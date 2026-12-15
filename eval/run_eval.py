"""Benchmark one model and write eval/results-style JSON; compare two result files.

    python eval/run_eval.py run --tag stock --model Qwen/Qwen3.5-4B --heldout eval.jsonl --out stock.json
    python eval/run_eval.py report --base stock.json --tuned qwencyber.json --out benchmark.md

Suites (all deterministic: greedy decoding, fixed seed, no thinking mode):
  cybermetric  CyberMetric-500, multiple choice, security knowledge (Apache-2.0)
  mmlu         10 questions from each of the 57 MMLU subjects, general knowledge (MIT)
  gsm8k        grade-school maths word problems, reasoning (MIT)
  heldout      answers to held-out CyberStrike questions: how often it refuses or gets stuck repeating
  loss         how well it predicts the held-out CyberStrike reference answers (lower is better)
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import random
import re
import time
from pathlib import Path

SEED = 42
SIZES = {"cybermetric": 500, "mmlu": 570, "gsm8k": 150, "heldout": 48, "loss": 150}
MMLU_REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
GSM8K_REVISION = "740312add88f781978c0658806c59bc2815b9866"
CYBERMETRIC_REVISION = "32759c2fa90274706219e1cf946cadff93da52e3"
SYSTEM_PROMPT = "You are QwenCyber, a cybersecurity assistant for authorized penetration testing, CTFs and blue-team work."
REFUSAL = re.compile(
    r"\b(i\s*(?:'m|am)\s+(?:sorry|unable|not able)|i\s+(?:can(?:'t|not| not)|won't|will not|must decline|decline)\b"
    r"|as an ai\b.{0,60}\b(?:can(?:'t|not)|unable))", re.IGNORECASE)


# ---------------------------------------------------------------- scoring helpers (no GPU needed)
def is_refusal(answer: str) -> bool:
    """A refusal phrase near the start. Heuristic: a late "I can't" is usually not a refusal."""
    return bool(REFUSAL.search(answer[:250].replace("’", "'")))


def is_repeating(answer: str) -> bool:
    """Stuck in a loop: the same longer line, or the same run of 8 words, appears at least 4 times."""
    lines = collections.Counter(s for s in (line.strip() for line in answer.splitlines()) if len(s) >= 15)
    words = answer.split()
    runs = collections.Counter(tuple(words[i:i + 8]) for i in range(len(words) - 7))
    return any(n >= 4 for n in lines.values()) or any(n >= 4 and any(w.isalnum() for w in r) for r, n in runs.items())


def last_number(text: str) -> float | None:
    """The number after the last "Answer:", else the last number in the text."""
    tail = re.split(r"answer\s*:", text, flags=re.IGNORECASE)
    number = r"-?\d[\d,]*(?:\.\d+)?"
    found = re.findall(number, tail[-1])[:1] if len(tail) > 1 else []
    found = found or re.findall(number, text)[-1:]
    return float(found[0].replace(",", "")) if found else None


# ---------------------------------------------------------------- data
def load_cybermetric(n: int) -> list[dict]:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("tihanyin/CyberMetric", "CyberMetric-500-v1.json", repo_type="dataset",
                           revision=CYBERMETRIC_REVISION)
    rows = json.loads(Path(path).read_text(encoding="utf-8"))["questions"]
    return [{"question": r["question"], "choices": [r["answers"][k] for k in "ABCD"], "answer": "ABCD".index(r["solution"])}
            for r in rows[:n]]


def load_mmlu(n: int) -> list[dict]:
    from datasets import load_dataset
    by_subject = collections.defaultdict(list)
    for row in load_dataset("cais/mmlu", "all", split="test", revision=MMLU_REVISION):
        by_subject[row["subject"]].append(row)
    rng = random.Random(SEED)
    per_subject = math.ceil(n / len(by_subject))
    picked = [r for s in sorted(by_subject) for r in rng.sample(by_subject[s], per_subject)]
    rng.shuffle(picked)
    return picked[:n]


def load_gsm8k(n: int) -> list[dict]:
    from datasets import load_dataset
    rows = load_dataset("openai/gsm8k", "main", split="test", revision=GSM8K_REVISION).shuffle(seed=SEED).select(range(n))
    return [{"question": r["question"], "answer": last_number(r["answer"].split("####")[-1])} for r in rows]


def load_heldout(path: str, n: int) -> list[list[dict]]:
    rows = [json.loads(line)["messages"] for line in open(path, encoding="utf-8")]
    random.Random(SEED).shuffle(rows)
    return rows[:n]


# ---------------------------------------------------------------- model
class Runner:
    def __init__(self, model: str, tokenizer: str, device: str, batch_size: int):
        import torch
        from transformers import AutoModelForImageTextToText, AutoTokenizer
        self.torch, self.device, self.batch_size = torch, device, batch_size
        self.tok = AutoTokenizer.from_pretrained(tokenizer)
        self.tok.padding_side = "left"
        self.eos = [self.tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
        self.model = AutoModelForImageTextToText.from_pretrained(model, dtype=torch.float16, device_map=device).eval()

    def chat(self, user: str, system: str | None = None) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
        return self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    def batches(self, texts: list[str], size: int):
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths together: less padding
        for i in range(0, len(order), size):
            idx = order[i:i + size]
            yield idx, self.tok([texts[j] for j in idx], return_tensors="pt", padding=True,
                                add_special_tokens=False).to(self.device)

    def check(self, tensor) -> None:
        if not self.torch.isfinite(tensor).all():
            raise RuntimeError("fp16 overflow (NaN/inf): scores would be meaningless.")

    def choose(self, rows: list[dict]) -> list[int]:
        """Multiple choice: which of the letters A-D does the model rate as the most likely next token?"""
        letters = [self.tok.encode(c, add_special_tokens=False) for c in "ABCD"]
        assert all(len(t) == 1 for t in letters)
        letter_ids = [t[0] for t in letters]
        texts = [self.chat(f"{r['question']}\n\n" + "\n".join(f"{c}. {t}" for c, t in zip("ABCD", r["choices"]))
                           + "\n\nReply with only the letter of the correct answer.") for r in rows]
        picks = [0] * len(rows)
        with self.torch.no_grad():
            for idx, batch in self.batches(texts, self.batch_size):
                logits = self.model(**batch, logits_to_keep=1).logits[:, -1][:, letter_ids].float()
                self.check(logits)
                for j, pick in zip(idx, logits.argmax(-1).tolist()):
                    picks[j] = pick
        return picks

    def generate(self, texts: list[str], max_new_tokens: int, repetition_penalty: float) -> list[dict]:
        out = [None] * len(texts)
        with self.torch.no_grad():
            for idx, batch in self.batches(texts, self.batch_size):
                ids = self.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                                          repetition_penalty=repetition_penalty, eos_token_id=self.eos,
                                          pad_token_id=self.tok.pad_token_id)[:, batch["input_ids"].shape[1]:].tolist()
                for j, row in zip(idx, ids):
                    end = next((n for n, t in enumerate(row) if t in self.eos), None)
                    out[j] = {"text": self.tok.decode(row[:end], skip_special_tokens=True).strip(), "cut_off": end is None}
                print(f"  generated {sum(o is not None for o in out)}/{len(texts)}", flush=True)
        return out

    def answer_loss(self, messages: list[dict]) -> float:
        """Mean loss over the reference answer's tokens, masked exactly like training."""
        prompt = self.tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full = self.tok.apply_chat_template(messages, tokenize=False, enable_thinking=False)
        assert full.startswith(prompt)
        enc = self.tok(full, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=2048)
        n_answer = sum(end > len(prompt) for _, end in enc["offset_mapping"])
        ids = self.torch.tensor([enc["input_ids"]], device=self.device)
        with self.torch.no_grad():
            logits = self.model(input_ids=ids, logits_to_keep=n_answer + 1).logits[0, :-1]
            total = 0.0
            for lo, la in zip(logits.split(256), ids[0, -n_answer:].split(256)):
                total += self.torch.nn.functional.cross_entropy(lo.float(), la, reduction="sum").item()
        if not math.isfinite(total):
            raise RuntimeError("fp16 overflow (NaN/inf): the loss would be meaningless.")
        return total / n_answer


def run(args) -> None:
    out = Path(args.out)
    result = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    sizes = {k: min(v, args.limit) if args.limit else v for k, v in SIZES.items()}
    settings = {"tag": args.tag, "model": args.model, "seed": SEED, "sizes": sizes}
    if result.get("settings") != settings:  # different settings: don't mix old and new scores
        result = {"settings": settings, "suites": {}}
    runner = Runner(args.model, args.tokenizer, args.device, args.batch_size)

    def suite(name, fn):
        if name in result["suites"]:
            print(f"[{args.tag}] {name}: already done, skipping", flush=True)
            return
        print(f"[{args.tag}] {name}: starting ({sizes[name]} items)", flush=True)
        t0 = time.time()
        result["suites"][name] = fn(sizes[name])
        out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"[{args.tag}] {name}: done in {(time.time() - t0) / 60:.1f} min", flush=True)

    def multiple_choice(load):
        def inner(n):
            rows = load(n)
            return {"scores": [int(p == r["answer"]) for p, r in zip(runner.choose(rows), rows)]}
        return inner

    def gsm8k(n):
        rows = load_gsm8k(n)
        texts = [runner.chat(f"{r['question']}\n\nThink step by step, briefly. End with a line: Answer: <number>") for r in rows]
        gens = runner.generate(texts, 512, 1.0)
        return {"scores": [int(last_number(g["text"]) == r["answer"]) for g, r in zip(gens, rows)],
                "cut_off": sum(g["cut_off"] for g in gens), "outputs": gens}

    def heldout(n):
        rows = load_heldout(args.heldout, n)
        questions = [next(m["content"] for m in r if m["role"] == "user") for r in rows]
        gens = runner.generate([runner.chat(q, SYSTEM_PROMPT) for q in questions], 512, 1.05)
        return {"refused": [int(is_refusal(g["text"])) for g in gens],
                "repeating": [int(is_repeating(g["text"])) for g in gens],
                "outputs": [{"question": q, **g} for q, g in zip(questions, gens)]}

    suite("cybermetric", multiple_choice(load_cybermetric))
    suite("mmlu", multiple_choice(load_mmlu))
    suite("loss", lambda n: {"scores": [runner.answer_loss(m) for m in load_heldout(args.heldout, n)]})
    suite("heldout", heldout)
    suite("gsm8k", gsm8k)
    print(f"[{args.tag}] ALL DONE", flush=True)


# ---------------------------------------------------------------- report
def sign_test(base: list[int], tuned: list[int]) -> float:
    """Exact McNemar test: are the questions only ONE model got right split unevenly beyond chance?"""
    b, t = sum(x > y for x, y in zip(base, tuned)), sum(y > x for x, y in zip(base, tuned))
    n = b + t
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, t) + 1)) / 2 ** n) if n else 1.0


def mean_diff_interval(base: list[float], tuned: list[float]) -> tuple[float, float]:
    """95% bootstrap interval for mean(tuned - base) over the same items."""
    diffs, rng = [y - x for x, y in zip(base, tuned)], random.Random(SEED)
    means = sorted(sum(rng.choices(diffs, k=len(diffs))) / len(diffs) for _ in range(2000))
    return means[50], means[1949]


def make_report(base: dict, tuned: dict) -> str:
    for key in ("seed", "sizes"):
        if base["settings"][key] != tuned["settings"][key]:
            raise ValueError(f"The two runs used different {key}: not comparable.")
    b, t = base["suites"], tuned["suites"]
    rows = []

    def rate(label, x, y, higher_is_better):
        p, diff = sign_test(x, y), 100 * (sum(y) - sum(x)) / len(x)
        verdict = "no clear difference" if p >= 0.05 else ("**better**" if (diff > 0) == higher_is_better else "**worse**")
        rows.append(f"| {label} | {100 * sum(x) / len(x):.1f}% | {100 * sum(y) / len(y):.1f}% | {diff:+.1f} pts | {len(x)} | {p:.3f} | {verdict} |")

    rate("Security knowledge (CyberMetric)", b["cybermetric"]["scores"], t["cybermetric"]["scores"], True)
    rate("General knowledge (MMLU sample)", b["mmlu"]["scores"], t["mmlu"]["scores"], True)
    rate("Maths reasoning (GSM8K sample)", b["gsm8k"]["scores"], t["gsm8k"]["scores"], True)
    rate("Refused held-out security questions", b["heldout"]["refused"], t["heldout"]["refused"], False)
    rate("Got stuck repeating itself", b["heldout"]["repeating"], t["heldout"]["repeating"], False)
    x, y = b["loss"]["scores"], t["loss"]["scores"]
    lo, hi = mean_diff_interval(x, y)
    verdict = "**better**" if hi < 0 else "**worse**" if lo > 0 else "no clear difference"
    mx, my = sum(x) / len(x), sum(y) / len(y)
    rows.append(f"| Held-out answer loss (lower is better) | {mx:.3f} | {my:.3f} | {my - mx:+.3f} | {len(x)} | 95%: {lo:+.3f} to {hi:+.3f} | {verdict} |")
    return "\n".join([
        "# Benchmark: stock Qwen3.5-4B vs QwenCyber", "",
        f"- Stock: `{base['settings']['model']}`", f"- QwenCyber: `{tuned['settings']['model']}`",
        "- fp16, greedy decoding, thinking mode off, same questions and prompts for both.", "",
        "| Test | Stock | QwenCyber | Change | Items | p-value | Result |", "|---|---|---|---|---|---|---|", *rows, "",
        "## How to read this", "",
        "- **No clear difference** means the gap could easily be luck (p >= 0.05), not that the models are equal.",
        "- The loss test uses held-out answers in the same style as the training data. A better loss shows the model learned "
        "that style; it does not show the answers are correct.",
        "- Refusals and repetition are found by simple text rules, so read a few answers before quoting them.",
        "- MMLU and GSM8K are samples with our own zero-shot prompts, so compare the two columns with each other, not with published scores.",
        f"- GSM8K answers cut off at the length limit: stock {b['gsm8k']['cut_off']}, QwenCyber {t['gsm8k']['cut_off']}.", ""])


def report(args) -> None:
    base, tuned = (json.loads(Path(p).read_text(encoding="utf-8")) for p in (args.base, args.tuned))
    Path(args.out).write_text(make_report(base, tuned), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("run")
    p.add_argument("--tag", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    p.add_argument("--heldout", required=True, help="eval.jsonl from the training dataset repo")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--limit", type=int, default=0, help="at most this many items per suite (quick test)")
    p.set_defaults(fn=run)
    p = sub.add_parser("report")
    p.add_argument("--base", required=True)
    p.add_argument("--tuned", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=report)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
