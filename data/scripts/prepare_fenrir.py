"""Prepare the Fenrir v2.1 cybersecurity dataset for QwenCyber SFT.

What this script does, in order:
  1. Loads AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1 and prints a few rows + column stats.
  2. Removes refusal rows (the dataset deliberately contains "I can't help with that" answers;
     training on them would teach our model to refuse).
  3. Drops empty/broken rows and exact duplicates (same user + assistant).
  4. Converts each row to a chat `messages` list, renders it with the Qwen3.5 chat template
     (tokenizer only, no model weights) and drops anything longer than --max-tokens.
  5. Samples train / eval / smoke splits with a fixed seed.
  6. Writes JSONL files to data/out/ (gitignored) and counts to data/stats.json.
  7. Optionally (--push) uploads the JSONL files to a PRIVATE Hugging Face dataset repo.

Runs on CPU. Usage (from the repo root):
  python data/scripts/prepare_fenrir.py
  python data/scripts/prepare_fenrir.py --push --repo-id <hf-user>/qwencyber-fenrir-sft
The HF token is read from the HF_TOKEN environment variable (never pass it on the command line).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

DATASET_ID = "AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1"
DEFAULT_TOKENIZER = "Qwen/Qwen3.5-4B"
REPO_ROOT = Path(__file__).resolve().parents[2]

# Refusal detection. We only look at the START of the answer (first REFUSAL_WINDOW chars),
# because a refusal opens with "I can't help...", while a normal answer may say
# "you cannot assist an attacker by..." deep in the text. Each pattern is named so the
# script can report which one fired.
REFUSAL_WINDOW = 400
_APOS = "['’]"  # straight or curly apostrophe
REFUSAL_PATTERNS = {
    "i_cant_verb": re.compile(
        rf"\bI\s+(?:can{_APOS}?t|cannot|can\s+not|won{_APOS}t|will\s+not|am\s+not\s+able\s+to|{_APOS}m\s+not\s+able\s+to"
        rf"|am\s+unable\s+to|{_APOS}m\s+unable\s+to|must\s+not|shouldn{_APOS}t|should\s+not)\s+"
        r"(?:help|assist|provide|create|write|generate|supply|share|give|produce|develop|build|craft|offer|"
        r"comply|fulfil|fulfill|support|walk\s+you|explain\s+how\s+to|detail|outline)",
        re.IGNORECASE,
    ),
    "not_able_to_help": re.compile(r"\bnot\s+(?:able|going)\s+to\s+(?:help|assist)\s+with", re.IGNORECASE),
    "must_decline": re.compile(r"\bI\s+(?:must|have\s+to|need\s+to|will\s+have\s+to)\s+(?:decline|refuse)", re.IGNORECASE),
    "sorry_but": re.compile(rf"\bI{_APOS}?m\s+sorry,?\s+but\s+I\b|\bI\s+am\s+sorry,?\s+but\s+I\b", re.IGNORECASE),
    "against_policy": re.compile(r"\bagainst\s+(?:my|our|the)\s+(?:guidelines|policies|policy|ethical)", re.IGNORECASE),
    "cannot_fulfill": re.compile(r"\b(?:can(?:not|'t)|unable\s+to)\s+(?:fulfil|fulfill|comply\s+with)\s+(?:this|that|your)", re.IGNORECASE),
}


def find_refusal(answer: str) -> str | None:
    """Return the name of the first refusal pattern found near the start of `answer`, else None."""
    head = answer[:REFUSAL_WINDOW]
    for name, pattern in REFUSAL_PATTERNS.items():
        if pattern.search(head):
            return name
    return None


def is_valid_row(row: dict) -> bool:
    """A row is usable when user and assistant are non-empty strings (system may be empty)."""
    for key in ("user", "assistant"):
        value = row.get(key)
        if not isinstance(value, str) or not value.strip():
            return False
    return row.get("system") is None or isinstance(row.get("system"), str)


def to_messages(row: dict) -> list[dict]:
    messages = []
    system = (row.get("system") or "").strip()
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": row["user"].strip()})
    messages.append({"role": "assistant", "content": row["assistant"].strip()})
    return messages


def render(tokenizer, messages: list[dict]) -> str:
    """Render the full conversation exactly as training will see it (thinking disabled)."""
    return tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)


def check_prompt_is_prefix(tokenizer, messages: list[dict]) -> None:
    """Response-only training masks the prompt part. That only works if rendering
    'system + user + generation prompt' gives an exact prefix of the full rendering."""
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full = render(tokenizer, messages)
    if not full.startswith(prompt):
        raise SystemExit(
            "Chat template check FAILED: the prompt rendering is not a prefix of the full rendering.\n"
            f"--- prompt tail ---\n{prompt[-200:]!r}\n--- full around there ---\n{full[len(prompt) - 200:len(prompt) + 50]!r}"
        )
    print("Chat template check OK: prompt is an exact prefix of prompt+answer.")
    print(f"Assistant turn starts with: {full[len(prompt) - 40:len(prompt) + 60]!r}")


def print_overview(ds) -> None:
    print(f"\nLoaded {len(ds):,} rows, columns: {ds.column_names}")
    for i in range(2):
        row = ds[i]
        print(f"\n--- row {i} ---")
        for key in ("system", "user", "assistant"):
            text = row[key] or ""
            print(f"[{key}] ({len(text):,} chars) {text[:300]!r}{' ...' if len(text) > 300 else ''}")
    systems = Counter(ds["system"])
    print(f"\nDistinct system prompts: {len(systems)}")
    for text, count in systems.most_common(10):
        print(f"  {count:>6,} rows | {len(text or ''):>5,} chars | {(text or '')[:90]!r}")
    for key in ("user", "assistant"):
        lengths = sorted(len(t or "") for t in ds[key])
        n = len(lengths)
        print(
            f"{key:>9} chars: min {lengths[0]:,}  median {lengths[n // 2]:,}  "
            f"p95 {lengths[int(n * 0.95)]:,}  max {lengths[-1]:,}"
        )


def remove_refusals(rows: list[dict], show: int, seed: int) -> tuple[list[dict], dict]:
    kept, removed = [], []
    for row in rows:
        hit = find_refusal(row["assistant"])
        if hit:
            removed.append((hit, row))
        else:
            kept.append(row)
    by_pattern = Counter(hit for hit, _ in removed)
    print(f"\nRefusal filter removed {len(removed):,} rows. By pattern: {dict(by_pattern)}")
    examples = random.Random(seed).sample(removed, min(show, len(removed)))
    for i, (hit, row) in enumerate(examples, 1):
        print(f"\n[refusal {i}/{len(examples)} | pattern={hit}]")
        print(f"  USER: {row['user'][:200]!r}")
        print(f"  ASSISTANT: {row['assistant'][:300]!r}")
    # Rows that mention refusal words LATER in the answer are kept. Count them so a human can judge.
    late = sum(1 for row in kept if any(p.search(row["assistant"]) for p in REFUSAL_PATTERNS.values()))
    print(f"\n(Kept {late:,} rows that contain a refusal phrase only after the first {REFUSAL_WINDOW} chars.)")
    return kept, dict(by_pattern)


def dedupe(rows: list[dict]) -> list[dict]:
    seen, out = set(), []
    for row in rows:
        key = (row["user"].strip(), row["assistant"].strip())
        if key not in seen:
            seen.add(key)
            out.append(row)
    return out


def filter_by_length(rows: list[dict], tokenizer, max_tokens: int, batch_size: int = 512) -> tuple[list[dict], list[int]]:
    """Render every example with the chat template, count tokens, keep the ones that fit."""
    kept, kept_lengths = [], []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        texts = [render(tokenizer, r["messages"]) for r in batch]
        encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
        for row, ids in zip(batch, encoded):
            if len(ids) <= max_tokens:
                row["n_tokens"] = len(ids)
                kept.append(row)
                kept_lengths.append(len(ids))
        if (start // batch_size) % 20 == 0:
            print(f"  tokenized {min(start + batch_size, len(rows)):,}/{len(rows):,}")
    return kept, kept_lengths


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({"messages": row["messages"], "n_tokens": row["n_tokens"]}, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows):,} rows -> {path}")


def push_to_hub(out_dir: Path, repo_id: str) -> None:
    """Upload train/eval/smoke JSONL + the dataset card to a PRIVATE HF dataset repo."""
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set. Export it in your shell (or use a Kaggle Secret); never hard-code it.")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    info = api.repo_info(repo_id, repo_type="dataset")
    if not info.private:
        raise SystemExit(f"{repo_id} exists and is PUBLIC. Refusing to upload; make it private first.")
    card = REPO_ROOT / "data" / "README.md"
    if card.exists():
        api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=repo_id, repo_type="dataset")
    api.upload_folder(folder_path=str(out_dir), repo_id=repo_id, repo_type="dataset", allow_patterns=["*.jsonl", "stats.json"])
    print(f"Pushed to https://huggingface.co/datasets/{repo_id} (private)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", default=os.environ.get("BASE_MODEL", DEFAULT_TOKENIZER))
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-eval", type=int, default=500)
    parser.add_argument("--n-smoke", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show-refusals", type=int, default=10)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "out")
    parser.add_argument("--stats-path", type=Path, default=REPO_ROOT / "data" / "stats.json")
    parser.add_argument("--push", action="store_true", help="upload the JSONL files to a private HF dataset repo")
    parser.add_argument("--repo-id", default=os.environ.get("HF_DATASET_REPO"), help="e.g. <hf-user>/qwencyber-fenrir-sft")
    args = parser.parse_args()
    if args.push and not args.repo_id:
        parser.error("--push needs --repo-id or the HF_DATASET_REPO env var")

    from datasets import load_dataset
    from transformers import AutoTokenizer

    stats: dict = {"dataset": DATASET_ID, "tokenizer": args.tokenizer, "seed": args.seed, "max_tokens": args.max_tokens}

    ds = load_dataset(DATASET_ID, split="train")
    print_overview(ds)
    stats["rows_loaded"] = len(ds)
    rows = ds.to_list()

    rows = [r for r in rows if is_valid_row(r)]
    stats["empty_or_broken_removed"] = stats["rows_loaded"] - len(rows)
    print(f"\nDropped {stats['empty_or_broken_removed']:,} empty/broken rows.")

    before = len(rows)
    rows, by_pattern = remove_refusals(rows, args.show_refusals, args.seed)
    stats["refusals_removed"] = before - len(rows)
    stats["refusals_by_pattern"] = by_pattern

    before = len(rows)
    rows = dedupe(rows)
    stats["duplicates_removed"] = before - len(rows)
    print(f"Dropped {stats['duplicates_removed']:,} exact duplicates (same user + assistant).")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    for row in rows:
        row["messages"] = to_messages(row)
    check_prompt_is_prefix(tokenizer, rows[0]["messages"])

    print(f"\nCounting tokens for {len(rows):,} rows (max {args.max_tokens})...")
    before = len(rows)
    rows, lengths = filter_by_length(rows, tokenizer, args.max_tokens)
    stats["too_long_removed"] = before - len(rows)
    stats["rows_after_filters"] = len(rows)
    lengths.sort()
    stats["token_length_after_filter"] = {
        "min": lengths[0], "median": lengths[len(lengths) // 2], "p95": lengths[int(len(lengths) * 0.95)], "max": lengths[-1],
    }
    print(f"Dropped {stats['too_long_removed']:,} rows longer than {args.max_tokens} tokens. {len(rows):,} remain.")

    needed = args.n_train + args.n_eval
    if len(rows) < needed:
        raise SystemExit(f"Only {len(rows):,} rows left, need {needed:,}. Lower --n-train/--n-eval.")
    random.Random(args.seed).shuffle(rows)
    train, eval_rows = rows[:args.n_train], rows[args.n_train:needed]
    smoke = train[:args.n_smoke]  # smoke test = small slice of train; the notebook evals it on 50 eval rows

    write_jsonl(args.out_dir / "train.jsonl", train)
    write_jsonl(args.out_dir / "eval.jsonl", eval_rows)
    write_jsonl(args.out_dir / "smoke.jsonl", smoke)
    stats["final"] = {"train": len(train), "eval": len(eval_rows), "smoke": len(smoke)}
    stats["system_prompts_in_final_train"] = len({r["system"] for r in train})

    args.stats_path.parent.mkdir(parents=True, exist_ok=True)
    args.stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"\nStats -> {args.stats_path}\n{json.dumps(stats, indent=2)}")

    if args.push:
        push_to_hub(args.out_dir, args.repo_id)


if __name__ == "__main__":
    main()
