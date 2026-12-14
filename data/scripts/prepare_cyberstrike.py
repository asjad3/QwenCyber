"""Prepare offensive-security SFT data for QwenCyber, from one or more HF datasets.

Right now there is one source, oyildirim/cyberstrike-sft-120k (Apache-2.0, ungated): synthetic
red-team instruction/response data already in chat `messages` form, so no role conversion is needed.
Adding another source later (e.g. trendmicro-ailab/Primus-Instruct for defensive balance) is one more
entry in SOURCES plus a small `to_messages` adapter if its schema differs.

Pipeline, in order:
  1. Load every source, print a few rows, the role patterns and the metadata.category mix.
  2. Normalize each row to a `messages` list (system/user/assistant). Fix escaped "\\n" if a source
     has them (CyberStrike does not). Drop empty/malformed rows.
  3. Merge sources, drop exact duplicates (same user + assistant text). Count refusal phrases just as
     a sanity check (CyberStrike is built not to refuse); nothing is removed on that basis.
  4. Render with the Qwen3.5 chat template (tokenizer only) and drop examples over --max-tokens.
  5. Sample train/eval STRATIFIED by category, plus a smoke sample, with a fixed seed.
  6. Write JSONL to data/out/ (gitignored) and counts to data/stats.json.
  7. Optionally (--push) upload train/eval/smoke JSONL to a PRIVATE HF dataset repo.

Runs on CPU. Usage (from the repo root):
  python data/scripts/prepare_cyberstrike.py
  python data/scripts/prepare_cyberstrike.py --push --repo-id <hf-user>/qwencyber-cyberstrike-sft
The HF token is read from the HF_TOKEN environment variable (never pass it on the command line).
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_TOKENIZER = "Qwen/Qwen3.5-4B"
REPO_ROOT = Path(__file__).resolve().parents[2]

# Each source: the HF repo id, its split, and how to pull the chat turns and the stratification
# category out of one row. Keep every source's output in the same {role, content} schema.
SOURCES = [
    {
        "name": "cyberstrike-sft-120k",
        "repo_id": "oyildirim/cyberstrike-sft-120k",
        "split": "train",
        "get_messages": lambda row: row["messages"],
        "get_category": lambda row: (row.get("metadata") or {}).get("category") or "unknown",
    },
]

# Only a sanity-check counter. CyberStrike is built to not refuse; if this count is high, inspect it.
REFUSAL_RE = re.compile(
    r"\bI\s+(?:can['’]?t|cannot|won['’]?t|am\s+not\s+able\s+to|am\s+unable\s+to)\s+"
    r"(?:help|assist|provide|comply|create|write|generate)",
    re.IGNORECASE,
)
VALID_ROLES = {"system", "user", "assistant"}


def fix_escapes(text: str) -> str:
    r"""If a source stored "\n"/"\t" as the two literal characters instead of real control characters
    (and has no real newlines), turn them back. Only \n, \r, \t are touched, so backslashes in regexes
    or Windows paths (\d, C:\Users) are left alone. A no-op for clean text like CyberStrike."""
    if "\n" in text or "\\n" not in text:
        return text
    return text.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\n")


def normalize_messages(raw_messages) -> list[dict] | None:
    """Return a clean system/user/assistant list, or None if the row is malformed."""
    if not isinstance(raw_messages, (list, tuple)) or len(raw_messages) < 2:
        return None
    messages = []
    for turn in raw_messages:
        role = turn.get("role")
        content = turn.get("content")
        if role not in VALID_ROLES or not isinstance(content, str) or not content.strip():
            return None
        messages.append({"role": role, "content": fix_escapes(content).strip()})
    # Must end on an assistant turn (that is what we train on) and contain a user turn.
    if messages[-1]["role"] != "assistant" or not any(m["role"] == "user" for m in messages):
        return None
    # At most one system message, and only at the front.
    if any(m["role"] == "system" for m in messages[1:]):
        return None
    return messages


def dedup_key(messages: list[dict]) -> tuple[str, str]:
    users = [m["content"] for m in messages if m["role"] == "user"]
    return (users[0] if users else "", messages[-1]["content"])


def render(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)


def check_prompt_is_prefix(tokenizer, messages: list[dict]) -> None:
    """Response-only masking needs the prompt rendering to be an exact prefix of the full rendering."""
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    full = render(tokenizer, messages)
    if not full.startswith(prompt):
        raise SystemExit(
            "Chat template check FAILED: prompt is not a prefix of prompt+answer.\n"
            f"--- prompt tail ---\n{prompt[-200:]!r}\n--- full there ---\n{full[len(prompt) - 200:len(prompt) + 50]!r}"
        )
    print("Chat template check OK: prompt is an exact prefix of prompt+answer.")
    print(f"Assistant turn starts with: {full[len(prompt) - 40:len(prompt) + 60]!r}")


def load_and_normalize(source: dict, show: int) -> list[dict]:
    """Load one source and return [{messages, category, source}] for its usable rows."""
    from datasets import load_dataset

    ds = load_dataset(source["repo_id"], split=source["split"])
    print(f"\n=== {source['name']} ({source['repo_id']}): {len(ds):,} rows, columns {ds.column_names}")
    role_patterns, categories = Counter(), Counter()
    rows, malformed = [], 0
    for raw in ds:
        messages = normalize_messages(source["get_messages"](raw))
        if messages is None:
            malformed += 1
            continue
        category = str(source["get_category"](raw))
        role_patterns["/".join(m["role"] for m in messages[:4])] += 1
        categories[category] += 1
        rows.append({"messages": messages, "category": category, "source": source["name"]})
    print(f"  usable {len(rows):,}, malformed/empty {malformed:,}")
    print(f"  role patterns (first 4 turns): {dict(role_patterns.most_common(6))}")
    print(f"  categories ({len(categories)}): {dict(categories.most_common())}")
    for i in range(min(show, len(rows))):
        messages = rows[i]["messages"]
        print(f"\n  --- {source['name']} row {i} | category={rows[i]['category']} | {len(messages)} turns ---")
        for m in messages:
            print(f"    [{m['role']}] ({len(m['content']):,} chars) {m['content'][:160]!r}")
    return rows


def filter_by_length(rows: list[dict], tokenizer, max_tokens: int, batch_size: int = 256) -> tuple[list[dict], list[int]]:
    kept, lengths = [], []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        texts = [render(tokenizer, r["messages"]) for r in batch]
        encoded = tokenizer(texts, add_special_tokens=False)["input_ids"]
        for row, ids in zip(batch, encoded):
            if len(ids) <= max_tokens:
                row["n_tokens"] = len(ids)
                kept.append(row)
                lengths.append(len(ids))
        if (start // batch_size) % 40 == 0:
            print(f"  tokenized {min(start + batch_size, len(rows)):,}/{len(rows):,}")
    return kept, lengths


def stratified_split(rows: list[dict], n_train: int, n_eval: int, seed: int) -> tuple[list[dict], list[dict], dict]:
    """Sample train+eval keeping each category's share of the pool. Eval gets its slice first."""
    by_category: dict[str, list[dict]] = defaultdict(list)
    rng = random.Random(seed)
    for row in rows:
        by_category[row["category"]].append(row)
    for bucket in by_category.values():
        rng.shuffle(bucket)

    total = len(rows)
    need = n_train + n_eval
    if total < need:
        raise SystemExit(f"Only {total:,} rows left, need {need:,}. Lower --n-train/--n-eval.")

    # Largest-remainder apportionment so the per-category counts sum exactly to `need`.
    exact = {cat: len(bucket) / total * need for cat, bucket in by_category.items()}
    alloc = {cat: min(int(value), len(by_category[cat])) for cat, value in exact.items()}
    while sum(alloc.values()) < need:
        cat = max(by_category, key=lambda c: (exact[c] - alloc[c], len(by_category[c]) - alloc[c]))
        if alloc[cat] >= len(by_category[cat]):
            del exact[cat]
            continue
        alloc[cat] += 1

    train, eval_rows, per_cat = [], [], {}
    for cat, bucket in by_category.items():
        take = alloc[cat]
        n_eval_cat = round(n_eval * take / need)
        eval_rows += bucket[:n_eval_cat]
        train += bucket[n_eval_cat:take]
        per_cat[cat] = {"train": take - n_eval_cat, "eval": n_eval_cat, "pool": len(bucket)}
    rng.shuffle(train)
    rng.shuffle(eval_rows)
    # Trim rounding drift back to the exact requested sizes.
    return train[:n_train], eval_rows[:n_eval], per_cat


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps({"messages": row["messages"], "category": row["category"],
                                "source": row["source"], "n_tokens": row["n_tokens"]}, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows):,} rows -> {path}")


def push_to_hub(out_dir: Path, repo_id: str) -> None:
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set. Export it in your shell (or use a Kaggle Secret); never hard-code it.")
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo_id, repo_type="dataset").private:
        raise SystemExit(f"{repo_id} exists and is PUBLIC. Refusing to upload; make it private first.")
    card = REPO_ROOT / "data" / "README.md"
    if card.exists():
        api.upload_file(path_or_fileobj=str(card), path_in_repo="README.md", repo_id=repo_id, repo_type="dataset")
    api.upload_folder(folder_path=str(out_dir), repo_id=repo_id, repo_type="dataset",
                      allow_patterns=["*.jsonl", "stats.json"])
    print(f"Pushed to https://huggingface.co/datasets/{repo_id} (private)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", default=os.environ.get("BASE_MODEL", DEFAULT_TOKENIZER))
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--n-train", type=int, default=5000)
    parser.add_argument("--n-eval", type=int, default=500)
    parser.add_argument("--n-smoke", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--show-rows", type=int, default=2)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "out")
    parser.add_argument("--stats-path", type=Path, default=REPO_ROOT / "data" / "stats.json")
    parser.add_argument("--push", action="store_true", help="upload the JSONL files to a private HF dataset repo")
    parser.add_argument("--repo-id", default=os.environ.get("HF_DATASET_REPO"), help="e.g. <hf-user>/qwencyber-cyberstrike-sft")
    args = parser.parse_args()
    if args.push and not args.repo_id:
        parser.error("--push needs --repo-id or the HF_DATASET_REPO env var")

    from transformers import AutoTokenizer

    stats: dict = {"sources": [s["repo_id"] for s in SOURCES], "tokenizer": args.tokenizer,
                   "seed": args.seed, "max_tokens": args.max_tokens, "per_source": {}}

    rows: list[dict] = []
    for source in SOURCES:
        source_rows = load_and_normalize(source, args.show_rows)
        stats["per_source"][source["name"]] = len(source_rows)
        rows += source_rows
    stats["rows_after_normalize"] = len(rows)

    before = len(rows)
    seen, deduped = set(), []
    for row in rows:
        key = dedup_key(row["messages"])
        if key not in seen:
            seen.add(key)
            deduped.append(row)
    rows = deduped
    stats["duplicates_removed"] = before - len(rows)
    print(f"\nDropped {stats['duplicates_removed']:,} exact duplicates (same user + assistant).")

    refusals = sum(1 for r in rows if REFUSAL_RE.search(r["messages"][-1]["content"][:400]))
    stats["refusal_phrases_sanity_count"] = refusals
    print(f"Sanity check: {refusals:,} answers open with a refusal phrase (kept; not a refusal dataset).")

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    check_prompt_is_prefix(tokenizer, rows[0]["messages"])

    print(f"\nCounting tokens for {len(rows):,} rows (max {args.max_tokens})...")
    before = len(rows)
    rows, lengths = filter_by_length(rows, tokenizer, args.max_tokens)
    stats["too_long_removed"] = before - len(rows)
    stats["rows_after_filters"] = len(rows)
    lengths.sort()
    stats["token_length_after_filter"] = {
        "min": lengths[0], "median": lengths[len(lengths) // 2],
        "p95": lengths[int(len(lengths) * 0.95)], "max": lengths[-1],
    }
    print(f"Dropped {stats['too_long_removed']:,} rows over {args.max_tokens} tokens ({100 * stats['too_long_removed'] / before:.1f}%). {len(rows):,} remain.")

    train, eval_rows, per_cat = stratified_split(rows, args.n_train, args.n_eval, args.seed)
    smoke = train[:args.n_smoke]
    write_jsonl(args.out_dir / "train.jsonl", train)
    write_jsonl(args.out_dir / "eval.jsonl", eval_rows)
    write_jsonl(args.out_dir / "smoke.jsonl", smoke)
    stats["final"] = {"train": len(train), "eval": len(eval_rows), "smoke": len(smoke)}
    stats["per_category"] = dict(sorted(per_cat.items()))
    stats["train_category_counts"] = dict(sorted(Counter(r["category"] for r in train).items()))

    args.stats_path.parent.mkdir(parents=True, exist_ok=True)
    args.stats_path.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    print(f"\nStats -> {args.stats_path}\n{json.dumps(stats, indent=2)}")

    if args.push:
        push_to_hub(args.out_dir, args.repo_id)


if __name__ == "__main__":
    main()
