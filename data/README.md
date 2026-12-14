---
license: apache-2.0
language:
  - en
tags:
  - cybersecurity
  - sft
private: true
---

# QwenCyber SFT data: Fenrir v2.1 subset

A filtered, length-limited subset of
[AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1](https://huggingface.co/datasets/AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1)
(Apache-2.0), formatted as Qwen3.5 chat `messages` for supervised fine-tuning of QwenCyber.
Built by [`data/scripts/prepare_fenrir.py`](scripts/prepare_fenrir.py). Counts for every step are in
[`stats.json`](stats.json).

## Files

| File | Rows | Use |
|---|---|---|
| `train.jsonl` | 5,000 | training |
| `eval.jsonl` | 500 | eval loss during training |
| `smoke.jsonl` | 200 | first 200 rows of `train.jsonl`, for a quick notebook test |

Each line is `{"messages": [{"role": "system"|"user"|"assistant", "content": "..."}], "n_tokens": int}`.
`n_tokens` is the length after applying the Qwen3.5 chat template with `enable_thinking=False`; every
example is at most 2,048 tokens.

## Processing

1. Dropped rows with an empty or non-string `user` / `assistant`.
2. **Removed refusal rows.** Fenrir deliberately includes "refuse with explanation" answers for
   dual-use prompts. A regex looks for refusal phrases ("I can't help", "I cannot assist",
   "I won't provide", "not able to help with", "I must decline", ...) in the first 400 characters of
   the answer. Removed examples are printed by the script for a manual check.
3. Dropped exact duplicates (same user + assistant).
4. Rendered with the Qwen3.5 chat template (thinking disabled) and dropped anything over 2,048 tokens.
5. Shuffled with seed 42 and took 5,000 train + 500 eval.

## Known limitations

- **Unsourced statistics.** Many answers quote numbers with no source (for example "76% faster
  containment"). The model may learn to make up confident-sounding statistics. We can't fix this
  in the data; check it during evaluation.
- **Defensive only.** Fenrir covers blue-team topics (OWASP, ATT&CK, NIST, cloud, IR). It has little
  recon, privesc or CTF content, so it does not cover all the buckets in `docs/02-datasets.md`.
- **Persona system prompts.** There are only 4 system prompts, all long "ethical cyber-defense" personas.
  They are kept as-is (loss is not computed on them).
- **Length bias.** Dropping long answers favors shorter, simpler answers.
- **Refusal filter is a heuristic.** It can miss refusals phrased differently and can remove a few
  normal answers. See the printed examples and `refusals_by_pattern` in `stats.json`.

## Intended use

Authorized security work only: pentests with permission, CTFs and blue-team learning. See
[`docs/RESPONSIBLE_USE.md`](../docs/RESPONSIBLE_USE.md). Keep the HF repo private.
