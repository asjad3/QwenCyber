# AGENTS.md: briefing for AI agents

You are picking up **QwenCyber**: a 4B pentesting and cybersecurity assistant made by abliterating Qwen3.5-4B, fine-tuning it on curated security data using free GPUs, and shipping it behind a chat UI plus an agent interface. Read this file, then [`docs/PLAN.md`](docs/PLAN.md), then the phase doc for your task.

## Ground truth

- **Base model:** [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B). It has a hybrid architecture (Gated DeltaNet + gated attention, 32 layers) and is tagged image-text-to-text on HF. Before writing loading code, **check the model card** for the correct `transformers` class, the minimum `transformers` version and the chat template. Don't rely on what you remember about Qwen2.5/Qwen3.
- **Compute:** free tier only. That means Google Colab (T4 16 GB, session limits vary) or Kaggle (T4 x2 or P100, about 30 GPU-h/week). Every notebook must run end-to-end on a single **16 GB T4** and save checkpoints to Drive or HF Hub, because sessions can die at any time.
- **Data agent:** Claude Fable (`claude-fable-5-2`) finds, filters and synthesizes training data. See [`docs/02-datasets.md`](docs/02-datasets.md).
- **Artifacts:** weights and datasets go to **private** Hugging Face repos (under the team's HF account, TBD) and never into git. Git holds code, configs, notebooks and docs only.

## Phase ownership and status

There are three members. **All three share the abliteration and fine-tuning work**, each on their own free GPU quota. On top of that, each member owns one other area: **M1 = Dataset, M2 = Frontend, M3 = Backend**. See [`docs/TEAM_SPLIT.md`](docs/TEAM_SPLIT.md) for each member's tasks, handoffs and the day-by-day plan. **Find out which member your task belongs to and stay in that member's folders.** Keep this table updated when you start or finish something.

| Phase | Doc | Who | Status |
|---|---|---|---|
| 0. Repo + planning | this repo | asjad3 | ✅ done |
| 1. Abliteration | `docs/01-abliteration.md` | M1 (prompts + manual candidate), M2 (Heretic candidate), M3 (scoring + pick) | ⬜ todo |
| 2. Dataset | `docs/02-datasets.md` | M1 | 🟡 CyberStrike subset pipeline built (`data/scripts/prepare_cyberstrike.py`); defensive blend todo |
| 3. Fine-tune | `docs/03-finetuning.md` | M1 (data pipeline + run #1), M2 (notebook + run #2), M3 (run #3 + merge/export) | 🟡 Kaggle notebooks + configs built on stock Qwen3.5-4B (`finetune/`); runs not done yet |
| 4. Eval | `docs/05-evaluation.md` | M3 | ⬜ todo |
| 5a. Interface (UI) | `docs/04-interface.md`, `docs/API_CONTRACT.md` | M2 | ⬜ todo |
| 5b. Agent backend + sandbox + guardrails | `docs/04-interface.md`, `docs/API_CONTRACT.md` | M3 | ⬜ todo |

Phases 1 and 2 can run **in parallel**. Phase 3 needs both. The frontend is built against M3's mock server from day 1.

## Planned layout (create as you go)

```
abliteration/      notebooks + scripts for refusal-direction removal
data/
  sources.yaml     every source: URL, license, size, status
  scripts/         scrapers, converters, dedup, filters
  synth/           Fable prompts + generation scripts
  README.md        dataset card (mirrors the HF dataset card)
finetune/          Colab/Kaggle notebooks, training configs
eval/              eval harness, prompts, results/*.json
app/               QwenCyber UI + agent harness (see docs/04-interface.md)
docs/              planning docs (this folder)
```

## Working rules

1. **Update the docs as you work.** If a decision changes, edit the relevant `docs/*.md` and add a dated line to the *Decision log* in `docs/PLAN.md`. Tick items in `TASKS.md`.
2. **Verify, don't assume.** Model classes, library support for Qwen3.5 (Unsloth, Heretic, llama.cpp), dataset names and licenses all move fast. Check the source before depending on it, and record what you checked.
3. **Licenses matter.** Log every data source's license in `data/sources.yaml`. Leave out anything with unclear or non-commercial terms unless the team approves it. Don't bulk-scrape copyrighted writeups for redistribution. Summarizing or paraphrasing with attribution, done by the synthesis step, is the default.
4. **No secrets in git.** HF tokens and API keys go in Colab secrets / `.env` (gitignored).
5. **Small, reproducible steps.** Each notebook sets seeds, pins library versions in its first cell, and writes its outputs (weights, metrics) to a versioned HF repo.
6. **Guardrails live in the harness.** The model is uncensored on purpose. Safety comes from the agent layer: scope allowlist, command approval, audit log. See [`docs/RESPONSIBLE_USE.md`](docs/RESPONSIBLE_USE.md). Don't remove those to "make the demo smoother".
