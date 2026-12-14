# QwenCyber

QwenCyber is a small, local pentesting and cybersecurity assistant built on **Qwen3.5-4B**. It is meant to help with **authorized** security work: recon, enumeration, exploit triage, CTFs, writing reports, and blue-team analysis.

> **Status:** Planning only (2026-12-14). No code, weights or data in this repo yet. Start with [`AGENTS.md`](AGENTS.md).

## The idea in one paragraph

Stock Qwen3.5-4B refuses many normal security tasks (writing a port-scan script, explaining a CVE exploit chain, building a reverse shell for a CTF box). First we **abliterate** the model: we find the "refusal direction" in its residual stream and project it out of the weights, which removes reflexive refusals without retraining. Then **Claude Fable** (an AI agent) finds, cleans and, where needed, synthesizes a focused cybersecurity instruction dataset. We **QLoRA fine-tune** the abliterated model on that data in about 1–2 hours on free GPUs (Google Colab or Kaggle T4). Last, we ship it behind a clean **QwenCyber** interface: a chat UI plus an agent mode that can run real security tools in a sandbox, limited to targets that are explicitly in scope.

## Pipeline

```
Qwen/Qwen3.5-4B
   │  Phase 1: abliteration (refusal-direction removal)       → docs/01-abliteration.md
   ▼
qwencyber-4b-abliterated
   │  Phase 2: dataset collection/synthesis via Claude Fable   → docs/02-datasets.md
   │  Phase 3: QLoRA SFT on free Colab/Kaggle GPU (~1–2 h)     → docs/03-finetuning.md
   ▼
qwencyber-4b (merged + GGUF)
   │  Phase 4: evaluation (capability + refusal + regression)  → docs/05-evaluation.md
   │  Phase 5: QwenCyber interface + agent harness             → docs/04-interface.md
   ▼
QwenCyber app
```

## Repo map

| Path | What it is |
|---|---|
| [`AGENTS.md`](AGENTS.md) | **Read first.** Briefing and working rules for any AI agent picking this up |
| [`docs/PLAN.md`](docs/PLAN.md) | Overall goals, phases, timeline, decisions, open questions |
| [`docs/TEAM_SPLIT.md`](docs/TEAM_SPLIT.md) | **Who does what:** everyone shares abliteration + fine-tuning; dataset, frontend and backend split one each; handoffs, day-by-day plan |
| [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md) | Backend ↔ frontend API and SSE event schema |
| [`docs/01-abliteration.md`](docs/01-abliteration.md) | How to remove refusals from Qwen3.5-4B |
| [`docs/02-datasets.md`](docs/02-datasets.md) | Data spec, candidate sources, Fable collection/synthesis workflow |
| [`docs/03-finetuning.md`](docs/03-finetuning.md) | Free-tier QLoRA recipe (Unsloth / TRL), hyperparameters, export |
| [`docs/04-interface.md`](docs/04-interface.md) | QwenCyber UI and agent/tool harness design |
| [`docs/05-evaluation.md`](docs/05-evaluation.md) | Benchmarks and acceptance criteria |
| [`docs/RESPONSIBLE_USE.md`](docs/RESPONSIBLE_USE.md) | Scope rules and the guardrails built into the agent layer |
| [`TASKS.md`](TASKS.md) | Running checklist. Tick items off as they get done |

## Team

- [@asjad3](https://github.com/asjad3)
- [@Hamjaster](https://github.com/Hamjaster)
- [@malisaqib](https://github.com/malisaqib)

Everyone works on abliteration and fine-tuning. Beyond that: **Member 1** Dataset · **Member 2** Frontend · **Member 3** Backend. Members are claimed in [`docs/TEAM_SPLIT.md`](docs/TEAM_SPLIT.md).

## Constraints

- **$0 compute.** Free Colab / Kaggle GPUs only. No RunPod or Lambda credits.
- **Fast.** Fine-tuning has to fit in one free-tier session of about 1–2 hours.
- **Small.** 4B parameters, so it runs on a laptop once quantized (GGUF Q4_K_M is about 2.5–3 GB).
