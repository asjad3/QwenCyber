# Team split

Two rules:

1. **Everyone does AI work.** Abliteration and fine-tuning are split three ways so every member gets hands-on with the model. It also triples our compute, because each member runs GPU jobs on **their own free Colab/Kaggle quota** in parallel.
2. **The rest is divided equally.** Dataset, frontend and backend each go to one member, sized to about the same effort.

| | AI work (shared) | Other work (one area each) | Est. total |
|---|---|---|---|
| **Member 1** | Prompt sets, tool-support checks, **manual abliteration** candidate, SFT data pipeline, fine-tune **run #1** | **Dataset** (with Claude Fable), agent prompt, model/dataset cards, demo | ~3.5 days |
| **Member 2** | **Heretic abliteration** candidate, training notebook, fine-tune **run #2** | **Frontend** (QwenCyber app UI) | ~3.5 days |
| **Member 3** | Measurement + eval harness, picks the winning abliteration, fine-tune **run #3**, merge + GGUF + serving | **Backend** (agent loop, sandbox, guardrails, mock server) | ~3.5 days |

> **Owners:** _TBD_. Put your GitHub handle next to a member number when you claim it, and update `AGENTS.md`.
> Team: [@asjad3](https://github.com/asjad3), [@Hamjaster](https://github.com/Hamjaster), [@malisaqib](https://github.com/malisaqib).
>
> | Member 1 | Member 2 | Member 3 |
> |---|---|---|
> | _TBD_ | _TBD_ | _TBD_ |

---

## Shared AI work

### Abliteration: two competing candidates, one judge

We build **two** abliterated models with different methods, measure both, and keep the better one. See [`01-abliteration.md`](01-abliteration.md).

| Who | Task | Est. |
|---|---|---|
| M1 | Verify Qwen3.5-4B loading (`transformers` class, version, chat template) and whether Heretic, Unsloth and llama.cpp support the hybrid architecture. Post findings in `abliteration/NOTES.md` | 0.25 d |
| M1 | Build the shared **harmful/harmless prompt sets** (+100–200 cyber prompts stock Qwen refuses), with an 80/20 train/held-out split, in `abliteration/prompts/` | 0.25 d |
| M1 | **Candidate B:** manual Arditi-style notebook (residual-stream hooks, per-layer direction, weight orthogonalization) on M1's own GPU quota | 0.5 d |
| M2 | **Candidate A:** Heretic run (KL/refusal Optuna search) on M2's own GPU quota, keeping the study on Drive so it can resume | 0.5 d |
| M3 | `eval/` measurement script: refusal rate on held-out prompts, KL vs. stock, quick MMLU/GSM8K subsets. Score **A, B and a community Qwen3.5-4B abliteration**, pick the winner, write `abliteration/report.md`, push `qwencyber-4b-abliterated` | 0.5 d |

### Fine-tuning: three parallel runs, best one ships

Everyone runs one config on their own free GPU at the same time. M3 evaluates all three and ships the best. See [`03-finetuning.md`](03-finetuning.md).

| Who | Task | Est. |
|---|---|---|
| M1 | **SFT data pipeline** shared by all runs: Qwen3.5 chat template, response-only loss masking, packing to 2048, loads `qwencyber-sft` from HF | 0.25 d |
| M2 | **Training notebook** (`finetune/train.ipynb` + Kaggle mirror): Unsloth (TRL+PEFT fallback), reads `finetune/configs/*.yaml`, checkpoints to HF every ~50 steps, pinned versions | 0.5 d |
| All | Each runs one config on their own account (about 1–1.5 h of GPU, which runs in the background while you do your other work) | 0.25 d each |
| M3 | Score the three adapters with the eval harness, merge the winner, export GGUF (Q4_K_M / Q5_K_M / Q8_0), smoke-test in Ollama, write the comparison table | 0.5 d |

Starting configs (adjust after the dry run):

| Run | Owner | LoRA r / alpha | LR | Epochs | Notes |
|---|---|---|---|---|---|
| #1 | M1 | 16 / 32 | 2e-4 | 2 | Baseline |
| #2 | M2 | 32 / 64 | 1e-4 | 2 | Higher capacity, lower LR |
| #3 | M3 | 16 / 32 | 2e-4 | 1 | Short run, checks whether 2 epochs overfit |

---

## Other work (one area each)

### Member 1: Dataset + agent prompt + docs (~2.25 d)

Read [`02-datasets.md`](02-datasets.md).

| # | Task | Est. |
|---|---|---|
| D1 | Claude Fable: source discovery + license log in `data/sources.yaml` | 0.25 d |
| D2 | Converters to the `messages` schema, Fable grounded synthesis for thin buckets, agent-trace examples | 0.75 d |
| D3 | LLM-judge filter, dedup, stratified train/eval split, push `qwencyber-sft` + dataset card; a 200-example sample on day 1 so M2 can test the notebook | 0.5 d |
| D4 | Agent system prompt + tool-call format in `app/server/prompts/` (M3's backend uses it) | 0.25 d |
| D5 | Model card, README results section, demo screen recording | 0.5 d |

**Folders:** `data/`, `app/server/prompts/`, `abliteration/prompts/`, `abliteration/manual/`

### Member 2: Frontend (~2.5 d)

Read [`04-interface.md`](04-interface.md) and [`API_CONTRACT.md`](API_CONTRACT.md). Build against M3's mock server from day 1.

| # | Task | Est. |
|---|---|---|
| F1 | Scaffold `app/web/` (Next.js + TS + Tailwind), theme, QwenCyber branding | 0.25 d |
| F2 | Chat mode: streaming, markdown + code copy, conversation list | 0.5 d |
| F3 | Engagement setup: scope editor, rules of engagement, authorization attestation | 0.5 d |
| F4 | Agent run view: plan, tool-call timeline, streamed output, approve/reject, scope-violation alerts | 0.75 d |
| F5 | Findings list, report download, audit log viewer (UI only; M3 serves the data) | 0.25 d |
| F6 | Switch to the real backend, polish, screenshots for the demo | 0.25 d |

**Folders:** `app/web/`, `abliteration/heretic/`, `finetune/` (notebook + configs)

### Member 3: Backend + platform (~2.25 d)

Read [`04-interface.md`](04-interface.md), [`API_CONTRACT.md`](API_CONTRACT.md) and [`RESPONSIBLE_USE.md`](RESPONSIBLE_USE.md). Develop against **stock Qwen3.5-4B in Ollama** until the fine-tuned model ships.

| # | Task | Est. |
|---|---|---|
| B1 | Mock server that replays `API_CONTRACT.md` events, so M2 is unblocked on day 1 | 0.25 d |
| B2 | FastAPI backend: `/chat` + agent plan → tool → observe loop over the OpenAI-compatible model API, SSE events | 0.5 d |
| B3 | Docker sandbox + tool registry with validated args | 0.5 d |
| B4 | Guardrails: scope allowlist, approval gate, append-only audit log, rate caps | 0.5 d |
| B5 | Findings/report generation (MD/PDF) + audit-log endpoints; `docker-compose.yml` for model + backend + web | 0.5 d |

**Folders:** `app/server/` (except `prompts/`), `app/sandbox/`, `app/mock/`, `eval/`, `docker-compose.yml`

---

## Handoffs

| # | From → To | What | Due |
|---|---|---|---|
| H1 | M1 → M2, M3 | Tool-support findings + prompt sets | Day 1 |
| H2 | M3 → M2 | Mock API server | Day 1 |
| H3 | M1 → M2 | 200-example SFT sample (to test the notebook) | Day 1 |
| H4 | M1, M2 → M3 | Abliteration candidates B and A on HF | Day 2 |
| H5 | M3 → All | Winning abliterated model + eval harness | End of day 2 |
| H6 | M1 → All | Full `qwencyber-sft` + SFT data pipeline | Morning of day 3 |
| H7 | M1, M2, M3 → M3 | Three LoRA adapters on HF | End of day 3 |
| H8 | M3 → All | Final `qwencyber-4b` served at an OpenAI-compatible endpoint + eval table | Day 4 |

## Day-by-day

| Day | Member 1 | Member 2 | Member 3 |
|---|---|---|---|
| 1 | Tool checks, prompt sets, 200-sample → start dataset | Heretic setup, training notebook skeleton → F1 | Measurement script, mock server → B2 |
| 2 | **Manual abliteration run** · dataset D2–D3 | **Heretic run** · F2, F3 | **Score candidates, pick winner** · B2, B3 |
| 3 | SFT pipeline · **fine-tune run #1** · D4 | **Fine-tune run #2** · F4 | **Fine-tune run #3** · B4 |
| 4 | D5 (cards, README) | F4, F5 | **Pick + merge + GGUF + serve** · B5 |
| 5 | Demo recording | F6 integration | Integration support |

## Working agreements

- **Branches:** `m1/<topic>`, `m2/<topic>`, `m3/<topic>`. PR into `main`; one other member reviews.
- **GPU etiquette:** every GPU job checkpoints to HF/Drive and pins its library versions, so anyone can resume it from their own account if your quota runs out.
- **Daily sync:** at the end of each day, tick your items in `TASKS.md` and update `AGENTS.md`.
- **Guardrails** in `app/server/` are not optional, and the frontend must show approvals and scope errors rather than hide them. See `RESPONSIBLE_USE.md`.
