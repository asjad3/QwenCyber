# Team split: three equal parts

The project is split into three parts of roughly equal effort (about 3 working days each). Each part has one owner, clear deliverables, and fixed handoff contracts so all three can work in parallel from day 1.

| Part | Role | Owner | Phases covered | Est. effort |
|---|---|---|---|---|
| **A** | AI Architect | _TBD_ | 1 Abliteration, 3 Fine-tune, 4 Eval, model serving | ~3 days |
| **B** | Frontend | _TBD_ | 5 Interface (all UI), demo | ~3 days |
| **C** | Data + Platform | _TBD_ | 2 Dataset (with Claude Fable), 5 agent backend, sandbox, guardrails | ~3 days |

> Owners: fill in the GitHub handle when you claim a part, and update the phase table in [`AGENTS.md`](../AGENTS.md).
> Team: [@asjad3](https://github.com/asjad3), [@Hamjaster](https://github.com/Hamjaster), [@malisaqib](https://github.com/malisaqib).

---

## Part A: AI Architect

Owns everything that changes or measures the **model weights**, and how the model is served and prompted.

**Read:** [`01-abliteration.md`](01-abliteration.md), [`03-finetuning.md`](03-finetuning.md), [`05-evaluation.md`](05-evaluation.md)

| # | Work | Est. |
|---|---|---|
| A1 | Verify Qwen3.5-4B loading (`transformers` class, version, chat template) and tool support: Heretic, Unsloth, llama.cpp | 0.25 d |
| A2 | Abliteration: prompt sets, Heretic run (or manual notebook), refusal/KL report, push `qwencyber-4b-abliterated` | 1 d |
| A3 | Fine-tune notebook (Colab + Kaggle), dry run, full QLoRA run on Part C's dataset, merge, push `qwencyber-4b` | 0.75 d |
| A4 | Export GGUF quants, smoke-test in Ollama / llama.cpp | 0.25 d |
| A5 | Eval harness + LLM-judge rubric, run stock / abliterated / qwencyber, write comparison table | 0.5 d |
| A6 | Agent prompting: system prompt, tool-call format the model sees, and the **agent-trace example format** given to Part C for the dataset | 0.25 d |

**Folders owned:** `abliteration/`, `finetune/`, `eval/`, `app/server/prompts/`

**Done when:** `qwencyber-4b` (merged + GGUF) is on private HF, served at an OpenAI-compatible endpoint, and passes the ship bar in `05-evaluation.md`.

---

## Part B: Frontend

Owns the whole **QwenCyber interface** the user sees. Builds against a mock of the backend API from day 1, so it never waits on Part C.

**Read:** [`04-interface.md`](04-interface.md), [`API_CONTRACT.md`](API_CONTRACT.md)

| # | Work | Est. |
|---|---|---|
| B1 | Scaffold `app/web/` (Next.js + TypeScript + Tailwind), design tokens, layout, dark theme, QwenCyber branding | 0.25 d |
| B2 | Mock API server (MSW or a tiny Express stub) that replays the events in `API_CONTRACT.md` | 0.25 d |
| B3 | **Chat mode:** streaming chat, markdown + code blocks with copy, conversation list | 0.5 d |
| B4 | **Engagement setup:** create engagement, scope editor (hosts/CIDRs/URLs), rules of engagement, authorization attestation | 0.5 d |
| B5 | **Agent run view:** live plan, tool-call timeline, streamed tool output, **approve / reject** prompts for gated actions | 0.75 d |
| B6 | **Findings & report:** findings list with severity, evidence links, export report to Markdown/PDF; audit log viewer | 0.5 d |
| B7 | Swap mock for the real backend, end-to-end polish, demo screenshots + screen recording, README visuals | 0.25 d |

**Folders owned:** `app/web/`

**Done when:** a full engagement (setup → agent run with approvals → report export) works against the real backend and is captured in the demo.

---

## Part C: Data + Platform

Owns the **training data** (with Claude Fable) and the **backend** that runs the agent safely.

**Read:** [`02-datasets.md`](02-datasets.md), [`04-interface.md`](04-interface.md), [`RESPONSIBLE_USE.md`](RESPONSIBLE_USE.md), [`API_CONTRACT.md`](API_CONTRACT.md)

| # | Work | Est. |
|---|---|---|
| C1 | Fable: source discovery + license log in `data/sources.yaml` | 0.25 d |
| C2 | Converters to the `messages` schema, Fable grounded synthesis for thin buckets, agent-trace examples (format from A6) | 0.75 d |
| C3 | LLM-judge filter, dedup, stratified train/eval split, push `qwencyber-sft` + dataset card | 0.5 d |
| C4 | FastAPI backend: chat endpoint + agent plan → tool → observe loop over the OpenAI-compatible model API, SSE events per `API_CONTRACT.md` | 0.5 d |
| C5 | Sandbox: Docker tool container(s) and the tool registry with validated args | 0.5 d |
| C6 | Guardrails: scope allowlist, approval gate, append-only audit log, rate caps; `docker-compose.yml` for model + backend + web | 0.5 d |

**Folders owned:** `data/`, `app/server/` (except `prompts/`), `app/sandbox/`, `docker-compose.yml`

**Done when:** `qwencyber-sft` is on private HF and handed to Part A, and the backend runs real engagements with every guardrail in `RESPONSIBLE_USE.md` enforced.

---

## Handoff contracts

These let all three parts start at once. Changing one needs a heads-up to the other owner and a line in the decision log in `PLAN.md`.

| # | From → To | What | Due | Until then |
|---|---|---|---|---|
| H1 | A → C | Agent-trace example format (tool-call JSON shape, roles) | Day 1 | C builds Q&A examples first |
| H2 | C → A | `qwencyber-sft` dataset (`messages` schema, train/eval splits) | End of day 2 | A tunes the training notebook on a 200-example sample from C |
| H3 | A → C | Model endpoint: OpenAI-compatible URL + model name + tool-call format | Day 3 | C develops against **stock Qwen3.5-4B in Ollama** |
| H4 | C ↔ B | Backend API + SSE event schema ([`API_CONTRACT.md`](API_CONTRACT.md)) | Day 1 (draft is already written) | B uses the mock server |
| H5 | A → B, C | Eval numbers + model card text for the README and UI "About" page | Day 4 | — |

## Day-by-day

| Day | Part A | Part B | Part C |
|---|---|---|---|
| 1 | A1, start A2, deliver H1 | B1, B2, start B3 | C1, start C2, start C4 |
| 2 | Finish A2, prep A3 on a data sample | B3, B4 | Finish C2, C3, deliver H2 |
| 3 | A3, A4, deliver H3 | B5 | C4, C5 |
| 4 | A5, A6, deliver H5 | B6 | C6 |
| 5 | Fix-ups from eval | B7: integration + demo | Integration + demo support |

## Working agreements

- **Branches:** `part-a/<topic>`, `part-b/<topic>`, `part-c/<topic>`. PR into `main`; one other teammate reviews.
- **Stay in your folders.** Touching another part's folder means a PR the owner reviews.
- **Daily sync:** each owner updates their rows in `TASKS.md` and the phase table in `AGENTS.md` at end of day.
- **Guardrails** in `app/server/` (Part C) are not optional. Part B must surface approvals and scope errors rather than hide them.
