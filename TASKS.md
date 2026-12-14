# TASKS

Running checklist, grouped by part (see [`docs/TEAM_SPLIT.md`](docs/TEAM_SPLIT.md)). Tick items as they land. Keep the phase table in `AGENTS.md` in sync.

## Setup (shared)
- [x] Create repo, add collaborators (Hamjaster, malisaqib)
- [x] Write planning docs
- [x] Split the project into three parts + API contract
- [ ] Each owner claims a part in `docs/TEAM_SPLIT.md`
- [ ] Decide HF account/org for private weights + datasets
- [ ] Add `.env.example` and Colab secret names once credentials exist

## Part A: AI Architect
- [ ] A1 Confirm Qwen3.5-4B `transformers` class, min version, chat template
- [ ] A1 Confirm Heretic / Unsloth / llama.cpp support for the hybrid architecture
- [ ] A2 Harmful/harmless prompt sets (+100–200 cyber refusal prompts)
- [ ] A2 Run abliteration; refusal rate + KL before/after; quick MMLU/GSM8K check
- [ ] A2 Push `qwencyber-4b-abliterated` (private HF) + `abliteration/report.md`
- [ ] H1 Agent-trace example format sent to Part C
- [ ] A3 `finetune/train.ipynb` on free T4 with checkpointing; dry run on a data sample
- [ ] A3 Full run on `qwencyber-sft`; merge; push `qwencyber-4b`
- [ ] A4 GGUF quants + Ollama smoke test (or note why it's deferred)
- [ ] H3 Model endpoint (URL, model name, tool format) sent to Part C
- [ ] A5 Eval harness + judge rubric; results for stock / abliterated / qwencyber
- [ ] A6 Agent system prompt + tool-call format in `app/server/prompts/`
- [ ] H5 Eval table + model card text sent to Parts B and C

## Part B: Frontend
- [ ] B1 Scaffold `app/web/` (Next.js + TS + Tailwind), theme, branding
- [ ] B2 Mock API server replaying `docs/API_CONTRACT.md` events
- [ ] B3 Chat mode with streaming, markdown, code copy, conversation list
- [ ] B4 Engagement setup: scope editor, rules of engagement, authorization attestation
- [ ] B5 Agent run view: plan, tool timeline, streamed output, approve/reject
- [ ] B6 Findings list, report export (MD/PDF), audit log viewer
- [ ] B7 Switch to the real backend; polish; demo screenshots + recording

## Part C: Data + Platform
- [ ] C1 Fable source discovery → `data/sources.yaml` with licenses
- [ ] C2 Converters to `messages`; Fable grounded synthesis; agent-trace examples
- [ ] C3 Judge filter, dedup, stratified split; push `qwencyber-sft` + dataset card
- [ ] H2 Dataset handed to Part A (200-example sample on day 1)
- [ ] C4 FastAPI backend: `/chat` + agent loop + SSE per API contract (against stock Qwen in Ollama)
- [ ] C5 Docker sandbox + validated tool registry
- [ ] C6 Guardrails: scope allowlist, approval gate, audit log, rate caps
- [ ] C6 `docker-compose.yml` for model + backend + web
