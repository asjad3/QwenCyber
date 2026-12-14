# TASKS

Running checklist, grouped by member (see [`docs/TEAM_SPLIT.md`](docs/TEAM_SPLIT.md)). Tick items as they land. Keep `AGENTS.md` in sync.

## Setup (shared)
- [x] Create repo, add collaborators (Hamjaster, malisaqib)
- [x] Write planning docs
- [x] Team split + API contract
- [ ] Each person claims a member number in `docs/TEAM_SPLIT.md`
- [ ] Decide HF account/org for private weights + datasets
- [ ] Add `.env.example` and Colab secret names once credentials exist

## Member 1: AI share + Dataset + agent prompt + docs
**AI**
- [ ] Verify Qwen3.5-4B loading + Heretic / Unsloth / llama.cpp support → `abliteration/NOTES.md` (loading, Unsloth and llama.cpp done in `finetune/NOTES.md`; Heretic still open)
- [ ] Shared harmful/harmless prompt sets (+ cyber refusal prompts), 80/20 split
- [ ] Candidate B: manual abliteration notebook, run on own GPU quota, push to HF
- [x] SFT data pipeline (chat template, response-only masking; no packing): `data/scripts/prepare_cyberstrike.py` + `finetune/train_kaggle.ipynb`
- [ ] Fine-tune run #1 (r16, lr 2e-4, 2 epochs) → adapter on HF

**Dataset + docs**
- [ ] D1 Fable source discovery → `data/sources.yaml` with licenses (CyberStrike in use; Fenrir rejected; Primus-Instruct candidate)
- [ ] D2 Converters, Fable grounded synthesis, agent-trace examples
- [ ] D3 Judge filter, dedup, split; 200-example sample on day 1; push `qwencyber-sft`
- [ ] D4 Agent system prompt + tool-call format in `app/server/prompts/`
- [ ] D5 Model card, README results, demo recording

## Member 2: AI share + Frontend
**AI**
- [ ] Candidate A: Heretic abliteration on own GPU quota, push to HF
- [x] Training notebook (Kaggle), configs, checkpointing, pinned versions: `finetune/` (Colab version not made)
- [ ] Fine-tune run #2 (r32, lr 1e-4, 2 epochs) → adapter on HF

**Frontend**
- [ ] F1 Scaffold `app/web/` (Next.js + TS + Tailwind), branding
- [ ] F2 Chat mode with streaming
- [ ] F3 Engagement setup: scope, rules of engagement, authorization attestation
- [ ] F4 Agent run view: plan, tool timeline, output, approve/reject, scope alerts
- [ ] F5 Findings, report download, audit log viewer
- [ ] F6 Switch to the real backend, polish, screenshots

## Member 3: AI share + Backend
**AI**
- [ ] Measurement/eval harness (refusal, KL, MMLU/GSM8K, LLM-judge security score)
- [ ] Score candidates A, B and a community baseline; push winner `qwencyber-4b-abliterated` + `abliteration/report.md`
- [ ] Fine-tune run #3 (r16, lr 2e-4, 1 epoch) → adapter on HF
- [ ] Score three adapters, merge winner → `qwencyber-4b`, GGUF quants, Ollama smoke test
- [ ] Final comparison table: stock / abliterated / qwencyber

**Backend**
- [ ] B1 Mock server replaying `docs/API_CONTRACT.md` (day 1)
- [ ] B2 FastAPI `/chat` + agent loop + SSE (against stock Qwen in Ollama)
- [ ] B3 Docker sandbox + validated tool registry
- [ ] B4 Guardrails: scope allowlist, approval gate, audit log, rate caps
- [ ] B5 Report generation + audit endpoints; `docker-compose.yml`
