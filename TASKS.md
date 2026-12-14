# TASKS

Running checklist. Tick items as they land. Keep the phase table in `AGENTS.md` in sync.

## Phase 0 — setup
- [x] Create repo, add collaborators
- [x] Write planning docs
- [ ] Decide HF account/org for private weights + datasets (open question)
- [ ] Create `.env.example` and Colab secret names once credentials exist

## Phase 1 — abliteration
- [ ] Confirm `transformers` class + min version + chat template from the Qwen3.5-4B model card
- [ ] Confirm Heretic supports Qwen3.5's hybrid architecture (else use manual notebook)
- [ ] Assemble harmful/harmless prompt sets (+100–200 cyber refusal prompts)
- [ ] Run abliteration, record refusal rate + KL before/after
- [ ] Quick MMLU/GSM8K regression check
- [ ] Publish `qwencyber-4b-abliterated` (private HF) + `abliteration/report.md`

## Phase 2 — dataset
- [ ] Fable: discover sources → `data/sources.yaml` (+ licenses)
- [ ] Converters to `messages` schema
- [ ] Fable: grounded synthesis for thin buckets
- [ ] LLM-judge filtering + dedup
- [ ] Stratified train/eval split (+ held-out hard CTF tasks)
- [ ] Publish `qwencyber-sft` (private HF) + dataset card + `data/stats.json`

## Phase 3 — fine-tune
- [ ] Confirm Unsloth supports Qwen3.5-4B (else TRL+PEFT)
- [ ] `finetune/train.ipynb` running on free T4, checkpointing
- [ ] Hyperparameter dry run, then full run (≤ ~90 min)
- [ ] Merge + push `qwencyber-4b` (private HF)
- [ ] Confirm llama.cpp supports arch; export GGUF quants (or note deferral)
- [ ] `finetune/report.md` with curves

## Phase 4 — eval
- [ ] `eval/` harness + LLM-judge rubric
- [ ] Run stock / abliterated / qwencyber on all suites
- [ ] Refusal + MMLU/GSM8K regression numbers
- [ ] Comparison table in README + `eval/report.md`

## Phase 5 — interface + agent
- [ ] Model server (Ollama/llama.cpp) exposing OpenAI API
- [ ] FastAPI agent backend: plan→tool→observe loop
- [ ] Guardrail middleware: scope allowlist, approval, audit log
- [ ] Sandboxed tool registry (Docker)
- [ ] Frontend (Next.js) or Gradio demo
- [ ] End-to-end demo against an owned vulnerable box + screenshots/recording
