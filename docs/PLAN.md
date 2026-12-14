# QwenCyber: master plan

## Goal

Ship **QwenCyber**: a small (4B), locally runnable pentesting and cybersecurity assistant that:

1. **Does the work instead of refusing.** It answers offensive-security questions a working pentester or CTF player would ask, with no reflexive refusals.
2. **Knows the domain.** It does noticeably better than stock Qwen3.5-4B on security knowledge and tool use: nmap/ffuf/sqlmap/metasploit/burp workflows, CVE/CWE/ATT&CK reasoning, privesc, AD attacks, web vulns, malware triage, detection engineering, report writing.
3. **Acts as an agent.** It can plan and run tool calls in a sandbox against **in-scope** targets and produce a structured findings report.
4. **Costs $0 to build.** Free Colab/Kaggle GPUs, open weights, open data.

### Non-goals (for v1)

- Beating frontier models. A useful 4B is the bar.
- Autonomous exploitation of arbitrary targets. The agent stays scope-locked and human-approved (see `RESPONSIBLE_USE.md`).
- Multimodal (screenshot) understanding. Qwen3.5-4B can take images, but v1 is text only.
- RL / DPO. v1 is SFT only. DPO is a stretch goal.

## Phases

| # | Phase | Output | Est. effort | Depends on |
|---|---|---|---|---|
| 1 | Abliteration | `qwencyber-4b-abliterated` (HF, private) + refusal-rate/KL report | 0.5–1 day | — |
| 2 | Dataset | `qwencyber-sft` dataset (HF, private), about 3–8k high-quality examples + held-out eval split | 1–2 days | — |
| 3 | Fine-tune | LoRA adapter + merged model + GGUF quants | 1–2 h GPU, ~0.5 day total | 1, 2 |
| 4 | Evaluation | `eval/results/*.json` + comparison table in README | 0.5 day | 3 |
| 5 | Interface + agent | `app/`: chat UI, agent mode, sandboxed tools, demo | 1–2 days | 3 (can start against the abliterated or stock model) |

Phases 1 and 2 run in parallel. Phase 5 can start early against the stock model served through an OpenAI-compatible API, then switch to the final model later.

## Key decisions (current)

| Topic | Decision | Why |
|---|---|---|
| Base model | `Qwen/Qwen3.5-4B` (instruct/thinking hybrid) | Strong small model, Apache-2.0, long context, fits a T4 in 4-bit |
| Uncensoring method | Abliteration (refusal-direction orthogonalization), tool: **Heretic**, with a manual Arditi-style notebook as fallback | No training needed, keeps capabilities better than "uncensored SFT", automated KL/refusal tradeoff search |
| Order | Abliterate **first**, then SFT on top | SFT data teaches domain skill. Abliteration removes the refusal prior so we don't waste data unlearning refusals. Re-check refusals after SFT anyway |
| Fine-tune method | QLoRA (4-bit base, LoRA r=16–32) with **Unsloth** (fallback: TRL + PEFT) | Fastest option on a free T4, low VRAM |
| Data size | ~3–8k examples, seq len ≤ 2048 | Fits in a 1–2 h run on a T4 |
| Data format | ShareGPT-style `messages` with system/user/assistant (+ tool calls for agent traces) | Matches Qwen chat template and tool-call format |
| Serving | GGUF Q4_K_M through llama.cpp / Ollama locally; vLLM if a GPU is available | Runs on laptops |
| UI | See `04-interface.md` (default: Next.js or Gradio frontend + FastAPI agent backend) | — |
| Artifact hosting | Private HF repos, gated if ever made public | An uncensored security model needs care before public release |

## Timeline (target)

- **Day 1:** Phase 1 notebook working; Fable starts source discovery (Phase 2a).
- **Day 2:** Dataset assembled, deduped, split; abliterated model on HF.
- **Day 3:** Fine-tune run(s) on Colab/Kaggle; eval; GGUF export.
- **Day 4–5:** QwenCyber interface + agent harness + demo video/screenshots.

## Risks

| Risk | Mitigation |
|---|---|
| Hybrid Qwen3.5 architecture (Gated DeltaNet) isn't supported by a tool (Heretic, Unsloth, llama.cpp) | Check support first (task in `TASKS.md`). Fallbacks: manual abliteration via hooks on the residual stream; TRL+PEFT instead of Unsloth; HF transformers serving instead of GGUF |
| Abliteration hurts reasoning (math drops are common) | Use Heretic's KL-constrained search; compare GSM8K/MMLU before and after; SFT afterward partly recovers it |
| Free GPU session dies mid-run | Checkpoint every N steps to Drive/HF; keep runs under ~90 min; Kaggle as backup |
| Dataset quality or licensing | Source license log, dedup, LLM-judge filtering, manual spot checks (see `02-datasets.md`) |
| Fable declines to generate some content | Use Fable for discovery, curation, grading and grounded paraphrasing; take raw offensive content (payloads, commands) from permissively licensed public sources |
| Misuse of the released model | Private weights; agent-layer scope enforcement; responsible-use doc |

## Open questions

- [ ] Which HF account/org holds weights and datasets?
- [ ] Is the UI a web app (Next.js) or Gradio, and is it a desktop app wrapper too?
- [ ] Do we keep Qwen3.5 "thinking" mode during SFT (train with reasoning traces) or train non-thinking only?
- [ ] Do we ever release publicly? If so, gated with a usage agreement.

## Decision log

- **2026-12-14:** Project kicked off. Repo created, planning docs written. Base = Qwen3.5-4B; abliterate → SFT → UI; $0 compute.
- **2026-12-14:** Work split into three equal parts (A AI Architect, B Frontend, C Data + Platform) with handoff contracts; draft API contract v0 written. See `TEAM_SPLIT.md`.
- **2026-12-14:** Split revised: all three members share abliteration (two competing candidates, M3 judges) and fine-tuning (three parallel config runs on each member's own free GPU quota, best one ships). Dataset (M1), frontend (M2) and backend (M3) are divided one each.
- **2026-12-14:** Fine-tune on stock Qwen3.5-4B first, on Kaggle; swap base to abliterated model later. QLoRA (4-bit NF4) kept despite Unsloth's advice against 4-bit on Qwen3.5; 16-bit LoRA is the fallback. Non-thinking SFT. See `finetune/NOTES.md`.
- **2026-12-14:** Dataset switched from Fenrir v2.1 to `oyildirim/cyberstrike-sft-120k` (Apache-2.0, ungated, offensive/red-team, no refusals) to avoid re-teaching refusals; fine-tune on stock Qwen3.5-4B first on Kaggle; swap base to abliterated model later. Primus-Instruct noted as a future blend for defensive balance.
