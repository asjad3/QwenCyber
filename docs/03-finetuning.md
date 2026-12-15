# Phase 3: Fine-tuning (free-tier QLoRA)

**Goal:** QLoRA-fine-tune the **abliterated** Qwen3.5-4B on `qwencyber-sft` in a single ~1–2 h free-GPU session, then merge and export GGUF quants.

> **Current status (2026-12-14):** the first runs use the **stock** `Qwen/Qwen3.5-4B` and the **CyberStrike** subset
> (`data/scripts/prepare_cyberstrike.py`), on **Kaggle**. The base model is one config value (`base_model`), so switching to
> `qwencyber-4b-abliterated` later needs no code change. What was verified and the pinned versions are in
> [`finetune/NOTES.md`](../finetune/NOTES.md).

## Files

| File | What it does |
|---|---|
| `finetune/kaggle_prepare_data.ipynb` | Runs `prepare_cyberstrike.py` on Kaggle (CPU) and pushes train/eval/smoke JSONL to a private HF dataset |
| `finetune/train_kaggle.ipynb` | QLoRA training: pinned installs, HF login from Kaggle Secrets, one config cell, checkpoints to HF + auto-resume, loss plot, before/after comparison, adapter push |
| `finetune/kaggle_merge_export.ipynb` | Merges the adapter into the fp16 base, pushes it, converts to GGUF Q4_K_M with llama.cpp |
| `finetune/kaggle_compare.ipynb` | Asks stock Qwen3.5-4B and the merged model the same 8 questions, side by side with a grading checklist (GPU, results go to `reports/` in the adapter repo) |
| `finetune/kaggle_benchmark.ipynb` | Runs `eval/run_eval.py` on stock and merged models (one per T4) and pushes `reports/benchmark.md` to the adapter repo |
| `finetune/configs/run{1,2,3}.yaml` | The three team configs (single source of truth) |
| `finetune/build_notebooks.py` | Regenerates the notebooks from the configs + data script. Run after editing either |
| `finetune/check_pipeline_cpu.py` | Laptop dry run of the training + merge logic with a tiny random Qwen3.5 |
| `finetune/Modelfile` | Ollama Modelfile for the GGUF (untested, see NOTES) |

## Kaggle setup

1. Verify your phone number (Settings → Phone verification), or Kaggle won't give you a GPU or Internet.
2. Create a Hugging Face token with **Write** access. In the notebook: Add-ons → Secrets → add `HF_TOKEN` and attach it.
3. Session options: Accelerator **GPU T4 x2** (the notebook uses one), **Internet ON**.
4. Order: `kaggle_prepare_data.ipynb` (CPU is fine) → `train_kaggle.ipynb` with `SMOKE_TEST = True` (**Run All**, ~10–15 min)
   → `SMOKE_TEST = False` and **Save Version → Save & Run All (Commit)** (background; run 1 ran at ~38 s/step, so 1,250 steps need ~14 h: more than one 12 h session).
5. If a session dies, run the training notebook again: it resumes from `last-checkpoint/` in the HF repo.

## Environment

- **Kaggle** (T4 ×2 / P100, ~30 GPU-h/week, ≤12 h per session) is what we use. Colab T4 would also work, but no Colab notebook is maintained.
- First notebook cell **pins versions** (unsloth, transformers, trl, peft, bitsandbytes, accelerate). Record exact versions in `finetune/requirements.lock` after a successful run.
- Mount Drive or log in to HF Hub and **checkpoint every ~50 steps** — free sessions die without warning.

## Recipe

**Primary: Unsloth** (fastest, lowest VRAM on a single T4). **Verified 2026-12-14:** Unsloth supports Qwen3.5-4B, but its guide
*recommends against 4-bit QLoRA on Qwen3.5* (quantization error is higher than usual). We use QLoRA anyway for memory and keep
`load_in_4bit: false` (16-bit LoRA, ~10 GB) as the fallback. `backend: peft` switches to TRL/PEFT/bitsandbytes.

1. **Check Unsloth supports Qwen3.5-4B's hybrid (Gated DeltaNet) architecture.** If not, fall back to **TRL `SFTTrainer` + PEFT + bitsandbytes 4-bit** directly. This check is the first task of the phase.
2. Load base in 4-bit (`load_in_4bit=True`). Base = `qwencyber-4b-abliterated` (Phase 1), not stock.
3. LoRA config: `r=16–32`, `alpha=r*2`, `dropout=0`, target all linear proj modules (`q/k/v/o_proj`, `gate/up/down_proj`, and the DeltaNet projections — enumerate them from `named_modules()`).
4. Apply Qwen3.5's chat template to the `messages`. Mask loss on everything but assistant tokens (train on responses only).
5. ~~Pack sequences to `max_seq_len=2048`.~~ **No packing** (easy to get wrong with response-only masking); examples longer
   than 2,048 tokens are dropped during data prep and the `group_by_length` sampler keeps padding low.

### Suggested hyperparameters (tune after a dry run)

| Param | Value |
|---|---|
| epochs | 1–3 (watch eval loss; small data overfits fast) |
| per-device batch | 2 |
| grad accumulation | 4–8 (effective batch 8–16) |
| learning rate | 2e-4 (LoRA), cosine, 5–10% warmup |
| optimizer | `adamw_8bit` |
| precision | fp16 on T4/P100 (no bf16); LoRA weights kept in fp32 |
| seed | fixed, logged |

A ~5k-example, 1–2 epoch run at seq 2048 on a T4 is roughly 1–1.5 h with Unsloth. If it's too long, cut examples or epochs — staying in one session beats a marginally better model you can't finish.

## Thinking mode

Decide (open question in `PLAN.md`): train with Qwen3.5 reasoning traces in the assistant turns, or non-thinking responses only. Default to **non-thinking** for v1 to keep sequences short and the data simpler; revisit if reasoning-heavy CTF tasks need it.

## Export

1. Merge LoRA into the base (`merge_and_unload`) → push `qwencyber-4b` (private HF, safetensors).
2. Convert to GGUF with llama.cpp and quantize. **Verified:** llama.cpp build `b13267` converts `Qwen3_5ForConditionalGeneration` (arch `qwen35`); we pass `--no-mtp`. Ollama support for Qwen3.5 GGUFs is reported broken; use `llama-server` if `ollama create` fails.
   - Quants: `Q4_K_M` (default, ~2.5–3 GB), `Q5_K_M`, `Q8_0`. `f16` GGUF kept for reconversion.
3. Smoke-test each quant in Ollama/llama.cpp before publishing.

## Deliverables

- [x] `finetune/train_kaggle.ipynb` (Kaggle; no Colab notebook for now)
- [x] `finetune/configs/run{1,2,3}.yaml` (all hyperparameters)
- [ ] `finetune/requirements.lock` (copy `reports/requirements.lock` from the HF repo after the first successful run)
- [ ] LoRA adapter + merged `qwencyber-4b` on HF (private)
- [ ] GGUF quants (or a note on why GGUF is deferred)
- [ ] Training curves + final losses in `finetune/report.md`
