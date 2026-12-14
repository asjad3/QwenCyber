# Phase 3: Fine-tuning (free-tier QLoRA)

**Goal:** QLoRA-fine-tune the **abliterated** Qwen3.5-4B on `qwencyber-sft` in a single ~1–2 h free-GPU session, then merge and export GGUF quants.

## Environment

- **Google Colab** (T4 16 GB) or **Kaggle** (T4 ×2 / P100, ~30 GPU-h/week). Kaggle is the backup when Colab is stingy.
- First notebook cell **pins versions** (unsloth, transformers, trl, peft, bitsandbytes, accelerate). Record exact versions in `finetune/requirements.lock` after a successful run.
- Mount Drive or log in to HF Hub and **checkpoint every ~50 steps** — free sessions die without warning.

## Recipe

**Primary: Unsloth** (fastest, lowest VRAM on a single T4).

1. **Check Unsloth supports Qwen3.5-4B's hybrid (Gated DeltaNet) architecture.** If not, fall back to **TRL `SFTTrainer` + PEFT + bitsandbytes 4-bit** directly. This check is the first task of the phase.
2. Load base in 4-bit (`load_in_4bit=True`). Base = `qwencyber-4b-abliterated` (Phase 1), not stock.
3. LoRA config: `r=16–32`, `alpha=r*2`, `dropout=0`, target all linear proj modules (`q/k/v/o_proj`, `gate/up/down_proj`, and the DeltaNet projections — enumerate them from `named_modules()`).
4. Apply Qwen3.5's chat template to the `messages`. Mask loss on everything but assistant tokens (train on responses only).
5. Pack sequences to `max_seq_len=2048`.

### Suggested hyperparameters (tune after a dry run)

| Param | Value |
|---|---|
| epochs | 1–3 (watch eval loss; small data overfits fast) |
| per-device batch | 2 |
| grad accumulation | 4–8 (effective batch 8–16) |
| learning rate | 2e-4 (LoRA), cosine, 5–10% warmup |
| optimizer | `adamw_8bit` |
| precision | bf16 if supported else fp16 |
| seed | fixed, logged |

A ~5k-example, 1–2 epoch run at seq 2048 on a T4 is roughly 1–1.5 h with Unsloth. If it's too long, cut examples or epochs — staying in one session beats a marginally better model you can't finish.

## Thinking mode

Decide (open question in `PLAN.md`): train with Qwen3.5 reasoning traces in the assistant turns, or non-thinking responses only. Default to **non-thinking** for v1 to keep sequences short and the data simpler; revisit if reasoning-heavy CTF tasks need it.

## Export

1. Merge LoRA into the base (`merge_and_unload`) → push `qwencyber-4b` (private HF, safetensors).
2. Convert to GGUF with llama.cpp and quantize. **Verify llama.cpp supports the architecture first**; if not, serve via vLLM/transformers and defer GGUF.
   - Quants: `Q4_K_M` (default, ~2.5–3 GB), `Q5_K_M`, `Q8_0`. `f16` GGUF kept for reconversion.
3. Smoke-test each quant in Ollama/llama.cpp before publishing.

## Deliverables

- [ ] `finetune/train.ipynb` (Colab) + `finetune/train_kaggle.ipynb` mirror
- [ ] `finetune/config.yaml` (all hyperparameters)
- [ ] `finetune/requirements.lock`
- [ ] LoRA adapter + merged `qwencyber-4b` on HF (private)
- [ ] GGUF quants (or a note on why GGUF is deferred)
- [ ] Training curves + final losses in `finetune/report.md`
