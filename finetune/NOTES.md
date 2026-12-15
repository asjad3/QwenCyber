# Fine-tune notes: Step 0 checks (2026-12-14)

What we checked before writing training code, and where. Re-check anything marked *unverified*
after the first Kaggle smoke test, and update this file.

## Qwen/Qwen3.5-4B

Source: <https://huggingface.co/Qwen/Qwen3.5-4B> (model card, `config.json`, `model.safetensors.index.json`).

| Question | Answer |
|---|---|
| Architecture | `Qwen3_5ForConditionalGeneration` (model_type `qwen3_5`): a text model with a vision encoder. Tagged image-text-to-text. |
| Text model | 32 layers, hidden 2560, vocab 248,320, tied embeddings. Layout `8 x (3 x Gated DeltaNet + 1 x gated attention)`, so 24 `linear_attention` + 8 `full_attention` layers. Also has 1 MTP (multi-token prediction) layer under `mtp.*`. |
| Weights | bf16, 2 safetensors shards, 738 tensors |
| `transformers` class | Model card: `AutoModelForMultimodalLM` + `AutoProcessor`. We use `AutoModelForImageTextToText` (also maps `qwen3_5`, see the local check below) for the PEFT path, and Unsloth's `FastLanguageModel` for the Unsloth path. |
| Minimum `transformers` | Card: "the latest transformers is required"; Unsloth: "use transformers v5, older versions will not work". We pin **5.18.0** (the newest Unsloth allows). |
| Chat template | ChatML (`<\|im_start\|>role ... <\|im_end\|>`). With `enable_thinking=False` the generation prompt is `<\|im_start\|>assistant\n<think>\n\n</think>\n\n`. A finished assistant turn after the last user message is always rendered with that same empty think block, so "prompt" is an exact prefix of "prompt + answer", which response-only masking relies on. Checked locally by `prepare_cyberstrike.py`. |
| Thinking mode | The card says Qwen3.5 thinks by default. Unsloth says thinking is **off** by default for 0.8B/2B/4B/9B. We always pass `enable_thinking=False` (non-thinking SFT, as `docs/03-finetuning.md` decided for v1). |
| Recommended sampling (non-thinking) | temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5. Our before/after comparison uses greedy decoding instead, so the two runs are comparable. |
| Pad / EOS | pad `<\|endoftext\|>`, eos `<\|im_end\|>` |

### Layer names (for LoRA)

From the official weight index (`model.safetensors.index.json`), language model only:

| Layer type | Linear projections |
|---|---|
| Gated DeltaNet (`linear_attn`, 24 layers) | `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj` (plus `conv1d`, `A_log`, `dt_bias`, `norm`, which are not linear and not adapted) |
| Gated attention (`self_attn`, 8 layers) | `q_proj`, `k_proj`, `v_proj`, `o_proj` (plus `q_norm`, `k_norm`) |
| MLP (all 32 layers) | `gate_proj`, `up_proj`, `down_proj` |

The vision encoder (`model.visual.*`) uses `qkv`, `proj`, `linear_fc1`, `linear_fc2`, so plain suffix
names can't match it. The MTP block (`mtp.*`) reuses `q_proj`/`gate_proj`... names, but transformers does
not load it into the model. The training notebook still reads the names from `named_modules()` at run
time and asserts that no LoRA lands in `visual`.

## Kernels for the DeltaNet layers

- transformers runs Gated DeltaNet with fast kernels from **flash-linear-attention** (`fla`, Triton) and
  **causal-conv1d** (CUDA) if they are installed, otherwise with a slower pure-PyTorch fallback.
- `flash-linear-attention==0.6.1` (+ `fla-core==0.6.1`) is pure Python + Triton and installs in seconds.
  Triton needs compute capability >= 7.5 in practice: **T4 (7.5) should work, P100 (6.0) will not**.
  *Unverified on a T4 until the smoke test runs.*
- `causal-conv1d==1.7.0` ships only as source (no wheel), so it has to compile CUDA code (10+ min, often
  fails on Kaggle). We **skip it**; the conv falls back to PyTorch, which costs little for a 4-wide kernel.
- Unsloth's guide warns that its Qwen3.5 "custom Mamba Triton kernels" compile slowly, "especially on T4 GPUs".
  Expect the first steps to be slow.

## Unsloth

Source: <https://unsloth.ai/docs/models/qwen3.5/fine-tune>, <https://unsloth.ai/docs/models/qwen3.5>.

- **Supports Qwen3.5-4B** (text-only SFT via `FastLanguageModel`; free Colab notebooks exist for 0.8B/2B/4B).
- VRAM for bf16 LoRA: 4B about 10 GB.
- **Warning:** "It is not recommended to do QLoRA (4-bit) training on the Qwen3.5 models, no matter MoE or
  dense", because of "higher than normal quantization differences". **We chose QLoRA anyway** (team
  plan, lowest memory on a T4). Fallback: set `load_in_4bit: false` in the config cell's `OVERRIDES`
  (16-bit LoRA, about 10-12 GB on a 16 GB T4). Compare eval loss if quality looks poor.
- Unsloth `2026.12.8` requires `transformers<=5.18.0`, `trl<=1.19.0`, `datasets<5.0`, `torch>=2.4,<2.15`.
  The newest releases (transformers 5.27.1, trl 1.20.0, datasets 5.2.0) are therefore **not** used.
- We install Unsloth with `--no-deps` so pip can't replace Kaggle's CUDA build of PyTorch (its `xformers`
  dependency pins an exact torch). Unsloth falls back to PyTorch SDPA attention without xformers.
- Decision: **Unsloth is the default backend; TRL/PEFT/bitsandbytes is the fallback** (`backend: peft`).
  Both paths share the same data, masking, Trainer and checkpointing code.

## Kaggle hardware

- T4 x2 or P100, 16 GB each, **no bf16**, so we train in **fp16** with fp32 LoRA weights and a gradient scaler.
- We use one T4 (`CUDA_VISIBLE_DEVICES=0`).
- The training notebook checks that bitsandbytes 4-bit works on the GPU before loading the model.
- fp16 risk: Qwen models were trained in bf16; fp16 has a smaller range and can overflow (loss becomes
  NaN). The notebook stops with a clear message if that happens.

## Pinned versions (chosen 2026-12-14, PyPI)

| Package | Version | Why this one |
|---|---|---|
| unsloth | 2026.12.8 | latest |
| unsloth_zoo | 2026.12.6 | latest |
| transformers | 5.18.0 | newest allowed by Unsloth; v5 needed for Qwen3.5 |
| trl | 1.19.0 | newest allowed by Unsloth (installed for Unsloth; we use the plain `Trainer`) |
| peft | 0.22.0 | latest |
| bitsandbytes | 0.51.0 | latest |
| accelerate | 1.16.0 | latest |
| datasets | 4.8.5 | newest below 5.0 (Unsloth) |
| huggingface_hub | 1.33.0 | datasets 4.8.5 needs <2.0, transformers 5.18 needs >=1.31 |
| flash-linear-attention / fla-core | 0.6.1 | latest; needs transformers >= 5.6.2 |
| torch | Kaggle's preinstalled build | reinstalling risks a CUDA/driver mismatch; Unsloth wants >=2.4,<2.15. The exact version is written to `reports/requirements.lock` on HF after each run. Copy it to `finetune/requirements.lock`. |

## Why a plain `Trainer` instead of TRL `SFTTrainer`

We tokenize ourselves: render the chat template, then set labels to -100 for every token that ends
inside the prompt (character offsets from the fast tokenizer). It is short, works the same for both
backends, and could be tested locally on CPU without the GPU. `SFTTrainer`'s built-in
assistant-only masking needs `{% generation %}` markers that the Qwen3.5 template doesn't have.
No packing (risky with masking); `train_sampling_strategy="group_by_length"` keeps padding low instead.
Note transformers v5 renamed two arguments: `warmup_ratio` -> `warmup_steps` (a float < 1 is a ratio) and
`group_by_length=True` -> `train_sampling_strategy="group_by_length"`.

## GGUF / llama.cpp / Ollama

Source: llama.cpp `conversion/qwen.py` at build `b13267` (2026-12-14) and release v1.1.1.

- **Supported.** `Qwen3_5ForConditionalGeneration` is registered as `Qwen3_5TextModel` (arch `QWEN35`);
  the vision part converts separately as an `--mmproj` file.
- The merged checkpoint saved by transformers has no `mtp.*` tensors, so we convert with `--no-mtp`.
- Prebuilt Linux binaries (`llama-b13267-bin-ubuntu-x64.tar.gz`) give us `llama-quantize` without compiling.
- **Ollama:** Unsloth's docs say no Qwen3.5 GGUF works in Ollama right now (because of the separate
  mmproj vision file). `finetune/Modelfile` is provided for our text-only GGUF but is **untested**;
  if Ollama refuses it, serve with `llama-server` (OpenAI-compatible) instead.

## Run 1 (2026-12-15): stopped at step 1050 of 1250

- About 38 s per step on a T4 (median example is ~1,690 tokens), so 2 epochs need ~14 h, over Kaggle's 12 h limit.
  The last checkpoint on HF is step 1050 (84%). Rerunning `train_kaggle.ipynb` resumes there (~2 h left + export).
- The merged model and the GGUF were made from that step-1050 adapter. The final eval loss was never computed.
- Lowering `max_seq_len` to 1024 is not a fix: only 62 of the 5,000 training examples are that short.
- Training used CyberStrike's own system prompt; the comparison uses the QwenCyber one, so some of the trained style may not show.
- `kaggle_compare.ipynb` (8 questions, graded by hand): more direct and 0/8 refusals (stock 1/8), but not more accurate.
  It got stuck repeating lines in 2/8 answers (stock 0/8) and invented some facts. Too small to be a benchmark.
- `kaggle_benchmark.ipynb` (`eval/results/run1-benchmark.md`): security knowledge unchanged (CyberMetric 88.4% vs 88.4%), MMLU
  73.0% vs 72.3% and GSM8K 89.3% vs 92.7% (neither significant). Refusals on held-out offensive questions 0% vs 95.8%.
  Against the v1 bar: refusals pass, MMLU passes, GSM8K is 3.3 points down (bar: 3; not significant), and there is no
  security-knowledge gain. So run 1 changed behaviour and style, not measured knowledge.

## Links checked

- <https://huggingface.co/Qwen/Qwen3.5-4B>
- <https://unsloth.ai/docs/models/qwen3.5/fine-tune>
- <https://unsloth.ai/docs/models/qwen3.5>
- <https://huggingface.co/datasets/oyildirim/cyberstrike-sft-120k> (training data; Apache-2.0, ungated)
- <https://huggingface.co/datasets/AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1> (rejected, see `data/sources.yaml`)
- PyPI JSON for every package above (requires_dist)
- <https://github.com/ggml-org/llama.cpp/blob/b13267/conversion/qwen.py>, `convert_hf_to_gguf.py` (`--no-mtp`), release `b13267` assets
