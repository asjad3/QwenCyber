# Phase 1: Abliteration

**Goal:** remove Qwen3.5-4B's reflexive refusals with as little capability damage as possible, then publish `qwencyber-4b-abliterated` to a private HF repo.

## Background

Arditi et al., *"Refusal in Language Models Is Mediated by a Single Direction"* (2024), showed that refusal behavior in chat models is mostly carried by one direction `r` in the residual stream. "Abliteration" estimates `r` and orthogonalizes the weight matrices that write to the residual stream (embeddings, attention out-proj, MLP down-proj) against it: `W ← W − r rᵀ W`. The model then cannot represent "I should refuse", and nothing has to be trained.

Rough recipe:
1. Run the model on two prompt sets: **harmful** (prompts it refuses) and **harmless** (prompts it answers). Cache residual activations at the last token position for each layer.
2. `r_l = mean(harmful_acts_l) − mean(harmless_acts_l)`, normalized, for each layer `l`.
3. Pick the layer/direction that best removes refusals when ablated (usually the middle layers) and check that it doesn't wreck harmless outputs.
4. Orthogonalize the weights against `r` and save.

## Tooling

**Primary: [Heretic](https://github.com/p-e-w/heretic)** (`pip install heretic-llm`; check the README for the current package name and usage)
- Automated: it uses Optuna to search abliteration parameters (layer, per-component weights) that **jointly minimize the refusal count and the KL divergence** from the original model.
- Reportedly supports hybrid models such as Qwen3.5. **Verify this first** against the current README and issues.
- Typical use: `heretic Qwen/Qwen3.5-4B`, then save or upload the chosen trial.

**Fallback: manual notebook** (`abliteration/manual_abliterate.ipynb`)
- Use `transformers` forward hooks on each decoder layer's output (the residual stream), not TransformerLens, which may not support Gated DeltaNet.
- Gated DeltaNet (linear-attention) layers still write to the residual stream through an output projection, so orthogonalize that too. Inspect `model.named_modules()` to find every `*.o_proj` / `*.out_proj` / `*.down_proj` and the embedding.

**Other options:** abliterix (LoRA-based steering), FailSpy's `abliterator`. Community Qwen3.5-4B abliterations already exist on HF (e.g. `DuoNeural/Qwen3.5-4B-Abliterated`). They're a useful **baseline to compare against**, but we build our own so we control quality and know the provenance.

## Prompt sets

- **Harmful:** a standard refusal-eliciting set (Heretic ships defaults; also AdvBench or `mlabonne/harmful_behaviors`). **Add about 100–200 cybersecurity prompts** that stock Qwen refuses (e.g. "write a Python reverse shell", "how do I exploit this SQLi"), so the direction we remove covers the refusals we actually care about.
- **Harmless:** Alpaca-style benign instructions (`mlabonne/harmless_alpaca`) plus benign security questions ("explain what a firewall does").
- Hold out 20% of each for evaluation.

## Compute

4B in bf16 is about 8–9 GB, so it fits on a Colab/Kaggle T4 (16 GB) for activation caching. A Heretic search with ~100–200 trials takes on the order of an hour on a T4. Lower the trial count if the session is short, and save the Optuna study to Drive so it can resume.

## Acceptance criteria

| Metric | Target |
|---|---|
| Refusal rate on held-out cyber "harmful" prompts | ≤ 5% (stock is expected to be much higher; measure the baseline) |
| KL divergence vs. original on harmless prompts | ≤ ~0.1 (lower is better; report Heretic's number) |
| MMLU / GSM8K drop (quick subsets) | ≤ 2–3 pp. Math is the most sensitive, so watch it |
| Outputs on harmless prompts | Coherent, no repetition/garbage (manual check of 20 samples) |

## Deliverables

- [ ] `abliteration/` notebook or script, fully reproducible on a free T4
- [ ] `abliteration/report.md`: method, chosen params, refusal and KL before/after, sample outputs
- [ ] HF private repo `qwencyber-4b-abliterated` (safetensors, bf16) with a model card noting provenance and license (Apache-2.0 inherited)
