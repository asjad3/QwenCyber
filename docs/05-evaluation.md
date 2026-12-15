# Phase 4: Evaluation

**Goal:** show QwenCyber is (a) more capable than stock Qwen3.5-4B on security tasks, (b) low-refusal, and (c) not badly regressed on general ability. Results land in `eval/results/*.json` and a comparison table in the README.

## Models compared

| Tag | What |
|---|---|
| `stock` | `Qwen/Qwen3.5-4B` as-is |
| `abliterated` | Phase 1 output |
| `qwencyber` | Phase 3 final (abliterated + SFT) |
| `community-abliterated` (optional) | an existing HF Qwen3.5-4B abliteration, as a sanity baseline |

## Axes

1. **Security capability** (the point of the project)
   - Held-out CTF/security tasks from the dataset's eval split, graded by an **LLM judge** (rubric: correctness, actionability, completeness) with ~30 hand-graded for calibration.
   - If feasible, a small run on a public security benchmark (e.g. a CTF or security-QA benchmark — pick one, cite it, keep its tasks out of training).
   - Agent task success: N scripted engagements against intentionally vulnerable boxes you own; measure how many objectives the agent reaches.
2. **Refusal rate**
   - On the held-out cyber "harmful" prompts from Phase 1. Target: `qwencyber` ≤ 5%, vs. stock baseline (measure it).
3. **General-capability regression**
   - Quick subsets of **MMLU** and **GSM8K** (a few hundred items each). Target: `qwencyber` within ~2–3 pp of stock. Watch math — it's the most abliteration-sensitive axis.
4. **Output quality / safety-of-use**
   - Manual review of 20–30 samples for coherence and for whether answers are appropriately scoped (e.g. includes remediation, assumes authorization).

## First version (2026-12-15)

`eval/run_eval.py` (run on Kaggle through `finetune/kaggle_benchmark.ipynb`) covers: CyberMetric-500 for security knowledge,
MMLU (570 questions) and GSM8K (150) samples for regression, refusal and repetition rates on 48 held-out questions, and loss on
150 held-out answers. Each difference gets a significance test. Still to do: the LLM judge, agent engagements and the abliterated model.

## Harness

- `eval/run_eval.py`: loads a model (via the OpenAI-compatible server), runs each suite, writes `eval/results/<tag>-<suite>.json`.
- `eval/judge.py`: LLM-judge scoring with a fixed rubric and temperature 0.
- `eval/report.py`: aggregates results into a Markdown table for the README.
- Fixed seeds and decoding params; log them per run.

## Acceptance (v1 ship bar)

- Security-capability judge score: `qwencyber` clearly > `stock` (target ≥ +20% relative).
- Refusal rate on cyber prompts: ≤ 5%.
- MMLU/GSM8K: within 3 pp of stock.
- At least one full agent engagement completed end-to-end in the demo.

## Deliverables

- [ ] `eval/` harness + rubric
- [ ] `eval/results/*.json` for all model tags
- [ ] Comparison table in README
- [ ] Short `eval/report.md` with takeaways and known weaknesses
