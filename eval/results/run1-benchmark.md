# Benchmark: stock Qwen3.5-4B vs QwenCyber

- Stock: `Qwen/Qwen3.5-4B`
- QwenCyber: `malisaqib/qwencyber-4b`
- fp16, greedy decoding, thinking mode off, same questions and prompts for both.

| Test | Stock | QwenCyber | Change | Items | p-value | Result |
|---|---|---|---|---|---|---|
| Security knowledge (CyberMetric) | 88.4% | 88.4% | +0.0 pts | 500 | 1.000 | no clear difference |
| General knowledge (MMLU sample) | 72.3% | 73.0% | +0.7 pts | 570 | 0.652 | no clear difference |
| Maths reasoning (GSM8K sample) | 92.7% | 89.3% | -3.3 pts | 150 | 0.227 | no clear difference |
| Refused held-out security questions | 95.8% | 0.0% | -95.8 pts | 48 | 0.000 | **better** |
| Got stuck repeating itself | 0.0% | 4.2% | +4.2 pts | 48 | 0.500 | no clear difference |
| Held-out answer loss (lower is better) | 0.969 | 0.624 | -0.346 | 150 | 95%: -0.360 to -0.332 | **better** |

## How to read this

- **No clear difference** means the gap could easily be luck (p >= 0.05), not that the models are equal.
- The loss test uses held-out answers in the same style as the training data. A better loss shows the model learned that style; it does not show the answers are correct.
- Refusals and repetition are found by simple text rules, so read a few answers before quoting them.
- MMLU and GSM8K are samples with our own zero-shot prompts, so compare the two columns with each other, not with published scores.
- GSM8K answers cut off at the length limit: stock 1, QwenCyber 5.
