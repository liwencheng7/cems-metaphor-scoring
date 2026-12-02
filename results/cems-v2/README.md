# CEMS v2 core results

We use five grouped outer folds, with nested training-side predictions for calibration and fusion. The evaluation covers 671 COGMED expressions and 356 Wang sentences, including 119 novel metaphors. MAE uses the original 1–5 and 1–7 scales, respectively.

## Matched calibration follow-up

[Qwen3-14B regression under matched isotonic calibration](qwen3-14b-matched-calibration/README.md) reports COGMED and Wang MAE, per-trait results, and paired intervals.

## Four-backbone comparison

Each cell compares the model's own ordinal-expectation scorer with isotonic calibration to the same scorer in full CEMS. Confidence intervals for paired differences are available in the [machine-readable results](backbone_comparison.json).

| Scoring backbone | COGMED MAE ↓ | Wang MAE ↓ | Wang novel-metaphor Spearman ↑ |
| --- | --- | --- | --- |
| Qwen3-14B | 0.294 → 0.254 | 0.514 → 0.541 | 0.174 → 0.209 |
| Qwen3-8B | 0.345 → 0.261 | 0.722 → 0.559 | 0.131 → 0.158 |
| Llama-3.1-8B-Instruct | 0.345 → 0.263 | 0.646 → 0.559 | 0.007 → 0.145 |
| Mistral-7B-Instruct-v0.3 | 0.359 → 0.262 | 0.804 → 0.555 | 0.119 → 0.174 |

Fusion improves COGMED MAE across all four scorers. On Wang it improves MAE for the three smaller scorers; standalone calibrated Qwen3-14B reaches the lowest MAE in this comparison. On novel-metaphor ordering, the paired interval for Llama's Spearman gain is [0.007, 0.269]. All four models use the same rating criteria and labeled examples. Mistral scores after its native whitespace prefix.

- [Core results by dataset and trait](core_metrics.json)
- [Backbone comparisons and paired intervals](backbone_comparison.csv)
- [COGMED-to-Wang transfer](transfer_metrics.json)
- [Strong-baseline comparisons, within-fold item-pair ordering, and 20-shot calibration](supplemental_metrics.json)

This snapshot contains aggregate metrics. The datasets are described by [Huang et al.](https://doi.org/10.1057/s41599-024-03593-2) and [Wang](https://doi.org/10.3389/fpsyg.2022.922722).
