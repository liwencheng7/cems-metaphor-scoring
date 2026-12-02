# Qwen3-14B under matched isotonic calibration

This follow-up compares the same ordinal Qwen3-14B scorer and full CEMS using the same post-hoc calibration procedure. Each isotonic map is fitted per trait on predictions from the outer training side. We evaluate on the same five grouped held-out folds and report macro MAE on each dataset's native rating scale. Paired 95% intervals use 2,000 material-group bootstrap draws.

| Dataset | Items | Qwen + isotonic | Full CEMS | Full CEMS + isotonic | Matched MAE difference [95% CI] |
| --- | ---: | ---: | ---: | ---: | --- |
| COGMED | 671 | 0.2940 | 0.2536 | 0.2511 | -0.0429 [-0.0534, -0.0328] |
| Wang | 356 | 0.5143 | 0.5407 | 0.5059 | -0.0084 [-0.0297, +0.0118] |

On COGMED, full CEMS under matched calibration reduces MAE relative to calibrated Qwen. On Wang, the same calibration reduces full CEMS MAE from 0.5407 to 0.5059 (paired change −0.0348, 95% CI [−0.0499, −0.0202]). The overall Wang contrast against calibrated Qwen spans zero. Across the Wang traits, metaphoricity MAE decreases from 0.3602 to 0.3076, meaningfulness stays near 0.63, and familiarity changes from 0.5517 to 0.5810.

[COGMED aggregate JSON](cogmed.json) · [Wang aggregate JSON](wang.json)
