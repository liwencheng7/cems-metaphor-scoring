# CEMS

CEMS estimates human mean ratings for Chinese metaphor-related expressions. A language model scores an expression against a trait rubric and rated examples, using a validated evidence card when available. Two other branches predict ratings from semantic neighbors and a supervised multi-trait encoder. A learned gate combines the scores before cross-trait correction and isotonic calibration.

[Read the paper](paper/acl_revision_1204/main.pdf) · [Framework diagram](paper/acl_revision_1204/figures/framework.pdf) · [LaTeX source](paper/acl_revision_1204/main.tex)

## Evaluation

The Qwen3-14B-AWQ study compares CEMS with adaptations of AutoSCORE and RULERS under grouped five-fold evaluation. The scorer extension reuses Qwen's extracted evidence cards and evaluates Llama-3.1-8B-Instruct and Mistral-7B-Instruct-v0.3 in BF16. The paired backbone comparison measures the contribution of adding the evidence card to the same scorer's fusion pipeline.

| Predictor | COGMED MAE (1–5) | Wang MAE (1–7) |
| --- | ---: | ---: |
| AutoSCORE-adapted, Qwen + isotonic | 0.2912 | 0.6103 |
| RULERS-adapted, Qwen + isotonic | 0.3077 | 0.6268 |
| CEMS, Qwen scorer | **0.2542** | 0.5294 |
| CEMS, Llama scorer | 0.2629 | 0.5334 |
| CEMS, Mistral scorer | 0.2585 | **0.5209** |

[Qwen reports](evidence_extraction/formal_output) · [Scorer comparisons and paired intervals](evidence_extraction/backbone_extension/results/RESULTS.md)

## Code and inputs

The [extractor](evidence_extraction/typed_evidence.py), [scoring prompts](score_aes.py), [encoder training](train_encoder.py), [fold-wise evaluation](evaluate_aes.py), and [backbone extension](evidence_extraction/backbone_extension) implement the experiments. The public release includes aggregate reports. Running inference or recomputing item-level analyses additionally requires the original norming materials, prepared fold inputs, encoder outputs, scoring caches, and model checkpoints. The Wang preprocessing utility is in [data/wang](data/wang). The source studies are cited in the paper.

For the evaluation scripts, include the repository root and the relevant script directory on the Python module search path. Input roles, anchors and split constraints are defined in the read_task function of score_aes.py. The evaluator reads per-dataset inputs from assets/input, fold-specific encoder predictions from assets/output, and SQLite scores from the supplied run root's output directory.

## Build the paper

From paper/acl_revision_1204, run XeLaTeX on main.tex, BibTeX on main, then XeLaTeX twice. The checked-in tables and figures are sufficient for compilation.
