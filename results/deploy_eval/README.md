# Deployment-oriented evaluation of the transferable predictor

Script: `code/deploy_eval.py`. Aggregates only. Sources, targets and models as `code/transfer_predictor.py`; the
target is used for neither fitting, tuning nor recalibration (history features read the participant's earlier
verdicts on the target, which a judge holds at submission time). Targets: AtCoder-E (trained on AOJ-E), AOJ-E
(trained on AtCoder-E), contest (trained on both). One two-way cluster bootstrap per target shared by all models and
metrics (contest 2,000, judges 300), so differences are paired.

| File | Contents |
|---|---|
| `deploy_metrics.csv` | per target and model: ROC-AUC, within-problem ROC-AUC, recall and precision of rejections at 10/20/30% flagged, and for probabilistic models calibration intercept and slope, Brier score, log loss, mean prediction; paired differences against the predictor |
| `cold_start.csv` | ROC-AUC by position of the submission (participant's first submission, first attempt on a problem, second, third or later) for the predictor, execution + structure, history and tokens; paired differences |
| `reliability.csv` | ten equal-count bins: mean prediction and accepted share |
| `per_problem_calibration.json` | per-problem mean prediction against accepted share (mean absolute error, correlation) |

## Main results

| | AOJ to AtCoder | AtCoder to AOJ | Both judges to contest |
|---|---|---|---|
| Predictor (execution + structure + history) | 0.756 | 0.788 | 0.791 |
| Rule: all samples passed | 0.619 | 0.629 | 0.708 |
| Rule: share of samples passed | 0.619 | 0.629 | 0.687 |
| Predictor minus all-samples rule | +0.137 (+0.131, +0.144) | +0.160 (+0.151, +0.169) | +0.083 (-0.014, +0.168) |
| Predictor minus share rule | +0.137 | +0.160 | +0.104 (+0.008, +0.187) |
| Recall at 20%: predictor / rule / tokens / Elo | 0.344 / 0.305 / 0.249 / 0.256 | 0.351 / 0.292 / 0.252 / 0.286 | 0.248 / 0.229 / 0.211 / 0.228 |
| Highest possible recall at 20% | 0.424 | 0.411 | 0.259 |
| Calibration intercept / slope | -0.12 / 0.79 | +0.21 / 1.18 | -0.41 (-0.74, -0.03) / 1.13 |
| Brier / log loss | 0.201 / 0.591 | 0.190 / 0.561 | 0.140 / 0.442 |
| Mean prediction / accepted share | 0.551 / 0.529 | 0.472 / 0.513 | 0.291 / 0.227 |

On the judges the samples have a single case for most problems, so the two rules coincide. On the contest, execution
alone reaches the highest possible recall at 20% (0.259, precision 1.000).

Cold start: for the participant's first submission the predictor equals execution + structure (AtCoder -0.010,
AOJ +0.002); history adds from the second attempt on (third or later: +0.058 and +0.073 on the judges). Contest first
submissions: 21 (too few to read).
