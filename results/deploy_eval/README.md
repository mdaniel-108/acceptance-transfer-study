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

| | AOJ to AtCoder | AtCoder to AOJ | Both judges to contest | Both judges to PCK 2025 |
|---|---|---|---|---|
| Predictor (execution + structure + history) | 0.761 | 0.794 | 0.836 | 0.900 |
| Rule: all samples passed | 0.625 | 0.636 | 0.785 | 0.680 |
| Rule: share of samples passed | 0.625 | 0.636 | 0.780 | 0.680 |
| Predictor minus all-samples rule | +0.135 (+0.129, +0.141) | +0.158 (+0.150, +0.166) | +0.051 (-0.034, +0.126) | +0.221 (+0.059, +0.310) |
| Predictor minus share rule | +0.135 | +0.158 | +0.056 (-0.025, +0.127) | +0.221 (+0.059, +0.310) |
| Within-problem ROC-AUC: predictor / all-samples rule | 0.713 / 0.642 | 0.766 / 0.648 | 0.736 / 0.756 | 0.651 / 0.731 |
| Recall at 20%: predictor / rule / tokens / Elo | 0.347 / 0.332 / 0.249 / 0.256 | 0.355 / 0.324 / 0.252 / 0.285 | 0.255 / 0.252 / 0.211 / 0.228 | 0.282 / 0.288 / 0.256 / 0.266 |
| Highest possible recall at 20% | 0.424 | 0.411 | 0.259 | 0.288 |
| Calibration intercept / slope | -0.12 / 0.77 | +0.18 / 1.19 | -0.36 (-0.70, +0.07) / 1.29 | -0.62 (-1.33, +0.35) / 1.67 |
| Brier / log loss | 0.199 / 0.589 | 0.187 / 0.553 | 0.128 / 0.407 | 0.128 / 0.417 |
| Mean prediction / accepted share | 0.549 / 0.528 | 0.479 / 0.513 | 0.280 / 0.227 | 0.409 / 0.306 |

The PCK 2025 column is in `results/pck25_transfer/` (the same fitted model; bootstrap 2,000 replicates). On the judges
the samples have a single case for most problems, so the two rules coincide. On the contest, execution alone reaches
the highest possible recall at 20% (0.259, precision 1.000).

Cold start: for the participant's first submission the predictor equals execution + structure (AtCoder -0.006,
AOJ +0.001); history adds from the second attempt on (third or later: +0.057 and +0.068 on the judges). Contest first
submissions: 21 (too few to read).
