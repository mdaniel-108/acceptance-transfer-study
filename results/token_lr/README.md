# Vocabulary token model on all three datasets

Script: `code/token_lr.py` (`check`, then `pck atcoder aoj_all`). Aggregates only; matrices and predictions stay in the
work folder (`config.WORK_CN`).

The vocabulary token model is the token model of the contest-only protocol (`code/generalization_study.py`, class
`TokenLR`): binary code-token unigrams and bigrams, the 20,000 n-grams most frequent in the training fold (each in at
least two training submissions), L2-regularised logistic regression with C in {0.1, 1, 10} chosen by grouped inner
3-fold cross-validation on log loss. It is fitted exactly by full-batch L-BFGS on the GPU (intercept not penalised).
On the judges every n-gram that occurs in at least 100 submissions is indexed once, without labels (candidates from
50,000-submission chunks at a per-chunk threshold of ceil(100 / chunks), then counted exactly: AtCoder 62,055
n-grams, AOJ 84,231). Each outer training fold counts document frequencies over its own rows only and takes its
20,000 most frequent n-grams; the inner folds reuse that vocabulary. The 20,000th n-gram of every fold occurs in at
least 267 (AtCoder) and 477 (AOJ) training submissions, above the pool threshold of 100 (asserted per fold), so the
selection equals counting the training fold alone. Revision 2026-11-30: an earlier run drew the pool from a random
sample of all submissions, test rows included; the rerun with the training-only vocabulary gives the same ROC-AUCs to
three decimals. Folds are `aoj_full.folds` with the RQ1 seed, the folds of the saved hashed-token
predictions and of online Elo, with one shared two-way cluster bootstrap per dataset and setting (paired).

| File | Contents |
|---|---|
| `token_lr.csv` | ROC-AUC, within-problem ROC-AUC, calibration slope of the vocabulary token model, the hashed token model and online Elo; paired differences |
| `token_lr_params.json` | chosen C per fold (0.1 in every fold), the smallest training document frequency in the vocabulary, and the pool size per judge |
| `gpu_vs_liblinear.json` | contest check: L-BFGS against the liblinear fit, C = 1, same folds |

## Results (ROC-AUC, 95% interval)

| | Random | Unseen participant | Unseen problem | Crossed |
|---|---|---|---|---|
| AOJ vocabulary / hashed | 0.748 / 0.763 | 0.711 / 0.719 | 0.659 / 0.664 | 0.644 / 0.646 |
| AOJ vocabulary minus hashed | -0.015 (-0.017, -0.013) | -0.008 (-0.010, -0.006) | -0.005 (-0.007, -0.002) | -0.003 (-0.007, +0.002) |
| AtCoder vocabulary / hashed | 0.713 / 0.721 | 0.668 / 0.667 | 0.658 / 0.648 | 0.639 / 0.634 |
| AtCoder vocabulary minus hashed | -0.008 (-0.009, -0.006) | +0.001 (-0.002, +0.004) | +0.010 (+0.007, +0.013) | +0.006 (-0.001, +0.012) |
| Contest vocabulary / hashed | 0.900 / 0.835 | 0.862 / 0.806 | 0.587 / 0.587 | -- |
| Contest vocabulary minus hashed | +0.065 (+0.019, +0.118) | +0.055 (+0.016, +0.101) | +0.001 (-0.105, +0.112) | -- |

GPU check on the contest (C = 1): ROC-AUC 0.902 / 0.900 (random), 0.862 / 0.859 (participant), 0.583 / 0.591
(problem) for L-BFGS / liblinear; correlation of predictions 0.978-0.998. Probabilities differ more (liblinear also
penalises the intercept).

The two implementations are within 0.015 on the judges; on the contest the vocabulary model is higher for seen
problems and level for unseen problems, so the loss for new problems holds for both.
