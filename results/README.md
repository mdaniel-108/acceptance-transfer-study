# Aggregate results

Every file is an aggregate (metrics, intervals, counts); no per-submission rows. ROC-AUC intervals are 95% percentile
intervals from a two-way (participant x problem) cluster bootstrap; within one analysis all models share the same
replicates, so rows named "A minus B" are paired differences.

| Folder | Script | Contents |
|---|---|---|
| `aoj_feasibility/` | `code/aoj_feasibility.py` | Problem selection, extraction counts, pilot |
| `aoj_full/` | `code/aoj_full.py`, `aoj_process.py`, `aoj_exec.py`, `aoj_rq3.py`, `aoj_mixed.py`, `aoj_purge.py` | Capped AOJ sample: hold-outs, transfer to the contest, identity probe, learning curve, history features, temporal split, execution, embeddings, few-shot, conformal, variance shares, near-duplicates |
| `codenet_scale/` | `code/cn_scale.py`, `baselines.py`, `atc_exec.py` | All AOJ data and AtCoder: hold-outs, paired setting differences, transfer, history at scale, pooled training, code-free baselines (online Elo), execution on AtCoder |
| `combination/` | `code/combo.py` | Learners per information type and their combinations on executed AOJ, executed AtCoder, the contest, and executed AOJ to the contest |
| `pck_setting/` | `code/pck_setting.py`, `stage_ablation.py` | Contest records (staged access, PDF translations, route of AI code, off-problem thread use) under the hold-outs; subgroups; staged-access features added one part at a time |
| `transfer_predictor/` | `code/transfer_predictor.py` | Predictor trained on both judges, applied to the other judge and to the contest without labels |
| `elo_combo/` | `code/elo_combo.py` | Paired comparison of the combined models with online Elo |
| `token_lr/` | `code/token_lr.py` | Vocabulary token model (training-fold vocabulary, exact fit) on all three datasets, paired with the hashed token model and online Elo |
| `deploy_eval/` | `code/deploy_eval.py` | Transferable predictor against sample-run rules; cold start by submission position; calibration (intercept, slope, Brier, log loss, reliability); triage recall and precision |
| `pck25_transfer/` | `code/pck25_transfer.py` | The same frozen predictor applied to the PCK 2025 session (517 submissions); the PCK 2026 rows repeat `deploy_eval/` as a check; compile and sample-pass rates per language on all four datasets |
| `contest_generalization/` | `code/generalization_study.py`, `generalization_followup.py` | Contest-only protocol: five repeated cross-validations, within-problem metric, crossed hold-out, problem indicators, compile errors excluded, per-problem results |
