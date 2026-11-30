# What carries over to new problems: submission acceptance prediction across two online judges and an AI-assisted contest

Analysis code, code-free feature tables, aggregate results and figures for a study of submission-acceptance
prediction on new problems and in a new context (University of Aizu, Japan).

The study evaluates acceptance predictors on two human-era online judges from Project CodeNet, Aizu Online Judge
(AOJ, 2009-2020) and AtCoder (2016-2020), and on a four-hour AI-assisted programming contest (PCK 2026: 21 participants,
13 problems, 1,047 judge submissions, every AI request logged). Models are compared under participant, problem,
crossed and temporal hold-outs, against code-free baselines, and in transfer between the datasets, with two-way
(participant x problem) cluster bootstrap intervals.

> **No participant data are included.** There is no source code, prompt, assistant answer, timestamp, judge submission
> ID or account ID from the contest in this repository. The contest appears only as one pseudonymised, code-free
> feature table in [`data/`](data/). The judge tables are derived from the public Project CodeNet release.

## Repository layout

| Path | Contents |
|---|---|
| [`code/`](code/) | The full analysis pipeline (see [Pipeline](#pipeline)); input locations in [`code/config.py`](code/config.py) |
| [`data/`](data/) | Code-free feature tables: executed AOJ and AtCoder submissions, and the pseudonymised contest table |
| [`results/`](results/) | Aggregate outputs of every analysis (CSV, JSON) |
| [`figures/`](figures/) | Figures (PDF, with PNG copies for viewing): result figures rebuilt from `results/` by `code/make_figures.py`; the two design diagrams from TikZ sources in `figures/src/` |
| [`reproduce/`](reproduce/) | A script that recomputes the transferable-predictor results from `data/` and checks them against `results/` |

## Research questions and main results

ROC-AUC with 95% two-way cluster bootstrap intervals; files are under `results/`.

| | Question | Result |
|---|---|---|
| RQ1 | How much accuracy survives for unseen participants, unseen problems, both, and a later period? | The largest loss comes with new problems on all three datasets: token model AOJ 0.763 (random) to 0.719 (unseen participant) and 0.664 (unseen problem); AtCoder 0.721 to 0.667 and 0.648; contest 0.835 to 0.806 and 0.587 (`codenet_scale/rq1_*.csv`, `codenet_scale/baselines.csv`). A sample capped at 300 submissions per problem makes new participants look almost as costly as new problems (AOJ 0.663 vs 0.655, `aoj_full/rq1_performance.csv`). An online Elo rating that reads no code reaches 0.736 for unseen AOJ problems (`codenet_scale/baselines.csv`). A vocabulary token model fitted exactly is within 0.015 of the hashed token model on the judges and shows the same loss for new problems on all three datasets (`token_lr/`). |
| RQ2 | Which information carries over? | Behaviour on the statement's sample inputs with code structure: 0.725 (AOJ) and 0.737 (AtCoder) for unseen problems (`aoj_full/rq3_execution.csv`, `codenet_scale/atcoder_execution.csv`). Combining all information reaches 0.81 (AOJ) and 0.78 (AtCoder) for unseen problems, carried by execution and submission history (`combination/`). In the contest, the record of staged AI access adds +0.045 and +0.039 over history and AI-log features (`pck_setting/`). |
| RQ3 | Do judge-trained predictors work on the contest? | Code-text models transfer at 0.52-0.62. A predictor trained once on both judges with execution, structure and history reaches 0.756 (AOJ to AtCoder), 0.788 (AtCoder to AOJ) and 0.791 (0.685-0.870) on the contest without fitting, tuning or recalibrating on it, calibration slope 1.13 (`transfer_predictor/`); it ranks above simply running the statement's samples (+0.14 and +0.16 on the judges, +0.08 on the contest, where the interval includes zero, `deploy_eval/`). Against online Elo on the same rows and folds, the combined models are 0.06-0.15 higher on the judges and 0.16-0.22 on the contest (`elo_combo/`). |

## Figures

**Study overview.** Datasets, information types, models and evaluation.

![Study overview](figures/fig_method_overview.png)

**Evaluation design.** How each cross-validation setting divides participant-problem pairs into training, test and
left-out cells; the temporal split; transfer between datasets; and the weights of one two-way cluster bootstrap
replicate.

![Evaluation design](figures/fig_evaluation_design.png)

**Hold-outs.** Token model and online Elo under each hold-out, per dataset (AOJ also on the capped sample).

![Hold-outs](figures/fig1_holdouts.png)

**Information types.** ROC-AUC for unseen problems by information type and for all types combined.

![Information types](figures/fig2_information_types.png)

**Transfer.** Between the judges and from both judges to the contest without any contest label (contest tokens: trained
on AtCoder).

![Transfer](figures/fig3_transfer.png)

**Contest records.** Added ROC-AUC of each group of contest records over history and AI-log features (paired).

![Contest records](figures/fig4_contest_records.png)

**Reliability.** Observed accepted share against the transferable predictor's mean prediction (ten equal-count bins),
on each target without fitting to it.

![Reliability](figures/fig5_reliability.png)

**History by attempt.** ROC-AUC of execution + structure with and without history, by the submission's position
(participant's first submission, first attempt on a further problem, second attempt, third or later attempt).

![History by attempt](figures/fig6_history_by_attempt.png)

## Reproducing the results

From the released files (Python 3.10 or later with NumPy, pandas and scikit-learn):

```
python reproduce/transfer_predictor.py
```

The script trains the transferable predictor and its variants on `data/aoj_executed_features.csv.gz` and
`data/atcoder_executed_features.csv.gz`, applies them to the other judge and to `data/pck2026_features.csv`, and checks
20 ROC-AUC values against `results/transfer_predictor/transfer_predictor.csv`. Feature values in `data/` are rounded
to six significant digits, so values can differ in the third decimal. Expected last line:
`20 of 20 checks within 0.005 of results/transfer_predictor/transfer_predictor.csv`.

The result figures are rebuilt from `results/` with `python code/make_figures.py` (pandas, Matplotlib); the two
design diagrams with `pdflatex` on the files in `figures/src/` (TikZ, Libertine font).

## Pipeline

The full pipeline needs the CodeNet archive and the private contest records; input locations are set in
[`code/config.py`](code/config.py) through environment variables. Every number in `results/` comes from one of these
scripts.

| Step | Script | Output in `results/` |
|---|---|---|
| 1. Feasibility | `aoj_feasibility.py select / extract / pilot` | `aoj_feasibility/` |
| 2. AOJ sample and hold-outs | `aoj_full.py build / rq1 / rq2 / explain / mixedprep` | `aoj_full/data_summary.json`, `rq1_*`, `rq2_*`, `explain.json`, `learning_curve.csv` |
| 3. Person and problem variance | `aoj_mixed.py` | `aoj_full/mixed_variance.json` |
| 4. Near-duplicates | `aoj_purge.py scan / effect` | `aoj_full/near_duplicates.json`, `near_duplicate_purge.csv` |
| 5. History features, temporal split | `aoj_process.py process / temporal` | `aoj_full/process_features.csv`, `temporal_*` |
| 6. Execution on sample inputs (AOJ, contest) | `aoj_exec.py prepare --all / run / evaluate / paired` | `aoj_full/rq3_execution*.csv`, `execution_summary*.json` |
| 7. Embeddings and shift learners | `aoj_rq3.py embed / learn / dann_sens` | `aoj_full/rq3_learners.csv`, `rq3_fewshot.csv`, `rq3_conformal.csv`, `rq3_dann_sensitivity.csv`, `rq3_info.json`, `embedding_info.json` |
| 8. All AOJ data, AtCoder, transfer | `cn_scale.py build / rq1 / transfer / process / paired / pooled` | `codenet_scale/` (except the two rows below) |
| 9. Code-free baselines | `baselines.py` | `codenet_scale/baselines.csv` |
| 10. Execution on AtCoder | `atc_exec.py prepare / run / evaluate` | `codenet_scale/atcoder_execution*` |
| 11. Learners and combinations | `combo.py stack aoje / stack atce / stack pck / stack transfer / multiview / embed_atc` | `combination/` |
| 12. Contest records | `pck_setting.py` | `pck_setting/` |
| 13. Transferable predictor | `transfer_predictor.py` | `transfer_predictor/` |
| 14. Paired comparison with online Elo | `elo_combo.py aoje / atce / pck / transfer` | `elo_combo/` |
| 15. Vocabulary token model (GPU) | `token_lr.py check`, `token_lr.py pck atcoder aoj_all` | `token_lr/` |
| 16. Sample-run rules, cold start, calibration, triage | `deploy_eval.py` | `deploy_eval/` |
| 17. Staged-access ablation | `stage_ablation.py` | `pck_setting/stage_ablation.csv` |
| 18. Contest-only protocol (five repeats, within-problem metric, sensitivity analyses) | `generalization_study.py`, `generalization_followup.py` | `contest_generalization/` |
| Figures | `make_figures.py` | `figures/` |
| Release tables | `export_features.py` | `data/` |

The sandbox steps (`aoj_exec.py run`, `atc_exec.py run`) run under WSL Ubuntu 22.04 with gcc/g++ 11 and OpenJDK, each
compile and run inside `unshare -rn` (no network), 2 s (Java 4 s), 1 GB, in a fresh temporary folder. Only the
statement's sample inputs are used. The embeddings use the frozen Qwen2.5-Coder-0.5B model from a local Hugging Face
cache.

## What is not included

- Source code written by contest participants, prompts, assistant answers, editor events and timestamps.
- Judge submission IDs, account IDs, contest problem statements and their test cases (contest copyright).
- The extracted CodeNet source code and the intermediate work files (feature caches, predictions, sandbox outputs);
  CodeNet itself is available from https://github.com/IBM/Project_CodeNet.

## Requirements

See [`requirements.txt`](requirements.txt). The reproduce script and the figure script need only NumPy, pandas,
scikit-learn and Matplotlib.
