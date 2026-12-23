# What carries over to new problems: submission acceptance prediction across two online judges and an AI-assisted contest

Analysis code, code-free feature tables, aggregate results and figures for a study of submission-acceptance
prediction on new problems and in a new context (University of Aizu, Japan).

The study evaluates acceptance predictors on two human-era online judges from Project CodeNet, Aizu Online Judge
(AOJ, 2009-2020) and AtCoder (2016-2020), and on a four-hour AI-assisted programming contest (PCK 2026: 21 participants,
13 problems, 1,047 judge submissions, every AI request logged). An earlier session (PCK 2025: 15 participants,
13 problems, 517 submissions, AI use not logged) serves as a second target for the transferable predictor. Models are compared under participant, problem,
crossed and temporal hold-outs, against code-free baselines, and in transfer between the datasets, with two-way
(participant x problem) cluster bootstrap intervals.

> **No participant data are included.** There is no source code, prompt, assistant answer, timestamp, judge submission
> ID or account ID from the contest in this repository. The contest appears only as one pseudonymised, code-free
> feature table in [`data/`](data/), and the PCK 2025 session only as aggregate results in
> [`results/pck25_transfer/`](results/pck25_transfer/). The judge tables are derived from the public Project CodeNet
> release.

## Repository layout

| Path | Contents |
|---|---|
| [`code/`](code/) | The full analysis pipeline (see [Pipeline](#pipeline)); input locations in [`code/config.py`](code/config.py) |
| [`data/`](data/) | Code-free feature tables: executed AOJ and AtCoder submissions, and the pseudonymised contest table |
| [`results/`](results/) | Aggregate outputs of every analysis (CSV, JSON) |
| [`figures/`](figures/) | Figures (PDF, with PNG copies for viewing): result figures rebuilt from `results/` by `code/make_figures.py`; the two design diagrams from TikZ sources in `figures/src/` |
| [`reproduce/`](reproduce/) | A script that recomputes the transferable-predictor results from `data/` and checks them against `results/` |
| [`results/tr_samplepass/`](results/tr_samplepass/) | Aggregate outputs of the failure-prediction study after preliminary tests (see [below](#failure-prediction-after-preliminary-tests-pass)), with its LaTeX tables in `latex/` |
| [`figures/tr/`](figures/tr/) | Figures of that study, rebuilt from `results/` by `code/t65_tr_figures.py` and `code/t65_tr_tables.py` |
| [`docs/tr_protocol.md`](docs/tr_protocol.md) | Protocol of that study with every dated amendment |

## Research questions and main results

ROC-AUC with 95% two-way cluster bootstrap intervals; files are under `results/`.

| | Question | Result |
|---|---|---|
| RQ1 | How much accuracy survives for unseen participants, unseen problems, both, and a later period? | The largest loss comes with new problems on all three datasets: token model AOJ 0.763 (random) to 0.719 (unseen participant) and 0.664 (unseen problem); AtCoder 0.721 to 0.667 and 0.648; contest 0.835 to 0.806 and 0.587 (`codenet_scale/rq1_*.csv`, `codenet_scale/baselines.csv`). A sample capped at 300 submissions per problem makes new participants look almost as costly as new problems (AOJ 0.663 vs 0.655, `aoj_full/rq1_performance.csv`). An online Elo rating that reads no code reaches 0.736 for unseen AOJ problems (`codenet_scale/baselines.csv`). A vocabulary token model fitted exactly is within 0.015 of the hashed token model on the judges and shows the same loss for new problems on all three datasets (`token_lr/`). |
| RQ2 | Which information carries over? | Behaviour on the statement's sample inputs with code structure: 0.734 (AOJ) and 0.742 (AtCoder) for unseen problems (`aoj_full/rq3_execution.csv`, `codenet_scale/atcoder_execution.csv`). Combining all information reaches 0.82 (AOJ) and 0.79 (AtCoder) for unseen problems, carried by execution and submission history (`combination/`). In the contest, the record of staged AI access adds +0.045 and +0.039 over history and AI-log features (`pck_setting/`). |
| RQ3 | Do judge-trained predictors work on the contest? | Code-text models transfer at 0.52-0.62. A predictor trained once on both judges with execution, structure and history reaches 0.761 (AOJ to AtCoder), 0.794 (AtCoder to AOJ), 0.836 (0.731-0.911) on the contest and 0.900 (0.813-0.958) on the PCK 2025 session without fitting, tuning or recalibrating on either (`transfer_predictor/`, `pck25_transfer/`). Over all submissions it ranks above simply running the statement's samples on the judges (+0.14 and +0.16) and on PCK 2025 (+0.22, +0.06 to +0.31), but not detectably on the contest (+0.05, -0.03 to +0.13); within problems the all-samples rule ranks the submissions of both sessions at least as well (`deploy_eval/`, `pck25_transfer/`). Against online Elo on the same rows and folds, the combined models are 0.07-0.15 higher on the judges and 0.19-0.25 on the contest (`elo_combo/`). |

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

**Transfer.** Between the judges and from both judges to the contest and to the PCK 2025 session without any label from
them (contest tokens: trained on AtCoder).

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

## Failure prediction after preliminary tests pass

A second study, "Software Failure Prediction After Preliminary Tests Pass: An Empirical Study of Generalization Across
Online Judges and AI-Assisted Programming" (manuscript for IEEE Transactions on Reliability), uses the same judges and
contests. Its population is the programs that pass every sample test of their statement in the sandbox: 117,478 on AOJ
and 111,411 on AtCoder, 529 on PCK 2026, 388 on PCK 2025, and 287 assistant answers from the PCK 2026 session. The
outcome is rejection by the judge's hidden tests. Within-problem ROC-AUC with a two-way cluster bootstrap is the main
measure. Its scripts are `code/t65_*.py`, its aggregates are in `results/tr_samplepass/` and its protocol is
`docs/tr_protocol.md`.

| Question | Result (files in `results/tr_samplepass/`) |
|---|---|
| RQ1: Which signals predict residual failure on the judges, on unseen problems and on an unseen judge? | Submitter history carries the trained predictors: within-problem AUC 0.61 to 0.71 on unseen problems and on an unseen judge; fine-tuned Qwen2.5-Coder models stay below them across judges. Two LLM reviewers reach 0.92 to 0.98 within problems on a 4,000-program sample (`samplepass.csv`, `stage2_*.csv`, `llmjudge_full.csv`). |
| RQ2: Do the predictors keep their discrimination on AI-assisted code? | No trained predictor shows a detectable within-problem advantage over chance on PCK 2026, PCK 2025 or the AI answers (0.34 to 0.56), while pooled AUC reaches up to 0.86 (`contest_stage3.csv`, `review_contest_ai.csv`, `review_history_time.csv`). |
| RQ3: Does a cheap gate in front of an LLM reviewer help? | At a 20% budget the gate catches 1.63 to 1.71 times as many failures as a random budget of the same realized size on the judges, 1.34 to 1.49 within problems; on the AI-assisted populations no advantage is detectable within problems (`review_cascade.csv`). |

Pipeline, in order: `t65_samplepass.py` (sample-passing population and trained predictors), `t65_ft.py` (fine-tuned
code models, on a GPU), `t65_llmjudge.py` (sample, LLM reviewer batches, scoring; needs the user's own OpenAI and
Anthropic API keys and spends money), `t65_llmextra.py`, `t65_perspectives.py`, `t65_failtype.py` and `t65_probe.py`
(further analyses on the reviewed sample), `t65_contest.py` (contest items, sandbox run in WSL, frozen transfer),
`t65_histtime.py` (history of the AI answers at the answer's time stamp), `t65_review.py verdicts / ftcodenet /
contest / cascade / evaluable / perproblem`, and `t65_tr_tables.py` and `t65_tr_figures.py`. The last two read only
`results/` and rebuild every table and figure of the manuscript:

```
python code/t65_tr_tables.py
```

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
| 16b. PCK 2025 as a second target; execution by language | `pck25_transfer.py samples / prepare / run / evaluate / languages` | `pck25_transfer/` |
| 17. Staged-access ablation | `stage_ablation.py` | `pck_setting/stage_ablation.csv` |
| 18. Contest-only protocol (five repeats, within-problem metric, sensitivity analyses) | `generalization_study.py`, `generalization_followup.py` | `contest_generalization/` |
| Figures | `make_figures.py` | `figures/` |
| Release tables | `export_features.py` | `data/` |

The sandbox steps (`aoj_exec.py run`, `atc_exec.py run`) run under WSL Ubuntu 22.04 with gcc/g++ 11 and OpenJDK, each
compile and run inside `unshare -rn` (no network), 2 s (Java 4 s), address space 1 GB (Java 8 GB with a 512 MB heap),
in a fresh temporary folder. Only the
statement's sample inputs are used. The embeddings use the frozen Qwen2.5-Coder-0.5B model from a local Hugging Face
cache.

## What is not included

- Source code written by contest participants, prompts, assistant answers, editor events and timestamps.
- Judge submission IDs, account IDs, contest problem statements and their test cases (contest copyright).
- The requests sent to the LLM reviewers and their answers, the fine-tuned model weights and their predictions, and
  the oracle inputs built for the PCK 2026 problems.
- The extracted CodeNet source code and the intermediate work files (feature caches, predictions, sandbox outputs);
  CodeNet itself is available from https://github.com/IBM/Project_CodeNet.

## Changes

- 23 December 2026: added the scripts, aggregates, figures and protocol of the failure-prediction study after
  preliminary tests pass (`code/t65_*.py`, `results/tr_samplepass/`, `figures/tr/`, `docs/tr_protocol.md`).
- 18 December 2026: under the earlier 4 GB address-space limit the Java virtual machine could not start its
  256 MB-stack thread, so no Java program ran in the sandbox and every Java submission counted as crashed. The limit
  for Java is now 8 GB (heap still 512 MB); all execution features, the tables in `data/`, every execution-based
  result and the figures were recomputed. Among accepted submissions, 94-100% of Java programs now pass all samples
  (`results/pck25_transfer/execution_by_language.csv`). Two superseded files from an earlier 300-problem execution
  run were removed. PCK 2025 was added as a second target.

## Requirements

See [`requirements.txt`](requirements.txt). The reproduce script and the figure script need only NumPy, pandas,
scikit-learn and Matplotlib.
