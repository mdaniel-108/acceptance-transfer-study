# T65 for IEEE Transactions on Reliability: protocol for the sample-passing analysis

Target journal: IEEE Transactions on Reliability (Author decision, 2026-12-22). The rules below were written on
2026-12-22, before any model was scored on the sample-passing subset. A later change is added as a new dated entry
with its reason; the original rule stays. The rules are pre-specified, not preregistered.

## Question

Among programs that pass every sample case printed in the problem statement, can we tell which ones the judge
rejects on its hidden tests, on problems and platforms the model has never seen?

Once the samples pass, running the samples gives no further information: every such program looks the same to the
sample rule. Any model that ranks these programs above chance adds information the samples do not hold. The label is
the judge verdict. A rejection of a sample-passing program is called a *hidden-test failure* (Wrong Answer, Time
Limit, Memory Limit, Runtime Error, Output Limit or Presentation Error on the hidden tests). It is not a field failure
of deployed software, and the paper says so.

## Data (counts made before scoring, 2026-12-22)

| Data | Sample-passing programs | Hidden-test failures | Problems with at least 10 of each class |
|---|---|---|---|
| AOJ-E | 117,478 | 46,866 (40%) | 1,124 |
| AtCoder-E | 111,411 | 43,866 (39%) | 1,084 |
| PCK 2026 | 529 | 304 (57%) | 7 |
| PCK 2025 | 388 | 230 (59%) | 3 |

The judges carry the claims. The two contests are run once, at the end, with every setting frozen, and are reported as
supporting evidence with their intervals. They have already been analysed for the earlier manuscript, so they are not
called untouched.

## Settings (stage 1, judges only, no GPU)

1. **Unseen problems within a judge.** Five folds grouped by problem (stratified), on the sample-passing programs.
2. **Unseen platform.** Train on one judge, test on the other (AOJ-E to AtCoder-E and back).

## Models (stage 1)

Gradient boosting with the fixed settings of the transferable predictor (depth 3, 300 iterations), on:
execution (among sample-passing programs only running time and output length still vary), structure, history,
execution + structure, execution + structure + history. Each is trained on sample-passing programs.
Also: the transferable predictor trained on all submissions (as in the manuscript) and applied to the sample-passing
programs; the hashed token model (RQ1 settings); online Elo with no target training rows (code-free).

## Metrics

ROC-AUC over all sample-passing programs and within problems (the main measure, because a judge or a tester ranks the
programs of one problem); recall and precision of hidden-test failures among the 10, 20 and 30% flagged as riskiest;
calibration (intercept, slope, Brier score, log loss, mean prediction against the failure share). Two-way
(participant x problem) cluster bootstrap, 300 replicates per target, shared by all models, so differences are paired.

## Decision rules

- **R1, information beyond the samples.** The sample-passing analysis supports the claim "there is information beyond
  the samples" if, on both judges and in both settings, the 95% interval of the within-problem ROC-AUC of
  execution + structure + history lies above 0.55. If the interval includes 0.55 in any of the four cases, the paper
  reports that the available signals barely separate sample-passing programs, and this becomes the main finding.
- **R2, what carries it.** The contribution of each information type is read from the paired differences against
  execution + structure + history. Code information counts as carrying the signal only if execution + structure has
  a within-problem ROC-AUC interval above 0.55 without history.
- **R3, training on the subset.** Training on sample-passing programs counts as better than the transferable
  predictor trained on all submissions only if the paired difference in within-problem ROC-AUC has a 95% interval
  above 0 on both judges.

## Stage 2 (GPU, after stage 1, rules fixed before it starts)

Fine-tuned code model on code only, and on statement + code, under the same hold-outs and the same rows; a zero-shot
LLM judge given statement and code; within-problem ranking objective. Rule, fixed now: a stage-2 model counts as adding
information if its paired difference in within-problem ROC-AUC over execution + structure + history has a 95%
interval above 0.02 on both judges. Model checkpoints released before the contest problems are preferred, and the
contamination risk of CodeNet problems is stated.

## Stage 3 (contests, once)

Both judges pooled as the source, every model and setting frozen; applied once to the sample-passing programs of
PCK 2026 and PCK 2025 (2,000 replicates each).

## Outputs

Script `tools/t65_samplepass.py`; aggregates in `research/outputs/samplepass/`. Code and per-submission tables stay
on D:.

## Stage 1 result (2026-12-22)

Output `research/outputs/samplepass/samplepass.csv`. Within-problem ROC-AUC (95% interval), execution + structure +
history trained on sample-passing programs: AOJ unseen problems 0.710 (0.693, 0.714); AtCoder unseen problems 0.636
(0.623, 0.642); AOJ to AtCoder 0.613 (0.599, 0.616); AtCoder to AOJ 0.683 (0.666, 0.688).

- **R1: met** in all four cases (lower bounds 0.599 to 0.693, above 0.55).
- **R2: met in three of four cases, not met in AOJ to AtCoder.** Execution + structure gives within-problem lower
  bounds 0.570, 0.560, 0.548 and 0.558. History carries most of the signal (adding it: +0.054 to +0.126). Among
  sample-passing programs execution adds almost nothing over structure (at most +0.004).
- **R3: not met.** Training on the sample-passing subset gives the same within-problem ROC-AUC as the transferable
  predictor trained on all submissions (differences -0.001 to +0.001, every interval includes 0); the manuscript's
  predictor is kept.
- Hidden-test failures among sample-passing programs include judge compile errors (AOJ 1,994, AtCoder 491): the
  sandbox compiler accepted code that the judge's compiler rejected. Reported as such.

## Stage 2 settings (fixed 2026-12-22, before any training)

- **Model.** Qwen2.5-Coder-0.5B (the family of the frozen embeddings in the manuscript), fine-tuned in full with a
  classification head on the last token. Chosen because 745 of the 1,345 AOJ statements in CodeNet contain Japanese
  text, which English-only code models do not read.
- **Inputs.** Code only: the program, up to 1,024 tokens. Statement + code: the statement text (HTML tags removed) up
  to 384 tokens, then the program, up to 1,024 tokens in total. Longer programs are cut at the end.
- **Training.** Sample-passing programs of the training problems; one epoch; AdamW, learning rate 2e-5, 3% warm-up
  then linear decay, effective batch 32, bfloat16, seed fixed. No setting is tuned on test rows; there is no tuning.
- **Pilot.** AOJ, fold 1 of the stage-1 unseen-problem split (same seed). The pilot is scored with the stage-2 rule
  (paired within-problem difference over execution + structure + history, recomputed on the same rows). The full run
  (all five AOJ folds, AtCoder folds, both transfer directions) follows whatever the pilot shows; the pilot does not
  change the settings above.
- **Contamination.** CodeNet problems and solutions may be in the model's pre-training data. This is stated in the
  paper.

## Stage 2 pilot result (AOJ fold 1, 2026-12-22)

23,460 sample-passing programs of unseen problems; outputs `research/outputs/samplepass/stage2_pilot_aoj_f1.csv`.
Within-problem ROC-AUC: execution + structure + history 0.716; history 0.708; execution + structure 0.578;
fine-tuned code only 0.615; fine-tuned statement + code 0.638. Paired differences (95% interval): statement + code
minus code only +0.024 (+0.005, +0.041); code only minus execution + structure +0.037 (+0.018, +0.062); statement +
code minus execution + structure + history -0.077 (-0.093, -0.052).

- **Stage-2 rule: not met on the pilot.** Neither fine-tuned model is above execution + structure + history.
- Exploratory, not part of the rule: a logistic combination of execution + structure + history with the fine-tuned
  statement + code model, its two weights learned on the other half of the test problems (cross-fitted by problem),
  adds +0.006 (+0.002, +0.012) within problems; with the code-only model +0.004 (+0.001, +0.008). Correlation of the
  statement + code predictions with the history model 0.52, with execution + structure 0.58.

## Stage 2 full run (started 2026-12-22, settings unchanged from the pilot)

Settings as fixed above, nothing tuned after the pilot. Runs: AOJ folds 2 to 5 and AtCoder folds 1 to 5 of the stage-1
unseen-problem splits (same seed), and both unseen-judge directions (all sample-passing programs of one judge for
training, all of the other judge for testing), each in both variants (22 runs, with the two pilot runs 24 in total).
Execution + structure + history, execution + structure and history are retrained on exactly the same training rows for
each setting, so every comparison is paired. The only code change after the pilot stores token ids as int32 arrays and
drops the program text after encoding, to fit the lab PC's memory; the tokens and the training are identical.
Outputs: `research/outputs/samplepass/stage2_<setting>.csv`. The stage-2 rule is read on the pooled AOJ folds, the
pooled AtCoder folds and each direction; it is met only if it holds on both judges.
- **Implementation change during the run (2026-12-23, 10:05).** From AtCoder fold 5, statement + code, onward, gradient
  checkpointing (recomputing activations in the backward pass to save GPU memory) is switched off to speed up training.
  The model has no dropout, so the computation is the same; model, inputs, settings and seed are unchanged. The earlier
  steps ran with it on.

## Stage 2b: zero-shot LLM judges (fixed 2026-12-23, before any call)

- **Question.** Can a general LLM that reads the problem statement and the program tell which sample-passing programs
  fail the hidden tests, and does it add to execution + structure + history?
- **Judges.** gpt-6.2-sol (OpenAI) and claude-sonnet-5-6 (Anthropic), the current mid-tier model of each provider at
  the same price (batch: USD 1 per million input tokens, USD 5 per million output tokens, official pricing pages read
  2026-12-23). Batch APIs, reasoning effort medium, at most 16,000 output tokens, one system prompt, one task text and
  one JSON schema for both (script `tools/t65_llmjudge.py`). Input: the statement (HTML removed), time and memory
  limits, language and program. Output: probability of acceptance with two decimals and a one-sentence reason. No
  examples, no labels, no tuning on these rows.
- **Sample.** For each judge site, 100 problems drawn at random (seed 20261223) among those with at least 10 accepted
  and 10 rejected sample-passing programs (AOJ 1,124 eligible, AtCoder 1,084), and 10 programs of each outcome per
  problem: 4,000 programs. Each carries its out-of-fold stage-1 scores (execution + structure + history, execution +
  structure, history), so every comparison is paired on the same rows. Pilot: the first 50 programs per site in the
  stored random order; the pilot checks answers, refusals and cost and is not used for the decision.
- **Measures.** Within-problem ROC-AUC with a two-way (participant x problem) cluster bootstrap, 1,000 replicates;
  the number of distinct probability values each judge emits; unusable answers (no parsable probability) are
  reported and the affected rows dropped from that judge's comparison.
- **Rule.** A judge adds information if its paired within-problem difference over execution + structure + history has
  a 95% interval above 0.02 on both judge sites. A judge above execution + structure but below the predictor is
  reported as reading the code without matching the submitter's record.
- **Contamination.** CodeNet AOJ and AtCoder programs and statements may be in the judges' training data. The
  contests (PCK 2025, PCK 2026) are judged in stage 3 with the same prompt, as the check least exposed to it.
- **Pilot result (2026-12-23, 10:40).** 100 of 100 usable answers per model, no refusals; cost USD 0.25 (gpt-6.2-sol)
  and USD 0.61 (claude-sonnet-5-6); distinct probability values 11 and 28. No setting changed after the pilot.
- **Flagship rule (fixed 2026-12-23, before the full mid-tier run).** After the full mid-tier run, one flagship model
  judges the same 4,000 programs with the same prompt and settings: claude-opus-5-6 if claude-sonnet-5-6 has the higher
  within-problem ROC-AUC pooled over both judge sites (point estimate), otherwise gpt-6.3-astra. The flagship answers
  whether a stronger model changes the conclusion; the same decision rule applies to it.
- **Mid-tier result (2026-12-23, 10:55).** 4,000 of 4,000 usable answers per model; cost USD 9.98 (gpt-6.2-sol) and
  USD 26.70 (claude-sonnet-5-6); distinct values 43 and 94. Within-problem ROC-AUC (95% interval), AOJ / AtCoder:
  execution + structure + history 0.705 (0.648, 0.748) / 0.643 (0.587, 0.684); gpt-6.2-sol 0.916 (0.887, 0.940) /
  0.956 (0.936, 0.973); claude-sonnet-5-6 0.947 (0.923, 0.966) / 0.979 (0.963, 0.990). Paired differences over the
  predictor: gpt-6.2-sol +0.212 (+0.162, +0.271) / +0.313 (+0.269, +0.370); claude-sonnet-5-6 +0.242 (+0.194, +0.300)
  / +0.336 (+0.293, +0.392). Accuracy at 0.5: 0.898 for both. Output `research/outputs/samplepass/llmjudge_full.csv`.
- **Stage-2b rule: met** for both judges on both sites. **Flagship rule:** claude-sonnet-5-6 is higher on both sites,
  so the flagship is claude-opus-5-6.
- **Main threat to this result: contamination.** CodeNet statements and programs are public and may be in the
  judges' training data, so part of this accuracy may come from recognising problems or solutions. The contests
  (stage 3) are the check; the result is not interpreted before it.

## Amendment (2026-12-23, 11:30, written after seeing the mid-tier judge results and before any analysis below)

- **Flagship moved to the contests.** The flagship rule picked claude-opus-5-6. Because the mid-tier judges already
  reach 0.92 to 0.98 within problems on CodeNet, the flagship could add little there. This decision was made after
  observing the gpt-6.2-sol and claude-sonnet-5-6 results. claude-opus-5-6 judges the contest programs in stage 3
  (same prompt and settings), where contamination is least likely and there is room to improve; it is not run on the
  4,000 CodeNet programs.
- **LLM + history combination.** Logistic regression on the logit of the judge's probability and the logit of the
  predictor's probability. Evaluated (a) within each judge site with five folds grouped by problem (fitted on four
  folds of problems, scored on the fifth) and (b) across sites without retraining (fitted on all AOJ rows, scored on
  AtCoder, and the reverse). Measure: paired within-problem difference over the judge alone, two-way cluster
  bootstrap, 1,000 replicates. The combination adds information if the interval lies above 0.
- **Cost-performance cascade.** A budget of b% of programs (b = 5, 10, 20, 30, 50, 100) is sent to the LLM judge,
  chosen as the programs the predictor rates least likely to be accepted; a program is flagged when the judge gives
  p < 0.5. Reported: share of all rejected programs flagged (failure recall) and precision of the flags, against the
  same budget chosen at random and against judging every program. Weighted to the population of sample-passing
  programs on the eligible problems (inverse inclusion probability per problem and outcome), and also unweighted.
- **Calibration (minimal).** Brier score and a ten-bin reliability curve for each judge and the predictor, with the
  same inverse-probability weights, because the sample has ten programs of each outcome per problem.
- **Contamination probe (indirect evidence only).** For one program per sampled problem (200), each mid-tier judge
  sees only the program, no statement, and is asked which online-judge problem it solves (judge, problem identifier,
  title). Reported: share named correctly. Recognition shows exposure; failure to recognise does not show its
  absence. The contests remain the main check.
- **Scope.** After these analyses and stage 3, no further experiments are added unless a result reveals a major
  weakness.
- **Follow-up results (2026-12-23, 11:25; `research/outputs/samplepass/llmjudge_followup.csv`).**
  Combination with the predictor, paired within-problem difference over the judge alone (95% interval), AOJ /
  AtCoder: gpt-6.2-sol, held out by problem +0.014 (-0.007, +0.034) / +0.011 (-0.001, +0.023), fitted on the other
  site +0.020 (+0.004, +0.035) / +0.009 (-0.004, +0.022); claude-sonnet-5-6 +0.006 (-0.006, +0.017) / +0.001 (-0.004,
  +0.007), other site +0.006 (-0.002, +0.015) / +0.002 (-0.005, +0.008). The predictor adds at most about 0.02 to
  the judges, detectable only once (gpt-6.2-sol, AOJ, fitted on AtCoder).
  Cascade (weighted to the population): sending the 20% of programs the predictor rates riskiest to the judge
  flags 27% to 32% of all rejected programs with precision 0.90 to 0.98, against 17% to 19% for the same budget at
  random; the predictor alone at 20% reaches recall 0.33 with precision 0.71 to 0.74; judging every program reaches
  recall 0.82 to 0.97 with precision 0.80 to 0.98.
  Brier score (weighted): predictor 0.201 / 0.216; gpt-6.2-sol 0.113 / 0.045; claude-sonnet-5-6 0.078 / 0.044.

## Amendment (2026-12-23, 12:00, before the analyses it lists)

- **Failure type.** Within-problem ROC-AUC separately for Wrong Answer against Accepted and for Time Limit Exceeded
  against Accepted (each failure type with all accepted programs of the same problems), for every model on the 4,000
  judged CodeNet programs and later on the contests. Other rejection types are reported as counts only.
- **AI answers from the PCK 2026 session.** The 341 sample-passing runnable AI answers (IJHCI study: 587 runnable
  answers after a failure; AOJ accepted 101 of the 341) are judged by the same three LLM judges with the same prompt,
  deduplicated against the contest submissions (an identical program reuses its score). They overlap with the
  submissions and are not treated as an independent dataset. Primary label: the AOJ verdict; sensitivity check: the
  independent oracle of the IJHCI study.
- **Provenance and wording.** The PCK 2026 problems were newly written for the final, unpublished before the session
  on 7 November 2026 and published on AOJ (4096 to 4108) afterwards (IJHCI manuscript). Model release dates from the
  providers' model lists (2026-12-23): gpt-6.2-sol 2026-11-02, gpt-6.3-astra 2026-12-06, claude-sonnet-5-6 and
  claude-opus-5-6 2026-12-21. The OpenAI batch reports the alias gpt-6.2-sol for every answer, with no dated
  snapshot, so it cannot be shown that the served model was unchanged since its release. PCK 2026 is described as a
  temporally held-out evaluation with reduced contamination risk, not as contamination-free; a drop in performance
  there would not by itself establish contamination (difficulty, code and failure mix also differ).
- **Related work.** The learned warning for sample-passing AI answers in the IJHCI study (its RQ4) is cited; this paper
  differs by cross-judge generalization, external validation and cost-aware assessment.
- **Scope.** No experiments beyond these and stage 3.
- **Failure-type result (2026-12-23, 12:10; `research/outputs/samplepass/llmjudge_failtype.csv`).** Within-problem
  ROC-AUC, Wrong Answer against Accepted / Time Limit Exceeded against Accepted. AOJ: predictor 0.697 / 0.774;
  execution + structure 0.526 / 0.622; fine-tuned statement + code 0.643 / 0.657; gpt-6.2-sol 0.938 / 0.931;
  claude-sonnet-5-6 0.965 / 0.965. AtCoder: predictor 0.635 / 0.665; execution + structure 0.539 / 0.581;
  fine-tuned statement + code 0.595 / 0.660; gpt-6.2-sol 0.959 / 0.974; claude-sonnet-5-6 0.982 / 0.978. Time-limit
  failures rest on 52 (AOJ) and 45 (AtCoder) problems, so their intervals are wider.
- **Contamination probe result (2026-12-23, 11:45; `llmjudge_probe.csv`, `llmjudge_probe_split.csv`).** From one
  accepted program per problem and no statement, the judges named the problem title for 25 (gpt-6.2-sol) and 37
  (claude-sonnet-5-6) of 100 AOJ problems and for 69 and 66 of 100 AtCoder problems; they said unknown for 66 and 62
  (AOJ) and 24 and 30 (AtCoder). Exposure to these problems is therefore likely. Within-problem AUC did not differ
  between recognised and unrecognised problems: gpt-6.2-sol AOJ 0.904 (25 problems) against 0.920 (75), AtCoder
  0.956 (69) against 0.955 (31); claude-sonnet-5-6 AOJ 0.939 (37) against 0.951 (63), AtCoder 0.982 (66) against
  0.973 (34); all intervals overlap. Matching rule fixed after the first scoring: CodeNet AtCoder names carry the
  contest before " - ", and only the title part is compared (the first scoring counted 0 AtCoder matches for this
  reason alone). Indirect evidence; the temporally held-out PCK 2026 evaluation remains the main check.

## Amendment 3 (2026-12-23, 11:50, before any analysis it lists): several perspectives

The Author asked for results from several perspectives, with the secondary ones in the supplement. Main text keeps the
within-problem AUC, the transfer, the combination, the cascade, the failure type and the contests; everything below is
reported for every predictor family (history predictor, execution + structure, fine-tuned, LLM judges), on CodeNet and,
where the data exist, on the contests.

Free (existing scores):
1. Subgroups: language (C, C++, Java, Python, other); problem difficulty (acceptance rate tercile; AtCoder contest type
   ABC/ARC/AGC); program length tercile; submitter experience (number of earlier submissions, including first-time
   submitters); problem age (CodeNet submission year) as a contamination proxy.
2. Operating points: recall of failures at false-alarm rates 5, 10 and 20%; precision-recall curves; risk-coverage
   curves; expected cost per program for cost ratios (missed failure : false alarm) of 1, 5 and 10.
3. Calibration per site and judge: reliability diagrams, Brier decomposition, expected calibration error; weighted.
4. Agreement: GPT against Claude (rank correlation, agreement at 0.5, Cohen's kappa); GPT + Claude average as an
   ensemble; where the two disagree, which is right.
5. Error analysis: reason text coded into categories (logic, edge case, overflow, complexity, format, other) by a
   fixed keyword rule; categories against the actual verdict; the confident misses (p >= 0.9 and rejected, p <= 0.1 and
   accepted) counted by category.
6. Cost: dollars and tokens per program and per caught failure for each judge; latency of the batches.
7. Spread over problems: distribution of per-problem AUC; share of problems with AUC below 0.5.
8. Fine-tuned model: per-fold variation; code against statement + code; within-site against transfer.

Paid (proposed with a cost, run only after the Author approves):
9. Repeatability: the same 500 programs judged twice more by gpt-6.2-sol and claude-sonnet-5-6 (about $4).
10. Prompt ablation on 1,000 programs: without the statement (code only) and without the limits (about $18).
11. Reasoning effort low and high against medium on 500 programs (about $8).
- **Stage 3 result without the fine-tuned model (2026-12-23, 12:20; `contest_stage3.csv`, `contest_cascade.csv`).**
  Judged once: 529 PCK 2026 and 388 PCK 2025 sample-passing submissions and the 341 sample-passing AI answers (250 of
  them identical to a submission and scored once; 1,008 programs sent to each judge; cost $18.47). Within-problem AUC
  (95% interval, 2,000 two-way replicates), PCK 2026 / PCK 2025 / AI answers with the AOJ label / AI answers with the
  oracle label: history predictor 0.525 (0.372, 0.665) / 0.431 (0.230, 0.730) / 0.401 (0.249, 0.540) / 0.437 (0.280,
  0.584); gpt-6.2-sol 0.977 / 0.902 / 0.942 / 0.823; claude-sonnet-5-6 0.980 / 0.964 / 0.975 / 0.955; claude-opus-5-6
  0.995 / 0.991 / 0.992 / 0.956. Pooled AUC of the history predictor 0.725 / 0.864 / 0.572 / 0.457 (it separates
  problems, not programs within a problem). Opus minus gpt-6.2-sol: +0.018 (+0.002, +0.048) on PCK 2026, +0.049 (0.000,
  +0.147) on the AI answers, +0.133 (+0.023, +0.232) under the oracle; Opus minus Sonnet: intervals reach 0 everywhere.
  By failure type the judges stay between 0.90 and 1.00 for both Wrong Answer and Time Limit Exceeded in all three
  populations; the predictor stays between 0.36 and 0.57. Cascade: routing the 20% the predictor rates riskiest to a
  judge flags 19% to 30% of the failures, about what a random 20% gives; the predictor does not work as a gate on the
  contests. Our own sample run passed 287 of the 341 AI answers (the IJHCI run, with its own limits, passed all 341);
  the population follows the IJHCI definition. gpt-6.2-sol (release 2026-11-02) scores 0.977 on PCK 2026, whose
  problems were unpublished before 2026-11-07.
- **Perspectives result (2026-12-23, 12:25; `perspectives_*.csv`).** Repeatability: three runs of each judge on 500
  programs, Spearman 0.96 to 0.98, same side of 0.5 for 97% to 99%, within-problem AUC spread 0.011 (gpt-6.2-sol) and
  0.004 (claude-sonnet-5-6). Prompt ablation on 1,000: without statement and limits gpt-6.2-sol -0.030 (-0.080, +0.014),
  claude-sonnet-5-6 -0.050 (-0.091, -0.014); without limits only, -0.001 to +0.012, intervals across 0. Effort low or
  high against medium: differences -0.018 to +0.021, all intervals across 0; high effort costs 2.1x (gpt) and 1.7x
  (claude) medium. Agreement GPT and Claude: Spearman 0.87 / 0.88, kappa at 0.5 0.70 / 0.87; the average beats GPT by
  0.037 / 0.029 (intervals above 0) and Claude by 0.006 (intervals reach 0). Calibration (weighted, AOJ / AtCoder): ECE
  predictor 0.023 / 0.046, gpt 0.113 / 0.043, claude 0.048 / 0.045, average 0.029 / 0.018; resolution 0.04 for the
  predictor against 0.15 to 0.22 for the judges. Failure recall at 5% false alarms: predictor 0.21 / 0.19, fine-tuned
  0.11 / 0.16, gpt 0.52 / 0.95, claude 0.83 / 0.97. Expected cost per program at cost ratio 5 (no predictor 0.577 /
  0.551): predictor 0.531 / 0.588, gpt 0.240 / 0.098, claude 0.256 / 0.138. Per-problem AUC below 0.5: predictor 11% /
  16%, fine-tuned 21% / 21%, judges 0%. Cost per caught failure: gpt $0.005, claude $0.015 to $0.017. Subgroups: the
  judges stay at or above 0.89 in every language, difficulty, length, experience, year and contest-type group; the
  predictor ranges 0.59 to 0.85. Reason categories: the fixed keyword rule puts many reasons under "output format"
  because its pattern contains "print"; that category is therefore inflated and is reported with this note.
- **Audit of the LLM results (2026-12-23, 12:27).** (1) Prompt: instructions, statement, limits, language, program and
  the task text only; no verdict, label or identifier of the outcome; no verdict-like words in any comment of the 1,258
  contest programs. (2) Served models: every OpenAI answer reports gpt-6.2-sol (alias, no dated snapshot); every
  Anthropic answer reports claude-sonnet-5-6 or claude-opus-5-6. (3) De-duplication: 250 AI answers reuse the score of an
  identical submission; the AOJ label of the answer and the contest-judge label of the submission agree for 248 of 250.
  (4) Intervals: two-way (participant x problem) cluster bootstrap throughout. (5) Accuracy at 0.5 on the contests
  (PCK 2026 / PCK 2025 / AI answers): gpt-6.2-sol 0.955 / 0.954 / 0.953, claude-sonnet-5-6 0.951 / 0.943 / 0.938,
  claude-opus-5-6 0.974 / 0.969 / 0.968; the paper reports AUC and accuracy separately. (6) Overlap: the LLM-as-a-Judge
  paper (Amin et al.) judges the same PCK 2025 attempts (15 participants, 13 problems, 517 attempts) with LLM judges and
  reports ROC-AUC. T65 cites it, states that its PCK 2025 programs are a sample-passing subset of those attempts, and
  carries no judge-instrument analysis (rubric, scale validity, defect injection); PCK 2026 and the AI answers, which that
  paper does not use, carry the contest claim.
- **Overlap check with the LLM-as-a-Judge preprint (2026-12-23, 12:31, full text read).** Same data: its corpus is the
  PCK 2025 AI-permitted track (15 participants, 13 problems, 517 attempts), of which T65's PCK 2025 rows are the 388
  sample-passing ones. Same task: an LLM returns an acceptance probability from statement and code, scored by ROC-AUC
  against the contest verdict. Analyses it already reports: input specification (statement against identifier),
  calibration (Brier, ECE), inter-judge agreement (kappa, Spearman), a judge panel, repeated judgments of identical code,
  served-model identity, and the provenance argument for unpublished contest problems. Decisions: (1) T65 cites it and
  states the PCK 2025 reuse; (2) T65 makes no judge-instrument claim (scale validity, defect injection, panel design,
  input specification as a finding); (3) T65's statement ablation, agreement, average of two judges, repeatability and
  judge calibration are reported as replications on new data, in the supplement, not as contributions; (4) the contest
  claim rests on PCK 2026 and the AI answers, with PCK 2025 kept as supporting evidence; (5) the difference from its PCK
  2025 AUCs (0.70 to 0.92, all attempts, 2025 models, rubric prompt) is explained by population, models and prompt;
  (6) no text or figure is reused.
- **Data reconciliation with the LLM-as-a-Judge preprint (2026-12-23, 12:34).** Verdicts: T65 reads `result` from
  `codes.csv` of the 2025 package: 158 Accept, 192 Wrong Answer, 147 Time Limit Exceeded, 20 Compile Error, identical to
  the preprint's corrected counts (its V3 correction, 193 to 158). Languages: the package labels 233 C++, 172 C and 112
  Java; a syntax check of every program finds no Python or Go program (507 of 517 match their label; the 10 others are
  C, C++ or Java under a neighbouring label). Accepted by language: C 63, C++ 57, Java 38. The preprint's perturbation
  seeds list C++ 57, C 39, Java 38 and "24 accepted Python and Go programs"; 39 + 24 = 63, so its 24 are C programs in
  this package. T65 keeps the package labels. The point goes to the preprint's authors. Also checked: the preprint's
  problem-weighting check (Section VI-A12) compares pooled with macro-averaged AUC. Correction (12:46): its Section
  VI-A10 does show a per-problem breakdown in which one judge's ROC-AUC falls to 0.06 on one problem while its pooled
  discrimination holds, so the observation that pooled AUC can hide poor within-problem ranking is in the preprint. T65
  claims only the systematic comparison of pooled and within-problem discrimination across predictor families, platforms
  and populations, and cites the preprint for the observation.
- **Positioning decisions (2026-12-23, 12:37, after a further external review).** Dataset roles: AOJ and AtCoder are
  the primary large-scale evaluation; PCK 2026 the primary AI-assisted transfer evaluation; the PCK 2026 AI answers an
  additional candidate-level evaluation; PCK 2025 a secondary transfer evaluation on previously studied data, kept in
  the main comparative table, with its subgroup detail in the supplement, and its reuse stated in the data section, the
  related work and the cover letter. Two corrections to the overlap entry above: (5) the paper does not explain the
  difference from the preprint's PCK 2025 AUCs by models, prompt or population, since none of these was isolated and the
  preprint reports pooled AUC over all attempts while T65 leads with within-problem AUC on sample-passing programs; it
  states only that the two are not directly comparable and why. (3) Replication analyses are reported as replication or
  robustness analyses, each stating where it agrees with and where it differs from the preprint, never as consistent by
  default.

## Amendment 4 (2026-12-23, 12:46): scope of the manuscript, decided after the results, to avoid overlap

Decided after all LLM results above were known, for one reason: to avoid duplicating the LLM-as-a-Judge preprint (same
PCK 2025 attempts, same acceptance-probability task, and its analyses of judges as instruments). The question of the
paper is the generalization of residual failure prediction under distribution shift; the LLM judges are competing
predictors, not the subject. In the main text: LLM judges against the trained predictors on CodeNet, PCK 2026 and the AI
answers; their generalization; the cascade on CodeNet and on the contests; failure types. Not in the main text: the PCK
2025 LLM results (PCK 2025 stays for the trained predictors, as previously studied data), the comparison of GPT, Sonnet
and Opus as an objective, the prompt ablation, agreement and the averaged pair, repeatability, reasoning effort and the
detailed judge calibration. These results stay in the supplement and in this protocol, complete, with this amendment
named as the reason. The three group papers (LLM-as-a-Judge, Revision-Aware Success Prediction, IJHCI study) are cited,
each with the difference stated. The manuscript is written after the fine-tuned results are scored.
- **Stage 2 full result (2026-12-23, 13:53; `stage2_aoj.csv`, `stage2_atcoder.csv`, `stage2_aoj2atcoder.csv`,
  `stage2_atcoder2aoj.csv`).** All 22 runs ended without error. Within-problem AUC (95% interval), AOJ / AtCoder /
  AOJ to AtCoder / AtCoder to AOJ: execution + structure + history 0.710 / 0.636 / 0.613 / 0.683; history 0.700 / 0.616 /
  0.602 / 0.691; execution + structure 0.584 / 0.571 / 0.558 / 0.571; fine-tuned code only 0.637 / 0.601 / 0.552 /
  0.586; fine-tuned statement + code 0.649 / 0.619 / 0.565 / 0.601. Paired difference fine-tuned statement + code minus
  execution + structure + history: -0.061 (-0.067, -0.046) / -0.017 (-0.025, -0.005) / -0.048 (-0.055, -0.033) / -0.082
  (-0.089, -0.066). The stage-2 rule (interval above +0.02 on both judges) is not met in any setting. The statement adds
  +0.012 to +0.019 over code only in all four settings (intervals above 0). Over execution + structure the fine-tuned
  model adds +0.030 to +0.065 within a judge and -0.006 to +0.030 across judges (AOJ to AtCoder intervals include 0).
- **Fine-tuned model on the contests, code only, and its check (2026-12-23, 15:04).** Within-problem AUC: PCK 2026
  0.365 (0.226, 0.519), PCK 2025 0.344 (0.143, 0.667), AI answers AOJ label 0.348 (0.197, 0.501), oracle label 0.352
  (0.197, 0.488); only the last interval excludes 0.5. Check for inversion or mapping errors: all 1,258 rows have a
  prediction; the same lab code and output convention give pooled AUC 0.627 on the CodeNet transfer; on the contests the
  pooled AUC is 0.563 / 0.510 / 0.537 and the mean predicted acceptance is higher for accepted than for rejected programs
  in every population; training used only rows marked as training. The below-0.5 values are therefore a within-problem
  pattern, not a flipped score. Wording: no better than chance within problems, below 0.5 in point estimate, with the
  interval excluding 0.5 in one of four populations.
- **Fine-tuned model on the contests, statement + code (2026-12-23, 16:03; `contest_stage3.csv`).** Within-problem
  AUC: PCK 2026 0.418 (0.262, 0.616), PCK 2025 0.548 (0.343, 0.861), AI answers AOJ label 0.429 (0.271, 0.632), oracle
  label 0.511 (0.355, 0.687); every interval includes 0.5. With the code-only variant (0.344 to 0.365) and the history
  predictor (0.401 to 0.525), no trained predictor separates programs within a contest problem; the LLM judges reach
  0.823 to 0.995 on the same rows. Stage 3 is complete; the lab work for T65 is finished (T68, resumed at 15:58 by the
  T65 watcher, is no longer touched by T65).
- **Amendment 5: analyses requested by an external review of the manuscript (2026-12-23, 17:10, before any of them was
  run).** All use existing predictions; no new model, LLM call or data. (a) AI answers: the primary population becomes
  the answers that passed the samples in this study's own sandbox run (287 of 341); all 341, selected by the reliance
  study's procedure, become a sensitivity analysis. (b) Outcome: residual judge rejection; a sensitivity analysis drops
  the rejected programs whose judge verdict is a compile error, a judge or system error or another verdict that does not
  come from running hidden tests (keeping Wrong Answer, Time Limit Exceeded, Memory Limit Exceeded, Runtime Error,
  Output Limit Exceeded, Presentation Error), on the stage-2 rows of all four judge settings. (c) Cascade: besides the
  global budget (riskiest b% of all programs), a within-problem budget (riskiest b% of each problem's programs, at least
  one), on the CodeNet sample and the contests; 95% intervals (two-way cluster bootstrap, 1,000 replicates) for the
  cascade recall, the random-budget recall and their ratio. (d) Fine-tuned models' all-failure within-problem AUC on the
  4,000-program sample (missing in the table). (e) No decision rule depends on these results; they change the wording of
  the main text only where a result contradicts it.
- **Check 6: timing of the AI-answer history (2026-12-23, 18:05, after a second external review; a check, not an
  amendment).** The history of each AI answer is recomputed at the answer's own timestamp from submissions strictly
  before it (`tools/t65_histtime.py`) and the AI answers are rescored with the unchanged trained predictor. The primary
  analysis stays as specified; the check is reported in the supplement (Table S, history timing). Result: attempt
  number and previous verdict identical for all 341 answers; time gaps differ for all; earlier-submission count and
  acceptance rate differ for 3; within-problem AUC changes by -0.024 to +0.001, all values below 0.5.
- **Amendment 6: after the second external review (2026-12-23, 19:15).** (a) AI-answer history: the answer-time
  history of Check 6 becomes the primary analysis, since the next-submission record can carry information from after
  the answer; the next-submission version is kept as a sensitivity analysis (`review_history_time.csv`). The AI-answer
  rows of `review_contest_ai.csv` and `review_cascade.csv` use the answer-time predictions. (b) Cascade comparator: the
  random budget now sends the realized share of programs sent by the gate (weighted to the population on the CodeNet
  sample, recomputed in each bootstrap replicate); the realized share is reported (`budget_realized`). (c) Added
  outputs: `review_evaluable_problems.csv` (problems with both outcomes) and `review_ai_oracle_crosstab.csv`. Contest
  and cascade results, and the failure-type results over all 341 answers (`contest_stage3.csv`), were rerun with no
  other change; no model, LLM call or data was added.
