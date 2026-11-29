# Feature tables

Code-free tables, one row per judge submission. Written by `code/export_features.py`. Values are rounded to six
significant digits.

| File | Rows | Source |
|---|---|---|
| `aoj_executed_features.csv.gz` | 151,542 | Executed Aizu Online Judge submissions (1,345 problems with statement sample input and output, up to 100 submissions per problem), Project CodeNet |
| `atcoder_executed_features.csv.gz` | 138,700 | Executed AtCoder submissions (1,387 problems, up to 100 per problem), Project CodeNet |
| `pck2026_features.csv` | 1,047 | All judge submissions of the PCK 2026 contest, pseudonymised |

## Columns

| Column | Meaning |
|---|---|
| `submission_id`, `problem_id`, `user_id` | Project CodeNet identifiers (judge tables only; public in CodeNet) |
| `row_id`, `participant`, `problem` | Contest table only: random row ID, new participant ID (P01-P21), problem number (1-13) |
| `language` | C, C++ or Java |
| `accepted` | 1 if the judge accepted the submission |
| `exec_*` (7) | Running the program on the statement's sample inputs: compile success, share of sample cases passed, all passed, crash, timeout, longest run time (s), output-length ratio |
| `struct_*` (22) | Structural code features: log characters and lines, counts of `for`, `while`, `if`, `else`, `switch`, `return`, `break`/`continue`, maximum brace depth, functions, index brackets, use of sorting, maps or sets, queues or stacks, vectors or lists, `long`, `double`, fast input-output, comment share, language indicators |
| `hist_*` (11) | From the participant's earlier submissions only: attempt number on the problem, log seconds since the previous attempt on the problem and since the previous submission anywhere (-1 if none), log number of earlier submissions, earlier accepted share (-1 if none), previous verdict on the problem (none, WA, TLE, RE, CE, other) |
| `ai_*` (3) | Contest only: AI requests in the 15 minutes before the submission (any thread, same problem), highest similarity of the submitted code to earlier AI code (0-1) |
| `setting_stage_*` (8) | Contest only, records before the submission: log accepted AI requests on the problem and on all problems, highest unlocked stage on the problem (0 = none), selected stage of the last request, share of requests with a lower stage than unlocked, provider of the last request (one-hot) |
| `setting_pdf_*` (2) | Contest only: log PDF translations by the participant, all earlier and in the last 15 minutes |
| `setting_route_*` (6) | Contest only: log edit proposals on the problem shown, applied and rejected, applied in the last 15 minutes; route of the submitted code (applied proposal or copied chat code) |
| `setting_thread_*` (2) | Contest only: submitted AI code taken from the thread of another problem; log number of the participant's earlier such submissions |

The contest table has no submission IDs or times, and its rows are shuffled.
