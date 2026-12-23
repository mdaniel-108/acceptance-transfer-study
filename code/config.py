"""Locations of the inputs and work files. None of the private inputs is in this repository; set the environment
variables to run the pipeline on a machine that holds the data (see README, "What is not included").

Project CodeNet is public (https://github.com/IBM/Project_CodeNet); the contest records are private."""
import os

_ROOT = os.environ.get("ACCEPT_DATA_ROOT", "/data/acceptance")

# Project CodeNet (public): the extracted metadata folder and the full archive
CODENET = os.environ.get("ACCEPT_CODENET", os.path.join(_ROOT, "codenet", "Project_CodeNet"))
CODENET_TAR = os.environ.get("ACCEPT_CODENET_TAR", os.path.join(_ROOT, "codenet", "Project_CodeNet.tar.gz"))
# list of CodeNet problems excluded because an earlier project used them (CSV with a problem_id column)
EXCLUDED_PROBLEMS = os.environ.get("ACCEPT_EXCLUDED_PROBLEMS", os.path.join(_ROOT, "codenet", "excluded_problems.csv"))

# work files: extracted code, feature caches, predictions, sandbox inputs and outputs (not released)
WORK = os.environ.get("ACCEPT_WORK", os.path.join(_ROOT, "work"))
WORK_CN = os.environ.get("ACCEPT_WORK_CN", os.path.join(WORK, "cn"))
# the same folders as seen from inside WSL, where the sandbox runs
WORK_WSL = os.environ.get("ACCEPT_WORK_WSL", WORK)
WORK_CN_WSL = os.environ.get("ACCEPT_WORK_CN_WSL", WORK_CN)

# PCK 2026 contest (private): judge submissions with code, audit linkage table, platform records, problem
# statements and their sample cases (contest copyright)
PCK_DATA = os.environ.get("ACCEPT_PCK_DATA", os.path.join(_ROOT, "pck2026", "judge"))
PCK_LINKAGE = os.environ.get("ACCEPT_PCK_LINKAGE", os.path.join(_ROOT, "pck2026", "audit", "submission_linkage.csv"))
PCK_RECORDS = os.environ.get("ACCEPT_PCK_RECORDS", os.path.join(_ROOT, "pck2026", "platform_records.zip"))
PCK_STATEMENTS = os.environ.get("ACCEPT_PCK_STATEMENTS", os.path.join(_ROOT, "pck2026", "statements"))
PCK_SAMPLE_TESTS = os.environ.get("ACCEPT_PCK_SAMPLE_TESTS", os.path.join(_ROOT, "pck2026", "sample_tests.json"))

# PCK 2025 session (private): the package with codes.csv (submissions with code and verdicts)
PCK25_PACKAGE = os.environ.get("ACCEPT_PCK25_PACKAGE", os.path.join(_ROOT, "pck2025", "package.zip"))

# frozen code model (Hugging Face cache, offline)
HF_HOME = os.environ.get("ACCEPT_HF_HOME", os.path.join(_ROOT, "hf"))
QWEN_DIR = os.environ.get("ACCEPT_QWEN_DIR", os.path.join(HF_HOME, "hub", "models--Qwen--Qwen2.5-Coder-0.5B", "snapshots", "main"))

# Software-failure-prediction study after preliminary tests (IEEE Transactions on Reliability manuscript; scripts
# code/t65_*.py): work folder with sandbox runs, the LLM reviewer requests and answers, fine-tuned predictions and
# contest items (not released), and the same folder as seen from inside WSL
TR_WORK = os.environ.get("ACCEPT_TR_WORK", os.path.join(_ROOT, "tr"))
TR_WORK_WSL = os.environ.get("ACCEPT_TR_WORK_WSL", TR_WORK)
# hidden AOJ test data of the contest problems (problem list) and the PCK 2026 AI-answer records with the oracle
# labels (private)
AOJ_TESTS = os.environ.get("ACCEPT_AOJ_TESTS", os.path.join(_ROOT, "aoj_tests"))
STUDY2 = os.environ.get("ACCEPT_STUDY2", os.path.join(_ROOT, "pck2026", "ai_answers"))
PCK_T61 = os.environ.get("ACCEPT_PCK_T61", os.path.join(_ROOT, "pck2026", "dataset"))
