"""Feasibility: can Project CodeNet (AOJ part) carry the generalization study at scale?

Three steps, each writing only aggregate counts to results/aoj_feasibility/ (in Git);
code and per-submission tables stay in config.WORK (not released).

  python code/aoj_feasibility.py select    # metadata only
  python code/aoj_feasibility.py extract   # one pass over the CodeNet tar
  python code/aoj_feasibility.py pilot     # the token and structural models on an AOJ sample and AOJ -> PCK

Selection (fixed before any model is run):
- CodeNet problems with dataset == AIZU, minus the AIZU problems used in an earlier project (config.EXCLUDED_PROBLEMS).
- Languages C, C++ and Java (the languages used in PCK 2026).
- All statuses kept, as in the contest study; outcome = status == "Accepted".
- Eligible problem: >= 100 submissions, >= 30 distinct users, accepted share in [0.05, 0.95].
- Extraction keeps at most CAP submissions per eligible problem, sampled at random (seed below).
CodeNet AOJ submissions date from 2009-2020, before AI coding assistants were in general use.
"""
from __future__ import annotations

import collections
import csv
import json
import random
import sqlite3
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "aoj_feasibility"
CN = Path(config.CODENET)
TAR = Path(config.CODENET_TAR)
EXCLUDED_PROBLEMS = Path(config.EXCLUDED_PROBLEMS)
WORK = Path(config.WORK)
DB = WORK / "aoj_code.sqlite"
LANGS = {"C", "C++", "Java"}
MIN_SUBS, MIN_USERS, AC_LO, AC_HI = 100, 30, 0.05, 0.95
CAP = 300
SEED = 20261128


def select():
    plist = {r["id"]: r for r in csv.DictReader(open(CN / "metadata" / "problem_list.csv", encoding="utf-8"))}
    excluded = {r["problem_id"] for r in csv.DictReader(open(EXCLUDED_PROBLEMS, encoding="utf-8"))}
    rng = random.Random(SEED)
    stats = collections.Counter()
    eligible, rows = [], []
    years = collections.Counter()
    for pid, meta in sorted(plist.items()):
        if meta["dataset"] != "AIZU":
            continue
        stats["aizu_problems"] += 1
        if pid in excluded:
            stats["excluded_earlier"] += 1
            continue
        f = CN / "metadata" / f"{pid}.csv"
        if not f.exists():
            stats["no_metadata"] += 1
            continue
        subs = [r for r in csv.DictReader(open(f, encoding="utf-8")) if r["language"] in LANGS]
        if not subs:
            continue
        users = {r["user_id"] for r in subs}
        ac = sum(r["status"] == "Accepted" for r in subs) / len(subs)
        if len(subs) < MIN_SUBS or len(users) < MIN_USERS or not (AC_LO <= ac <= AC_HI):
            stats["ineligible"] += 1
            continue
        eligible.append(pid)
        take = subs if len(subs) <= CAP else rng.sample(subs, CAP)
        for r in take:
            rows.append(dict(submission_id=r["submission_id"], problem_id=pid, user_id=r["user_id"],
                             date=r["date"], language=r["language"], ext=r["filename_ext"],
                             status=r["status"]))
            years[time.gmtime(int(r["date"])).tm_year] += 1
    WORK.mkdir(parents=True, exist_ok=True)
    with open(WORK / "selected.csv", "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    st = collections.Counter(r["status"] for r in rows)
    lg = collections.Counter(r["language"] for r in rows)
    users = collections.Counter(r["user_id"] for r in rows)
    probs_per_user = collections.Counter()
    for (u, p) in {(r["user_id"], r["problem_id"]) for r in rows}:
        probs_per_user[u] += 1
    info = dict(
        rule=dict(languages=sorted(LANGS), min_submissions=MIN_SUBS, min_users=MIN_USERS,
                  accepted_share=[AC_LO, AC_HI], cap_per_problem=CAP, seed=SEED,
                  earlier_problems_excluded=True),
        aizu_problems=stats["aizu_problems"], excluded_earlier=stats["excluded_earlier"],
        no_metadata=stats["no_metadata"], ineligible=stats["ineligible"],
        eligible_problems=len(eligible), selected_submissions=len(rows),
        selected_users=len(users), accepted_share=round(st["Accepted"] / len(rows), 4),
        status=st.most_common(), language=lg.most_common(),
        users_with_ge5_problems=sum(1 for v in probs_per_user.values() if v >= 5),
        years=sorted(years.items()),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


def extract():
    rows = {f"Project_CodeNet/data/{r['problem_id']}/{r['language']}/{r['submission_id']}.{r['ext']}": r
            for r in csv.DictReader(open(WORK / "selected.csv", encoding="utf-8"))}
    con = sqlite3.connect(DB)
    con.execute("CREATE TABLE IF NOT EXISTS code (submission_id TEXT PRIMARY KEY, code TEXT)")
    got, t0 = 0, time.time()
    with tarfile.open(TAR, "r|gz") as t:
        for m in t:
            r = rows.get(m.name)
            if r and m.isfile():
                src = t.extractfile(m).read().decode("utf-8", errors="replace")
                con.execute("INSERT OR REPLACE INTO code VALUES (?, ?)", (r["submission_id"], src))
                got += 1
                if got % 20000 == 0:
                    con.commit()
                    print(f"{got} files, {time.time() - t0:.0f}s", flush=True)
    con.commit()
    con.close()
    info = dict(wanted=len(rows), extracted=got, seconds=round(time.time() - t0))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "extraction.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))


# ---------------------------------------------------------------- pilot
PILOT_PROBLEMS = 300
PILOT_PER_PROBLEM = 100
BOOT = 500


def load_aoj(problems=None, per_problem=None, seed=SEED):
    import pandas as pd
    d = pd.read_csv(WORK / "selected.csv", dtype=str)
    con = sqlite3.connect(DB)
    code = dict(con.execute("SELECT submission_id, code FROM code"))
    con.close()
    d = d[d["submission_id"].isin(code)].copy()
    rng = np.random.default_rng(seed)
    if problems:
        keep = rng.choice(sorted(d["problem_id"].unique()), problems, replace=False)
        d = d[d["problem_id"].isin(keep)]
    if per_problem:
        d = d.sample(frac=1.0, random_state=seed)
        d = d[d.groupby("problem_id").cumcount() < per_problem]
    d["code"] = d["submission_id"].map(code)
    d["y"] = (d["status"] == "Accepted").astype(int)
    d["user"], d["problem"] = d["user_id"], d["problem_id"]
    return d.reset_index(drop=True)


def pilot():
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, str(ROOT / "code"))
    import generalization_study as g

    d = load_aoj(PILOT_PROBLEMS, PILOT_PER_PROBLEM)
    d["struct"] = [np.array(g.struct_features(c, l), float) for c, l in zip(d["code"], d["language"])]
    pck = g.load(g.DATA)
    pck["struct"] = [np.array(g.struct_features(c, l), float) for c, l in zip(pck["code"], pck["language"])]
    rng = np.random.default_rng(SEED)

    def boot_auc(y, p, groups):
        u = np.unique(groups)
        idx = {k: np.where(groups == k)[0] for k in u}
        vals = []
        for _ in range(BOOT):
            s = np.concatenate([idx[k] for k in rng.choice(u, len(u))])
            if 0 < y[s].sum() < len(s):
                vals.append(roc_auc_score(y[s], p[s]))
        return [round(float(np.percentile(vals, q)), 3) for q in (2.5, 97.5)]

    def within_problem(y, p, prob):
        num = den = 0.0
        for k in np.unique(prob):
            m = prob == k
            if 0 < y[m].sum() < m.sum():
                num += roc_auc_score(y[m], p[m]) * m.sum()
                den += m.sum()
        return round(num / den, 3) if den else None

    res = []
    y = d["y"].to_numpy()
    for setting, groups in [("random", None), ("participant", d["user"].to_numpy()),
                            ("problem", d["problem"].to_numpy())]:
        for model in ["problem_rate", "participant_rate", "token_lr", "struct_gb"]:
            t0 = time.time()
            p, _, chosen, _ = g.run_cv(d, groups, SEED, model)
            auc = roc_auc_score(y, p)
            res.append(dict(setting=setting, model=model, roc_auc=round(auc, 3),
                            ci_problem_boot=boot_auc(y, p, d["problem"].to_numpy()),
                            within_problem_auc=within_problem(y, p, d["problem"].to_numpy()),
                            params=sorted(set(chosen)), seconds=round(time.time() - t0)))
            print(res[-1], flush=True)

    # transfer: train on all selected AOJ data (problem sample), test on all 1,047 PCK submissions
    big = load_aoj(None, 100)
    big["struct"] = [np.array(g.struct_features(c, l), float) for c, l in zip(big["code"], big["language"])]
    yp = pck["y"].to_numpy()
    for model, params in [("token_lr", dict(C=1.0)), ("struct_gb", dict(max_depth=3, max_iter=300))]:
        m = g.make(model, params).fit(big)
        p = m.predict(pck)
        res.append(dict(setting="aoj_to_pck", model=model, train_n=len(big),
                        train_problems=int(big["problem"].nunique()), test_n=len(pck),
                        roc_auc=round(roc_auc_score(yp, p), 3),
                        ci_problem_boot=boot_auc(yp, p, pck["problem"].to_numpy()),
                        within_problem_auc=within_problem(yp, p, pck["problem"].to_numpy()),
                        mean_pred=round(float(p.mean()), 3), pck_ac_rate=round(float(yp.mean()), 3)))
        print(res[-1], flush=True)

    info = dict(pilot_problems=PILOT_PROBLEMS, per_problem=PILOT_PER_PROBLEM, n=len(d),
                users=int(d["user"].nunique()), accepted_share=round(float(y.mean()), 3),
                cv="Protocol: 5 outer folds, 3 inner folds, same grids; one repeat; "
                   "problem-cluster bootstrap 500 reps (pilot only)",
                results=res)
    (OUT / "pilot.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    {"select": select, "extract": extract, "pilot": pilot}[sys.argv[1]]()
