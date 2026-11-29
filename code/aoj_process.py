"""process and history features under the same grouped hold-outs , and a temporal split.

  python code/aoj_process.py process    # AOJ and PCK: process/history features vs code features
  python code/aoj_process.py temporal   # AOJ: train on 2009-2017, test on 2019-2020

Process features, available in both datasets at submission time (computed from earlier submissions only):
  attempt number on the problem; log seconds since the previous attempt on the problem (first attempt: -1);
  previous verdict on the problem (none, WA, TLE, RE, CE, other; one-hot); the user's number of earlier
  submissions and earlier accepted share across other problems in the data (history), and log seconds since the
  user's previous submission anywhere.
PCK-only AI-log features (from the audit linkage table of the IEEE Access paper, cited): AI requests in the 15 minutes
before the submission (any thread and same-problem thread), and best similarity to earlier AI code (0-1).
Models: histogram gradient boosting (grid of the contest models). Settings: unseen participant, unseen problem (and crossed on AOJ);
3 repeats with inner grid search on PCK, 1 repeat with the modal RQ1 parameters (depth 3, 300 iterations) on AOJ; two-way cluster bootstrap (AOJ 500, PCK 2,000 replicates).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import aoj_full as A  # noqa: E402

OUT, WORK, SEED = A.OUT, A.WORK, A.SEED
VERD = ["none", "WA", "TLE", "RE", "CE", "other"]
AOJ_GB = dict(max_depth=3, max_iter=300)   # modal RQ1 choice for the structural model; no inner search on AOJ


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def verdict_class(s):
    s = str(s)
    if s in ("Wrong Answer", "WA", "WA: Presentation Error", "PE"):
        return "WA"
    if s in ("Time Limit Exceeded", "TLE"):
        return "TLE"
    if s in ("Runtime Error", "RE"):
        return "RE"
    if s in ("Compile Error", "CE"):
        return "CE"
    return "other"


def process_features(d, t_col, verdict_col, accepted):
    """d sorted arbitrarily; returns DataFrame of process features aligned with d.index."""
    x = d[["user", "problem", t_col, verdict_col]].copy()
    x["t"] = x[t_col].astype(float)
    x["acc"] = accepted.astype(int)
    x = x.sort_values(["user", "t"], kind="stable")
    # per (user, problem)
    gp = x.groupby(["user", "problem"], sort=False)
    x["attempt"] = gp.cumcount() + 1
    x["dt_prob"] = gp["t"].diff()
    x["prev_verdict"] = gp[verdict_col].shift(1).map(lambda v: "none" if pd.isna(v) else verdict_class(v))
    # per user across problems (history excludes the current problem's own earlier attempts? no: all earlier rows)
    gu = x.groupby("user", sort=False)
    x["user_prev_n"] = gu.cumcount()
    x["user_prev_acc"] = (gu["acc"].cumsum() - x["acc"]) / x["user_prev_n"].clip(lower=1)
    x.loc[x["user_prev_n"] == 0, "user_prev_acc"] = -1
    x["dt_user"] = gu["t"].diff()
    f = pd.DataFrame(index=x.index)
    f["attempt"] = x["attempt"]
    f["log_dt_prob"] = np.where(x["dt_prob"].isna(), -1, np.log1p(x["dt_prob"].clip(lower=0)))
    f["log_dt_user"] = np.where(x["dt_user"].isna(), -1, np.log1p(x["dt_user"].clip(lower=0)))
    f["log_user_prev_n"] = np.log1p(x["user_prev_n"])
    f["user_prev_acc"] = x["user_prev_acc"]
    for v in VERD:
        f[f"prev_{v}"] = (x["prev_verdict"] == v).astype(int)
    return f.loc[d.index]


def run_gb(d, X, setting, repeats, fixed=None):
    y = d["y"].to_numpy()
    P = np.full((repeats, len(d)), np.nan)
    for r in range(repeats):
        for tr, te in A.folds(d, setting, SEED + 1000 * r):
            ig = A.inner_groups(d, setting)
            params = fixed or A.choose(A.GB, A.GB_GRID, X[tr], y[tr], None if ig is None else ig[tr], SEED + 7)
            P[r, te] = A.GB(**params).fit(X[tr], y[tr]).predict(X[te])
    return np.nanmean(P, axis=0)


def summarize(d, preds, label, nb):
    y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
    keep = np.isfinite(next(iter(preds.values())))
    ui, pi = pd.factorize(d["user"])[0], pd.factorize(d["problem"])[0]
    bs = A.boot(ui[keep], pi[keep], y[keep], {k: v[keep] for k, v in preds.items()}, lab[keep], nb, SEED + 31)
    rows = []
    for k, p in preds.items():
        m = A.metric_set(y[keep], p[keep], lab[keep])
        row = dict(analysis=label, features=k, n=int(keep.sum()))
        for mm in ("roc_auc", "within_problem_auc", "cal_slope"):
            lo, hi = A.g.ci(bs[k][mm])
            row.update({mm: round(m[mm], 4), f"{mm}_lo": round(lo, 4), f"{mm}_hi": round(hi, 4)})
        rows.append(row)
        log(label, k, row["roc_auc"])
    # paired difference: best combination minus code-only
    return rows


def process():
    rows = []
    # ---------------- AOJ
    d = A.load_aoj()
    pf = process_features(d, "date", "status", d["y"])
    Xst = A.cache("aoj_struct", lambda: A.struct_matrix(d["code"], d["language"]))
    pr = np.load(WORK / "rq1_preds.npz")
    sets = {"structure": Xst, "process": pf.to_numpy(float), "process+structure": np.c_[pf.to_numpy(float), Xst]}
    for setting in ("participant", "problem", "crossed"):
        preds = {k: run_gb(d, X, setting, 1, AOJ_GB) for k, X in sets.items()}
        preds["tokens (RQ1)"] = np.nanmean(pr[f"{setting}|token_sgd"], axis=0)
        tok = np.clip(preds["tokens (RQ1)"], 1e-4, 1 - 1e-4)
        tl = np.log(tok / (1 - tok))
        # stacking: out-of-fold token score + process + structure (token score is itself out of fold)
        preds["process+structure+token score"] = run_gb(d, np.c_[pf.to_numpy(float), Xst, tl], setting, 1, AOJ_GB)
        rows += summarize(d, preds, f"aoj_{setting}", 500)
    # ---------------- PCK
    pck = A.load_pck()
    pck["t"] = [pd.to_datetime(s, utc=True).timestamp() for s in pck["submitted_at"]]  # epoch seconds (datetime unit is microseconds)
    pf2 = process_features(pck, "t", "verdict", pck["y"])
    link = pd.read_csv(A.LINK, encoding="utf-8-sig", dtype=str)
    link = link.set_index("submission_id").loc[pck["submission_id"].astype(str)]
    ai = pd.DataFrame({"ai_calls_15": link["chat_calls_prior_15min"].astype(float).to_numpy(),
                       "ai_calls_15_same": link["chat_calls_prior_15min_same_problem"].astype(float).to_numpy(),
                       "best_ai_similarity": link["best_ai_similarity"].astype(float).fillna(0).to_numpy()})
    st = A.struct_matrix(pck["code"], pck["language"])
    tokX = A.token_matrix(pck["code"])
    yp = pck["y"].to_numpy()
    sets = {"structure": st, "process": pf2.to_numpy(float), "process+structure": np.c_[pf2.to_numpy(float), st],
            "ai_log": ai.to_numpy(float), "process+ai_log": np.c_[pf2.to_numpy(float), ai.to_numpy(float)],
            "process+ai_log+structure": np.c_[pf2.to_numpy(float), ai.to_numpy(float), st]}
    for setting in ("participant", "problem"):
        preds = {k: run_gb(pck, X, setting, 3) for k, X in sets.items()}
        P = np.zeros((3, len(pck)))
        for r in range(3):
            for tr, te in A.folds(pck, setting, SEED + 1000 * r):
                ig = A.inner_groups(pck, setting)[tr]
                params = A.choose(A.TokenSGD, [dict(alpha=a) for a in A.SGD_ALPHAS], tokX[tr], yp[tr], ig, SEED + 7)
                P[r, te] = A.TokenSGD(**params).fit(tokX[tr], yp[tr]).predict(tokX[te])
        preds["tokens"] = P.mean(0)
        rows += summarize(pck, preds, f"pck_{setting}", 2000)
    pd.DataFrame(rows).to_csv(OUT / "process_features.csv", index=False)
    log("process done")


def temporal():
    d = A.load_aoj()
    Xtok = A.cache("aoj_tok", lambda: A.token_matrix(d["code"]))
    Xst = A.cache("aoj_struct", lambda: A.struct_matrix(d["code"], d["language"]))
    year = pd.to_datetime(d["date"].astype(int), unit="s").dt.year.to_numpy()
    y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
    tok_p = A.modal(OUT / "rq1_params.json", "random|token_sgd")
    gb_p = A.modal(OUT / "rq1_params.json", "random|struct_gb")
    tr_all, te_all = np.where(year <= 2017)[0], np.where(year >= 2019)[0]
    rng = np.random.default_rng(SEED)
    probs = np.array(sorted(d["problem"].unique()))
    half = set(rng.choice(probs, len(probs) // 2, replace=False))
    inA = np.array([p in half for p in lab])
    test_users = set(d["user"].to_numpy()[te_all])
    old_users = set(d["user"].to_numpy()[tr_all])
    splits = {
        "time (problems shared)": (tr_all, te_all),
        "time + unseen problem": (tr_all[inA[tr_all]], te_all[~inA[te_all]]),
        "time, new users only": (tr_all, te_all[~np.isin(d["user"].to_numpy()[te_all], list(old_users))]),
    }
    rows = []
    for name, (tr, te) in splits.items():
        for model, X, cls, pp in [("token_sgd", Xtok, A.TokenSGD, tok_p), ("struct_gb", Xst, A.GB, gb_p)]:
            p = cls(**pp).fit(X[tr], y[tr]).predict(X[te])
            rows.append(dict(split=name, model=model, train_n=len(tr), test_n=len(te),
                             roc_auc=round(A.fast_auc(y[te], p), 4),
                             within_problem_auc=round(A.within_auc(y[te], p, lab[te]), 4)))
            log(rows[-1])
    info = dict(train_years="2009-2017", test_years="2019-2020", test_users_new=int(len(test_users - old_users)),
                test_users=len(test_users))
    pd.DataFrame(rows).to_csv(OUT / "temporal_split.csv", index=False)
    (OUT / "temporal_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log("temporal done")


if __name__ == "__main__":
    {"process": process, "temporal": temporal}[sys.argv[1]]()
