"""T65 stage 1 for IEEE Transactions on Reliability: hidden-test failures among sample-passing programs.

  python code/t65_samplepass.py

Protocol: docs/tr_protocol.md (rules fixed 2026-12-22 before scoring). Judges only (AOJ-E, AtCoder-E).
Population: programs that pass every statement sample. Label: judge verdict (1 = accepted, 0 = hidden-test failure).
Settings: unseen problems within a judge (five stratified folds grouped by problem) and unseen platform (one judge to
the other). Models: gradient boosting (transferable-predictor settings) on execution, structure, history and their
combinations, trained on sample-passing programs; the transferable predictor trained on all submissions; hashed tokens;
online Elo with no target training rows. Two-way cluster bootstrap, 300 replicates per target, shared by all models.
Output: results/tr_samplepass/ (aggregates only).
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import aoj_full as A  # noqa: E402
import deploy_eval as D  # noqa: E402
import transfer_predictor as T  # noqa: E402

OUT = ROOT / "results" / "tr_samplepass"
SEED = A.SEED
NB = 300
QS = (0.10, 0.20, 0.30)
MAIN = "execution + structure + history"
ALL = "transferable predictor trained on all submissions"
SUB_VIEWS = ["execution", "structure", "history", "execution + structure", MAIN]
DIFFS = [(MAIN, "execution + structure"), (MAIN, "history"), (MAIN, "tokens"), (MAIN, "online Elo"), (MAIN, ALL),
         ("execution + structure", "structure")]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def gb(Xs, ys, Xt):
    return T.predict(T.learner("gradient boosting"), Xs, ys, Xt)


def point(y, p, lab):
    m = dict(roc_auc=A.fast_auc(y, p), within_problem_auc=A.within_auc(y, p, lab))
    for q in QS:
        r, pr = D.triage(y, 1 - p, np.ones(len(y)), q)  # recall and precision of rejections, risk = 1 - p
        m[f"failure_recall@{int(q * 100)}"], m[f"failure_precision@{int(q * 100)}"] = r, pr
    m.update({k: v for k, v in D.calib(y, p).items()})
    return m


def report(Dt, idx, preds, label):
    d = Dt["d"].iloc[idx]
    y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
    ui, pi = pd.factorize(d["user"])[0], pd.factorize(d["problem"])[0]
    rows = []
    for k, p in preds.items():
        rows.append(dict(setting=label, model=k, kind="level", n=len(y), failures=int((y == 0).sum()),
                         **{m: round(float(v), 4) for m, v in point(y, p, lab).items()}))
    rng = np.random.default_rng(SEED + 131)
    nu, npb = ui.max() + 1, pi.max() + 1
    reps = {k: collections.defaultdict(list) for k in preds}
    for b in range(NB):
        w = A.g.twoway_weights(ui, pi, nu, npb, rng)
        for k, p in preds.items():
            reps[k]["roc_auc"].append(A.fast_auc(y, p, w))
            reps[k]["within_problem_auc"].append(A.within_auc(y, p, lab, w))
            reps[k]["failure_recall@20"].append(D.triage(y, 1 - p, w, 0.20)[0])
        if (b + 1) % 50 == 0:
            log(label, "replicate", b + 1)
    reps = {k: {m: np.array(v) for m, v in mm.items()} for k, mm in reps.items()}
    for r in rows:
        for m in ("roc_auc", "within_problem_auc", "failure_recall@20"):
            lo, hi = A.g.ci(reps[r["model"]][m])
            r[f"{m}_lo"], r[f"{m}_hi"] = round(lo, 4), round(hi, 4)
    for a, b_ in DIFFS:
        if a not in preds or b_ not in preds:
            continue
        r = dict(setting=label, model=f"{a} minus {b_}", kind="difference", n=len(y), failures=int((y == 0).sum()))
        for m in ("roc_auc", "within_problem_auc", "failure_recall@20"):
            dd = reps[a][m] - reps[b_][m]
            lo, hi = A.g.ci(dd)
            r[m] = round(float(next(x for x in rows if x["model"] == a)[m] - next(x for x in rows if x["model"] == b_)[m]), 4)
            r[f"{m}_lo"], r[f"{m}_hi"] = round(lo, 4), round(hi, 4)
        rows.append(r)
    for r in rows:
        log(label, r["model"], r["roc_auc"], r["within_problem_auc"], r.get("within_problem_auc_lo"),
            r.get("within_problem_auc_hi"))
    return rows


def passers(Dt):
    return np.flatnonzero(Dt["d"]["all_pass"].to_numpy() == 1)


def within_judge(Dt, name, tok_p):
    from sklearn.model_selection import StratifiedGroupKFold
    idx = passers(Dt)
    d = Dt["d"].iloc[idx]
    y, grp = d["y"].to_numpy(), d["problem"].to_numpy()
    y_all = Dt["d"]["y"].to_numpy()
    prob_all = Dt["d"]["problem"].to_numpy()
    elo = T.zero_shot_elo(Dt)[idx]
    preds = {k: np.full(len(idx), np.nan) for k in SUB_VIEWS + [ALL, "tokens"]}
    for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y, grp)):
        for v in SUB_VIEWS:
            X = T.mat(Dt, v)[idx]
            preds[v][te] = gb(X[tr], y[tr], X[te])
        test_probs = set(grp[te])
        tr_all = np.flatnonzero(~np.isin(prob_all, list(test_probs)))  # all submissions of the training problems
        Xa = T.mat(Dt, MAIN)
        preds[ALL][te] = gb(Xa[tr_all], y_all[tr_all], Xa[idx[te]])
        tok = Dt["tok"][idx]
        preds["tokens"][te] = A.TokenSGD(**tok_p).fit(tok[tr], y[tr]).predict(tok[te])
        log(name, "fold", f + 1, "done")
    preds["online Elo"] = elo
    return report(Dt, idx, preds, f"{name}: unseen problems")


def cross_judge(S, Tt, label, tok_p):
    si, ti = passers(S), passers(Tt)
    ys, ys_all = S["d"]["y"].to_numpy()[si], S["d"]["y"].to_numpy()
    preds = {v: gb(T.mat(S, v)[si], ys, T.mat(Tt, v)[ti]) for v in SUB_VIEWS}
    preds[ALL] = gb(T.mat(S, MAIN), ys_all, T.mat(Tt, MAIN)[ti])
    preds["tokens"] = A.TokenSGD(**tok_p).fit(S["tok"][si], ys).predict(Tt["tok"][ti])
    preds["online Elo"] = T.zero_shot_elo(Tt)[ti]
    return report(Tt, ti, preds, label)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {k: T.dataset(k) for k in ("aoj_e", "atcoder_e")}
    tok_p = A.modal(A.OUT / "rq1_params.json", "problem|token_sgd")
    info = {}
    for k, Dt in data.items():
        d = Dt["d"].iloc[passers(Dt)]
        info[k] = dict(sample_passing=len(d), accepted=int(d["y"].sum()), hidden_test_failures=int((d["y"] == 0).sum()),
                       problems=int(d["problem"].nunique()),
                       failure_verdicts=(d.loc[d["y"] == 0, "status" if "status" in d else "verdict"]
                                         .value_counts().to_dict() if ("status" in d or "verdict" in d) else {}))
    (OUT / "samplepass_info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    log("info", info)
    rows = []
    for k, Dt in data.items():
        rows += within_judge(Dt, k, tok_p)
        pd.DataFrame(rows).to_csv(OUT / "samplepass.csv", index=False)
    rows += cross_judge(data["aoj_e"], data["atcoder_e"], "aoj_e to atcoder_e", tok_p)
    pd.DataFrame(rows).to_csv(OUT / "samplepass.csv", index=False)
    rows += cross_judge(data["atcoder_e"], data["aoj_e"], "atcoder_e to aoj_e", tok_p)
    pd.DataFrame(rows).to_csv(OUT / "samplepass.csv", index=False)
    log("done")


if __name__ == "__main__":
    main()
