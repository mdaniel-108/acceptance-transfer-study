"""paired comparison with online Elo: how much do execution and process add beyond knowing
who submits?

  python code/elo_combo.py aoje     # AOJ-E, unseen participant / problem
  python code/elo_combo.py atce     # AtCoder-E (needs `combo.py embed_atc`)
  python code/elo_combo.py pck      # PCK 2026
  python code/elo_combo.py transfer # judges -> PCK, with an ability-only Elo feature

Online Elo as in `code/baselines.py` (K = 1 / (1 + 0.05 n), fixed). For AOJ-E and AtCoder-E the Elo pass runs over
the whole capped AOJ set or `atcoder` set in submission order, so each participant's ability includes all earlier
submissions (as the process features); a problem's difficulty is updated only from rows of training problems
(unseen problem) or training participants (unseen participant). Elo enters the models as two features (pre-update
ability and difficulty) and alone through a logistic fit on the training rows.
Models per outer fold (same folds as `code/combo.py`, one repeat): online Elo; execution + process (gradient
boosting); early fusion (one gradient boosting on structure, execution, process, code embedding and code + statement
embedding, as `combo.py`); each of the two with the Elo features added. One two-way bootstrap per dataset and setting
shared by all models (AOJ-E and AtCoder-E 300, PCK 2,000 replicates), so differences are paired.
Transfer: the pooled execution + structure + history model of `code/transfer_predictor.py`, with and without an
ability-only Elo feature (difficulty 0 everywhere, the same in training and on PCK), applied to PCK without PCK labels.
Output: results/elo_combo/ (aggregates only).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import aoj_full as A  # noqa: E402
import combo as CB  # noqa: E402

SEED = A.SEED
OUT = ROOT / "results" / "elo_combo"
NB = {"aoje": 300, "atce": 300, "pck": 2000}
K_A, K_B = 1.0, 0.05
DENSE = ["structure", "execution", "process", "code_emb", "code_emb+statement"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def elo_pass(users, probs, y, order, is_train):
    """Pre-update ability and difficulty for every row (one pass in submission order)."""
    ab, df, nu, npb = {}, {}, {}, {}
    a_out, d_out = np.zeros(len(y)), np.zeros(len(y))
    for i in order:
        u, p = users[i], probs[i]
        a, b = ab.get(u, 0.0), df.get(p, 0.0)
        a_out[i], d_out[i] = a, b
        e = y[i] - 1.0 / (1.0 + math.exp(-(a - b)))
        k = nu.get(u, 0)
        ab[u] = a + K_A / (1 + K_B * k) * e
        nu[u] = k + 1
        if is_train[i]:
            k = npb.get(p, 0)
            df[p] = b - K_A / (1 + K_B * k) * e
            npb[p] = k + 1
    return a_out, d_out


def history_table(which):
    """Full set used for the Elo pass, and the positions of the evaluated rows in it."""
    if which == "aoje":
        full = A.load_aoj().drop(columns="code")
        t = full["date"].astype(float).to_numpy()
    elif which == "atce":
        import cn_scale as C
        full = C.load("atcoder", with_code=False)
        t = full["date"].astype(float).to_numpy()
    else:
        full = A.load_pck().drop(columns="code")
        t = np.array([pd.to_datetime(s, utc=True).timestamp() for s in full["submitted_at"]])
    full["submission_id"] = full["submission_id"].astype(str)
    order = np.lexsort((full["submission_id"].to_numpy(), t)).tolist()
    return full, order


def run(which):
    OUT.mkdir(parents=True, exist_ok=True)
    d, V, _ = {"aoje": CB.aoje, "atce": CB.atce, "pck": CB.pck_views}[which]()
    d["submission_id"] = d["submission_id"].astype(str)
    full, order = history_table(which)
    pos = pd.Series(np.arange(len(full)), index=full["submission_id"]).loc[d["submission_id"]].to_numpy()
    fu, fp, fy = full["user"].tolist(), full["problem"].tolist(), full["y"].astype(int).tolist()
    y = d["y"].to_numpy()
    Xep = np.c_[V["execution"], V["process"]]
    Xef = np.hstack([np.asarray(V[v], dtype=np.float32) for v in DENSE])
    rows = []
    for setting in ("participant", "problem"):
        names = ["online Elo", "execution + process", "execution + process + Elo", "early fusion", "early fusion + Elo"]
        preds = {k: np.full(len(d), np.nan) for k in names}
        for tr, te in A.folds(d, setting, SEED):
            col = "user" if setting == "participant" else "problem"
            train_keys = set(d[col].to_numpy()[tr])
            is_train = full[col].isin(train_keys).tolist()
            a, b = elo_pass(fu, fp, fy, order, is_train)
            Z = np.c_[a[pos], b[pos]]
            cal = LogisticRegression().fit((Z[tr, 0] - Z[tr, 1])[:, None], y[tr])
            preds["online Elo"][te] = cal.predict_proba((Z[te, 0] - Z[te, 1])[:, None])[:, 1]
            for name, X in (("execution + process", Xep), ("early fusion", Xef)):
                preds[name][te] = A.GB(3, 300).fit(X[tr], y[tr]).predict(X[te])
                Xz = np.c_[X, Z]
                preds[f"{name} + Elo"][te] = A.GB(3, 300).fit(Xz[tr], y[tr]).predict(Xz[te])
            log(which, setting, "fold", {k: round(A.fast_auc(y[te], v[te]), 3) for k, v in preds.items()})
        diffs = [("early fusion + Elo", "early fusion"), ("execution + process + Elo", "execution + process"),
                 ("early fusion", "online Elo"), ("execution + process", "online Elo"),
                 ("early fusion + Elo", "online Elo")]
        rows += report(d, preds, f"{which}_{setting}", NB[which], diffs)
        pd.DataFrame(rows).to_csv(OUT / f"elo_combo_{which}.csv", index=False)
    log("done", which)


def report(d, preds, label, nb, diffs):
    y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
    bs = A.boot(pd.factorize(d["user"])[0], pd.factorize(d["problem"])[0], y, preds, lab, nb, SEED + 91)
    rows = []
    for k, p in preds.items():
        m = A.metric_set(y, p, lab)
        lo, hi = A.g.ci(bs[k]["roc_auc"])
        rows.append(dict(analysis=label, model=k, kind="level", n=len(y), roc_auc=round(m["roc_auc"], 4), lo=round(lo, 4),
                         hi=round(hi, 4), within_problem_auc=round(m["within_problem_auc"], 4),
                         cal_slope=round(m["cal_slope"], 4)))
    for a, b in diffs:
        dd = bs[a]["roc_auc"] - bs[b]["roc_auc"]
        lo, hi = A.g.ci(dd)
        rows.append(dict(analysis=label, model=f"{a} minus {b}", kind="difference", n=len(y),
                         roc_auc=round(A.fast_auc(y, preds[a]) - A.fast_auc(y, preds[b]), 4), lo=round(lo, 4),
                         hi=round(hi, 4), share_replicates_above_0=round(float((dd > 0).mean()), 4)))
    for r in rows:
        log(label, r["model"], r["roc_auc"], r["lo"], r["hi"])
    return rows


def transfer():
    import transfer_predictor as TP
    OUT.mkdir(parents=True, exist_ok=True)
    data = {k: TP.dataset(k) for k in ("aoj_e", "atcoder_e", "pck")}
    feats = {}
    for k, D in data.items():
        full, order = history_table({"aoj_e": "aoje", "atcoder_e": "atce", "pck": "pck"}[k])
        a, _ = elo_pass(full["user"].tolist(), full["problem"].tolist(), full["y"].astype(int).tolist(), order,
                        [False] * len(full))
        pos = pd.Series(np.arange(len(full)), index=full["submission_id"]).loc[D["d"]["submission_id"].astype(str)].to_numpy()
        feats[k] = a[pos][:, None]
    v = "execution + structure + history"
    Xs = np.vstack([TP.mat(data["aoj_e"], v), TP.mat(data["atcoder_e"], v)])
    Es = np.vstack([feats["aoj_e"], feats["atcoder_e"]])
    ys = np.r_[data["aoj_e"]["d"]["y"].to_numpy(), data["atcoder_e"]["d"]["y"].to_numpy()]
    Xt, Et = TP.mat(data["pck"], v), feats["pck"]
    preds = {"pooled: execution + structure + history": A.GB(3, 300).fit(Xs, ys).predict(Xt),
             "pooled: execution + structure + history + Elo ability": A.GB(3, 300).fit(np.c_[Xs, Es], ys).predict(np.c_[Xt, Et]),
             "pooled: Elo ability only": A.GB(3, 300).fit(Es, ys).predict(Et)}
    diffs = [("pooled: execution + structure + history + Elo ability", "pooled: execution + structure + history"),
             ("pooled: execution + structure + history", "pooled: Elo ability only")]
    rows = report(data["pck"]["d"], preds, "judges_to_pck", NB["pck"], diffs)
    pd.DataFrame(rows).to_csv(OUT / "elo_combo_transfer.csv", index=False)
    log("done transfer")


if __name__ == "__main__":
    transfer() if sys.argv[1] == "transfer" else run(sys.argv[1])
