"""person-and-problem baselines: online Elo and participant + problem rates in one model.

  python code/baselines.py        # AOJ uncapped, AtCoder (random / participant / problem / crossed), PCK 2026 (no crossed)

Baselines (no code is read):
  participant + problem rate   logistic regression on the logits of the training participant rate and the training
                               problem rate, each shrunk to the training accepted share with 10 pseudo-submissions; an
                               unseen participant or problem gets the training share (as the single-rate baselines).
  online Elo                   ability per participant and difficulty per problem, P(accept) = sigmoid(ability -
                               difficulty), updated in submission order with K = 1 / (1 + 0.05 n) (n = earlier updates of
                               that participant or problem). Fixed values, not tuned. The participant's ability is updated
                               after each of the participant's own submissions (training or test; available at submission
                               time, as the process features); a problem's difficulty only from training rows, so a held-out
                               problem keeps the average difficulty 0. A one-dimensional logistic fit on the training rows
                               maps the Elo score to a probability (ranking unchanged).
Token-model predictions for AOJ and AtCoder are the saved RQ1 predictions of `code/cn_scale.py` (one repeat, same folds);
for PCK the token model is refitted on the same folds (inner choice, as RQ1). One two-way cluster bootstrap per dataset
and setting is shared by all models, so differences are paired.
Output: results/codenet_scale/baselines.csv (aggregates only).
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
import cn_scale as C  # noqa: E402

SEED = A.SEED
OUT = C.OUT
NB = {"aoj_all": 300, "atcoder": 500, "pck": 2000}
M_PSEUDO, K_A, K_B = 10.0, 1.0, 0.05


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def lg(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def joint_rates(d, tr, te):
    y = d["y"].to_numpy()
    mu = y[tr].mean()
    feats = []
    for col in ("user", "problem"):
        g = pd.DataFrame({"k": d[col].to_numpy()[tr], "y": y[tr]}).groupby("k")["y"].agg(["sum", "count"])
        rate = (g["sum"] + M_PSEUDO * mu) / (g["count"] + M_PSEUDO)
        feats.append(lambda idx, rate=rate, col=col: lg(d[col].iloc[idx].map(rate).fillna(mu).to_numpy(float)))
    Xtr = np.c_[feats[0](tr), feats[1](tr)]
    Xte = np.c_[feats[0](te), feats[1](te)]
    return LogisticRegression().fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]


def elo_scores(order, users, probs, y, is_train):
    """One pass in submission order; returns the pre-update Elo score for every row."""
    ab, df, nu, npb = {}, {}, {}, {}
    s = np.zeros(len(y))
    for i in order:
        u, p, yy = users[i], probs[i], y[i]
        z = ab.get(u, 0.0) - df.get(p, 0.0)
        s[i] = z
        e = yy - 1.0 / (1.0 + math.exp(-z))
        k = nu.get(u, 0)
        ab[u] = ab.get(u, 0.0) + K_A / (1 + K_B * k) * e
        nu[u] = k + 1
        if is_train[i]:
            k = npb.get(p, 0)
            df[p] = df.get(p, 0.0) - K_A / (1 + K_B * k) * e
            npb[p] = k + 1
    return s


def elo(d, t, tr, te):
    y = d["y"].to_numpy()
    order = np.lexsort((d["submission_id"].to_numpy(), t)).tolist()
    is_train = np.zeros(len(d), bool)
    is_train[tr] = True
    s = elo_scores(order, d["user"].tolist(), d["problem"].tolist(), y.tolist(), is_train.tolist())
    cal = LogisticRegression().fit(s[tr][:, None], y[tr])
    return cal.predict_proba(s[te][:, None])[:, 1]


def run(name):
    if name == "pck":
        d = A.load_pck().reset_index(drop=True)
        t = np.array([pd.to_datetime(s, utc=True).timestamp() for s in d["submitted_at"]])  # epoch seconds
        Xtok, Xst = A.token_matrix(d["code"]), A.struct_matrix(d["code"], d["language"])
    else:
        d = C.load(name).drop(columns="code").reset_index(drop=True)
        t = d["date"].astype(float).to_numpy()
    y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
    ui, pi = pd.factorize(d["user"])[0], pd.factorize(d["problem"])[0]
    rows = []
    for setting in (A.SETTINGS if name != "pck" else ("random", "participant", "problem")):  # crossed leaves PCK folds empty
        preds = {k: np.full(len(d), np.nan) for k in ("token model", "participant rate", "problem rate",
                                                       "participant + problem rate", "online Elo")}
        if name != "pck":
            saved = np.load(C.W / f"{name}_{setting}_preds.npy")
            preds["token model"] = saved[A.MODELS.index("token_sgd")].copy()
            preds["participant rate"] = saved[A.MODELS.index("participant_rate")].copy()
            preds["problem rate"] = saved[A.MODELS.index("problem_rate")].copy()
        for tr, te in A.folds(d, setting, SEED):
            if name == "pck":
                for m, key in (("token_sgd", "token model"), ("participant_rate", "participant rate"),
                               ("problem_rate", "problem rate")):
                    preds[key][te] = A.fit_predict(m, d, Xtok, Xst, tr, te, setting, SEED)[0]
            preds["participant + problem rate"][te] = joint_rates(d, tr, te)
            preds["online Elo"][te] = elo(d, t, tr, te)
        keep = np.isfinite(preds["online Elo"]) & np.isfinite(preds["token model"])
        sub = {k: v[keep] for k, v in preds.items()}
        yk, lk = y[keep], lab[keep]
        bs = A.boot(pd.factorize(ui[keep])[0], pd.factorize(pi[keep])[0], yk, sub, lk, NB[name], SEED + 51)
        for k, p in sub.items():
            mm = A.metric_set(yk, p, lk)
            lo, hi = A.g.ci(bs[k]["roc_auc"])
            rows.append(dict(dataset=name, setting=setting, n=int(keep.sum()), model=k, kind="level",
                             roc_auc=round(mm["roc_auc"], 4), lo=round(lo, 4), hi=round(hi, 4),
                             within_problem_auc=round(mm["within_problem_auc"], 4), cal_slope=round(mm["cal_slope"], 4)))
        for a, b in (("token model", "online Elo"), ("token model", "participant + problem rate"),
                     ("online Elo", "participant + problem rate")):
            diff = bs[a]["roc_auc"] - bs[b]["roc_auc"]
            lo, hi = A.g.ci(diff)
            rows.append(dict(dataset=name, setting=setting, n=int(keep.sum()), model=f"{a} minus {b}", kind="difference",
                             roc_auc=round(A.fast_auc(yk, sub[a]) - A.fast_auc(yk, sub[b]), 4), lo=round(lo, 4),
                             hi=round(hi, 4), share_replicates_above_0=round(float((diff > 0).mean()), 4)))
        log(name, setting, [(r["model"], r["roc_auc"]) for r in rows[-8:]])
    return rows


if __name__ == "__main__":
    rows = []
    for name in sys.argv[1:] or ("pck", "atcoder", "aoj_all"):
        rows += run(name)
        pd.DataFrame(rows).to_csv(OUT / "baselines.csv", index=False)
    log("baselines done")
