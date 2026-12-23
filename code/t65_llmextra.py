"""T65 stage 2b follow-up analyses on the 4,000 judged programs (protocol amendment of 2026-12-23, 11:30).

  python code/t65_llmextra.py

(1) LLM + predictor combination: logistic regression on logits, held out by problem within a site (five grouped
folds) and across sites without retraining; paired within-problem difference over the judge alone.
(2) Cost-performance cascade: the b% of programs the predictor rates least likely to be accepted go to the judge;
flag when the judge gives p < 0.5; failure recall and precision against a random budget and against judging all.
(3) Minimal calibration: Brier score and ten-bin reliability curves.
(2) and (3) are weighted to the sample-passing programs of the eligible problems (inverse inclusion probability per
problem and outcome) and also reported unweighted. Local only; outputs are aggregates.
"""
from __future__ import annotations

import config as C  # data locations (see config.py)

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import aoj_full as A  # noqa: E402

W = Path(f"{C.TR_WORK}/llm")
OUT = ROOT / "results" / "tr_samplepass"
SEED = 20261223
JUDGES = {"gpt-6.2-sol": "openai", "claude-sonnet-5-6": "anthropic"}
BASE = "esh"  # execution + structure + history, out of fold
NB = 1000


def load():
    rows = [json.loads(line) for line in open(W / "sample.jsonl", encoding="utf-8")][1:]
    d = pd.DataFrame(rows).drop(columns="code")
    for name, pv in JUDGES.items():
        d[name] = d["id"].map({r["id"]: r["p"] for r in map(json.loads, open(W / f"pred_{pv}_full.jsonl", encoding="utf-8"))})
    # inverse inclusion probability: each sampled program stands for N(problem, outcome) / 10 programs
    wt = {}
    for site in ("aoj", "atcoder"):
        z = [np.load(f"{C.TR_WORK}/ft/stage1_{site}_f{k}.npz", allow_pickle=True) for k in range(1, 6)]
        s1 = pd.DataFrame({"problem": np.concatenate([q["problem"] for q in z]), "y": np.concatenate([q["y"] for q in z])})
        for (p, y), n in s1.groupby(["problem", "y"]).size().items():
            wt[(site, str(p), int(y))] = n / 10.0
    d["w"] = [wt[(s, p, y)] for s, p, y in zip(d["site"], d["problem"], d["y"])]
    return d


def logit(p):
    p = np.clip(np.asarray(p, float), 0.005, 0.995)
    return np.log(p / (1 - p))


def boot_diff(g, a, b, rng):
    y, lab = g["y"].to_numpy(), g["problem"].to_numpy()
    ui, pi = pd.factorize(g["user"])[0], pd.factorize(lab)[0]
    da, db = g[a].to_numpy(), g[b].to_numpy()
    reps = []
    for _ in range(NB):
        w = A.g.twoway_weights(ui, pi, ui.max() + 1, pi.max() + 1, rng)
        reps.append(A.within_auc(y, da, lab, w) - A.within_auc(y, db, lab, w))
    lo, hi = A.g.ci(np.array(reps))
    return round(A.within_auc(y, da, lab) - A.within_auc(y, db, lab), 4), round(lo, 4), round(hi, 4)


def combination(d, rng):
    rows = []
    for name in JUDGES:
        X = np.c_[logit(d[name]), logit(d[BASE])]
        y = d["y"].to_numpy()
        comb = np.full(len(d), np.nan)
        for site in ("aoj", "atcoder"):
            idx = np.flatnonzero(d["site"].to_numpy() == site)
            for tr, te in GroupKFold(5).split(idx, groups=d["problem"].to_numpy()[idx]):
                m = LogisticRegression(C=1.0).fit(X[idx[tr]], y[idx[tr]])
                comb[idx[te]] = m.predict_proba(X[idx[te]])[:, 1]
        d[f"{name} + predictor (within site)"] = comb
        cross = np.full(len(d), np.nan)
        for s, t in (("aoj", "atcoder"), ("atcoder", "aoj")):
            si, ti = d["site"].to_numpy() == s, d["site"].to_numpy() == t
            m = LogisticRegression(C=1.0).fit(X[si], y[si])
            cross[ti] = m.predict_proba(X[ti])[:, 1]
        d[f"{name} + predictor (other site)"] = cross
        for site in ("aoj", "atcoder"):
            g = d[d["site"] == site]
            for k in (f"{name} + predictor (within site)", f"{name} + predictor (other site)"):
                v, lo, hi = boot_diff(g, k, name, rng)
                rows.append(dict(analysis="combination", setting=site, model=f"{k} minus {name}", value=v, lo=lo, hi=hi))
    return rows


def cascade(d, rng):
    rows = []
    for site in ("aoj", "atcoder"):
        g = d[d["site"] == site].reset_index(drop=True)
        y = g["y"].to_numpy()
        fail = y == 0
        for weighted in (True, False):
            w = g["w"].to_numpy() if weighted else np.ones(len(g))
            order = np.argsort(g[BASE].to_numpy(), kind="stable")  # least likely accepted first
            for name in JUDGES:
                flag = g[name].to_numpy() < 0.5
                for b in (5, 10, 20, 30, 50, 100):
                    k = int(round(len(g) * b / 100))
                    sent = np.zeros(len(g), bool)
                    sent[order[:k]] = True
                    f = sent & flag
                    rec = (w * (f & fail)).sum() / (w * fail).sum()
                    prec = (w * (f & fail)).sum() / max((w * f).sum(), 1e-12)
                    rr = []
                    for _ in range(200):  # same budget chosen at random
                        s2 = np.zeros(len(g), bool)
                        s2[rng.choice(len(g), k, replace=False)] = True
                        rr.append((w * (s2 & flag & fail)).sum() / (w * fail).sum())
                    rows.append(dict(analysis="cascade", setting=site, weighted=weighted, model=name, budget_pct=b,
                                     failure_recall=round(rec, 4), failure_precision=round(prec, 4),
                                     random_budget_recall=round(float(np.mean(rr)), 4)))
            # predictor alone at the same budgets (flag every program sent), for reference
            for b in (5, 10, 20, 30, 50):
                k = int(round(len(g) * b / 100))
                sent = np.zeros(len(g), bool)
                sent[order[:k]] = True
                rows.append(dict(analysis="cascade", setting=site, weighted=weighted, model="predictor alone", budget_pct=b,
                                 failure_recall=round((w * (sent & fail)).sum() / (w * fail).sum(), 4),
                                 failure_precision=round((w * (sent & fail)).sum() / (w * sent).sum(), 4)))
    return rows


def calibration(d):
    rows = []
    for site in ("aoj", "atcoder"):
        g = d[d["site"] == site]
        y = g["y"].to_numpy()
        for weighted in (True, False):
            w = g["w"].to_numpy() if weighted else np.ones(len(g))
            for name in [BASE] + list(JUDGES):
                p = g[name].to_numpy()
                brier = float((w * (p - y) ** 2).sum() / w.sum())
                rows.append(dict(analysis="calibration", setting=site, weighted=weighted,
                                 model="predictor" if name == BASE else name, bin="all", brier=round(brier, 4),
                                 observed_accept_rate=round(float((w * y).sum() / w.sum()), 4)))
                bins = np.minimum((p * 10).astype(int), 9)
                for k in range(10):
                    m = bins == k
                    if m.sum() == 0:
                        continue
                    rows.append(dict(analysis="calibration", setting=site, weighted=weighted,
                                     model="predictor" if name == BASE else name, bin=f"{k / 10:.1f}-{(k + 1) / 10:.1f}",
                                     n=int(m.sum()), mean_predicted=round(float((w[m] * p[m]).sum() / w[m].sum()), 4),
                                     observed_accept_rate=round(float((w[m] * y[m]).sum() / w[m].sum()), 4)))
    return rows


def main():
    rng = np.random.default_rng(SEED + 31)
    d = load()
    rows = combination(d, rng) + cascade(d, rng) + calibration(d)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "llmjudge_followup.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 400):
        print(out[out.analysis == "combination"].to_string(index=False))
        c = out[(out.analysis == "cascade") & (out.weighted)]
        print(c.drop(columns=["analysis", "weighted"]).to_string(index=False))
        k = out[(out.analysis == "calibration") & (out["bin"] == "all")]
        print(k[["setting", "weighted", "model", "brier", "observed_accept_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
