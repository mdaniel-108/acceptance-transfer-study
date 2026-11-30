"""deployment-oriented evaluation of the transferable predictor.

  python code/deploy_eval.py

Same sources, targets and models as code/transfer_predictor.py (no target label used for fitting, tuning or
calibration; history features use the participant's earlier verdicts on the target, which a judge holds at
submission time). Targets: AtCoder-E (trained on AOJ-E), AOJ-E (trained on AtCoder-E), PCK 2026 (trained on both).
  1. Sample-run rules: all statement samples passed (0/1), share of samples passed; against the learned models.
  2. Cold start: ROC-AUC by the submission's position: the participant's first submission on the target, first
     attempt on a problem (not the first submission), second attempt, third or later attempt.
  3. Calibration: intercept (calibration in the large, slope fixed at 1), slope, Brier score, log loss, mean
     prediction against the accepted share, ten-bin reliability table (equal-count bins), per-problem calibration.
  4. Triage: the share q in {10, 20, 30}% of submissions with the highest predicted risk of rejection is flagged;
     recall (share of all rejected submissions that are flagged) and precision (rejected share among flagged). Ties
     are split in proportion (the expected value under random tie-breaking). Reference: flagging at random gives
     recall q and precision equal to the rejected share.
Intervals: two-way (participant x problem) cluster bootstrap, one set of replicates per target shared by all models
and metrics (PCK 2,000, judges 300), so differences are paired. Output: results/deploy_eval/ (aggregates).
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
sys.path.insert(0, str(ROOT / "code"))
import aoj_full as A  # noqa: E402
import atc_exec as X  # noqa: E402
import transfer_predictor as T  # noqa: E402

OUT = ROOT / "results" / "deploy_eval"
SEED = A.SEED
NB = {"pck": 2000, "atcoder_e": 300, "aoj_e": 300}
QS = (0.10, 0.20, 0.30)
MAIN = "transferable predictor (execution + structure + history)"
EPS = 1e-6


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def triage(y, risk, w, q):
    """Weighted recall and precision of rejections among the top-q share by risk; ties split in proportion."""
    k = w > 0
    y, risk, w = y[k], risk[k], w[k]
    u, inv = np.unique(-risk, return_inverse=True)  # ascending -risk = descending risk
    wt = np.bincount(inv, weights=w, minlength=len(u))
    wr = np.bincount(inv, weights=w * (1 - y), minlength=len(u))
    budget = q * w.sum()
    cum = np.cumsum(wt)
    before = cum - wt
    frac = np.clip((budget - before) / np.maximum(wt, 1e-12), 0, 1)
    flagged_rej = float(np.sum(wr * frac))
    flagged = float(np.sum(wt * frac))
    rej = float(wr.sum())
    return flagged_rej / rej if rej else np.nan, flagged_rej / flagged if flagged else np.nan


def calib(y, p, w=None):
    w = np.ones(len(y)) if w is None else w
    pc = np.clip(p, EPS, 1 - EPS)
    a, b = A.g.calibration(y[w > 0], pc[w > 0], w[w > 0])
    return dict(cal_intercept=a, cal_slope=b, brier=float(np.average((p - y) ** 2, weights=w)),
                log_loss=float(-np.average(y * np.log(pc) + (1 - y) * np.log(1 - pc), weights=w)),
                mean_prediction=float(np.average(p, weights=w)), accepted_share=float(np.average(y, weights=w)))


def metrics(y, p, lab, w, prob):
    m = dict(roc_auc=A.fast_auc(y, p, w), within_problem_auc=A.within_auc(y, p, lab, w))
    for q in QS:
        r, pr = triage(y, 1 - p, w, q)
        m[f"recall@{int(q * 100)}"] = r
        m[f"precision@{int(q * 100)}"] = pr
    if prob:
        m.update(calib(y, p, w))
    return m


def predictions(data, src, tgt):
    Tg = data[tgt]
    if src == "pooled":
        S = {v: np.vstack([T.mat(data["aoj_e"], v), T.mat(data["atcoder_e"], v)]) for v in T.VIEWS}
        ys = np.r_[data["aoj_e"]["d"]["y"].to_numpy(), data["atcoder_e"]["d"]["y"].to_numpy()]
        tok_src = "atcoder_e"
    else:
        S = {v: T.mat(data[src], v) for v in T.VIEWS}
        ys = data[src]["d"]["y"].to_numpy()
        tok_src = src
    gb = lambda v: T.predict(T.learner("gradient boosting"), S[v], ys, T.mat(Tg, v))  # noqa: E731
    tok_p = A.modal(A.OUT / "rq1_params.json", "problem|token_sgd")
    d = Tg["d"]
    preds = {MAIN: gb("execution + structure + history"),
             "execution + structure": gb("execution + structure"), "execution": gb("execution"),
             "history": gb("history"),
             "tokens": A.TokenSGD(**tok_p).fit(data[tok_src]["tok"], data[tok_src]["d"]["y"].to_numpy()).predict(Tg["tok"]),
             "online Elo, no target training rows": T.zero_shot_elo(Tg)}
    rules = {"rule: all samples passed": d["all_pass"].to_numpy(float),
             "rule: share of samples passed": d["pass_share"].to_numpy(float)}
    return preds, rules


def positions(Tg):
    H = Tg["V"]["H"]
    attempt, prev_acc = H[:, 0], H[:, 4]
    first_ever = prev_acc < 0
    return {"participant's first submission": first_ever,
            "first attempt on a problem (not the first submission)": (attempt == 1) & ~first_ever,
            "second attempt on a problem": attempt == 2,
            "third or later attempt on a problem": attempt >= 3}


def evaluate(data, src, tgt):
    Tg = data[tgt]
    d = Tg["d"]
    y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
    ui, pi = pd.factorize(d["user"])[0], pd.factorize(d["problem"])[0]
    preds, rules = predictions(data, src, tgt)
    allp = {**preds, **rules}
    pos = positions(Tg)
    label = f"{src}_to_{tgt}"
    rng = np.random.default_rng(SEED + 91)
    nu, npb = ui.max() + 1, pi.max() + 1
    point = {k: metrics(y, p, lab, np.ones(len(y)), k in preds) for k, p in allp.items()}
    pos_point = {g: {k: A.fast_auc(y[m], allp[k][m]) for k in (MAIN, "execution + structure", "history", "tokens")}
                 for g, m in pos.items()}
    reps = {k: collections.defaultdict(list) for k in allp}
    pos_reps = {g: collections.defaultdict(list) for g in pos}
    for b in range(NB[tgt]):
        w = A.g.twoway_weights(ui, pi, nu, npb, rng)
        for k, p in allp.items():
            for mname, v in metrics(y, p, lab, w, k in preds).items():
                reps[k][mname].append(v)
        for g, m in pos.items():
            for k in pos_point[g]:
                pos_reps[g][k].append(A.fast_auc(y[m], allp[k][m], w[m]))
        if b % 100 == 0:
            log(label, "replicate", b)
    rows = []
    for k in allp:
        for mname, v in point[k].items():
            arr = np.array(reps[k][mname], float)
            lo, hi = A.g.ci(arr[np.isfinite(arr)])
            rows.append(dict(target=label, model=k, metric=mname, kind="level", n=len(y), value=round(v, 4),
                             lo=round(lo, 4), hi=round(hi, 4)))
            if k != MAIN and mname in reps[MAIN]:
                dd = np.array(reps[MAIN][mname], float) - arr
                lo, hi = A.g.ci(dd[np.isfinite(dd)])
                rows.append(dict(target=label, model=f"{MAIN} minus {k}", metric=mname, kind="difference", n=len(y),
                                 value=round(point[MAIN][mname] - v, 4), lo=round(lo, 4), hi=round(hi, 4),
                                 share_replicates_above_0=round(float((dd > 0).mean()), 4)))
    prow = []
    for g, m in pos.items():
        for k, v in pos_point[g].items():
            arr = np.array(pos_reps[g][k], float)
            lo, hi = A.g.ci(arr[np.isfinite(arr)])
            prow.append(dict(target=label, position=g, n=int(m.sum()), accepted=int(y[m].sum()), model=k,
                             kind="level", roc_auc=round(v, 4), lo=round(lo, 4), hi=round(hi, 4)))
        for k in ("execution + structure", "history", "tokens"):
            dd = np.array(pos_reps[g][MAIN], float) - np.array(pos_reps[g][k], float)
            lo, hi = A.g.ci(dd[np.isfinite(dd)])
            prow.append(dict(target=label, position=g, n=int(m.sum()), accepted=int(y[m].sum()),
                             model=f"{MAIN} minus {k}", kind="difference",
                             roc_auc=round(pos_point[g][MAIN] - pos_point[g][k], 4), lo=round(lo, 4), hi=round(hi, 4)))
    # reliability (equal-count bins) and per-problem calibration for the main predictor
    p = preds[MAIN]
    bins = np.array_split(np.argsort(p, kind="stable"), 10)
    rel = [dict(target=label, bin=i + 1, n=len(ix), mean_prediction=round(float(p[ix].mean()), 4),
                accepted_share=round(float(y[ix].mean()), 4)) for i, ix in enumerate(bins)]
    pp = pd.DataFrame({"problem": lab, "p": p, "y": y}).groupby("problem").agg(n=("y", "size"), mp=("p", "mean"),
                                                                              acc=("y", "mean"))
    per_problem = dict(target=label, problems=len(pp),
                       mean_abs_error_of_problem_means=round(float((pp["mp"] - pp["acc"]).abs().mean()), 4),
                       weighted_mean_abs_error=round(float(np.average((pp["mp"] - pp["acc"]).abs(), weights=pp["n"])), 4),
                       correlation_of_problem_means=round(float(np.corrcoef(pp["mp"], pp["acc"])[0, 1]), 4),
                       share_problems_overpredicted=round(float((pp["mp"] > pp["acc"]).mean()), 4))
    log(label, {k: round(point[k]["roc_auc"], 4) for k in allp})
    return rows, prow, rel, per_problem


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {k: T.dataset(k) for k in ("aoj_e", "atcoder_e", "pck")}
    rows, prow, rel, perp = [], [], [], []
    for src, tgt in (("pooled", "pck"), ("aoj_e", "atcoder_e"), ("atcoder_e", "aoj_e")):
        r, p, rl, pp = evaluate(data, src, tgt)
        rows += r
        prow += p
        rel += rl
        perp.append(pp)
        pd.DataFrame(rows).to_csv(OUT / "deploy_metrics.csv", index=False)
        pd.DataFrame(prow).to_csv(OUT / "cold_start.csv", index=False)
        pd.DataFrame(rel).to_csv(OUT / "reliability.csv", index=False)
        (OUT / "per_problem_calibration.json").write_text(json.dumps(perp, indent=1), encoding="utf-8")
    log("deploy_eval done")


if __name__ == "__main__":
    main()
