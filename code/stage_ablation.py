"""ablation of the staged-access record on PCK 2026.

  python code/stage_ablation.py

Features, models, folds and bootstrap as code/pck_setting.py (stage group; histogram gradient boosting with the
inner grouped grid; unseen participant and unseen problem; 3 repeats of 5 outer folds; 2,000 two-way cluster
replicates shared by all sets, so differences are paired). Under the unlock rule the highest unlocked stage follows
from the counted requests, so the two are added in order, not as independent explanations:
  base                     process + AI-log
  + request counts         accepted chat attempts on the problem and on all problems
  + unlocked stage         highest unlocked stage on the problem
  + selection              selected stage of the last attempt, share of attempts below the unlocked stage
  + provider               provider of the last attempt (one-hot) = the full stage group
  also: base + stage without counts (unlocked stage, selection, provider), and base + provider only.
Output: results/pck_setting/stage_ablation.csv (aggregates only).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import aoj_full as A  # noqa: E402
import aoj_process as P  # noqa: E402
import pck_setting as S  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def main():
    pck = A.load_pck()
    pck["submission_id"] = pck["submission_id"].astype(str)
    pck["t"] = [S.utc(s) for s in pck["submitted_at"]]
    link = pd.read_csv(A.LINK, encoding="utf-8-sig", dtype=str).set_index("submission_id").loc[pck["submission_id"]]
    der = link["derived_from_ai"].eq("True").to_numpy()
    src = link["best_match_source"].to_numpy()
    pck["off_thread"] = (der & link["match_in_same_problem_thread"].eq("False").to_numpy()).astype(int)
    pck["route"] = np.where(der & (src == "proposal"), "apply", np.where(der & (src == "chat"), "copy-paste", "none"))
    pf = P.process_features(pck, "t", "verdict", pck["y"]).to_numpy(float)
    ai = np.c_[link["chat_calls_prior_15min"].astype(float).to_numpy(),
               link["chat_calls_prior_15min_same_problem"].astype(float).to_numpy(),
               link["best_ai_similarity"].astype(float).fillna(0).to_numpy()]
    F, _, _ = S.build(pck)
    base = np.c_[pf, ai]
    cnt, unl, sel = ["att_p", "att_all"], ["unl_p"], ["sel_last", "lower_share"]
    prov = [f"prov_{v}" for v in S.PROVIDERS]
    f = lambda cols: np.c_[base, F[cols].to_numpy(float)]  # noqa: E731
    sets = {"process + AI-log": base, "+ request counts": f(cnt), "+ request counts + unlocked stage": f(cnt + unl),
            "+ request counts + unlocked stage + selection": f(cnt + unl + sel),
            "+ request counts + unlocked stage + selection + provider (full stage group)": f(cnt + unl + sel + prov),
            "+ unlocked stage + selection + provider (no counts)": f(unl + sel + prov),
            "+ provider only": f(prov)}
    names = list(sets)
    diffs = [(names[i], names[i - 1]) for i in range(1, 5)]
    diffs += [(names[4], names[0]), (names[5], names[0]), (names[6], names[0]), (names[4], names[5])]
    y, lab = pck["y"].to_numpy(), pck["problem"].to_numpy()
    ui, pi = pd.factorize(pck["user"])[0], pd.factorize(pck["problem"])[0]
    rows = []
    for setting in ("participant", "problem"):
        preds = {k: P.run_gb(pck, X, setting, S.REP) for k, X in sets.items()}
        bs = A.boot(ui, pi, y, preds, lab, S.NB, S.SEED + 61)
        for k, p in preds.items():
            lo, hi = A.g.ci(bs[k]["roc_auc"])
            rows.append(dict(setting=setting, model=k, kind="level", n=len(y), roc_auc=round(A.fast_auc(y, p), 4),
                             lo=round(lo, 4), hi=round(hi, 4)))
        for a, b in diffs:
            dd = bs[a]["roc_auc"] - bs[b]["roc_auc"]
            lo, hi = A.g.ci(dd)
            rows.append(dict(setting=setting, model=f"{a} minus {b}", kind="difference", n=len(y),
                             roc_auc=round(A.fast_auc(y, preds[a]) - A.fast_auc(y, preds[b]), 4), lo=round(lo, 4),
                             hi=round(hi, 4), share_replicates_above_0=round(float((dd > 0).mean()), 4)))
        log(setting, [(r["model"][:60], r["roc_auc"], r["lo"], r["hi"]) for r in rows[-len(sets) - len(diffs):]])
    corr = float(np.corrcoef(F["att_p"], F["unl_p"])[0, 1])
    rows.append(dict(setting="all", model="correlation of log1p(attempts on the problem) and unlocked stage",
                     kind="descriptive", n=len(y), roc_auc=round(corr, 4)))
    pd.DataFrame(rows).to_csv(S.OUT / "stage_ablation.csv", index=False)
    log("stage ablation done")


if __name__ == "__main__":
    main()
