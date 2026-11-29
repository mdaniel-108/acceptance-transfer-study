"""person and problem signal: random-intercept logistic models on AOJ and PCK 2026 (variational Bayes).

  python code/aoj_mixed.py

Model 0: y ~ 1 + (1 | participant) + (1 | problem).
Model 1: adds the out-of-fold code score (logit of the unseen-participant token-model prediction) as a fixed effect.
Reported: posterior means of the two random-effect standard deviations and the latent-scale variance shares
(participant, problem, residual pi^2/3). AOJ: about 12,500 submissions sampled by problem (all of 50 random problems'
submissions, seed fixed); PCK: all 1,047. Reads config.WORK/mixed_in_*.csv written by aoj_full.py mixedprep.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

import numpy as np
import pandas as pd
from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM

OUT = Path(__file__).resolve().parents[1] / "results" / "aoj_full"


def fit(df, with_score):
    formula = "y ~ 1 + score" if with_score else "y ~ 1"
    m = BinomialBayesMixedGLM.from_formula(formula, {"user": "0 + C(user)", "problem": "0 + C(problem)"}, df)
    r = m.fit_vb()
    names = list(m.vcp_names)
    sd = {n: float(np.exp(r.vcp_mean[i])) for i, n in enumerate(names)}
    tot = sum(v ** 2 for v in sd.values()) + np.pi ** 2 / 3
    return dict(sd=sd, share={n: round(v ** 2 / tot, 4) for n, v in sd.items()},
                residual_share=round((np.pi ** 2 / 3) / tot, 4),
                fixed=dict(zip(m.exog_names, np.round(r.fe_mean, 4).tolist())))


def main():
    res = {}
    for name in ("aoj", "pck"):
        df = pd.read_csv(f"{config.WORK}/mixed_in_{name}.csv", dtype={"user": str, "problem": str})
        res[name] = dict(n=len(df), users=int(df["user"].nunique()), problems=int(df["problem"].nunique()),
                         model0=fit(df, False), model1=fit(df, True))
        print(name, json.dumps(res[name]), flush=True)
    (OUT / "mixed_variance.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
