"""Recomputes the transferable-predictor results from the released feature tables (data/) and checks them against
results/transfer_predictor/transfer_predictor.csv.

  python reproduce/transfer_predictor.py

Needs NumPy, pandas and scikit-learn. The predictor is trained on the executed Aizu Online Judge and AtCoder
submissions with execution, structure and history features only, and applied to the contest without any contest label.
Feature values in data/ are rounded to six significant digits, so ROC-AUC can differ from the released results in the
third decimal; the check allows 0.005.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA, RES = ROOT / "data", ROOT / "results" / "transfer_predictor" / "transfer_predictor.csv"
SEED = 20261128
TOL = 0.005
VIEWS = {"execution": ("exec_",), "execution + structure": ("exec_", "struct_"),
         "execution + structure + history": ("exec_", "struct_", "hist_"), "history": ("hist_",)}


def cols(df, prefixes):
    return [c for c in df.columns if c.startswith(prefixes)]


def gb():
    return HistGradientBoostingClassifier(max_depth=3, max_iter=300, learning_rate=0.05, min_samples_leaf=20,
                                          l2_regularization=1.0, random_state=SEED)


def main():
    aoj = pd.read_csv(DATA / "aoj_executed_features.csv.gz")
    atc = pd.read_csv(DATA / "atcoder_executed_features.csv.gz")
    pck = pd.read_csv(DATA / "pck2026_features.csv")
    ref = pd.read_csv(RES).query("kind == 'level'")
    checks = []

    def check(target, model, y, p):
        auc = roc_auc_score(y, p)
        want = float(ref[(ref["target"] == target) & (ref["model"] == model)]["roc_auc"].iloc[0])
        ok = abs(auc - want) <= TOL
        checks.append(ok)
        print(f"{'OK ' if ok else 'BAD'} {target:20s} {model:58s} {auc:.4f} (released {want:.4f})")

    for src, tgt, name in ((aoj, atc, "aoj_e_to_atcoder_e"), (atc, aoj, "atcoder_e_to_aoj_e")):
        for v, pre in VIEWS.items():
            c = cols(src, pre)
            p = gb().fit(src[c].to_numpy(), src["accepted"]).predict_proba(tgt[c].to_numpy())[:, 1]
            check(name, f"{v}, gradient boosting", tgt["accepted"], p)
    pooled = pd.concat([aoj, atc], ignore_index=True)
    for src, tag in ((aoj, "aoj_e"), (atc, "atcoder_e"), (pooled, "pooled")):
        for v, pre in VIEWS.items():
            c = cols(src, pre)
            p = gb().fit(src[c].to_numpy(), src["accepted"]).predict_proba(pck[c].to_numpy())[:, 1]
            check("to_pck", f"{tag}: {v}, gradient boosting", pck["accepted"], p)
    print(f"{sum(checks)} of {len(checks)} checks within {TOL} of results/transfer_predictor/transfer_predictor.csv")


if __name__ == "__main__":
    main()
