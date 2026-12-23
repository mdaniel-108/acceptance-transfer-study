"""T65 failure-type breakdown on the 4,000 judged CodeNet programs (protocol amendment 2026-12-23, 12:00).

  python code/t65_failtype.py

Within-problem ROC-AUC for Wrong Answer against Accepted and for Time Limit Exceeded against Accepted, for every
model, with a two-way (participant x problem) cluster bootstrap. Local only; the CSV is an aggregate.
"""
from __future__ import annotations

import config as C  # data locations (see config.py)

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import aoj_full as A  # noqa: E402

W = Path(f"{C.TR_WORK}/llm")
SEED = 20261223
MODELS = {"execution + structure + history": "esh", "execution + structure": "es", "history": "h",
          "fine-tuned, code only": "ft_code", "fine-tuned, statement + code": "ft_stmt",
          "gpt-6.2-sol": "gpt", "claude-sonnet-5-6": "claude"}


def load():
    rows = [json.loads(line) for line in open(W / "sample.jsonl", encoding="utf-8")][1:]
    d = pd.DataFrame(rows).drop(columns="code")
    for pv, col in (("openai", "gpt"), ("anthropic", "claude")):
        d[col] = d["id"].map({r["id"]: r["p"] for r in map(json.loads, open(W / f"pred_{pv}_full.jsonl", encoding="utf-8"))})
    for v in ("code", "stmt"):
        mp = {}
        for s in ("aoj", "atcoder"):
            for k in range(1, 6):
                z = np.load(f"{C.TR_WORK}/ft/pred_{s}_f{k}_{v}.npz", allow_pickle=True)
                mp.update(zip(z["ids"].astype(str), z["p"]))
        d[f"ft_{v}"] = d["id"].map(mp)
    st = {}
    for p in d["problem"].unique():
        m = pd.read_csv(A.CN / "metadata" / f"{p}.csv", dtype=str, usecols=["submission_id", "status"])
        st.update(zip(m["submission_id"], m["status"]))
    d["status"] = d["id"].map(st)
    return d


def main():
    d = load()
    rng = np.random.default_rng(SEED + 41)
    rows = []
    for site in ("aoj", "atcoder"):
        for ftype in ("Wrong Answer", "Time Limit Exceeded"):
            g = d[(d["site"] == site) & ((d["y"] == 1) | (d["status"] == ftype))]
            keep = g.groupby("problem")["y"].transform(lambda s: s.nunique() == 2)
            g = g[keep]
            y, lab = g["y"].to_numpy(), g["problem"].to_numpy()
            ui, pi = pd.factorize(g["user"])[0], pd.factorize(lab)[0]
            reps = {k: [] for k in MODELS}
            for _ in range(1000):
                w = A.g.twoway_weights(ui, pi, ui.max() + 1, pi.max() + 1, rng)
                for k, c in MODELS.items():
                    reps[k].append(A.within_auc(y, g[c].to_numpy(), lab, w))
            for k, c in MODELS.items():
                lo, hi = A.g.ci(np.array(reps[k]))
                rows.append(dict(setting=site, failure=ftype, model=k, problems=int(g["problem"].nunique()),
                                 failures=int((g["y"] == 0).sum()), accepted=int(g["y"].sum()),
                                 within_problem_auc=round(A.within_auc(y, g[c].to_numpy(), lab), 4),
                                 lo=round(lo, 4), hi=round(hi, 4)))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "tr_samplepass" / "llmjudge_failtype.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
