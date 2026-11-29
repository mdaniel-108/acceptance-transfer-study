"""transferable acceptance predictor: trained once on human-era judge data, applied unchanged
to a new context, with no labels from it.

  python code/transfer_predictor.py

Design question: what must a predictor use to work on problems and contexts it has never seen? Only information that
exists for any new problem at submission time is allowed:
  execution  7 features from running the code on the statement sample inputs (`code/aoj_exec.py`, `code/atc_exec.py`)
  structure  22 structural code features
  history    process features of `code/aoj_process.py` (attempt number, time since the previous attempt, previous
             verdict, the participant's earlier submissions and accepted share); computed from the participant's own
             earlier submissions, which any judge has when the next one arrives
Sources (executed subsets): AOJ-E (151,542; history from the capped AOJ set), AtCoder-E (138,700; history from the
`atcoder` set), and both pooled. Target: PCK 2026 (1,047), with no PCK label used for fitting, tuning or calibration
(its history features use the participant's earlier verdicts, as on the judges). Cross-judge check: AOJ-E -> AtCoder-E
and AtCoder-E -> AOJ-E.
Variants (our own only): views (history; structure; execution; execution + structure; execution + history;
execution + structure + history), learner (histogram gradient boosting with fixed depth 3 and 300 iterations, the
modal RQ1 choice; standardized logistic regression), source. Reference: the token model (RQ1 modal parameters) on the
same source. Code-free reference on PCK without PCK training rows: online Elo with ability updates from the
participant's earlier verdicts and difficulty 0 for every unseen problem (`code/baselines.py`, K fixed), and the
participant's earlier accepted share. One two-way cluster bootstrap per target shared by all models (PCK 2,000,
AtCoder-E 500, AOJ-E 300 replicates), so differences are paired. Observed values only.
Output: results/transfer_predictor/ (aggregates only).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import aoj_full as A  # noqa: E402
import aoj_process as P  # noqa: E402
import atc_exec as X  # noqa: E402
import baselines as BL  # noqa: E402
import cn_scale as C  # noqa: E402

SEED = A.SEED
OUT = ROOT / "results" / "transfer_predictor"
NB = {"pck": 2000, "atcoder_e": 500, "aoj_e": 300}
VIEWS = {"history": ["H"], "structure": ["S"], "execution": ["E"], "execution + structure": ["E", "S"],
         "execution + history": ["E", "H"], "execution + structure + history": ["E", "S", "H"]}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def with_history(full, t_col, verdict_col):
    full = full.copy()
    full[t_col] = full[t_col].astype(float)
    H = P.process_features(full, t_col, verdict_col, full["y"])
    return pd.DataFrame(H.to_numpy(float), index=full["submission_id"].astype(str).to_numpy())


def dataset(name):
    if name == "pck":
        d = A.load_pck()
        d["submission_id"] = d["submission_id"].astype(str)
        d["t"] = [pd.to_datetime(s, utc=True).timestamp() for s in d["submitted_at"]]
        H = with_history(d, "t", "verdict").loc[d["submission_id"]].to_numpy(float)
        ex = X.exec_table(f"{config.WORK}/exec_out.jsonl", "pck")
        tcol = "t"
    elif name == "aoj_e":
        d = A.load_aoj()
        hist = with_history(d.drop(columns="code"), "date", "status")
        ex = X.exec_table(f"{config.WORK}/exec_out.jsonl", "aoj")
        tcol = "date"
    else:
        d = C.load("atcoder")
        hist = with_history(d.drop(columns="code"), "date", "status")
        ex = X.exec_table(f"{X.WIN}/atc_exec_out.jsonl", "atc")
        tcol = "date"
    d["submission_id"] = d["submission_id"].astype(str)
    d = d.merge(ex, left_on="submission_id", right_on="id").reset_index(drop=True)
    if name != "pck":
        H = hist.loc[d["submission_id"]].to_numpy(float)
    V = {"E": d[X.FEATS].to_numpy(float), "S": A.struct_matrix(d["code"], d["language"]), "H": H}
    t = d[tcol].astype(float).to_numpy()
    log("dataset", name, len(d), {k: v.shape[1] for k, v in V.items()})
    return dict(d=d, V=V, tok=A.token_matrix(d["code"]), t=t)


def mat(D, view):
    return np.hstack([D["V"][k] for k in VIEWS[view]])


def learner(kind):
    if kind == "gradient boosting":
        return A.GB(**P.AOJ_GB)
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))


def predict(m, Xs, ys, Xt):
    m.fit(Xs, ys)
    return m.predict(Xt) if isinstance(m, A.GB) else m.predict_proba(Xt)[:, 1]


def zero_shot_elo(D):
    d = D["d"]
    order = np.lexsort((d["submission_id"].to_numpy(), D["t"])).tolist()
    s = BL.elo_scores(order, d["user"].tolist(), d["problem"].tolist(), d["y"].tolist(), [False] * len(d))
    return 1 / (1 + np.exp(-s))


def report(T, preds, label, nb, diffs):
    d = T["d"]
    y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
    bs = A.boot(pd.factorize(d["user"])[0], pd.factorize(d["problem"])[0], y, preds, lab, nb, SEED + 81)
    rows = []
    for k, p in preds.items():
        m = A.metric_set(y, p, lab)
        lo, hi = A.g.ci(bs[k]["roc_auc"])
        rows.append(dict(target=label, model=k, kind="level", n=len(y), roc_auc=round(m["roc_auc"], 4), lo=round(lo, 4),
                         hi=round(hi, 4), within_problem_auc=round(m["within_problem_auc"], 4),
                         cal_slope=round(m["cal_slope"], 4), mean_prediction=round(float(np.mean(p)), 4),
                         target_accepted_share=round(float(y.mean()), 4)))
    for a, b in diffs:
        dd = bs[a]["roc_auc"] - bs[b]["roc_auc"]
        lo, hi = A.g.ci(dd)
        rows.append(dict(target=label, model=f"{a} minus {b}", kind="difference", n=len(y),
                         roc_auc=round(A.fast_auc(y, preds[a]) - A.fast_auc(y, preds[b]), 4), lo=round(lo, 4),
                         hi=round(hi, 4), share_replicates_above_0=round(float((dd > 0).mean()), 4)))
    for r in rows:
        log(label, r["model"], r["roc_auc"], r["lo"], r["hi"])
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {k: dataset(k) for k in ("aoj_e", "atcoder_e", "pck")}
    tok_p = A.modal(A.OUT / "rq1_params.json", "problem|token_sgd")
    rows = []
    main_model = "execution + structure + history, gradient boosting"
    # cross-judge check
    for s, t in (("aoj_e", "atcoder_e"), ("atcoder_e", "aoj_e")):
        S, T = data[s], data[t]
        ys = S["d"]["y"].to_numpy()
        preds = {f"{v}, gradient boosting": predict(learner("gradient boosting"), mat(S, v), ys, mat(T, v)) for v in VIEWS}
        preds[f"{main_model.split(',')[0]}, logistic regression"] = predict(
            learner("logistic regression"), mat(S, main_model.split(",")[0]), ys, mat(T, main_model.split(",")[0]))
        preds["tokens"] = A.TokenSGD(**tok_p).fit(S["tok"], ys).predict(T["tok"])
        diffs = [(main_model, "tokens"), (main_model, "execution + structure, gradient boosting"),
                 (main_model, "history, gradient boosting")]
        rows += report(T, preds, f"{s}_to_{t}", NB[t], diffs)
        pd.DataFrame(rows).to_csv(OUT / "transfer_predictor.csv", index=False)
    # to PCK from each source and pooled
    P_ = data["pck"]
    preds = {}
    for src in ("aoj_e", "atcoder_e", "pooled"):
        if src == "pooled":
            Xs = {v: np.vstack([mat(data["aoj_e"], v), mat(data["atcoder_e"], v)]) for v in VIEWS}
            ys = np.r_[data["aoj_e"]["d"]["y"].to_numpy(), data["atcoder_e"]["d"]["y"].to_numpy()]
        else:
            Xs = {v: mat(data[src], v) for v in VIEWS}
            ys = data[src]["d"]["y"].to_numpy()
        for v in VIEWS:
            preds[f"{src}: {v}, gradient boosting"] = predict(learner("gradient boosting"), Xs[v], ys, mat(P_, v))
        v = "execution + structure + history"
        preds[f"{src}: {v}, logistic regression"] = predict(learner("logistic regression"), Xs[v], ys, mat(P_, v))
        if src != "pooled":
            preds[f"{src}: tokens"] = A.TokenSGD(**tok_p).fit(data[src]["tok"], ys).predict(P_["tok"])
        log("pck from", src, "done")
    preds["online Elo, no PCK training rows"] = zero_shot_elo(P_)
    hist_acc = P_["V"]["H"][:, 4]  # participant's earlier accepted share (-1 = no earlier submission)
    preds["participant's earlier accepted share"] = np.where(hist_acc < 0, float(np.mean(hist_acc[hist_acc >= 0])), hist_acc)
    M = f"pooled: {main_model}"
    diffs = [(M, "aoj_e: tokens"), (M, "atcoder_e: tokens"), (M, "online Elo, no PCK training rows"),
             (M, "participant's earlier accepted share"), (M, "pooled: execution + structure, gradient boosting"),
             (M, "pooled: history, gradient boosting"), (M, "pooled: execution + history, gradient boosting"),
             (M, f"aoj_e: {main_model}"), (M, f"atcoder_e: {main_model}"),
             (M, "pooled: execution + structure + history, logistic regression")]
    rows += report(P_, preds, "to_pck", NB["pck"], diffs)
    pd.DataFrame(rows).to_csv(OUT / "transfer_predictor.csv", index=False)
    info = {k: dict(n=len(v["d"]), problems=int(v["d"]["problem"].nunique()), users=int(v["d"]["user"].nunique()),
                    accepted_share=round(float(v["d"]["y"].mean()), 4)) for k, v in data.items()}
    info["history_feature_order"] = "attempt, log_dt_prob, log_dt_user, log_user_prev_n, user_prev_acc, prev_{none,WA,TLE,RE,CE,other}"
    (OUT / "transfer_predictor_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main()
