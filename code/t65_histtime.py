"""History of each AI answer recomputed at the answer's own timestamp (reviewer check, 2026-12-23).

The primary analysis takes the participant's record at the next submission. Here every feature is computed from the
submissions made strictly before the answer: attempt number, time since the last submission on the problem and by the
participant (measured at the answer time), number and acceptance rate of earlier submissions, verdict of the last
submission on the problem. The trained predictor is refit exactly as in t65_contest.predictor and the AI answers are
rescored; out: results/tr_samplepass/review_history_time.csv and $ACCEPT_TR_WORK/review/predictor_answertime.json."""
import config as C  # data locations (see config.py)
import json, pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import aoj_full as A
import aoj_process as AP
import atc_exec as X
import transfer_predictor as T
import t65_samplepass as SP
import t65_contest as C
from sklearn.metrics import roc_auc_score

OUT = Path(__file__).resolve().parents[1] / "results/tr_samplepass"
d = A.load_pck()
d["t"] = [pd.to_datetime(s, utc=True).timestamp() for s in d["submitted_at"]]
d["problem"] = d["problem"].astype(int)
ans = {a["rid"]: a for a in pickle.load(open(f"{C.S2}/answers.pkl", "rb"))}
items = [json.loads(l) for l in open(f"{C.WIN}/items.jsonl", encoding="utf-8")]
ai = pd.DataFrame([i for i in items if i["set"] == "ai26"])
ex = X.exec_table(f"{C.WIN}/exec_out.jsonl", "ai26")
ai = ai.merge(ex, on="id", how="left")
rows, between = [], 0
for r in ai.itertuples():
    a = ans[r.id[5:]]
    t = pd.to_datetime(a["t"], utc=True).timestamp()
    u = d[(d["user"] == a["user"]) & (d["t"] < t)].sort_values("t")
    q = u[u["problem"] == int(a["problem"]) + 794]
    n = len(u)
    f = [len(q) + 1,
         np.log1p(max(t - q["t"].iloc[-1], 0)) if len(q) else -1,
         np.log1p(max(t - u["t"].iloc[-1], 0)) if n else -1,
         np.log1p(n),
         float(u["y"].mean()) if n else -1]
    pv = AP.verdict_class(q["verdict"].iloc[-1]) if len(q) else "none"
    f += [int(pv == v) for v in AP.VERD]
    rows.append(f)
    if a["next"] not in (None, "None"):  # any submission between the answer and the next one?
        tn = float(d.loc[d["submission_id"].astype(str) == str(a["next"]), "t"].iloc[0])
        between += int(((d["user"] == a["user"]) & (d["t"] >= t) & (d["t"] < tn)).sum())
Hn = np.array(rows, float)
src = {k: T.dataset(k) for k in ("aoj_e", "atcoder_e")}
pk = T.dataset("pck")
hidx = {s: k for k, s in enumerate(pk["d"]["submission_id"].astype(str))}
Ho = np.vstack([pk["V"]["H"][hidx.get(str(n) if n not in (None, "None") else str(f), hidx[str(f)])]
                for n, f in zip(ai["next"], ai["fail"])])
names = ["attempt", "log_dt_prob", "log_dt_user", "log_user_prev_n", "user_prev_acc"] + [f"prev_{v}" for v in AP.VERD]
diff = {nm: int((np.abs(Hn[:, j] - Ho[:, j]) > 1e-9).sum()) for j, nm in enumerate(names)}
print("answers", len(ai), "submissions between answer and next:", between, "rows differing per feature:", diff, flush=True)
E, S = ai[X.FEATS].to_numpy(float), A.struct_matrix(ai["code"], ai["language"])
pred = {}
for view, key, Xt in (("execution + structure + history", "esh", np.hstack([E, S, Hn])), ("history", "h", Hn)):
    Xs = np.vstack([T.mat(src[k], view)[SP.passers(src[k])] for k in src])
    ys = np.concatenate([src[k]["d"]["y"].to_numpy()[SP.passers(src[k])] for k in src])
    for i, v in zip(ai["id"], SP.gb(Xs, ys, Xt)):
        pred.setdefault(i, {})[key] = float(v)
json.dump(pred, open(f"{C.TR_WORK}/review/predictor_answertime.json", "w"))
old = json.load(open(f"{C.WIN}/predictor.json"))
rng = np.random.default_rng(20261223 + 600)
res = []
for popn, keep in (("287 passing own sample run", ai["all_pass"] == 1), ("all 341", ai["all_pass"].notna())):
    g = ai[keep].reset_index(drop=True)
    pb = g["problem"].to_numpy()
    ui, pi = pd.factorize(g["user"])[0], pd.factorize(pb)[0]
    W = [A.g.twoway_weights(ui, pi, ui.max() + 1, pi.max() + 1, rng) for _ in range(2000)]
    for lab in ("y", "oracle_y"):
        y = g[lab].astype(int).to_numpy()
        for key in ("esh", "h"):
            for ver, src_ in (("next submission (primary)", old), ("answer time", pred)):
                p = g["id"].map(lambda i: src_[i][key]).to_numpy(float)
                wr = np.array([A.within_auc(y, p, pb, w) for w in W], float)
                pr_ = np.array([roc_auc_score(y, p, sample_weight=w) for w in W], float)
                lo, hi = A.g.ci(wr[~np.isnan(wr)]); plo, phi = A.g.ci(pr_)
                res.append(dict(population=popn, label="AOJ" if lab == "y" else "oracle", predictor=key, history=ver,
                                pooled=round(roc_auc_score(y, p), 4), pooled_lo=round(plo, 4), pooled_hi=round(phi, 4),
                                within=round(A.within_auc(y, p, pb), 4), within_lo=round(lo, 4), within_hi=round(hi, 4)))
pd.DataFrame(res).to_csv(OUT / "review_history_time.csv", index=False)
print(pd.DataFrame(res).to_string())
