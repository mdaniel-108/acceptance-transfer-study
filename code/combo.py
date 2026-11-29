"""combination layers.

  python code/combo.py stack pck          # layers 1, 2, 4 on PCK 2026 (unseen participant, problem)
  python code/combo.py stack aoje         # layers 1, 2, 4 on AOJ-E (unseen participant, problem)
  python code/combo.py stack transfer     # layers 1, 2, 4 trained on AOJ-E, tested on PCK 2026
  python code/combo.py multiview          # layer 3 on AOJ-E folds and AOJ-E -> PCK (GPU)
  python code/combo.py embed_atc          # Qwen2.5-Coder-0.5B embeddings for AtCoder-E code and statements (GPU)
  python code/combo.py stack atce         # layers 1, 2, 4 on AtCoder-E

AOJ-E: the 151,542 AOJ submissions with execution records (1,345 problems). Views: tokens, structure, execution,
process, code embedding, code + statement embedding; PCK adds the AI-log view (not in the transfer).
Layer 1: several learners per view (fixed hyperparameters, listed in LEARNERS; the existing models keep their RQ
results). Layer 2: nested grouped stacking - inside each outer training fold, base models give out-of-fold predictions
by 3 grouped inner folds (participants for the unseen-participant setting, problems otherwise); meta-learners
(L2 logistic regression on base logits, gradient boosting) are fitted on them; base models refitted on the whole outer
training fold feed the meta-learner on the outer test fold. Leave-one-view-out stacks. Layer 4: problem-gated mixture of
one expert per view (gate = softmax of a linear map of the PCA-reduced statement embedding), trained on the same
inner out-of-fold predictions. Two-way cluster bootstrap; every level and paired difference uses the same replicates.
Outputs: results/combination/ (aggregates only).
"""
from __future__ import annotations

import collections
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import aoj_full as A  # noqa: E402
import aoj_process as P  # noqa: E402

WORK, SEED = A.WORK, A.SEED
OUT = ROOT / "results" / "combination"
FEATS = ["compile_ok", "pass_share", "all_pass", "crashed", "timeout", "max_time", "out_ratio"]
EXPERT = {"tokens": "sgd", "structure": "gb", "execution": "gb", "process": "gb", "code_emb": "lr",
          "code_emb+statement": "lr", "ai_log": "gb"}
NB = {"pck": 2000, "aoje": 300, "transfer": 2000, "atce": 300}
CNW = Path(config.WORK_CN)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- learners
class Sk:
    def __init__(self, make, scale=False):
        self.make, self.scale = make, scale

    def fit(self, X, y):
        from sklearn.preprocessing import StandardScaler
        X = np.asarray(X, dtype=np.float32)
        if self.scale:
            self.sc = StandardScaler().fit(X)
            X = self.sc.transform(X)
        self.m = self.make().fit(X, y)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if self.scale:
            X = self.sc.transform(X)
        return self.m.predict_proba(X)[:, 1]


class BNB:
    """Bernoulli naive Bayes on the hashed tokens. With 2^20 columns predict_proba saturates to exactly 0 or 1 (on PCK every
    prediction was 0, AUC 0.500), so the joint log-odds are used and mapped to a probability by a one-dimensional
    logistic (Platt) fit on the training rows; the ranking is that of the log-odds."""
    def fit(self, X, y):
        from sklearn.naive_bayes import BernoulliNB
        from sklearn.linear_model import LogisticRegression
        self.m = BernoulliNB(alpha=1.0).fit(X, y)
        s = self.score(X)
        self.mu, self.sd = s.mean(), s.std() + 1e-9
        self.cal = LogisticRegression(C=1.0).fit(((s - self.mu) / self.sd)[:, None], y)
        return self

    def score(self, X):
        jl = self.m.predict_joint_log_proba(X)
        return jl[:, 1] - jl[:, 0]

    def predict(self, X):
        return self.cal.predict_proba(((self.score(X) - self.mu) / self.sd)[:, None])[:, 1]


class SvdGB:
    """Truncated SVD (256 dimensions) of the 50,000 tokens with the highest training document frequency, then GB."""

    def fit(self, X, y):
        from sklearn.decomposition import TruncatedSVD
        df = np.asarray((X > 0).sum(axis=0)).ravel()
        self.cols = np.argsort(-df)[: min(50000, int((df > 0).sum()))]
        Xc = X[:, self.cols]
        k = min(256, Xc.shape[0] - 1, Xc.shape[1] - 1)
        self.svd = TruncatedSVD(k, algorithm="randomized", n_iter=3, random_state=SEED).fit(Xc)
        self.gb = A.GB(3, 300).fit(self.svd.transform(Xc), y)
        return self

    def predict(self, X):
        return self.gb.predict(self.svd.transform(X[:, self.cols]))


def lr():
    from sklearn.linear_model import LogisticRegression
    return Sk(lambda: LogisticRegression(C=1.0, max_iter=2000), scale=True)


def rf(et=False):
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    cls = ExtraTreesClassifier if et else RandomForestClassifier
    return Sk(lambda: cls(n_estimators=500, min_samples_leaf=20, max_features="sqrt", max_samples=None if et else 0.5,
                          bootstrap=not et, n_jobs=12, random_state=SEED))


class TorchMLP:
    """MLP (256-64, ReLU) on the GPU: standardized inputs, Adam (lr 1e-3), L2 weight 1e-4, batch 1024, early stopping on a
    10% stratified validation split (patience 10 epochs, at most max_epochs), as scikit-learn's MLPClassifier settings.
    Replaces the CPU MLPClassifier from 2026-11-29 10:00 (the earlier CPU results are kept as *_cpu_mlp.csv)."""

    def __init__(self, max_epochs=200):
        self.max_epochs = max_epochs

    def fit(self, X, y):
        import torch
        import torch.nn as nn
        from sklearn.model_selection import train_test_split
        torch.manual_seed(SEED)
        torch.cuda.set_per_process_memory_fraction(0.6)
        X = np.asarray(X, dtype=np.float32)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        X = (X - self.mu) / self.sd
        a, b = train_test_split(np.arange(len(y)), test_size=0.1, stratify=y, random_state=SEED)
        dev = "cuda"
        Xa, ya = torch.tensor(X[a], device=dev), torch.tensor(y[a], dtype=torch.float32, device=dev)
        Xb, yb = torch.tensor(X[b], device=dev), torch.tensor(y[b], dtype=torch.float32, device=dev)
        net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1)).to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        lossf = nn.BCEWithLogitsLoss()
        gen = torch.Generator(device="cpu").manual_seed(SEED)
        best, best_state, wait = np.inf, None, 0
        for ep in range(self.max_epochs):
            net.train()
            perm = torch.randperm(len(a), generator=gen).to(dev)
            for i in range(0, len(a), 1024):
                k = perm[i:i + 1024]
                loss = lossf(net(Xa[k]).squeeze(1), ya[k])
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                vl = float(lossf(net(Xb).squeeze(1), yb))
            if vl < best - 1e-4:
                best, wait = vl, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= 10:
                    break
        net.load_state_dict(best_state)
        self.net = net.eval()
        return self

    def predict(self, X):
        import torch
        X = (np.asarray(X, dtype=np.float32) - self.mu) / self.sd
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(self.net(torch.tensor(X[i:i + 8192], device="cuda")).squeeze(1)).cpu().numpy()
                                   for i in range(0, len(X), 8192)])


def mlp(max_iter=200):
    return TorchMLP(max_iter)


TAB = {"lr": lr, "rf": lambda: rf(False), "et": lambda: rf(True), "gb": lambda: A.GB(3, 300), "mlp": mlp}
LEARNERS = {"tokens": {"sgd": lambda: A.TokenSGD(1e-5), "bnb": BNB, "svd_gb": SvdGB},
            "structure": TAB, "execution": TAB, "process": TAB, "ai_log": TAB,
            "code_emb": {"lr": lr, "gb": lambda: A.GB(3, 300), "mlp": lambda: mlp(60)},
            "code_emb+statement": {"lr": lr, "gb": lambda: A.GB(3, 300), "mlp": lambda: mlp(60)}}


# ---------------------------------------------------------------- data
def exec_table():
    ex = pd.DataFrame([json.loads(line) for line in open(WORK / "exec_out.jsonl", encoding="utf-8")])
    ex["pass_share"] = ex["passed"] / ex["cases"].clip(lower=1)
    ex["all_pass"] = (ex["passed"] == ex["cases"]).astype(int) * ex["compile_ok"]
    return ex


def emb(path):
    E = np.load(path).astype(np.float32)
    return np.nan_to_num(E, nan=0.0, posinf=0.0, neginf=0.0)


def stmt_rows(problems, emb_file, ids_file):
    S = emb(WORK / emb_file)
    ids = pd.read_csv(WORK / ids_file).iloc[:, 0].astype(str).tolist()
    return S[pd.Series(problems).astype(str).map({p: i for i, p in enumerate(ids)}).to_numpy()]


def aoje():
    d = A.load_aoj()
    ex = exec_table()
    ex = ex[ex["src"] == "aoj"].set_index("id")
    keep = d["submission_id"].isin(ex.index).to_numpy()
    pf = P.process_features(d, "date", "status", d["y"]).to_numpy(float)
    Xtok = A.cache("aoj_tok", lambda: A.token_matrix(d["code"]))
    Xst = A.cache("aoj_struct", lambda: A.struct_matrix(d["code"], d["language"]))
    E = emb(WORK / "aoj_emb.npy")
    S = stmt_rows(d["problem"], "aoj_stmt_emb.npy", "aoj_stmt_ids.csv")
    idx = np.where(keep)[0]
    da = d.iloc[idx].reset_index(drop=True)
    V = {"tokens": Xtok[idx], "structure": Xst[idx],
         "execution": ex.loc[da["submission_id"], FEATS].to_numpy(float), "process": pf[idx],
         "code_emb": E[idx], "code_emb+statement": np.c_[E[idx], S[idx]]}
    return da, V, S[idx]


def pck_views():
    pck = A.load_pck()
    pck["submission_id"] = pck["submission_id"].astype(str)
    ex = exec_table()
    ex = ex[ex["src"] == "pck"].set_index("id")
    pck["t"] = [pd.to_datetime(s, utc=True).timestamp() for s in pck["submitted_at"]]  # epoch seconds (datetime unit is microseconds)
    pf = P.process_features(pck, "t", "verdict", pck["y"]).to_numpy(float)
    link = pd.read_csv(A.LINK, encoding="utf-8-sig", dtype=str).set_index("submission_id").loc[pck["submission_id"]]
    ai = np.c_[link["chat_calls_prior_15min"].astype(float), link["chat_calls_prior_15min_same_problem"].astype(float),
               link["best_ai_similarity"].astype(float).fillna(0)]
    E = emb(WORK / "pck_emb.npy")
    S = stmt_rows(pck["problem"], "pck_stmt_emb.npy", "pck_stmt_ids.csv")
    V = {"tokens": A.token_matrix(pck["code"]), "structure": A.struct_matrix(pck["code"], pck["language"]),
         "execution": ex.loc[pck["submission_id"], FEATS].to_numpy(float), "process": pf,
         "code_emb": E, "code_emb+statement": np.c_[E, S], "ai_log": ai}
    return pck, V, S


def atce_rows():
    """AtCoder-E: the executed AtCoder submissions (`code/atc_exec.py`), with process features from the `atcoder` set."""
    import cn_scale as C
    full = C.load("atcoder")
    full["date"] = full["date"].astype(float)
    pf = P.process_features(full.drop(columns="code"), "date", "status", full["y"]).to_numpy(float)
    ex = pd.DataFrame([json.loads(line) for line in open(CNW / "atc_exec_out.jsonl", encoding="utf-8")])
    ex["pass_share"] = ex["passed"] / ex["cases"].clip(lower=1)
    ex["all_pass"] = (ex["passed"] == ex["cases"]).astype(int) * ex["compile_ok"]
    ex = ex.set_index("id")
    idx = np.where(full["submission_id"].isin(ex.index).to_numpy())[0]
    d = full.iloc[idx].reset_index(drop=True)
    return d, pf[idx], ex.loc[d["submission_id"], FEATS].to_numpy(float)


def embed_atc():
    import torch
    from transformers import AutoModel, AutoTokenizer
    import aoj_rq3 as R
    torch.cuda.set_per_process_memory_fraction(0.6)
    tok = AutoTokenizer.from_pretrained(R.MODEL_DIR)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(R.MODEL_DIR, torch_dtype=torch.float16).cuda().eval()
    d, _, _ = atce_rows()
    probs = sorted(d["problem"].unique())
    np.save(CNW / "atce_stmt_emb.npy", R.embed_texts([R.statement_text(p) for p in probs], tok, model, bs=8))
    pd.Series(probs).to_csv(CNW / "atce_stmt_ids.csv", index=False)
    np.save(CNW / "atce_emb.npy", R.embed_texts(list(d["code"]), tok, model))
    d[["submission_id"]].to_csv(CNW / "atce_emb_ids.csv", index=False)
    log("embed_atc done", len(d), len(probs))


def atce():
    d, pf, ex = atce_rows()
    ids = pd.read_csv(CNW / "atce_emb_ids.csv", dtype=str)["submission_id"]
    assert (ids.to_numpy() == d["submission_id"].to_numpy()).all()
    E = emb(CNW / "atce_emb.npy")
    S_all = emb(CNW / "atce_stmt_emb.npy")
    sid = pd.read_csv(CNW / "atce_stmt_ids.csv").iloc[:, 0].astype(str).tolist()
    S = S_all[d["problem"].astype(str).map({p: i for i, p in enumerate(sid)}).to_numpy()]
    V = {"tokens": A.token_matrix(d["code"]), "structure": A.struct_matrix(d["code"], d["language"]),
         "execution": ex, "process": pf, "code_emb": E, "code_emb+statement": np.c_[E, S]}
    return d, V, S


def take(X, i):
    return X[i]


# ---------------------------------------------------------------- layers 1, 2, 4 for one train/test split
def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def specs(views):
    return [(v, l) for v in views for l in LEARNERS[v]]


def fit_gate(Ztr, Gtr, ytr, cols, epochs=300):
    """Problem-gated mixture over experts. Ztr: expert logits (n x K); Gtr: gate input (n x q)."""
    import torch
    torch.manual_seed(SEED)
    Z, G, Y = (torch.tensor(a, dtype=torch.float32) for a in (Ztr, Gtr, ytr))
    W = torch.zeros(G.shape[1], Z.shape[1], requires_grad=True)
    b = torch.zeros(Z.shape[1], requires_grad=True)
    a = torch.ones(1, requires_grad=True)
    c = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([W, b, a, c], lr=0.05)
    for _ in range(epochs):
        g = torch.softmax(G @ W + b, dim=1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(a * (g * Z).sum(1) + c, Y) + 1e-3 * (W ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step()

    def predict(Zn, Gn):
        with torch.no_grad():
            g = torch.softmax(torch.tensor(Gn, dtype=torch.float32) @ W + b, dim=1)
            z = a * (g * torch.tensor(Zn, dtype=torch.float32)).sum(1) + c
            return torch.sigmoid(z).numpy(), g.numpy()
    return predict


def one_split(Vtr, ytr, gtr, Vte, Str, Ste, views, seed):
    """Returns dict name -> test predictions, meta coefficients, and gate weights for the test rows."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    sps = specs(views)
    inner = list(GroupKFold(3).split(np.zeros(len(ytr)), ytr, gtr))
    oof = np.zeros((len(ytr), len(sps)))
    te = np.zeros((Vte[views[0]].shape[0], len(sps)))
    out = {}
    for j, (v, l) in enumerate(sps):
        t0 = time.time()
        for a, b in inner:
            oof[b, j] = LEARNERS[v][l]().fit(take(Vtr[v], a), ytr[a]).predict(take(Vtr[v], b))
        te[:, j] = LEARNERS[v][l]().fit(Vtr[v], ytr).predict(Vte[v])
        out[f"L1 {v} | {l}"] = te[:, j]
        log("  ", v, l, f"{time.time() - t0:.1f}s")
    Ztr, Zte = logit(oof), logit(te)
    m = LogisticRegression(C=1.0, max_iter=2000).fit(Ztr, ytr)
    out["L2 stack (logistic)"] = m.predict_proba(Zte)[:, 1]
    coef = dict(zip([f"{v} | {l}" for v, l in sps], m.coef_[0].round(4).tolist()))
    out["L2 stack (gradient boosting)"] = A.GB(3, 300).fit(Ztr, ytr).predict(Zte)
    for v in views:
        cols = [j for j, (vv, _) in enumerate(sps) if vv != v]
        out[f"L2 stack without {v}"] = LogisticRegression(C=1.0, max_iter=2000).fit(Ztr[:, cols], ytr).predict_proba(Zte[:, cols])[:, 1]
    # simple combinations (references for the stack): unweighted mean of the expert logits, and early fusion
    # (every view except the sparse tokens concatenated into one gradient-boosting model)
    ecols = [sps.index((v, EXPERT[v])) for v in views]
    out["L2 mean of experts"] = 1 / (1 + np.exp(-Zte[:, ecols].mean(1)))
    dense = [v for v in views if v != "tokens"]
    out["L2 early fusion (one gradient boosting on all dense views)"] = A.GB(3, 300).fit(
        np.hstack([np.asarray(Vtr[v], dtype=np.float32) for v in dense]), ytr).predict(
        np.hstack([np.asarray(Vte[v], dtype=np.float32) for v in dense]))
    # layer 4: one expert per view
    q = min(16, len(np.unique(Str, axis=0)) - 1)
    pca = PCA(q, random_state=seed).fit(np.unique(Str, axis=0))
    gs = lambda S: (pca.transform(S) - pca.transform(np.unique(Str, axis=0)).mean(0)) / (pca.transform(np.unique(Str, axis=0)).std(0) + 1e-6)
    gate = fit_gate(Ztr[:, ecols], gs(Str), ytr, views)
    out["L4 problem-gated mixture"], gw = gate(Zte[:, ecols], gs(Ste))
    return out, coef, gw


def evaluate(d, preds, nb, label):
    y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
    ui, pi = pd.factorize(d["user"])[0], pd.factorize(d["problem"])[0]
    bs = A.boot(ui, pi, y, preds, lab, nb, SEED + 31)
    rows = []
    for k, p in preds.items():
        mm = A.metric_set(y, p, lab)
        lo, hi = A.g.ci(bs[k]["roc_auc"])
        wlo, whi = A.g.ci(bs[k]["within_problem_auc"])
        rows.append(dict(analysis=label, model=k, kind="level", roc_auc=round(mm["roc_auc"], 4), lo=round(lo, 4),
                         hi=round(hi, 4), within_problem_auc=round(mm["within_problem_auc"], 4), w_lo=round(wlo, 4),
                         w_hi=round(whi, 4), cal_slope=round(mm["cal_slope"], 4)))
    l1 = {k: r["roc_auc"] for k, r in zip(preds, rows) if k.startswith("L1")}
    top = max(l1, key=l1.get)
    for a in ("L2 stack (logistic)", "L2 stack (gradient boosting)", "L4 problem-gated mixture"):
        for b in [top] + [f"L1 {v} | {EXPERT[v]}" for v in ("execution", "process") if f"L1 {v} | {EXPERT[v]}" in preds]:
            diff = bs[a]["roc_auc"] - bs[b]["roc_auc"]
            lo, hi = A.g.ci(diff)
            rows.append(dict(analysis=label, model=f"{a} minus {b}" + (" (highest layer-1 model)" if b == top else ""),
                             kind="difference", roc_auc=round(A.fast_auc(y, preds[a]) - A.fast_auc(y, preds[b]), 4),
                             lo=round(lo, 4), hi=round(hi, 4)))
    for b in ("L2 mean of experts", "L2 early fusion (one gradient boosting on all dense views)"):
        if b not in preds:
            continue
        for a in ("L2 stack (logistic)", "L2 stack (gradient boosting)"):
            diff = bs[a]["roc_auc"] - bs[b]["roc_auc"]
            lo, hi = A.g.ci(diff)
            rows.append(dict(analysis=label, model=f"{a} minus {b}", kind="difference",
                             roc_auc=round(A.fast_auc(y, preds[a]) - A.fast_auc(y, preds[b]), 4),
                             lo=round(lo, 4), hi=round(hi, 4)))
    for v in [k[len("L2 stack without "):] for k in preds if k.startswith("L2 stack without ")]:
        diff = bs["L2 stack (logistic)"]["roc_auc"] - bs[f"L2 stack without {v}"]["roc_auc"]
        lo, hi = A.g.ci(diff)
        rows.append(dict(analysis=label, model=f"contribution of {v} (stack minus stack without it)", kind="difference",
                         roc_auc=round(A.fast_auc(y, preds["L2 stack (logistic)"]) - A.fast_auc(y, preds[f"L2 stack without {v}"]), 4),
                         lo=round(lo, 4), hi=round(hi, 4)))
    return rows


def gate_summary(d, gw, views, label):
    from scipy.stats import spearmanr
    g = pd.DataFrame(gw, columns=views)
    g["problem"] = d["problem"].to_numpy()
    per = g.groupby("problem")[views].mean()
    desc = pd.DataFrame({"accepted_share": d.groupby("problem")["y"].mean(),
                         "mean_code_length": d.assign(n=d["code"].str.len()).groupby("problem")["n"].mean()})
    rows = []
    for v in views:
        r = dict(analysis=label, view=v, mean_weight=round(float(per[v].mean()), 4),
                 p10=round(float(per[v].quantile(0.1)), 4), p90=round(float(per[v].quantile(0.9)), 4))
        for k in desc:
            r[f"spearman_{k}"] = round(float(spearmanr(per[v], desc.loc[per.index, k]).correlation), 4) if len(per) > 2 else None
        rows.append(r)
    return rows


def stack(which):
    OUT.mkdir(parents=True, exist_ok=True)
    rows, coefs, gates = [], [], []
    if which in ("pck", "aoje", "atce"):
        d, V, S = {"pck": pck_views, "aoje": aoje, "atce": atce}[which]()
        views = list(V)
        y = d["y"].to_numpy()
        for setting in ("participant", "problem"):
            preds, gw = collections.defaultdict(lambda: np.full(len(d), np.nan)), np.full((len(d), len(views)), np.nan)
            for tr, te in A.folds(d, setting, SEED):
                gtr = d["user" if setting == "participant" else "problem"].to_numpy()[tr]
                o, coef, g = one_split({v: take(X, tr) for v, X in V.items()}, y[tr], gtr,
                                       {v: take(X, te) for v, X in V.items()}, S[tr], S[te], views, SEED)
                for k, p in o.items():
                    preds[k][te] = p
                gw[te] = g
                coefs.append(dict(analysis=f"{which}_{setting}", **coef))
                log(which, setting, "fold", {k: round(A.fast_auc(y[te], p), 3) for k, p in o.items() if not k.startswith("L1")})
            rows += evaluate(d, dict(preds), NB[which], f"{which}_{setting}")
            gates += gate_summary(d, gw, views, f"{which}_{setting}")
            log(which, setting, "done")
    else:
        da, Va, Sa = aoje()
        pck, Vp, Sp = pck_views()
        views = [v for v in Va if v in Vp]
        o, coef, g = one_split({v: Va[v] for v in views}, da["y"].to_numpy(), da["problem"].to_numpy(),
                               {v: Vp[v] for v in views}, Sa, Sp, views, SEED)
        rows += evaluate(pck, o, NB["transfer"], "aoje_to_pck")
        coefs.append(dict(analysis="aoje_to_pck", **coef))
        gates += gate_summary(pck, g, views, "aoje_to_pck")
    tag = which
    pd.DataFrame(rows).to_csv(OUT / f"stack_{tag}.csv", index=False)
    pd.DataFrame(coefs).groupby("analysis").mean().T.round(4).to_csv(OUT / f"meta_coefficients_{tag}.csv")
    pd.DataFrame(gates).to_csv(OUT / f"gate_{tag}.csv", index=False)
    log("stack done", tag)


# ---------------------------------------------------------------- layer 3
MV_VIEWS = ["code_emb", "statement", "execution", "process", "structure"]


def train_mv(views_tr, y, dom, method, lam=0.01, epochs=8, seed=SEED, view_drop=0.2):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.6)
    stats = [(v.mean(0), v.std(0) + 1e-6) for v in views_tr]
    T = [torch.tensor((v - m) / s, dtype=torch.float32, device=dev) for v, (m, s) in zip(views_tr, stats)]
    yt = torch.tensor(y, dtype=torch.float32, device=dev)
    dt = torch.tensor(dom, dtype=torch.long, device=dev)
    nd = int(dom.max()) + 1
    enc = nn.ModuleList([nn.Sequential(nn.Linear(t.shape[1], 64), nn.ReLU()) for t in T]).to(dev)
    head = nn.Sequential(nn.Linear(64 * len(T), 64), nn.ReLU(), nn.Dropout(0.2), nn.Linear(64, 1)).to(dev)
    dhead = nn.Linear(64 * len(T), nd).to(dev)
    params = list(enc.parameters()) + list(head.parameters()) + (list(dhead.parameters()) if method == "dann" else [])
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(reduction="none")
    q = torch.ones(nd, device=dev) / nd
    lam_now = [0.0]

    class GRL(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.view_as(x)

        @staticmethod
        def backward(ctx, gr):
            return -lam_now[0] * gr

    n = len(y)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def z_of(batch_views, train):
        hs = []
        for e, t in zip(enc, batch_views):
            h = e(t)
            if train and view_drop:
                keep = (torch.rand(h.shape[0], 1, device=dev) > view_drop).float()
                h = h * keep
            hs.append(h)
        return torch.cat(hs, 1)

    for ep in range(epochs):
        lam_now[0] = lam * (2 / (1 + np.exp(-10 * ep / max(epochs - 1, 1))) - 1)
        perm = torch.randperm(n, generator=gen).to(dev)
        enc.train(); head.train()
        for i in range(0, n, 1024):
            b = perm[i:i + 1024]
            z = z_of([t[b] for t in T], True)
            li = bce(head(z).squeeze(1), yt[b])
            if method == "dro":
                gl = torch.zeros(nd, device=dev).index_add_(0, dt[b], li)
                gc = torch.zeros(nd, device=dev).index_add_(0, dt[b], torch.ones_like(li))
                pr = gc > 0
                gm = torch.where(pr, gl / gc.clamp(min=1), torch.zeros_like(gl))
                with torch.no_grad():
                    q = q * torch.exp(0.01 * gm * pr)
                    q = q / q.sum()
                loss = (q[pr] * gm[pr]).sum() / q[pr].sum()
            else:
                loss = li.mean()
                if method == "dann":
                    loss = loss + nn.functional.cross_entropy(dhead(GRL.apply(z)), dt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    enc.eval(); head.eval()

    def predict(views_te):
        Tn = [torch.tensor((v - m) / s, dtype=torch.float32, device=dev) for v, (m, s) in zip(views_te, stats)]
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(head(z_of([t[i:i + 8192] for t in Tn], False)).squeeze(1)).cpu().numpy()
                                   for i in range(0, Tn[0].shape[0], 8192)])
    return predict


def multiview():
    OUT.mkdir(parents=True, exist_ok=True)
    da, Va, Sa = aoje()
    pck, Vp, Sp = pck_views()
    mv = lambda V, S: [V["code_emb"], S, V["execution"], V["process"], V["structure"]]
    XA, XP = mv(Va, Sa), mv(Vp, Sp)
    y, yp = da["y"].to_numpy(), pck["y"].to_numpy()
    dom = pd.factorize(da["problem"])[0]
    variants = {"standard": ("erm", 0.0), "domain-adversarial 0.001": ("dann", 0.001),
                "domain-adversarial 0.01": ("dann", 0.01), "GroupDRO": ("dro", 0.0),
                "standard, no view dropout": ("erm_nodrop", 0.0)}
    rows = []
    for name, (method, lam) in variants.items():
        vd = 0.0 if method == "erm_nodrop" else 0.2
        meth = "erm" if method == "erm_nodrop" else method
        for setting in ("participant", "problem"):
            p = np.full(len(da), np.nan)
            for tr, te in A.folds(da, setting, SEED):
                f = train_mv([x[tr] for x in XA], y[tr], pd.factorize(da["problem"].to_numpy()[tr])[0], meth, lam, view_drop=vd)
                p[te] = f([x[te] for x in XA])
            r = evaluate_simple(da, p, NB["aoje"], f"aoje_{setting}", name)
            rows.append(r)
            log(r)
        f = train_mv(XA, y, dom, meth, lam, view_drop=vd)
        r = evaluate_simple(pck, f(XP), NB["transfer"], "aoje_to_pck", name)
        rows.append(r)
        log(r)
    pd.DataFrame(rows).to_csv(OUT / "multiview.csv", index=False)
    log("multiview done")


def evaluate_simple(d, p, nb, label, name):
    y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
    bs = A.boot(pd.factorize(d["user"])[0], pd.factorize(d["problem"])[0], y, {"p": p}, lab, nb, SEED + 31)
    mm = A.metric_set(y, p, lab)
    lo, hi = A.g.ci(bs["p"]["roc_auc"])
    return dict(analysis=label, model=f"L3 multi-view network, {name}", roc_auc=round(mm["roc_auc"], 4), lo=round(lo, 4),
                hi=round(hi, 4), within_problem_auc=round(mm["within_problem_auc"], 4), cal_slope=round(mm["cal_slope"], 4))


if __name__ == "__main__":
    if sys.argv[1] == "stack":
        stack(sys.argv[2])
    elif sys.argv[1] == "embed_atc":
        embed_atc()
    else:
        multiview()
