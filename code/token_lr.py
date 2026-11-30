"""The vocabulary token model on all three datasets, paired with the hashed token model and online Elo.

  python code/token_lr.py check            # PCK: GPU fit vs exact scikit-learn liblinear fit
  python code/token_lr.py pck atcoder aoj_all

Vocabulary token model as in code/generalization_study.py (class TokenLR): binary code-token unigrams and bigrams (the token
pattern), vocabulary from the training fold (tokens in at least two training submissions, the 20,000 most frequent by
training document frequency), max-abs scaling (identity on binary columns), L2-regularised logistic regression with C
chosen from {0.1, 1, 10} by grouped inner 3-fold cross-validation on log loss (groups as aoj_full.inner_groups).

Fitting: the logistic loss  sum_i loss_i + ||w||^2 / (2C)  (intercept not penalised) is minimised by full-batch L-BFGS
on the GPU (torch, sparse CSR). The check command compares it with the liblinear fit on the PCK folds.
Vocabulary: from the training rows of each outer fold only. PCK: fitted per fold directly. Judges: every n-gram with
total document frequency >= 100 is indexed once (no labels; see pool_matrix), and each outer fold takes the 20,000
n-grams most frequent in its training rows; because every fold's cutoff is >= 100 (checked per fold), the selection is
identical to counting the training rows alone. The inner folds reuse the outer-fold vocabulary.
Folds: aoj_full.folds with the RQ1 seed, the same folds as the saved hashed-token predictions (cn_scale.py rq1) and the
online Elo of baselines.py; one two-way cluster bootstrap per dataset and setting is shared, so differences are paired.
Output: results/token_lr/ (aggregates only); matrices and predictions stay in the work folder (config.WORK_CN).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import aoj_full as A  # noqa: E402
import baselines as B  # noqa: E402
import cn_scale as C  # noqa: E402
import generalization_study as g  # noqa: E402

OUT = ROOT / "results" / "token_lr"
W = C.W
SEED = A.SEED
CS = (0.1, 1.0, 10.0)
VOCAB, MIN_DF, POOL_DF, CHUNK = 20000, 2, 100, 50000
POOL_INFO = {}
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEV.type == "cuda":
    torch.cuda.set_per_process_memory_fraction(0.75)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- features
def vec(**kw):
    return CountVectorizer(token_pattern=g.TOKEN_RE, lowercase=False, ngram_range=(1, 2), binary=True,
                           dtype=np.float32, **kw)


def _chunk_candidates(chunk, min_df):
    return set(vec(min_df=min_df).fit(chunk).vocabulary_)


def _chunk_df(chunk, vocab):
    return np.asarray(vec(vocabulary=vocab).transform(chunk).sum(axis=0)).ravel()


def pool_matrix(name, codes):
    """Binary matrix over every n-gram with total document frequency >= POOL_DF (judges); cached.

    Exact superset of every fold vocabulary: an n-gram among a training fold's 20,000 most frequent has training
    document frequency >= that fold's cutoff, so total frequency >= the cutoff; every fold checks cutoff >= POOL_DF.
    Candidates: an n-gram with total frequency >= POOL_DF has frequency >= ceil(POOL_DF / K) in at least one of the K
    chunks, so the union of per-chunk candidates contains it; their total frequencies are then counted exactly."""
    from joblib import Parallel, delayed
    p = W / f"{name}_toklr_exact.npz"
    if p.exists():
        return sp.load_npz(p).tocsr()
    chunks = [codes[i:i + CHUNK] for i in range(0, len(codes), CHUNK)]
    k_min = int(np.ceil(POOL_DF / len(chunks)))
    cand = set().union(*Parallel(n_jobs=4)(delayed(_chunk_candidates)(c, k_min) for c in chunks))
    vocab = {t: i for i, t in enumerate(sorted(cand))}
    log(name, "candidates", len(vocab), "chunk min_df", k_min)
    df = np.sum(Parallel(n_jobs=4)(delayed(_chunk_df)(c, vocab) for c in chunks), axis=0)
    terms = sorted(vocab, key=vocab.get)
    pool = {t: j for j, t in enumerate(t for t, f in zip(terms, df) if f >= POOL_DF)}
    del vocab, cand
    log(name, "pool (total df >= %d)" % POOL_DF, len(pool))
    X = sp.vstack(Parallel(n_jobs=4)(delayed(lambda c: vec(vocabulary=pool).transform(c).tocsr())(c) for c in chunks)).tocsr()
    sp.save_npz(p, X)
    POOL_INFO[name] = dict(chunks=len(chunks), chunk_min_df=k_min, pool_min_total_df=POOL_DF, pool_size=len(pool))
    log(name, "matrix", X.shape, X.nnz)
    return X


def select(X, tr):
    df = np.asarray(X[tr].sum(axis=0)).ravel()
    ok = np.flatnonzero(df >= MIN_DF)
    order = ok[np.argsort(-df[ok], kind="stable")][:VOCAB]
    return np.sort(order), int(df[order].min()) if len(order) else 0


# ---------------------------------------------------------------- GPU logistic regression
def to_dev(X):
    X = X.tocsr().astype(np.float32)
    return torch.sparse_csr_tensor(torch.from_numpy(X.indptr.astype(np.int32)),
                                   torch.from_numpy(X.indices.astype(np.int32)),
                                   torch.from_numpy(X.data), size=X.shape, device=DEV)


class GpuLR:
    def __init__(self, C):
        self.C = C

    def fit(self, X, y):
        Xd, Xt = to_dev(X), to_dev(X.T)
        yt = torch.as_tensor(y, dtype=torch.float32, device=DEV)
        n, k = X.shape
        w = torch.zeros(k + 1, device=DEV, requires_grad=True)
        opt = torch.optim.LBFGS([w], lr=1, max_iter=1000, tolerance_grad=1e-6, tolerance_change=1e-10,
                                history_size=20, line_search_fn="strong_wolfe")
        lam = 1.0 / self.C

        def closure():
            opt.zero_grad()
            with torch.no_grad():
                z = (Xd @ w[:k].unsqueeze(1)).squeeze(1) + w[k]
                loss = torch.nn.functional.softplus(z).sum() - (yt * z).sum() + 0.5 * lam * (w[:k] ** 2).sum()
                r = torch.sigmoid(z) - yt
                gw = (Xt @ r.unsqueeze(1)).squeeze(1) + lam * w[:k]
                w.grad = torch.cat([gw, r.sum().unsqueeze(0)]) / n
            return loss / n

        opt.step(closure)
        self.w = w.detach().cpu().numpy().astype(np.float64)
        del Xd, Xt
        torch.cuda.empty_cache()
        return self

    def predict(self, X):
        z = X @ self.w[:-1] + self.w[-1]
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def inner_splits(y, groups, seed):
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    if groups is None:
        return list(StratifiedKFold(A.K_INNER, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    return list(GroupKFold(A.K_INNER).split(np.zeros(len(y)), y, groups))


def token_lr_fold(X, y, tr, te, groups):
    cols, cut = select(X, tr)
    Xtr, Xte = X[tr][:, cols], X[te][:, cols]
    ytr = y[tr]
    best = None
    for c in CS:
        oof = np.zeros(len(tr))
        for a, b in inner_splits(ytr, None if groups is None else groups[tr], SEED + 7):
            oof[b] = GpuLR(c).fit(Xtr[a], ytr[a]).predict(Xtr[b])
        ll = log_loss(ytr, np.clip(oof, 1e-6, 1 - 1e-6))
        if best is None or ll < best[0]:
            best = (ll, c)
    return GpuLR(best[1]).fit(Xtr, ytr).predict(Xte), best[1], cut


# ---------------------------------------------------------------- data
def data(name):
    if name == "pck":
        d = A.load_pck().reset_index(drop=True)
        t = np.array([pd.to_datetime(s, utc=True).timestamp() for s in d["submitted_at"]])
        return d, t, None
    d = C.load(name).reset_index(drop=True)
    return d, d["date"].astype(float).to_numpy(), pool_matrix(name, d["code"].tolist())


def pck_matrix(d, tr):
    v = vec(min_df=MIN_DF, max_features=VOCAB).fit(d["code"].iloc[tr])
    return v


def run(name):
    OUT.mkdir(parents=True, exist_ok=True)
    d, t, X = data(name)
    log("loaded", name, len(d))
    y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
    ui, pi = pd.factorize(d["user"])[0], pd.factorize(d["problem"])[0]
    if name == "pck":
        Xh, Xs = A.token_matrix(d["code"]), A.struct_matrix(d["code"], d["language"])
    rows, chosen = [], {}
    for setting in (A.SETTINGS if name != "pck" else ("random", "participant", "problem")):
        preds = {k: np.full(len(d), np.nan) for k in ("Token LR", "hashed token model", "online Elo")}
        if name != "pck":
            preds["hashed token model"] = np.load(W / f"{name}_{setting}_preds.npy")[A.MODELS.index("token_sgd")].copy()
        ig = A.inner_groups(d, setting)
        chosen[setting] = []
        for tr, te in A.folds(d, setting, SEED):
            if len(te) == 0:
                continue
            if name == "pck":
                v = pck_matrix(d, tr)
                Xf = v.transform(d["code"]).tocsr()
                p, c, cut = token_lr_fold(Xf, y, tr, te, ig)
                preds["hashed token model"][te] = A.fit_predict("token_sgd", d, Xh, Xs, tr, te, setting, SEED)[0]
            else:
                p, c, cut = token_lr_fold(X, y, tr, te, ig)
                assert cut >= POOL_DF, f"fold cutoff {cut} below pool threshold {POOL_DF}: vocabulary not exact"
            preds["Token LR"][te] = p
            preds["online Elo"][te] = B.elo(d, t, tr, te)
            chosen[setting].append(dict(C=c, min_training_df_in_vocabulary=cut))
            log(name, setting, "fold", len(te), "C", c, "auc", round(A.fast_auc(y[te], p), 4))
        np.save(W / f"{name}_{setting}_toklr_preds.npy", preds["Token LR"])
        keep = np.all([np.isfinite(v) for v in preds.values()], axis=0)
        sub = {k: v[keep] for k, v in preds.items()}
        yk, lk = y[keep], lab[keep]
        bs = A.boot(pd.factorize(ui[keep])[0], pd.factorize(pi[keep])[0], yk, sub, lk, B.NB[name], SEED + 51)
        for k, p in sub.items():
            mm = A.metric_set(yk, p, lk)
            lo, hi = g.ci(bs[k]["roc_auc"])
            wlo, whi = g.ci(bs[k]["within_problem_auc"])
            rows.append(dict(dataset=name, setting=setting, n=int(keep.sum()), model=k, kind="level",
                             roc_auc=round(mm["roc_auc"], 4), lo=round(lo, 4), hi=round(hi, 4),
                             within_problem_auc=round(mm["within_problem_auc"], 4), wp_lo=round(wlo, 4),
                             wp_hi=round(whi, 4), cal_slope=round(mm["cal_slope"], 4)))
        for a, b in (("Token LR", "hashed token model"), ("Token LR", "online Elo")):
            diff = bs[a]["roc_auc"] - bs[b]["roc_auc"]
            lo, hi = g.ci(diff)
            rows.append(dict(dataset=name, setting=setting, n=int(keep.sum()), model=f"{a} minus {b}",
                             kind="difference", roc_auc=round(A.fast_auc(yk, sub[a]) - A.fast_auc(yk, sub[b]), 4),
                             lo=round(lo, 4), hi=round(hi, 4),
                             share_replicates_above_0=round(float((diff > 0).mean()), 4)))
        log(name, setting, [(r["model"], r["roc_auc"], r["lo"], r["hi"]) for r in rows[-5:]])
    return rows, chosen


def check():
    """PCK: GPU L-BFGS vs the exact liblinear fit, same folds and the same C per fold."""
    from sklearn.linear_model import LogisticRegression
    d = A.load_pck().reset_index(drop=True)
    y = d["y"].to_numpy()
    out = []
    for setting in ("random", "participant", "problem"):
        pg, pl = np.full(len(d), np.nan), np.full(len(d), np.nan)
        for tr, te in A.folds(d, setting, SEED):
            v = pck_matrix(d, tr)
            Xtr, Xte = v.transform(d["code"].iloc[tr]), v.transform(d["code"].iloc[te])
            for c in (1.0,):
                pg[te] = GpuLR(c).fit(Xtr, y[tr]).predict(Xte)
                pl[te] = LogisticRegression(C=c, solver="liblinear", max_iter=5000).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]
        out.append(dict(setting=setting, gpu=round(A.fast_auc(y, pg), 4), liblinear=round(A.fast_auc(y, pl), 4),
                        max_abs_prob_diff=round(float(np.nanmax(np.abs(pg - pl))), 4),
                        corr=round(float(np.corrcoef(pg, pl)[0, 1]), 5)))
        log(out[-1])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "gpu_vs_liblinear.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    args = sys.argv[1:] or ["pck", "atcoder", "aoj_all"]
    if args == ["check"]:
        check()
        sys.exit()
    rows, chosen = [], {}
    f = OUT / "token_lr.csv"
    if f.exists():
        prev = pd.read_csv(f)
        rows = prev[~prev["dataset"].isin(args)].to_dict("records")
    cj = OUT / "token_lr_params.json"
    if cj.exists():
        chosen = {k: v for k, v in json.loads(cj.read_text(encoding="utf-8")).items() if k not in args}
    for name in args:
        r, c = run(name)
        rows += r
        chosen[name] = c
        if name in POOL_INFO:
            chosen[f"{name}_pool"] = POOL_INFO[name]
        pd.DataFrame(rows).to_csv(f, index=False)
        cj.write_text(json.dumps(chosen, indent=1), encoding="utf-8")
    log("token_lr done")
