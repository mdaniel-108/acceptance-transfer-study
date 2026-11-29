"""Follow-up analyses for the contest generalization study.

Uses the same data, models, folds, seeds and bootstrap resamples as
code/generalization_study.py, so the participant and problem settings
reproduce performance.csv exactly and all differences are paired with it.
No new model families are introduced.

Adds:
1. Within-fold metrics. Pooled out-of-fold predictions mix fitted models from
   different folds, so even a constant-per-fold baseline can rank across folds.
   wf_auc = ROC-AUC within each outer fold; wf_wp_auc = ROC-AUC within each
   (outer fold, problem) cell. Each is a weighted mean over cells (weights =
   number of submissions), averaged over repeats.
2. Crossed hold-out ("participant_x_problem"): participants and problems are
   each split into 5 groups; for test cell (i, j) the training set excludes
   every submission of participant group i and of problem group j.
3. Problem-identity ablation: Token LR with problem indicators added
   ("token_lr_pid"), unseen-participant setting.
4. Compile errors excluded (AC vs WA/TLE/MLE), participant and problem settings.
5. Per-problem results and leave-one-problem-out influence on pooled ROC-AUC.

Writes only aggregates to results/contest_generalization/followup/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import MaxAbsScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generalization_study as G  # noqa: E402

OUT = G.OUT / "followup"
BASE_MODELS = ["majority", "problem_rate", "participant_rate", "token_lr", "struct_gb"]
R = G.R_REPEATS


class TokenLRPid(G.TokenLR):
    """Token LR with one indicator per training problem appended."""

    def fit(self, d):
        self.vec = CountVectorizer(token_pattern=G.TOKEN_RE, lowercase=False, ngram_range=(1, 2),
                                   min_df=2, max_features=20000, binary=True, dtype=np.float32)
        self.probs = sorted(d["problem"].unique())
        X = self._X(d, fit=True)
        self.clf = LogisticRegression(C=self.C, solver="liblinear", max_iter=5000).fit(X, d["y"])
        return self

    def _X(self, d, fit=False):
        Xc = self.vec.fit_transform(d["code"]) if fit else self.vec.transform(d["code"])
        idx = {p: i for i, p in enumerate(self.probs)}
        rows = [k for k, p in enumerate(d["problem"]) if p in idx]
        P = csr_matrix((np.ones(len(rows), np.float32), (rows, [idx[d["problem"].iloc[k]] for k in rows])),
                       shape=(len(d), len(self.probs)))
        X = hstack([Xc, P]).tocsr()
        if fit:
            self.sc = MaxAbsScaler().fit(X)
        return self.sc.transform(X)

    def predict(self, d):
        return self.clf.predict_proba(self._X(d))[:, 1]


def patch():
    """Register token_lr_pid in generalization_study (also inside worker processes)."""
    if getattr(G, "_pid_patched", False):
        return
    make0, grid0 = G.make, G.grid
    G.make = lambda model, params: TokenLRPid(**params) if model == "token_lr_pid" else make0(model, params)
    G.grid = lambda model: G.LR_GRID if model == "token_lr_pid" else grid0(model)
    G._pid_patched = True


patch()


def folds(d, setting, seed):
    """Return a list of (train_idx, test_idx, inner_groups_key) and a fold id per row."""
    y = d["y"].to_numpy()
    fid = np.full(len(d), -1)
    out = []
    if setting in ("participant", "problem"):
        g = d["user" if setting == "participant" else "problem"].to_numpy()
        for f, (a, b) in enumerate(G.splitter(g, y, G.K_OUTER, seed)):
            out.append((a, b, g)); fid[b] = f
        return out, fid
    # crossed: participant groups x problem groups
    u, p = d["user"].to_numpy(), d["problem"].to_numpy()
    uf, pf = np.full(len(d), -1), np.full(len(d), -1)
    for f, (_, b) in enumerate(StratifiedGroupKFold(G.K_OUTER, shuffle=True, random_state=seed).split(u, y, u)):
        uf[b] = f
    for f, (_, b) in enumerate(StratifiedGroupKFold(G.K_OUTER, shuffle=True, random_state=seed + 1).split(p, y, p)):
        pf[b] = f
    for i in range(G.K_OUTER):
        for j in range(G.K_OUTER):
            b = np.where((uf == i) & (pf == j))[0]
            a = np.where((uf != i) & (pf != j))[0]
            if len(b) == 0:
                continue
            out.append((a, b, p)); fid[b] = i * G.K_OUTER + j
    return out, fid


def run(d, setting, r, model):
    patch()
    seed = G.SEED + 1000 * r
    prob, thr = np.full(len(d), np.nan), np.full(len(d), np.nan)
    fl, fid = folds(d, setting, seed)
    for a, b, g in fl:
        p, t, _ = G.fit_fold(d.iloc[a], d.iloc[b], g[a], model, seed)
        prob[b], thr[b] = p, t
    return prob, thr, fid


def wauc(y, p, w):
    pos = y == 1
    wp, wn = w[pos], w[~pos]
    sp, sn = wp.sum(), wn.sum()
    if sp <= 0 or sn <= 0:
        return np.nan
    pp, pn = p[pos], p[~pos]
    gt = (pp[:, None] > pn[None, :]) + 0.5 * (pp[:, None] == pn[None, :])
    return float((wp[:, None] * wn[None, :] * gt).sum() / (sp * sn))


def cell_mean(y, p, w, cells):
    num = den = 0.0
    for c in cells:
        a = wauc(y[c], p[c], w[c])
        if np.isfinite(a):
            ww = w[c].sum(); num += ww * a; den += ww
    return num / den if den else np.nan


def make_cells(reps, lab):
    out = []
    for prob, fid in reps:
        fcells = [np.where(fid == f)[0] for f in np.unique(fid)]
        wpc = [np.where((fid == f) & (lab == q))[0] for f in np.unique(fid) for q in np.unique(lab[fid == f])]
        out.append((prob, fcells, wpc))
    return out


def within_fold(y, cells, w):
    """cells: per repeat (prob, fold cells, fold x problem cells). Returns (wf_auc, wf_wp_auc)."""
    a = [cell_mean(y, prob, w, fc) for prob, fc, _ in cells]
    b = [cell_mean(y, prob, w, wc) for prob, _, wc in cells]
    return float(np.nanmean(a)), float(np.nanmean(b))


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    d = G.load(G.DATA)
    d["struct"] = [np.array(G.struct_features(c, l), float) for c, l in zip(d["code"], d["language"])]
    nce = (d["verdict"] != "CE").to_numpy()
    dce = d[nce].reset_index(drop=True)

    jobs = [("full", s, r, m) for s in ("participant", "problem", "participant_x_problem")
            for r in range(R) for m in BASE_MODELS]
    jobs += [("full", "participant", r, "token_lr_pid") for r in range(R)]
    jobs += [("noce", s, r, m) for s in ("participant", "problem") for r in range(R) for m in BASE_MODELS]

    def job(j):
        sub, s, r, m = j
        return j, run(d if sub == "full" else dce, s, r, m)

    res = Parallel(n_jobs=16)(delayed(job)(j) for j in jobs)
    print(f"CV done in {time.time() - t0:.0f}s", flush=True)

    acc = {}
    for (sub, s, r, m), (p, t, fid) in res:
        acc.setdefault((sub, s, m), []).append((p, t, fid))
    keys = sorted(acc)
    data = {}
    for k in keys:
        sub = k[0]
        y = (d if sub == "full" else dce)["y"].to_numpy()
        lab = (d if sub == "full" else dce)["problem"].to_numpy()
        P = np.mean([a for a, _, _ in acc[k]], 0); T = np.mean([b for _, b, _ in acc[k]], 0)
        data[k] = dict(y=y, lab=lab, P=P, yh=(P >= T).astype(int),
                       cells=make_cells([(a, f) for a, _, f in acc[k]], lab))

    def metrics(k, wfull):
        x = data[k]
        w = wfull if k[0] == "full" else wfull[nce]
        m = G.wmetrics(x["y"], x["P"], x["yh"], w, x["lab"])
        if m is None:
            return None
        m["wf_auc"], m["wf_wp_auc"] = within_fold(x["y"], x["cells"], w)
        return m

    point = {k: metrics(k, np.ones(len(d))) for k in keys}
    print(f"points done in {time.time() - t0:.0f}s", flush=True)

    # same resample sequence as generalization_study.py
    ui, uu = pd.factorize(d["user"]); pi, pp = pd.factorize(d["problem"])
    rng = np.random.default_rng(G.SEED)
    B = int(sys.argv[1]) if len(sys.argv) > 1 else G.B_BOOT
    W = [G.twoway_weights(ui, pi, len(uu), len(pp), rng) for _ in range(B)]
    MET = G.METRICS + ["wf_auc", "wf_wp_auc"]

    def chunk(ws):
        outc = []
        for w in ws:
            v = {k: metrics(k, w) for k in keys}
            outc.append(None if any(x is None for x in v.values()) else {k: [v[k][m] for m in MET] for k in keys})
        return outc

    parts = Parallel(n_jobs=16)(delayed(chunk)(W[i::16]) for i in range(16))
    # restore original order
    flat = [None] * len(W)
    for i, part in enumerate(parts):
        for j, v in enumerate(part):
            flat[i + 16 * j] = v
    ok = [v for v in flat if v is not None]
    boot = {k: np.array([v[k] for v in ok]) for k in keys}
    print(f"bootstrap done in {time.time() - t0:.0f}s (usable {len(ok)}/{len(W)})", flush=True)

    rows = []
    for k in keys:
        row = dict(subset=k[0], setting=k[1], model=k[2], n=len(data[k]["y"]))
        for i, m in enumerate(MET):
            row[m] = point[k][m]; row[m + "_lo"], row[m + "_hi"] = G.ci(boot[k][:, i])
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "followup_performance.csv", index=False, float_format="%.4f")

    comps = [(("full", "participant_x_problem", m), ("full", "participant", m)) for m in BASE_MODELS]
    comps += [(("full", "participant_x_problem", m), ("full", "problem", m)) for m in BASE_MODELS]
    comps += [(("full", "problem", m), ("full", "participant", m)) for m in ("token_lr", "struct_gb")]
    comps += [(("full", "participant", "token_lr_pid"), ("full", "participant", "token_lr"))]
    comps += [(("noce", "problem", m), ("noce", "participant", m)) for m in ("token_lr", "struct_gb")]
    drows = []
    for a, b in comps:
        for i, m in enumerate(MET):
            diff = boot[a][:, i] - boot[b][:, i]
            lo, hi = G.ci(diff)
            drows.append(dict(a=" / ".join(a), b=" / ".join(b), metric=m, diff=point[a][m] - point[b][m], lo=lo, hi=hi))
    pd.DataFrame(drows).to_csv(OUT / "followup_differences.csv", index=False, float_format="%.4f")

    # per-problem results (Token LR, Structural GB), problems numbered 1-13 in judge order
    order = sorted(d["problem"].unique(), key=int)
    prow = []
    for n, q in enumerate(order, 1):
        m = d["problem"].to_numpy() == q
        y = d["y"].to_numpy()[m]
        row = dict(problem=n, submissions=int(m.sum()), accepted=int(y.sum()), accept_rate=float(y.mean()))
        lab = d["problem"].to_numpy()
        for s in ("participant", "problem", "participant_x_problem"):
            for mod in ("token_lr", "struct_gb"):
                x = data[("full", s, mod)]
                yy = x["y"]
                vals = []
                for prob, fc, _ in x["cells"]:
                    cells = [c[lab[c] == q] for c in fc]
                    cells = [c for c in cells if len(c)]
                    vals.append(cell_mean(yy, prob, np.ones(len(yy)), cells))
                row[f"{s}_{mod}_wf_auc"] = float(np.nanmean(vals))
        prow.append(row)
    pd.DataFrame(prow).to_csv(OUT / "per_problem.csv", index=False, float_format="%.4f")

    # leave-one-problem-out influence on pooled ROC-AUC, unseen-problem setting
    loo = {}
    for mod in ("token_lr", "struct_gb", "participant_rate"):
        x = data[("full", "problem", mod)]
        vals = [wauc(x["y"][x["lab"] != q], x["P"][x["lab"] != q], np.ones((x["lab"] != q).sum())) for q in order]
        loo[mod] = dict(min=float(np.min(vals)), max=float(np.max(vals)))
    proto = dict(
        note="same folds, seeds and bootstrap resamples as generalization_study.py",
        crossed=f"participants and problems each split into {G.K_OUTER} groups; train excludes the test cell's participant group and problem group; inner CV grouped by problem",
        noce_submissions=int(nce.sum()), noce_accepted=int(dce["y"].sum()),
        bootstrap_usable=[len(ok), len(W)],
        loo_problem_pooled_auc_unseen_problem=loo,
        runtime_s=round(time.time() - t0))
    (OUT / "followup_protocol.json").write_text(json.dumps(proto, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(pd.DataFrame(rows)[["subset", "setting", "model", "roc_auc", "roc_auc_lo", "roc_auc_hi",
                               "within_problem_auc", "wf_auc", "wf_wp_auc", "cal_slope"]].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
