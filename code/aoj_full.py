"""Aizu Online Judge (Project CodeNet) and the PCK 2026 contest: data, hold-out settings, transfer.

Code, predictions and per-submission tables stay in config.WORK
(not released); results/aoj_full/ receives aggregates only.

  python code/aoj_full.py build     # user-based sample + extraction of missing code
  python code/aoj_full.py rq1       # four settings x baselines and token and structural models
  python code/aoj_full.py rq2       # AOJ -> PCK transfer, PCK-origin subset, provenance strata
  python code/aoj_full.py explain   # identity probe, per-problem difficulty, learning curve
  python code/aoj_full.py embed     # frozen code and statement embeddings (cached local models)
  python code/aoj_full.py rq3       # learners on embeddings: standard, DANN, GroupDRO, few-shot, conformal

Changes from the feasibility pilot (code/aoj_feasibility.py), fixed before the full run:
- sampling by user: users of a problem are shuffled and all their submissions on it are kept until the cap of
  300 submissions is reached, so trajectories stay whole;
- the token model hashes token uni- and bigrams of the contest models (2^20 binary features, stateless, no vocabulary fitted on
  test folds) and is fitted by SGD with log loss; its penalty is chosen by grouped inner cross-validation;
- 3 repeats of 5 outer and 3 inner folds; two-way (participant x problem) cluster bootstrap, 1,000 replicates.
"""
from __future__ import annotations

import collections
import csv
import json
import random
import re
import sqlite3
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import generalization_study as g  # noqa: E402

OUT = ROOT / "results" / "aoj_full"
CN = Path(config.CODENET)
TAR = Path(config.CODENET_TAR)
EXCLUDED_PROBLEMS = Path(config.EXCLUDED_PROBLEMS)
WORK = Path(config.WORK)
DB = WORK / "aoj_code.sqlite"
FULL = WORK / "full.csv"
LINK = Path(config.PCK_LINKAGE)
LANGS = {"C", "C++", "Java"}
MIN_SUBS, MIN_USERS, AC_LO, AC_HI, CAP = 100, 30, 0.05, 0.95, 300
SEED = 20261128
R_REPEATS, K_OUTER, K_INNER, B_BOOT = 3, 5, 3, 1000
SGD_ALPHAS = (1e-6, 1e-5, 1e-4)
GB_GRID = [dict(max_depth=d, max_iter=n) for d in (2, 3) for n in (100, 300)]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- build
def build():
    plist = {r["id"]: r for r in csv.DictReader(open(CN / "metadata" / "problem_list.csv", encoding="utf-8"))}
    excluded = {r["problem_id"] for r in csv.DictReader(open(EXCLUDED_PROBLEMS, encoding="utf-8"))}
    rng = random.Random(SEED)
    rows = []
    for pid, meta in sorted(plist.items()):
        if meta["dataset"] != "AIZU" or pid in excluded:
            continue
        subs = [r for r in csv.DictReader(open(CN / "metadata" / f"{pid}.csv", encoding="utf-8"))
                if r["language"] in LANGS]
        if not subs:
            continue
        users = sorted({r["user_id"] for r in subs})
        ac = sum(r["status"] == "Accepted" for r in subs) / len(subs)
        if len(subs) < MIN_SUBS or len(users) < MIN_USERS or not (AC_LO <= ac <= AC_HI):
            continue
        by = collections.defaultdict(list)
        for r in subs:
            by[r["user_id"]].append(r)
        rng.shuffle(users)
        n = 0
        for u in users:
            if n >= CAP:
                break
            traj = sorted(by[u], key=lambda r: (int(r["date"]), r["submission_id"]))[: CAP - n]
            for k, r in enumerate(traj, 1):
                rows.append(dict(submission_id=r["submission_id"], problem_id=pid, user_id=u, date=r["date"],
                                 language=r["language"], ext=r["filename_ext"], status=r["status"], attempt=k))
            n += len(traj)
    WORK.mkdir(parents=True, exist_ok=True)
    with open(FULL, "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    con = sqlite3.connect(DB)
    have = {r[0] for r in con.execute("SELECT submission_id FROM code")}
    want = {f"Project_CodeNet/data/{r['problem_id']}/{r['language']}/{r['submission_id']}.{r['ext']}": r
            for r in rows if r["submission_id"] not in have}
    io_want = {f"Project_CodeNet/derived/input_output/data/{p}/{f}" for p in {r["problem_id"] for r in rows}
               for f in ("input.txt", "output.txt")}
    con.execute("CREATE TABLE IF NOT EXISTS sample_io (problem_id TEXT, kind TEXT, text TEXT, "
                "PRIMARY KEY (problem_id, kind))")
    log("rows", len(rows), "to extract", len(want))
    got = io = 0
    with tarfile.open(TAR, "r|gz") as t:
        for m in t:
            if m.name in want and m.isfile():
                r = want[m.name]
                con.execute("INSERT OR REPLACE INTO code VALUES (?, ?)",
                            (r["submission_id"], t.extractfile(m).read().decode("utf-8", errors="replace")))
                got += 1
                if got % 20000 == 0:
                    con.commit(); log("extracted", got)
            elif m.name in io_want and m.isfile():
                parts = m.name.split("/")
                con.execute("INSERT OR REPLACE INTO sample_io VALUES (?, ?, ?)",
                            (parts[-2], parts[-1][:-4], t.extractfile(m).read().decode("utf-8", errors="replace")))
                io += 1
    con.commit()
    con.close()
    d = pd.DataFrame(rows)
    info = dict(problems=int(d["problem_id"].nunique()), submissions=len(d), users=int(d["user_id"].nunique()),
                trajectories=int(d.groupby(["user_id", "problem_id"]).ngroups),
                accepted_share=round(float((d["status"] == "Accepted").mean()), 4),
                users_ge5_problems=int((d.groupby("user_id")["problem_id"].nunique() >= 5).sum()),
                language=d["language"].value_counts().to_dict(), newly_extracted=got,
                problems_with_sample_io=io // 2)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "data_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log(json.dumps(info))


# ---------------------------------------------------------------- data and features
def load_aoj():
    d = pd.read_csv(FULL, dtype=str)
    con = sqlite3.connect(DB)
    code = dict(con.execute("SELECT submission_id, code FROM code"))
    con.close()
    d["code"] = d["submission_id"].map(code)
    d = d[d["code"].notna()].reset_index(drop=True)
    d["y"] = (d["status"] == "Accepted").astype(int)
    d["user"], d["problem"] = d["user_id"], d["problem_id"]
    return d


def load_pck():
    d = pd.read_csv(g.DATA / "submissions.csv", encoding="utf-8-sig", dtype=str)
    d = d.sort_values(["user_id", "problem_id", "submitted_at", "submission_id"]).reset_index(drop=True)
    d["y"] = (d["verdict"] == "AC").astype(int)
    d["user"], d["problem"] = d["user_id"], d["problem_id"]
    d["code"] = [(g.DATA / p).read_text(encoding="utf-8", errors="replace") for p in d["code_path"]]
    link = pd.read_csv(LINK, encoding="utf-8-sig", dtype=str)[["submission_id", "derived_from_ai", "verbatim_ai"]]
    d = d.merge(link, on="submission_id", how="left")
    d["ai"] = d["derived_from_ai"].eq("True").astype(int)
    d["verbatim"] = d["verbatim_ai"].eq("True").astype(int)
    return d


def token_matrix(codes):
    from sklearn.feature_extraction.text import HashingVectorizer
    hv = HashingVectorizer(token_pattern=g.TOKEN_RE, lowercase=False, ngram_range=(1, 2), n_features=2 ** 20,
                           binary=True, norm=None, alternate_sign=False, dtype=np.float32)
    return hv.transform(codes)


def struct_matrix(codes, langs):
    return np.array([g.struct_features(c, l) for c, l in zip(codes, langs)], dtype=float)


def cache(name, fn):
    p = WORK / f"{name}.npz"
    if p.exists():
        z = np.load(p, allow_pickle=True)
        if "sparse" in z.files:
            import scipy.sparse as sp
            return sp.load_npz(WORK / f"{name}_sp.npz")
        return z["x"]
    x = fn()
    import scipy.sparse as sp
    if sp.issparse(x):
        sp.save_npz(WORK / f"{name}_sp.npz", x)
        np.savez(p, sparse=True)
    else:
        np.savez(p, x=x)
    return x


# ---------------------------------------------------------------- models
class TokenSGD:
    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, X, y):
        from sklearn.linear_model import SGDClassifier
        self.clf = SGDClassifier(loss="log_loss", alpha=self.alpha, max_iter=20, tol=1e-4,
                                 random_state=SEED).fit(X, y)
        return self

    def predict(self, X):
        return self.clf.predict_proba(X)[:, 1]


class GB:
    def __init__(self, max_depth, max_iter):
        self.kw = dict(max_depth=max_depth, max_iter=max_iter)

    def fit(self, X, y):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.clf = HistGradientBoostingClassifier(learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0,
                                                  random_state=SEED, **self.kw).fit(X, y)
        return self

    def predict(self, X):
        return self.clf.predict_proba(X)[:, 1]


def rate(train_keys, ytr, test_keys):
    gm = ytr.mean()
    s = pd.DataFrame({"k": train_keys, "y": ytr}).groupby("k")["y"].agg(["sum", "count"])
    r = ((s["sum"] + 2 * gm) / (s["count"] + 2))
    return pd.Series(test_keys).map(r).fillna(gm).to_numpy(float)


def folds(d, setting, seed):
    """Yield (train_idx, test_idx). crossed: test = users and problems of fold k; train excludes both."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
    y = d["y"].to_numpy()
    n = len(d)
    if setting == "random":
        yield from StratifiedKFold(K_OUTER, shuffle=True, random_state=seed).split(np.zeros(n), y)
    elif setting in ("participant", "problem"):
        grp = d["user" if setting == "participant" else "problem"].to_numpy()
        yield from StratifiedGroupKFold(K_OUTER, shuffle=True, random_state=seed).split(np.zeros(n), y, grp)
    elif setting == "crossed":
        rng = np.random.default_rng(seed)
        uf = {u: rng.integers(K_OUTER) for u in d["user"].unique()}
        pf = {p: rng.integers(K_OUTER) for p in d["problem"].unique()}
        fu, fp = d["user"].map(uf).to_numpy(), d["problem"].map(pf).to_numpy()
        for k in range(K_OUTER):
            yield np.where((fu != k) & (fp != k))[0], np.where((fu == k) & (fp == k))[0]


def inner_groups(d, setting):
    return {"random": None, "participant": d["user"].to_numpy(), "problem": d["problem"].to_numpy(),
            "crossed": d["problem"].to_numpy()}[setting]


def choose(model_cls, grid, X, y, groups, seed):
    from sklearn.metrics import log_loss
    from sklearn.model_selection import GroupKFold, StratifiedKFold
    if groups is None:
        sp = list(StratifiedKFold(K_INNER, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
    else:
        sp = list(GroupKFold(K_INNER).split(np.zeros(len(y)), y, groups))
    best = None
    for params in grid:
        oof = np.zeros(len(y))
        for a, b in sp:
            oof[b] = model_cls(**params).fit(X[a], y[a]).predict(X[b])
        ll = log_loss(y, np.clip(oof, 1e-6, 1 - 1e-6))
        if best is None or ll < best[0]:
            best = (ll, params)
    return best[1]


def fit_predict(model, d, Xtok, Xst, tr, te, setting, seed):
    y = d["y"].to_numpy()
    if model == "majority":
        return np.full(len(te), y[tr].mean()), None
    if model == "problem_rate":
        return rate(d["problem"].to_numpy()[tr], y[tr], d["problem"].to_numpy()[te]), None
    if model == "participant_rate":
        return rate(d["user"].to_numpy()[tr], y[tr], d["user"].to_numpy()[te]), None
    ig = inner_groups(d, setting)
    ig = None if ig is None else ig[tr]
    if model == "token_sgd":
        params = choose(TokenSGD, [dict(alpha=a) for a in SGD_ALPHAS], Xtok[tr], y[tr], ig, seed + 7)
        return TokenSGD(**params).fit(Xtok[tr], y[tr]).predict(Xtok[te]), params
    if model == "struct_gb":
        params = choose(GB, GB_GRID, Xst[tr], y[tr], ig, seed + 7)
        return GB(**params).fit(Xst[tr], y[tr]).predict(Xst[te]), params
    raise ValueError(model)


# ---------------------------------------------------------------- metrics
def fast_auc(y, p, w=None):
    if w is None:
        w = np.ones(len(y))
    k = w > 0
    y, p, w = y[k], p[k], w[k]
    wp, wn = w[y == 1].sum(), w[y == 0].sum()
    if wp == 0 or wn == 0:
        return np.nan
    u, inv = np.unique(p, return_inverse=True)
    neg = np.bincount(inv, weights=w * (y == 0), minlength=len(u))
    pos = np.bincount(inv, weights=w * (y == 1), minlength=len(u))
    below = np.cumsum(neg) - neg
    return float(np.sum(pos * (below + 0.5 * neg)) / (wp * wn))


def within_auc(y, p, lab, w=None):
    if w is None:
        w = np.ones(len(y))
    order = np.argsort(lab, kind="stable")
    y, p, lab, w = y[order], p[order], lab[order], w[order]
    cuts = np.flatnonzero(np.r_[True, lab[1:] != lab[:-1], True])
    num = den = 0.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        ww = w[a:b]
        if ww.sum() == 0:
            continue
        v = fast_auc(y[a:b], p[a:b], ww)
        if np.isfinite(v):
            num += v * ww.sum(); den += ww.sum()
    return num / den if den else np.nan


def metric_set(y, p, lab, w=None):
    ww = np.ones(len(y)) if w is None else w
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    ci, cs = g.calibration(y[ww > 0], pc[ww > 0], ww[ww > 0])
    return dict(roc_auc=fast_auc(y, p, ww), within_problem_auc=within_auc(y, p, lab, ww),
                brier=float(np.average((p - y) ** 2, weights=ww)), cal_intercept=ci, cal_slope=cs)


def boot(d_idx_user, d_idx_prob, y, preds, lab, nb, seed):
    """preds: dict name -> p (same rows). Two-way cluster bootstrap; returns name -> metric -> array."""
    rng = np.random.default_rng(seed)
    nu, npb = d_idx_user.max() + 1, d_idx_prob.max() + 1
    out = {k: collections.defaultdict(list) for k in preds}
    for _ in range(nb):
        w = g.twoway_weights(d_idx_user, d_idx_prob, nu, npb, rng)
        for k, p in preds.items():
            for m, v in metric_set(y, p, lab, w).items():
                out[k][m].append(v)
    return {k: {m: np.array(v) for m, v in mm.items()} for k, mm in out.items()}


# ---------------------------------------------------------------- RQ1
MODELS = ["majority", "problem_rate", "participant_rate", "token_sgd", "struct_gb"]
SETTINGS = ["random", "participant", "problem", "crossed"]


def rq1():
    d = load_aoj()
    log("loaded", len(d))
    Xtok = cache("aoj_tok", lambda: token_matrix(d["code"]))
    Xst = cache("aoj_struct", lambda: struct_matrix(d["code"], d["language"]))
    y = d["y"].to_numpy()
    lab = d["problem"].to_numpy()
    preds, params_log = {}, collections.defaultdict(list)
    for setting in SETTINGS:
        for model in MODELS:
            P = np.full((R_REPEATS, len(d)), np.nan)
            for r in range(R_REPEATS):
                seed = SEED + 1000 * r
                for tr, te in folds(d, setting, seed):
                    p, params = fit_predict(model, d, Xtok, Xst, tr, te, setting, seed)
                    P[r, te] = p
                    if params:
                        params_log[f"{setting}|{model}"].append(json.dumps(params))
            preds[(setting, model)] = P
            m = np.nanmean([fast_auc(y[np.isfinite(P[r])], P[r][np.isfinite(P[r])]) for r in range(R_REPEATS)])
            log(setting, model, "ROC-AUC", round(m, 4))
    np.savez_compressed(WORK / "rq1_preds.npz", **{f"{s}|{m}": v for (s, m), v in preds.items()})
    ui = pd.factorize(d["user"])[0]
    pi = pd.factorize(d["problem"])[0]
    rows, diffs = [], []
    for setting in SETTINGS:
        # average over repeats; crossed covers only rows whose user and problem share a fold
        avg = {m: np.nanmean(preds[(setting, m)], axis=0) for m in MODELS}
        keep = np.isfinite(avg["token_sgd"])
        point = {m: metric_set(y[keep], avg[m][keep], lab[keep]) for m in MODELS}
        bs = boot(ui[keep], pi[keep], y[keep], {m: avg[m][keep] for m in MODELS}, lab[keep], B_BOOT, SEED + 5)
        for m in MODELS:
            row = dict(setting=setting, model=m, n=int(keep.sum()))
            for k, v in point[m].items():
                lo, hi = g.ci(bs[m][k])
                row.update({k: round(v, 4), f"{k}_lo": round(lo, 4), f"{k}_hi": round(hi, 4)})
            rows.append(row)
        log("bootstrap done", setting)
    pd.DataFrame(rows).to_csv(OUT / "rq1_performance.csv", index=False)
    # paired differences between settings for the code models (rows present in both settings)
    for a, b in [("problem", "participant"), ("crossed", "participant"), ("participant", "random")]:
        pa = {m: np.nanmean(preds[(a, m)], axis=0) for m in ("token_sgd", "struct_gb")}
        pb = {m: np.nanmean(preds[(b, m)], axis=0) for m in ("token_sgd", "struct_gb")}
        keep = np.isfinite(pa["token_sgd"]) & np.isfinite(pb["token_sgd"])
        both = {f"{m}|a": pa[m][keep] for m in pa} | {f"{m}|b": pb[m][keep] for m in pb}
        bs = boot(ui[keep], pi[keep], y[keep], both, lab[keep], B_BOOT, SEED + 9)
        for m in ("token_sgd", "struct_gb"):
            for k in ("roc_auc", "within_problem_auc", "cal_slope"):
                pt = metric_set(y[keep], pa[m][keep], lab[keep])[k] - metric_set(y[keep], pb[m][keep], lab[keep])[k]
                dd = bs[f"{m}|a"][k] - bs[f"{m}|b"][k]
                lo, hi = g.ci(dd)
                diffs.append(dict(setting_a=a, setting_b=b, model=m, metric=k, diff=round(pt, 4),
                                  lo=round(lo, 4), hi=round(hi, 4), n=int(keep.sum())))
    pd.DataFrame(diffs).to_csv(OUT / "rq1_differences.csv", index=False)
    (OUT / "rq1_params.json").write_text(json.dumps({k: collections.Counter(v) for k, v in params_log.items()},
                                                    indent=1), encoding="utf-8")
    log("rq1 done")


# ---------------------------------------------------------------- RQ2
PCK_ORIGIN_RE = re.compile(r"パソコン甲子園|PC Koshien|PCK", re.I)


def pck_origin_problems(problems):
    out = []
    for p in problems:
        f = CN / "problem_descriptions" / f"{p}.html"
        if f.exists() and PCK_ORIGIN_RE.search(f.read_text(encoding="utf-8", errors="replace")):
            out.append(p)
    return out


def modal(params_file, key):
    c = json.loads(params_file.read_text(encoding="utf-8"))[key]
    return json.loads(max(c, key=c.get))


def pck_boot_rows(pck, preds, label, nb=2000):
    y, lab = pck["y"].to_numpy(), pck["problem"].to_numpy()
    ui, pi = pd.factorize(pck["user"])[0], pd.factorize(pck["problem"])[0]
    bs = boot(ui, pi, y, preds, lab, nb, SEED + 11)
    rows = []
    for k, p in preds.items():
        pt = metric_set(y, p, lab)
        row = dict(analysis=label, model=k, n=len(y), mean_pred=round(float(p.mean()), 4),
                   accepted_share=round(float(y.mean()), 4))
        for m, v in pt.items():
            lo, hi = g.ci(bs[k][m])
            row.update({m: round(v, 4), f"{m}_lo": round(lo, 4), f"{m}_hi": round(hi, 4)})
        rows.append(row)
    return rows


def strata_rows(pck, preds, label, nb=2000):
    """ROC-AUC by provenance stratum and the AI-derived minus other difference (two-way bootstrap)."""
    y = pck["y"].to_numpy()
    ui, pi = pd.factorize(pck["user"])[0], pd.factorize(pck["problem"])[0]
    rng = np.random.default_rng(SEED + 13)
    nu, npb = ui.max() + 1, pi.max() + 1
    rows = []
    for k, p in preds.items():
        for strat, mask in [("ai_derived", pck["ai"].to_numpy() == 1), ("other", pck["ai"].to_numpy() == 0),
                            ("verbatim", pck["verbatim"].to_numpy() == 1),
                            ("ai_edited", (pck["ai"].to_numpy() == 1) & (pck["verbatim"].to_numpy() == 0))]:
            vals = []
            for _ in range(nb):
                w = g.twoway_weights(ui, pi, nu, npb, rng)
                vals.append(fast_auc(y[mask], p[mask], w[mask]))
            lo, hi = g.ci(np.array(vals))
            rows.append(dict(analysis=label, model=k, stratum=strat, n=int(mask.sum()),
                             positives=int(y[mask].sum()), roc_auc=round(fast_auc(y[mask], p[mask]), 4),
                             lo=round(lo, 4), hi=round(hi, 4)))
        a, o = pck["ai"].to_numpy() == 1, pck["ai"].to_numpy() == 0
        diffs = []
        for _ in range(nb):
            w = g.twoway_weights(ui, pi, nu, npb, rng)
            diffs.append(fast_auc(y[a], p[a], w[a]) - fast_auc(y[o], p[o], w[o]))
        lo, hi = g.ci(np.array(diffs))
        rows.append(dict(analysis=label, model=k, stratum="ai_derived_minus_other",
                         roc_auc=round(fast_auc(y[a], p[a]) - fast_auc(y[o], p[o]), 4), lo=round(lo, 4),
                         hi=round(hi, 4)))
    return rows


def rq2():
    d = load_aoj()
    pck = load_pck()
    Xtok = cache("aoj_tok", lambda: token_matrix(d["code"]))
    Xst = cache("aoj_struct", lambda: struct_matrix(d["code"], d["language"]))
    Ptok = token_matrix(pck["code"])
    Pst = struct_matrix(pck["code"], pck["language"])
    y = d["y"].to_numpy()
    tok_p = modal(OUT / "rq1_params.json", "problem|token_sgd")
    gb_p = modal(OUT / "rq1_params.json", "problem|struct_gb")
    perf, strata = [], []
    origin = pck_origin_problems(sorted(d["problem"].unique()))
    sources = {"aoj_all": np.arange(len(d)), "aoj_pck_origin": np.where(d["problem"].isin(origin))[0]}
    for src, idx in sources.items():
        preds = {"token_sgd": TokenSGD(**tok_p).fit(Xtok[idx], y[idx]).predict(Ptok),
                 "struct_gb": GB(**gb_p).fit(Xst[idx], y[idx]).predict(Pst),
                 "majority": np.full(len(pck), y[idx].mean())}
        perf += pck_boot_rows(pck, preds, f"transfer_{src}")
        strata += strata_rows(pck, {k: v for k, v in preds.items() if k != "majority"}, f"transfer_{src}")
        log("transfer", src, len(idx), {k: round(fast_auc(pck['y'].to_numpy(), v), 4) for k, v in preds.items()})
    # PCK-internal reference with the same model classes (unseen participant, 3 repeats)
    yp = pck["y"].to_numpy()
    internal = {}
    for model, X, cls, grid_ in [("token_sgd", Ptok, TokenSGD, [dict(alpha=a) for a in SGD_ALPHAS]),
                                 ("struct_gb", Pst, GB, GB_GRID)]:
        P = np.zeros((R_REPEATS, len(pck)))
        for r in range(R_REPEATS):
            for tr, te in folds(pck, "participant", SEED + 1000 * r):
                params = choose(cls, grid_, X[tr], yp[tr], pck["user"].to_numpy()[tr], SEED + 7)
                P[r, te] = cls(**params).fit(X[tr], yp[tr]).predict(X[te])
        internal[model] = P.mean(0)
    perf += pck_boot_rows(pck, internal, "pck_internal_participant")
    strata += strata_rows(pck, internal, "pck_internal_participant")
    pd.DataFrame(perf).to_csv(OUT / "rq2_transfer.csv", index=False)
    pd.DataFrame(strata).to_csv(OUT / "rq2_provenance_strata.csv", index=False)
    # AOJ control: unseen-problem predictions restricted to AOJ problems inside PCK's per-problem accepted range
    pr = np.load(WORK / "rq1_preds.npz")
    pck_rates = pck.groupby("problem")["y"].mean()
    aoj_rates = d.groupby("problem")["y"].mean()
    inside = aoj_rates[(aoj_rates >= pck_rates.min()) & (aoj_rates <= pck_rates.max())].index
    m = d["problem"].isin(inside).to_numpy()
    ctrl = {}
    for model in ("token_sgd", "struct_gb", "problem_rate"):
        p = np.nanmean(pr[f"problem|{model}"], axis=0)
        ctrl[model] = dict(roc_auc_all=round(fast_auc(y, p), 4), roc_auc_matched=round(fast_auc(y[m], p[m]), 4),
                           within_matched=round(within_auc(y[m], p[m], d["problem"].to_numpy()[m]), 4))
    info = dict(pck_origin_problems=len(origin), pck_origin_submissions=int(len(sources["aoj_pck_origin"])),
                pck_problem_accepted_range=[round(float(pck_rates.min()), 4), round(float(pck_rates.max()), 4)],
                aoj_problems_in_range=int(len(inside)), aoj_submissions_in_range=int(m.sum()),
                token_params=tok_p, gb_params=gb_p, aoj_unseen_problem_control=ctrl)
    (OUT / "rq2_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log("rq2 done", json.dumps(info))


# ---------------------------------------------------------------- explanatory analyses
def explain():
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression
    d = load_aoj()
    Xtok = cache("aoj_tok", lambda: token_matrix(d["code"]))
    Xst = cache("aoj_struct", lambda: struct_matrix(d["code"], d["language"]))
    y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
    out = {}
    # 1. identity probe: predict the problem from each representation (100 random problems, 80/20 split)
    rng = np.random.default_rng(SEED)
    probs = rng.choice(sorted(d["problem"].unique()), 100, replace=False)
    idx = np.where(d["problem"].isin(probs))[0]
    perm = rng.permutation(idx)
    cut = int(0.8 * len(perm))
    tr, te = perm[:cut], perm[cut:]
    probe = {}
    from sklearn.preprocessing import StandardScaler
    for name, X in [("tokens", Xtok), ("structure", Xst)]:
        Xa, Xb = X[tr], X[te]
        if name == "structure":
            sc = StandardScaler().fit(Xa); Xa, Xb = sc.transform(Xa), sc.transform(Xb)
        if name == "tokens":
            from sklearn.linear_model import SGDClassifier
            cols = np.unique(Xa.nonzero()[1])          # hashed columns present in the probe's training rows
            Xa, Xb = Xa[:, cols], Xb[:, cols]
            clf = SGDClassifier(loss="log_loss", alpha=1e-5, max_iter=20, random_state=SEED, n_jobs=4).fit(Xa, lab[tr])
        else:
            clf = LogisticRegression(max_iter=2000, C=1.0).fit(Xa, lab[tr])
        probe[name] = round(float((clf.predict(Xb) == lab[te]).mean()), 4)
    out["identity_probe_accuracy_100_problems"] = probe
    out["identity_probe_chance"] = round(1 / 100, 4)
    log("probe", probe)
    # 2. per-problem unseen-problem ROC-AUC against problem properties
    pr = np.load(WORK / "rq1_preds.npz")
    rows = []
    stmt_len = {}
    for p in d["problem"].unique():
        f = CN / "problem_descriptions" / f"{p}.html"
        stmt_len[p] = len(re.sub(r"<[^>]+>", " ", f.read_text(encoding="utf-8", errors="replace"))) if f.exists() else np.nan
    for model in ("token_sgd", "struct_gb"):
        p_all = np.nanmean(pr[f"problem|{model}"], axis=0)
        per = []
        for q, gi in d.groupby("problem").indices.items():
            yy = y[gi]
            if 0 < yy.sum() < len(yy):
                per.append(dict(problem=q, auc=fast_auc(yy, p_all[gi]), acc=yy.mean(), n=len(gi),
                                users=d["user"].iloc[gi].nunique(), stmt=stmt_len[q],
                                code_len=np.log1p(d["code"].iloc[gi].str.len()).mean()))
        per = pd.DataFrame(per)
        corr = {}
        for col in ("acc", "n", "users", "stmt", "code_len"):
            ok = per[col].notna()
            rho, pv = spearmanr(per.loc[ok, "auc"], per.loc[ok, col])
            boots = []
            for _ in range(1000):
                s = per[ok].sample(frac=1, replace=True, random_state=int(rng.integers(1e9)))
                boots.append(spearmanr(s["auc"], s[col])[0])
            lo, hi = g.ci(np.array(boots))
            corr[col] = dict(rho=round(float(rho), 3), lo=round(lo, 3), hi=round(hi, 3))
        q = per["auc"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3).to_dict()
        rows.append(dict(model=model, problems=len(per), share_above_0_5=round(float((per["auc"] > 0.5).mean()), 3),
                         auc_quantiles=q, spearman=corr))
    out["per_problem_unseen"] = rows
    log("per-problem done")
    # 3. learning curve over the number of training problems (fixed 20% test problems)
    allp = np.array(sorted(d["problem"].unique()))
    rng2 = np.random.default_rng(SEED + 3)
    test_p = rng2.choice(allp, int(0.2 * len(allp)), replace=False)
    pool = np.setdiff1d(allp, test_p)
    te = np.where(d["problem"].isin(test_p))[0]
    tok_p = modal(OUT / "rq1_params.json", "problem|token_sgd")
    gb_p = modal(OUT / "rq1_params.json", "problem|struct_gb")
    curve = []
    for n in (25, 50, 100, 200, 400, 800, len(pool)):
        for r in range(3 if n < len(pool) else 1):
            sel = rng2.choice(pool, n, replace=False)
            tr = np.where(d["problem"].isin(sel))[0]
            for model, X, cls, pp in [("token_sgd", Xtok, TokenSGD, tok_p), ("struct_gb", Xst, GB, gb_p)]:
                p = cls(**pp).fit(X[tr], y[tr]).predict(X[te])
                curve.append(dict(train_problems=n, repeat=r, model=model, train_n=len(tr),
                                  roc_auc=round(fast_auc(y[te], p), 4),
                                  within_problem_auc=round(within_auc(y[te], p, lab[te]), 4)))
        log("curve", n)
    pd.DataFrame(curve).to_csv(OUT / "learning_curve.csv", index=False)
    out["learning_curve_test"] = dict(test_problems=len(test_p), test_submissions=len(te))
    (OUT / "explain.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    log("explain done")


def mixedprep():
    """Inputs for code/aoj_mixed.py: out-of-fold unseen-participant token scores (AOJ from RQ1; PCK refit)."""
    d = load_aoj()
    pr = np.load(WORK / "rq1_preds.npz")
    p = np.clip(np.nanmean(pr["participant|token_sgd"], axis=0), 1e-4, 1 - 1e-4)
    d["score"] = np.log(p / (1 - p))
    rng = np.random.default_rng(SEED + 21)
    keep = rng.choice(sorted(d["problem"].unique()), 50, replace=False)
    d[d["problem"].isin(keep)][["y", "user", "problem", "score"]].to_csv(WORK / "mixed_in_aoj.csv", index=False)
    pck = load_pck()
    X = token_matrix(pck["code"])
    yp = pck["y"].to_numpy()
    P = np.zeros((R_REPEATS, len(pck)))
    for r in range(R_REPEATS):
        for tr, te in folds(pck, "participant", SEED + 1000 * r):
            params = choose(TokenSGD, [dict(alpha=a) for a in SGD_ALPHAS], X[tr], yp[tr],
                            pck["user"].to_numpy()[tr], SEED + 7)
            P[r, te] = TokenSGD(**params).fit(X[tr], yp[tr]).predict(X[te])
    pp = np.clip(P.mean(0), 1e-4, 1 - 1e-4)
    pck["score"] = np.log(pp / (1 - pp))
    pck[["y", "user", "problem", "score"]].to_csv(WORK / "mixed_in_pck.csv", index=False)
    log("mixedprep done")


if __name__ == "__main__":
    {"build": build, "rq1": rq1, "rq2": rq2, "explain": explain, "mixedprep": mixedprep}[sys.argv[1]]()
