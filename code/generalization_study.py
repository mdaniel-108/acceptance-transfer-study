"""Generalization study on the PCK 2026 research session 

Question: does a model that predicts whether a submission is accepted still
work when the participant, or the problem, is unfamiliar?

Reads the 2026 judge dataset (the contest judge dataset, not released) and
writes ONLY aggregate, anonymous outputs (metrics, intervals, counts) to
results/contest_generalization/. No code, IDs or per-submission rows are
written.

The contribution is the evaluation protocol, not a model. The models are
deliberately simple:
- token_lr: logistic regression on code-token unigrams and bigrams
            (identifiers, keywords, numbers, operators);
- struct_gb: histogram gradient boosting on 22 structural features
             (size, control-flow counts, nesting, functions, library use,
             language).
Baselines: majority class, per-problem base rate, per-participant base rate.

Protocol
- Unit: one judge submission (1,047). Outcome: verdict == AC.
- Settings, each grouped stratified 5-fold CV repeated R times:
    random      rows at random (reference; ignores all grouping)
    trajectory  participant x problem trajectories held out
    participant whole participants held out
    problem     whole problems held out
  "+nd": the same folds, but training rows that are near-duplicates of any
  test row are purged (char 5-gram TF-IDF cosine >= 0.90 on comment- and
  whitespace-stripped code). Merging groups through near-duplicate links was
  rejected: 20 cross-problem pairs collapse the 13 problems into 5 groups.
- Everything fitted (vocabulary, hyperparameters, threshold, base rates) is
  fitted inside the outer training fold. Hyperparameters by inner grouped
  3-fold CV (same key as the outer setting) on log loss; the decision
  threshold maximises MCC on the inner out-of-fold predictions.
- Out-of-fold probabilities and thresholds are averaged per submission over
  the R repeats; metrics are computed on these pooled predictions.
- Intervals: percentile two-way cluster bootstrap (participants and problems
  resampled independently, each submission weighted by the product of the two
  multiplicities), B resamples, shared across settings and models so that all
  differences are paired.

Usage: python code/generalization_study.py [--jobs 16] [--boot 2000]
"""
from __future__ import annotations

import argparse
import json
import re
import time
from itertools import product
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, log_loss,
                             matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import MaxAbsScaler

DATA = Path(config.PCK_DATA)
OUT = Path(__file__).resolve().parents[1] / "results" / "contest_generalization"
ND_THRESHOLD = 0.90
R_REPEATS = 5
K_OUTER, K_INNER = 5, 3
B_BOOT = 2000
SEED = 20261119
EPS = 1e-6

TOKEN_RE = r"[A-Za-z_][A-Za-z0-9_]*|\d+|==|!=|<=|>=|&&|\|\||<<|>>|\+\+|--|[^\sA-Za-z0-9_]"
LR_GRID = [dict(C=c) for c in (0.1, 1.0, 10.0)]
GB_GRID = [dict(max_depth=d, max_iter=n) for d, n in product((2, 3), (100, 300))]
MODELS = ["majority", "problem_rate", "participant_rate", "token_lr", "struct_gb"]
SETTINGS = ["random", "trajectory", "participant", "problem",
            "trajectory+nd", "participant+nd", "problem+nd"]
METRICS = ["roc_auc", "pr_auc", "mcc", "brier", "within_problem_auc", "cal_intercept", "cal_slope"]


# ---------------------------------------------------------------- data
def load(root: Path) -> pd.DataFrame:
    d = pd.read_csv(root / "submissions.csv", encoding="utf-8-sig")
    d = d.sort_values(["user_id", "problem_id", "submitted_at", "submission_id"]).reset_index(drop=True)
    d["y"] = (d["verdict"] == "AC").astype(int)
    d["user"] = d["user_id"].astype(str)
    d["problem"] = d["problem_id"].astype(str)
    d["traj"] = d["user"] + "|" + d["problem"]
    d["code"] = [(root / p).read_text(encoding="utf-8", errors="replace") for p in d["code_path"]]
    return d[["user", "problem", "traj", "language", "verdict", "code", "y"]]


def strip_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    return re.sub(r"//[^\n]*", "", src)


STRUCT_NAMES = ["log_chars", "log_lines", "n_for", "n_while", "n_if", "n_else", "n_switch",
                "n_return", "n_break_continue", "max_brace_depth", "n_functions", "n_arrays",
                "uses_sort", "uses_map_set", "uses_queue_stack", "uses_vector_list",
                "uses_long", "uses_double", "uses_fast_io", "comment_share",
                "lang_c", "lang_java"]


def struct_features(code: str, lang: str) -> list[float]:
    body = strip_comments(code)
    cnt = lambda pat: len(re.findall(pat, body))
    depth = mx = 0
    for ch in body:
        if ch == "{":
            depth += 1; mx = max(mx, depth)
        elif ch == "}":
            depth = max(depth - 1, 0)
    funcs = cnt(r"\b[A-Za-z_][\w<>,\[\]\s\*&]*\s+[A-Za-z_]\w*\s*\([^;{}]*\)\s*(?:throws\s+[\w,\s]+)?\{")
    return [np.log1p(len(code)), np.log1p(code.count("\n") + 1), cnt(r"\bfor\b"), cnt(r"\bwhile\b"),
            cnt(r"\bif\b"), cnt(r"\belse\b"), cnt(r"\bswitch\b"), cnt(r"\breturn\b"),
            cnt(r"\b(?:break|continue)\b"), mx, funcs, cnt(r"\[[^\]]*\]"),
            int(bool(re.search(r"\bsort\b|Arrays\.sort|Collections\.sort|qsort", body))),
            int(bool(re.search(r"\b(?:map|set|unordered_map|unordered_set|HashMap|TreeMap|HashSet|TreeSet)\b", body))),
            int(bool(re.search(r"\b(?:queue|stack|deque|priority_queue|PriorityQueue|ArrayDeque)\b", body))),
            int(bool(re.search(r"\b(?:vector|ArrayList|List)\b", body))),
            int(bool(re.search(r"\blong\b", body))), int(bool(re.search(r"\bdouble\b", body))),
            int(bool(re.search(r"sync_with_stdio|BufferedReader|StreamTokenizer|getchar", body))),
            1 - len(body) / max(len(code), 1), int(lang == "C"), int(lang == "Java")]


def near_dup_pairs(d: pd.DataFrame, thr: float):
    norm = d["code"].map(lambda s: re.sub(r"\s+", "", strip_comments(s)))
    X = TfidfVectorizer(analyzer="char", ngram_range=(5, 5)).fit_transform(norm)
    S = (X @ X.T).tocoo()
    m = (S.row < S.col) & (S.data >= thr - 1e-9)
    return S.row[m], S.col[m]


def merged_group_count(base, i, j) -> int:
    codes = pd.factorize(base)[0]
    n = len(base)
    A = coo_matrix((np.ones(n + len(i)), (np.r_[np.arange(n), i], np.r_[n + codes, j])),
                   shape=(n + codes.max() + 1,) * 2)
    return int(len(np.unique(connected_components(A, directed=False)[1][:n])))


# ---------------------------------------------------------------- models
class RateModel:
    """Smoothed training base rate per key (unseen key -> global rate)."""

    def __init__(self, key):
        self.key = key

    def fit(self, d):
        self.g = d["y"].mean()
        if self.key:
            s = d.groupby(self.key)["y"].agg(["sum", "count"])
            self.r = ((s["sum"] + 2 * self.g) / (s["count"] + 2)).to_dict()
        return self

    def predict(self, d):
        if not self.key:
            return np.full(len(d), self.g)
        return d[self.key].map(self.r).fillna(self.g).to_numpy(float)


class TokenLR:
    def __init__(self, C):
        self.C = C

    def fit(self, d):
        self.vec = CountVectorizer(token_pattern=TOKEN_RE, lowercase=False, ngram_range=(1, 2),
                                   min_df=2, max_features=20000, binary=True, dtype=np.float32)
        self.sc = MaxAbsScaler()
        X = self.sc.fit_transform(self.vec.fit_transform(d["code"]))
        self.clf = LogisticRegression(C=self.C, solver="liblinear", max_iter=5000).fit(X, d["y"])
        return self

    def predict(self, d):
        return self.clf.predict_proba(self.sc.transform(self.vec.transform(d["code"])))[:, 1]


class StructGB:
    def __init__(self, max_depth, max_iter):
        self.kw = dict(max_depth=max_depth, max_iter=max_iter)

    def fit(self, d):
        self.clf = HistGradientBoostingClassifier(learning_rate=0.05, min_samples_leaf=10,
                                                  l2_regularization=1.0, random_state=SEED, **self.kw)
        self.clf.fit(np.stack(d["struct"].to_numpy()), d["y"])
        return self

    def predict(self, d):
        return self.clf.predict_proba(np.stack(d["struct"].to_numpy()))[:, 1]


def make(model, params):
    return {"majority": lambda: RateModel(None), "problem_rate": lambda: RateModel("problem"),
            "participant_rate": lambda: RateModel("user"), "token_lr": lambda: TokenLR(**params),
            "struct_gb": lambda: StructGB(**params)}[model]()


def grid(model):
    return {"token_lr": LR_GRID, "struct_gb": GB_GRID}.get(model, [None])


def splitter(groups, y, k, seed):
    if groups is None:
        return StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)
    return StratifiedGroupKFold(min(k, len(np.unique(groups))), shuffle=True,
                                random_state=seed).split(np.zeros(len(y)), y, groups)


def best_threshold(y, p):
    cand = np.unique(np.quantile(p, np.linspace(0, 1, 201)))
    best, bt = -2.0, 0.5
    for t in cand:
        yh = (p >= t).astype(int)
        m = matthews_corrcoef(y, yh) if 0 < yh.sum() < len(yh) else 0.0
        if m > best + 1e-12:
            best, bt = m, t
    return float(bt)


def fit_fold(train, test, gtrain, model, seed):
    ytr = train["y"].to_numpy()
    inner = list(splitter(gtrain, ytr, K_INNER, seed + 7))
    best = None
    for params in grid(model):
        oof = np.zeros(len(train))
        for a, b in inner:
            oof[b] = make(model, params).fit(train.iloc[a]).predict(train.iloc[b])
        ll = log_loss(ytr, np.clip(oof, EPS, 1 - EPS))
        if best is None or ll < best[0]:
            best = (ll, params, oof)
    _, params, oof = best
    return make(model, params).fit(train).predict(test), best_threshold(ytr, oof), params


def run_cv(d, groups, seed, model, nd_adj=None):
    y = d["y"].to_numpy()
    prob, thr, chosen, purged = np.full(len(d), np.nan), np.full(len(d), np.nan), [], 0
    for a, b in splitter(groups, y, K_OUTER, seed):
        if nd_adj is not None:
            bad = np.zeros(len(d), bool)
            for t in b:
                bad[nd_adj[t]] = True
            purged += int(bad[a].sum())
            a = a[~bad[a]]
        p, t, params = fit_fold(d.iloc[a], d.iloc[b], None if groups is None else groups[a], model, seed)
        prob[b], thr[b] = p, t
        chosen.append(json.dumps(params))
    return prob, thr, chosen, purged


# ---------------------------------------------------------------- metrics
def logit_fit(X, y, w, iters=100):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        mu = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        H = (X * (w * mu * (1 - mu))[:, None]).T @ X + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (w * (y - mu)))
        b += step
        if np.abs(step).max() < 1e-9:
            break
    return b


def calibration(y, p, w):
    lp = np.log(p / (1 - p))
    slope = np.nan if np.ptp(lp) < 1e-9 else logit_fit(np.c_[np.ones_like(lp), lp], y, w)[1]
    a = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(a + lp)))
        g = np.sum(w * (y - mu))
        a += g / max(np.sum(w * mu * (1 - mu)), 1e-12)
        if abs(g) < 1e-10:
            break
    return float(a), float(slope)


def wp_auc(y, p, w, lab):
    num = den = 0.0
    for q in np.unique(lab):
        m = lab == q
        if len(np.unique(y[m])) == 2:
            ww = w[m].sum()
            num += ww * roc_auc_score(y[m], p[m], sample_weight=w[m]); den += ww
    return num / den if den else np.nan


def wmetrics(y, p, yh, w, lab):
    k = w > 0
    y, p, yh, w, lab = y[k], p[k], yh[k], w[k], lab[k]
    if len(np.unique(y)) < 2:
        return None
    ci, cs = calibration(y, np.clip(p, EPS, 1 - EPS), w)
    return dict(roc_auc=roc_auc_score(y, p, sample_weight=w),
                pr_auc=average_precision_score(y, p, sample_weight=w),
                mcc=matthews_corrcoef(y, yh, sample_weight=w) if len(np.unique(yh)) > 1 else 0.0,
                brier=float(np.average((p - y) ** 2, weights=w)),
                within_problem_auc=wp_auc(y, p, w, lab), cal_intercept=ci, cal_slope=cs)


def twoway_weights(ui, pi, nu, npb, rng):
    mu = np.bincount(rng.integers(0, nu, nu), minlength=nu)
    mp = np.bincount(rng.integers(0, npb, npb), minlength=npb)
    return (mu[ui] * mp[pi]).astype(float)


def ci(a):
    a = a[np.isfinite(a)]
    return (np.nan, np.nan) if len(a) == 0 else tuple(np.percentile(a, [2.5, 97.5]))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--jobs", type=int, default=16)
    ap.add_argument("--boot", type=int, default=B_BOOT)
    ap.add_argument("--repeats", type=int, default=R_REPEATS)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    d = load(Path(args.data))
    d["struct"] = [np.array(struct_features(c, l), float) for c, l in zip(d["code"], d["language"])]
    y, lab = d["y"].to_numpy(), d["problem"].to_numpy()

    ni, nj = near_dup_pairs(d, ND_THRESHOLD)
    nd_adj = [[] for _ in range(len(d))]
    for a, b in zip(ni, nj):
        nd_adj[a].append(b); nd_adj[b].append(a)
    nd_adj = [np.array(v, dtype=int) for v in nd_adj]
    base = {"random": None, "trajectory": d["traj"].to_numpy(),
            "participant": d["user"].to_numpy(), "problem": d["problem"].to_numpy()}

    jobs = [(s, r, m) for s in SETTINGS for r in range(args.repeats) for m in MODELS]

    def run(job):
        s, r, m = job
        return job, run_cv(d, base[s.replace("+nd", "")], SEED + 1000 * r, m,
                           nd_adj if s.endswith("+nd") else None)

    res = Parallel(n_jobs=args.jobs)(delayed(run)(j) for j in jobs)
    print(f"CV done in {time.time() - t0:.0f}s", flush=True)

    acc, spread, chosen, purged = {}, [], [], {}
    for (s, r, m), (p, t, ch, pg) in res:
        acc.setdefault((s, m), []).append((p, t))
        spread.append(dict(setting=s, model=m, repeat=r,
                           **wmetrics(y, p, (p >= t).astype(int), np.ones(len(y)), lab)))
        chosen += [dict(setting=s, model=m, params=c) for c in ch]
        purged.setdefault(s, []).append(pg)
    pooled = {}
    for k, lst in acc.items():
        P = np.mean([a for a, _ in lst], 0); T = np.mean([b for _, b in lst], 0)
        pooled[k] = (P, (P >= T).astype(int))
    keys = [(s, m) for s in SETTINGS for m in MODELS]
    ones = np.ones(len(y))
    point = {k: wmetrics(y, pooled[k][0], pooled[k][1], ones, lab) for k in keys}

    ui, uu = pd.factorize(d["user"]); pi, pp = pd.factorize(d["problem"])
    rng = np.random.default_rng(SEED)
    boot = {k: [] for k in keys}; skipped = 0
    for _ in range(args.boot):
        w = twoway_weights(ui, pi, len(uu), len(pp), rng)
        vals = {k: wmetrics(y, pooled[k][0], pooled[k][1], w, lab) for k in keys}
        if any(v is None for v in vals.values()):
            skipped += 1; continue
        for k in keys:
            boot[k].append([vals[k][m] for m in METRICS])
    boot = {k: np.array(v) for k, v in boot.items()}
    print(f"bootstrap done in {time.time() - t0:.0f}s (skipped {skipped})", flush=True)

    rows = []
    for k in keys:
        row = dict(setting=k[0], model=k[1])
        for i, met in enumerate(METRICS):
            row[met] = point[k][met]; row[met + "_lo"], row[met + "_hi"] = ci(boot[k][:, i])
        rows.append(row)
    perf = pd.DataFrame(rows)
    perf.to_csv(out / "performance.csv", index=False, float_format="%.4f")

    pairs = [("trajectory", "random"), ("participant", "trajectory"), ("problem", "trajectory"),
             ("problem", "participant"), ("trajectory+nd", "trajectory"),
             ("participant+nd", "participant"), ("problem+nd", "problem")]
    drows = []
    for a, b in pairs:
        for m in MODELS:
            for i, met in enumerate(METRICS):
                diff = boot[(a, m)][:, i] - boot[(b, m)][:, i]
                lo, hi = ci(diff)
                drows.append(dict(setting_a=a, setting_b=b, model=m, metric=met,
                                  diff=point[(a, m)][met] - point[(b, m)][met], lo=lo, hi=hi,
                                  share_boot_gt0=float(np.mean(diff[np.isfinite(diff)] > 0))))
    pd.DataFrame(drows).to_csv(out / "setting_differences.csv", index=False, float_format="%.4f")

    rrows = []
    for s in SETTINGS:
        for i, met in enumerate(["roc_auc", "pr_auc", "mcc", "brier", "within_problem_auc"]):
            vals = {m: point[(s, m)][met] for m in MODELS}
            low = met == "brier"
            order = sorted(MODELS, key=lambda m: vals[m], reverse=not low)
            B = np.stack([boot[(s, m)][:, METRICS.index(met)] for m in MODELS], 1)
            best = np.argmin(B, 1) if low else np.nanargmax(np.nan_to_num(B, nan=-9), 1)
            tl, sg, pr = (B[:, MODELS.index(x)] for x in ("token_lr", "struct_gb", "problem_rate"))
            bc = np.minimum(tl, sg) if low else np.maximum(tl, sg)
            rrows.append(dict(setting=s, metric=met, ranking=" > ".join(order),
                              **{f"p_best_{m}": float(np.mean(best == j)) for j, m in enumerate(MODELS)},
                              token_minus_struct=vals["token_lr"] - vals["struct_gb"],
                              token_minus_struct_lo=ci(tl - sg)[0], token_minus_struct_hi=ci(tl - sg)[1],
                              bestcode_minus_problem_rate=(min if low else max)(vals["token_lr"], vals["struct_gb"]) - vals["problem_rate"],
                              bestcode_minus_problem_rate_lo=ci(bc - pr)[0], bestcode_minus_problem_rate_hi=ci(bc - pr)[1]))
    pd.DataFrame(rrows).to_csv(out / "model_rankings.csv", index=False, float_format="%.4f")

    pd.DataFrame(spread).groupby(["setting", "model"])[METRICS].agg(["min", "max"]).to_csv(
        out / "repeat_spread.csv", float_format="%.4f")
    pd.DataFrame(chosen).groupby(["setting", "model", "params"]).size().rename("n_outer_folds").to_csv(
        out / "chosen_hyperparameters.csv")

    g = d.groupby
    proto = {
        "data": "PCK 2026 judge dataset, the contest judge dataset (not released)",
        "submissions": int(len(d)), "accepted": int(y.sum()), "accept_rate": round(float(y.mean()), 4),
        "participants": int(d["user"].nunique()), "problems": int(d["problem"].nunique()),
        "trajectories": int(d["traj"].nunique()),
        "verdicts": d["verdict"].value_counts().to_dict(), "languages": d["language"].value_counts().to_dict(),
        "submissions_per_participant_min_median_max": [float(x) for x in g("user").size().quantile([0, .5, 1])],
        "submissions_per_problem_min_median_max": [float(x) for x in g("problem").size().quantile([0, .5, 1])],
        "problem_accept_rate_min_max": [round(float(x), 4) for x in g("problem")["y"].mean().agg(["min", "max"])],
        "participant_accept_rate_min_max": [round(float(x), 4) for x in g("user")["y"].mean().agg(["min", "max"])],
        "outer_cv": f"stratified (grouped) {K_OUTER}-fold, {args.repeats} repeats",
        "inner_cv": f"grouped stratified {K_INNER}-fold on the training fold, same key; log loss; MCC threshold",
        "token_lr": {"tokens": TOKEN_RE, "ngrams": [1, 2], "min_df": 2, "max_features": 20000,
                     "binary": True, "scaling": "MaxAbs", "grid": LR_GRID},
        "struct_gb": {"features": STRUCT_NAMES, "grid": GB_GRID,
                      "fixed": "learning_rate 0.05, min_samples_leaf 10, l2 1.0"},
        "base_rate_smoothing": "(successes + 2*global)/(n + 2); unseen key -> global training rate",
        "bootstrap": {"B": args.boot, "scheme": "two-way participant x problem (pigeonhole)",
                      "skipped_single_class": skipped},
        "near_duplicates": {
            "rule": "char 5-gram TF-IDF cosine >= 0.90, comments and whitespace removed",
            "pairs": int(len(ni)), "submissions_with_a_near_duplicate": int(len(np.unique(np.r_[ni, nj]))),
            "pairs_with_different_label": int((y[ni] != y[nj]).sum()),
            **{f"pairs_across_{k}": int((base[k][ni] != base[k][nj]).sum())
               for k in ("trajectory", "participant", "problem")},
            "groups_if_merged_instead_of_purged": {k: merged_group_count(base[k], ni, nj)
                                                   for k in ("trajectory", "participant", "problem")},
            "training_rows_purged_per_repeat_mean": {s: float(np.mean(v)) for s, v in purged.items() if s.endswith("+nd")},
        },
        "runtime_s": round(time.time() - t0),
    }
    (out / "dataset_protocol.json").write_text(json.dumps(proto, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(perf[["setting", "model", "roc_auc", "roc_auc_lo", "roc_auc_hi", "pr_auc", "mcc", "brier",
                "within_problem_auc", "cal_slope"]].to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
