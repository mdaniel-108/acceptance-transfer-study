"""near-duplicate check  between AOJ and PCK 2026 and within AOJ, and the effect of purging.

  python code/aoj_purge.py scan     # counts: PCK x all AOJ; AOJ within problem; exact across problems
  python code/aoj_purge.py effect   # AOJ random / unseen participant with near-duplicate training rows purged

Rule : code with comments and all whitespace removed; character 5-gram TF-IDF; cosine >= 0.90.
At AOJ scale the vocabulary is hashed (2^22 buckets, no sign flipping) and the IDF (smooth, as in scikit-learn) is
computed in a streaming pass over AOJ and PCK together; similarities are computed in chunks.
Pairs are searched for PCK against every AOJ submission, and within each AOJ problem. Across AOJ problems only
exact duplicates of the normalized code are counted (a full pairwise search over 360,598 submissions is not run).
Unseen-problem and crossed folds cannot place a within-problem pair on both sides, so only the random and
unseen-participant settings are re-run with purging (one repeat, the modal RQ1 parameters, paired bootstrap).
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import aoj_full as A  # noqa: E402

OUT, WORK, SEED = A.OUT, A.WORK, A.SEED
THR = 0.90
HV = HashingVectorizer(analyzer="char", ngram_range=(5, 5), n_features=2 ** 22, alternate_sign=False, norm=None)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def norm_code(s):
    return re.sub(r"\s+", "", A.g.strip_comments(str(s)))


def idf_from(texts_iter, n_total):
    df = np.zeros(2 ** 22, dtype=np.int64)
    for chunk in texts_iter:
        X = HV.transform(chunk)
        X.data[:] = 1
        df += np.asarray(X.sum(axis=0)).ravel().astype(np.int64)
    return np.log((1 + n_total) / (1 + df)) + 1


def tfidf(texts, idf):
    X = HV.transform(texts).tocsr().astype(np.float32)
    X = X @ sp.diags(idf.astype(np.float32))
    return normalize(X)


def chunks(seq, k):
    for i in range(0, len(seq), k):
        yield seq[i:i + k]


def scan():
    d = A.load_aoj().reset_index(drop=True)
    pck = A.load_pck().reset_index(drop=True)
    an = d["code"].map(norm_code).tolist()
    pn = pck["code"].map(norm_code).tolist()
    log("normalized", len(an), len(pn))
    idf = idf_from(chunks(an + pn, 20000), len(an) + len(pn))
    log("idf done")
    P = tfidf(pn, idf)
    # ---- PCK x all AOJ
    best = np.zeros(len(pn), dtype=np.float32)
    best_row = np.full(len(pn), -1)
    pairs_pa = []
    for start in range(0, len(an), 20000):
        X = tfidf(an[start:start + 20000], idf)
        S = (P @ X.T).toarray()
        m = S.max(axis=1)
        upd = m > best
        best[upd], best_row[upd] = m[upd], start + S.argmax(axis=1)[upd]
        i, j = np.where(S >= THR - 1e-6)
        pairs_pa += list(zip(i.tolist(), (j + start).tolist()))
    log("pck x aoj done", len(pairs_pa))
    pa = pd.DataFrame(pairs_pa, columns=["pck_row", "aoj_row"])
    np.save(WORK / "purge_pck_aoj_pairs.npy", pa.to_numpy())
    # ---- AOJ within problem
    ai, aj = [], []
    for p, idx in d.groupby("problem").indices.items():
        X = tfidf([an[k] for k in idx], idf)
        S = (X @ X.T).tocoo()
        m = (S.row < S.col) & (S.data >= THR - 1e-6)
        ai += idx[S.row[m]].tolist()
        aj += idx[S.col[m]].tolist()
    ai, aj = np.array(ai), np.array(aj)
    np.save(WORK / "purge_aoj_pairs.npy", np.c_[ai, aj])
    users = d["user"].to_numpy()
    cross_user = users[ai] != users[aj]
    log("aoj within problem done", len(ai))
    # ---- exact across problems
    h = pd.Series([hashlib.sha1(s.encode("utf-8", "ignore")).hexdigest() for s in an])
    g = pd.DataFrame({"h": h, "problem": d["problem"], "user": d["user"]})
    multi = g.groupby("h")["problem"].nunique()
    cross_prob_hashes = multi[multi > 1].index
    n_cross_prob_rows = int(g["h"].isin(cross_prob_hashes).sum())
    trivial = g[g["h"].isin(cross_prob_hashes)]
    lens = pd.Series(an)[g["h"].isin(cross_prob_hashes)].str.len()
    res = dict(
        rule="comments and whitespace removed; char 5-gram TF-IDF (hashed 2^22, streaming smooth IDF over AOJ+PCK); cosine >= 0.90",
        aoj_n=len(an), pck_n=len(pn),
        pck_vs_aoj=dict(
            pairs=int(len(pa)),
            pck_submissions_with_aoj_near_duplicate=int(pa["pck_row"].nunique()),
            pck_problems_involved=int(pck.loc[pa["pck_row"].unique(), "problem"].nunique()) if len(pa) else 0,
            aoj_submissions_involved=int(pa["aoj_row"].nunique()),
            aoj_problems_involved=int(d.loc[pa["aoj_row"].unique(), "problem"].nunique()) if len(pa) else 0,
            best_similarity_quantiles={q: round(float(np.quantile(best, q)), 4) for q in (0.5, 0.9, 0.99, 1.0)},
            pck_submissions_best_at_least={t: int((best >= t).sum()) for t in (0.5, 0.7, 0.8, 0.9)},
        ),
        aoj_within_problem=dict(
            pairs=int(len(ai)), pairs_between_different_users=int(cross_user.sum()),
            submissions_in_a_pair=int(len(np.unique(np.r_[ai, aj]))),
            submissions_in_a_cross_user_pair=int(len(np.unique(np.r_[ai[cross_user], aj[cross_user]]))),
            problems_with_a_cross_user_pair=int(d.loc[np.unique(ai[cross_user]), "problem"].nunique()),
        ),
        aoj_exact_across_problems=dict(
            distinct_codes_in_more_than_one_problem=int(len(cross_prob_hashes)),
            submissions_involved=n_cross_prob_rows,
            median_normalized_length=float(lens.median()) if len(lens) else 0.0,
            users_involved=int(trivial["user"].nunique()),
        ),
    )
    (OUT / "near_duplicates.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    log(json.dumps(res))


def effect():
    d = A.load_aoj().reset_index(drop=True)
    pairs = np.load(WORK / "purge_aoj_pairs.npy")
    users = d["user"].to_numpy()
    ai, aj = pairs[:, 0], pairs[:, 1]
    keep = users[ai] != users[aj]
    ai, aj = ai[keep], aj[keep]
    nbr = collections.defaultdict(list)
    for a, b in zip(ai, aj):
        nbr[a].append(b)
        nbr[b].append(a)
    Xtok = A.cache("aoj_tok", lambda: A.token_matrix(d["code"]))
    Xst = A.cache("aoj_struct", lambda: A.struct_matrix(d["code"], d["language"]))
    y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
    rows, purged_log = [], {}
    for setting in ("random", "participant"):
        tok_p = A.modal(OUT / "rq1_params.json", f"{setting}|token_sgd")
        gb_p = A.modal(OUT / "rq1_params.json", f"{setting}|struct_gb")
        preds = {k: np.full(len(d), np.nan) for k in ("token", "token purged", "structure", "structure purged")}
        purged = []
        for tr, te in A.folds(d, setting, SEED):
            te_set = set(te.tolist())
            bad = {b for a in te.tolist() for b in nbr.get(a, ()) if b not in te_set}
            trp = np.array([k for k in tr if k not in bad])
            purged.append(len(tr) - len(trp))
            preds["token"][te] = A.TokenSGD(**tok_p).fit(Xtok[tr], y[tr]).predict(Xtok[te])
            preds["token purged"][te] = A.TokenSGD(**tok_p).fit(Xtok[trp], y[trp]).predict(Xtok[te])
            preds["structure"][te] = A.GB(**gb_p).fit(Xst[tr], y[tr]).predict(Xst[te])
            preds["structure purged"][te] = A.GB(**gb_p).fit(Xst[trp], y[trp]).predict(Xst[te])
            log(setting, "fold", len(tr), len(trp))
        purged_log[setting] = dict(training_rows_purged_per_fold_mean=float(np.mean(purged)),
                                   training_rows_per_fold_mean=float(len(d) * 0.8))
        bs = A.boot(pd.factorize(d["user"])[0], pd.factorize(d["problem"])[0], y, preds, lab, 500, SEED + 31)
        for k, p in preds.items():
            lo, hi = A.g.ci(bs[k]["roc_auc"])
            rows.append(dict(setting=setting, model=k, kind="level", roc_auc=round(A.fast_auc(y, p), 4),
                             lo=round(lo, 4), hi=round(hi, 4)))
        for base in ("token", "structure"):
            diff = bs[f"{base} purged"]["roc_auc"] - bs[base]["roc_auc"]
            lo, hi = A.g.ci(diff)
            rows.append(dict(setting=setting, model=f"{base}: purged minus not purged", kind="difference",
                             roc_auc=round(A.fast_auc(y, preds[f"{base} purged"]) - A.fast_auc(y, preds[base]), 4),
                             lo=round(lo, 4), hi=round(hi, 4)))
        log(rows[-6:])
    pd.DataFrame(rows).to_csv(OUT / "near_duplicate_purge.csv", index=False)
    info = json.loads((OUT / "near_duplicates.json").read_text(encoding="utf-8"))
    info["purge_effect"] = dict(repeats=1, bootstrap_replicates=500, parameters="modal RQ1 choice per setting",
                                **purged_log)
    (OUT / "near_duplicates.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log("effect done")


if __name__ == "__main__":
    {"scan": scan, "effect": effect}[sys.argv[1]]()
