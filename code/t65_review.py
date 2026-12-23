"""T65 Amendment 5: analyses requested by an external review, all on existing predictions (no new model or LLM call).

  python code/t65_review.py verdicts   # judge settings without non-hidden-test rejections
  python code/t65_review.py ftcodenet  # fine-tuned all-failure AUC on the 4,000-program sample
  python code/t65_review.py contest    # AI answers passing our own sample run (287 of 341)
  python code/t65_review.py cascade    # global and within-problem cascade with intervals

Per-program tables stay on D:; outputs are aggregates in results/tr_samplepass/review_*.csv.
"""
from __future__ import annotations

import config as C  # data locations (see config.py)

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
OUT = ROOT / "results" / "tr_samplepass"
FT = Path(f"{C.TR_WORK}/ft")
WIN = f"{C.TR_WORK}/contest"
HIDDEN = {"Accepted", "Wrong Answer", "Time Limit Exceeded", "Memory Limit Exceeded", "Runtime Error",
          "Output Limit Exceeded", "Presentation Error", "WA: Presentation Error"}
SEED = 20261223


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def boot(y, lab, user, cols, nb, rng, extra_w=None):
    import aoj_full as A
    import generalization_study as G
    ui, pi = pd.factorize(user)[0], pd.factorize(lab)[0]
    reps = {k: [] for k in cols}
    for _ in range(nb):
        w = G.twoway_weights(ui, pi, ui.max() + 1, pi.max() + 1, rng)
        if extra_w is not None:
            w = w * extra_w
        for k, p in cols.items():
            reps[k].append(A.within_auc(y, p, lab, w))
    return {k: np.array(v, float) for k, v in reps.items()}


def verdicts():
    """Stage-2 rows of the four judge settings, all rejections against hidden-test rejections only."""
    import aoj_full as A
    import generalization_study as G
    meta = {}

    def status(problems):
        for p in set(problems) - set(meta):
            f = A.CN / "metadata" / f"{p}.csv"
            m = pd.read_csv(f, dtype=str, usecols=["submission_id", "status"])
            meta[p] = dict(zip(m["submission_id"], m["status"]))

    rows = []
    settings = [("aoj", [f"aoj_f{k}" for k in range(1, 6)]), ("atcoder", [f"atcoder_f{k}" for k in range(1, 6)]),
                ("aoj to atcoder", ["aoj2atcoder"]), ("atcoder to aoj", ["atcoder2aoj"])]
    for name, parts in settings:
        fr = []
        for part in parts:
            z = np.load(FT / f"stage1_{part}.npz", allow_pickle=True)
            d = pd.DataFrame({k: z[k] for k in ("ids", "y", "problem", "user", "esh", "es", "h")})
            for v in ("code", "stmt"):
                q = np.load(FT / f"pred_{part}_{v}.npz", allow_pickle=True)
                d[f"ft_{v}"] = d["ids"].map(dict(zip(q["ids"].astype(str), q["p"])))
            fr.append(d)
        d = pd.concat(fr, ignore_index=True).dropna()
        status(d["problem"].unique())
        d["status"] = [meta[p].get(s, "?") for p, s in zip(d["problem"], d["ids"])]
        counts = d.loc[d["y"] == 0, "status"].value_counts().to_dict()
        keep = (d["y"] == 1) | d["status"].isin(HIDDEN - {"Accepted"})
        for subset, g in (("all rejections", d), ("hidden-test rejections only", d[keep])):
            y, lab, user = g["y"].to_numpy(), g["problem"].to_numpy(), g["user"].to_numpy()
            cols = {k: g[k].to_numpy(float) for k in ("esh", "es", "h", "ft_code", "ft_stmt")}
            reps = boot(y, lab, user, cols, 300, np.random.default_rng(SEED + 501))
            for k, p in cols.items():
                lo, hi = G.ci(reps[k])
                rows.append(dict(setting=name, subset=subset, model=k, programs=len(g), failures=int((y == 0).sum()),
                                 within_problem_auc=round(A.within_auc(y, p, lab), 4), lo=round(lo, 4), hi=round(hi, 4)))
            dd = reps["ft_stmt"] - reps["esh"]
            lo, hi = G.ci(dd)
            rows.append(dict(setting=name, subset=subset, model="ft_stmt minus esh", programs=len(g),
                             failures=int((y == 0).sum()),
                             within_problem_auc=round(A.within_auc(y, cols["ft_stmt"], lab) - A.within_auc(y, cols["esh"], lab), 4),
                             lo=round(lo, 4), hi=round(hi, 4)))
            log(name, subset, len(g), "done")
        rows.append(dict(setting=name, subset="rejection verdicts", model=json.dumps(counts), programs=len(d),
                         failures=int((d["y"] == 0).sum())))
        pd.DataFrame(rows).to_csv(OUT / "review_verdicts.csv", index=False)


def ftcodenet():
    import aoj_full as A
    import generalization_study as G
    import t65_perspectives as P
    d = P.load()
    rows = []
    for site in ("aoj", "atcoder"):
        g = d[d["site"] == site]
        y, lab = g["y"].to_numpy(), g["problem"].to_numpy()
        cols = {k: g[k].to_numpy(float) for k in ("ft_code", "ft_stmt", "esh")}
        reps = boot(y, lab, g["user"].to_numpy(), cols, 1000, np.random.default_rng(SEED + 502))
        for k, p in cols.items():
            lo, hi = G.ci(reps[k])
            rows.append(dict(setting=site, model=k, programs=len(g), within_problem_auc=round(A.within_auc(y, p, lab), 4),
                             lo=round(lo, 4), hi=round(hi, 4)))
    pd.DataFrame(rows).to_csv(OUT / "review_ft_codenet.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


def contest_items():
    import atc_exec as X
    items = pd.DataFrame([json.loads(line) for line in open(f"{WIN}/items.jsonl", encoding="utf-8")]).drop(columns="code")
    pr = json.load(open(f"{WIN}/predictor.json"))
    for k in ("esh", "es", "h"):
        items[k] = items["id"].map(lambda i: pr.get(i, {}).get(k))
    # amendment of 2026-12-23: an AI answer's history is taken at the answer's own time stamp (t65_histtime.py);
    # the record at the next submission is kept as the sensitivity analysis (review_history_time.csv)
    at = json.load(open(f"{C.TR_WORK}/review/predictor_answertime.json"))
    ai = items["set"] == "ai26"
    for k in ("esh", "h"):
        items.loc[ai, k] = items.loc[ai, "id"].map(lambda i: at[i][k])
    for pv, col in (("openai", "gpt"), ("anthropic", "sonnet"), ("anthropic_flag", "opus")):
        p = {r["id"]: r["p"] for r in map(json.loads, open(f"{C.TR_WORK}/llm/pred_{pv}_contest.jsonl", encoding="utf-8"))}
        dup = items["dup_of"] if "dup_of" in items else pd.Series([None] * len(items))
        items[col] = [p.get(dd if isinstance(dd, str) and dd else i) for i, dd in zip(items["id"], dup)]
    for v in ("code", "stmt"):
        z = np.load(FT / f"pred_all2contest_{v}.npz", allow_pickle=True)
        items[f"ft_{v}"] = items["id"].map(dict(zip(z["ids"].astype(str), z["p"])))
    ex = X.exec_table(f"{WIN}/exec_out.jsonl", "ai26")[["id", "all_pass"]]
    items = items.merge(ex, on="id", how="left")
    return items


def contest():
    import aoj_full as A
    import generalization_study as G
    from sklearn.metrics import roc_auc_score
    items = contest_items()
    ai = items[items["set"] == "ai26"]
    log("AI answers", len(ai), "passing our sample run", int((ai["all_pass"] == 1).sum()))
    cols = ["esh", "es", "h", "ft_code", "ft_stmt", "gpt", "sonnet", "opus"]
    rows = []
    rng = np.random.default_rng(SEED + 503)
    for name, g0 in (("AI answers passing this study's sample run", ai[ai["all_pass"] == 1]),
                     ("AI answers, all 341", ai)):
        for lab_col, lab_name in (("y", "AOJ label"), ("oracle_y", "oracle label")):
            g = g0.dropna(subset=cols)
            y, pb = g[lab_col].astype(int).to_numpy(), g["problem"].to_numpy()
            ui, pi = pd.factorize(g["user"])[0], pd.factorize(pb)[0]
            reps = {c: ([], []) for c in cols}
            for _ in range(2000):
                w = G.twoway_weights(ui, pi, ui.max() + 1, pi.max() + 1, rng)
                for c in cols:
                    p = g[c].to_numpy(float)
                    ok = w[y == 1].sum() > 0 and w[y == 0].sum() > 0
                    reps[c][0].append(roc_auc_score(y, p, sample_weight=w) if ok else np.nan)
                    reps[c][1].append(A.within_auc(y, p, pb, w))
            for c in cols:
                p = g[c].to_numpy(float)
                for kind, k, val in (("pooled AUC", 0, roc_auc_score(y, p)), ("within-problem AUC", 1, A.within_auc(y, p, pb))):
                    lo, hi = G.ci(np.array(reps[c][k], float))
                    rows.append(dict(population=name, label=lab_name, model=c, measure=kind, programs=len(g),
                                     failures=int((y == 0).sum()), problems=int(g["problem"].nunique()),
                                     value=round(float(val), 4), lo=round(float(lo), 4), hi=round(float(hi), 4)))
            log(name, lab_name, "done")
    vc = items.groupby("set")["verdict"].value_counts().rename("n").reset_index()
    vc.to_csv(OUT / "review_contest_verdicts.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "review_contest_ai.csv", index=False)
    r = pd.DataFrame(rows)
    print(r[r.measure == "within-problem AUC"].to_string(index=False))


def cascade_rows(g, base, judges, budgets, setting, nb, rng, popw=None):
    """Global and within-problem budgets; the riskiest programs by `base` go to each judge, flagged if p < 0.5."""
    import generalization_study as G
    n = len(g)
    fail = (g["yy"] == 0).to_numpy()
    lab = g["problem"].to_numpy()
    ui, pi = pd.factorize(g["user"])[0], pd.factorize(lab)[0]
    pw = np.ones(n) if popw is None else popw
    risk = 1 - g[base].to_numpy(float)
    sent = {}
    for b in budgets:
        k = int(round(n * b / 100))
        s = np.zeros(n, bool)
        s[np.argsort(-risk, kind="stable")[:k]] = True
        sent[("global", b)] = s
        s = np.zeros(n, bool)
        for q in np.unique(lab):
            idx = np.flatnonzero(lab == q)
            kq = max(1, int(round(len(idx) * b / 100)))
            s[idx[np.argsort(-risk[idx], kind="stable")[:kq]]] = True
        sent[("within problem", b)] = s

    def realized(w, s, mode):
        """Share of the (weighted) population that was sent: over all programs, or per problem for each program.
        The random comparator sends the same realized share at random (amendment of 2026-12-23)."""
        if mode == "global":
            return np.full(n, (w * s).sum() / w.sum())
        num, den = np.bincount(pi, w * s, pi.max() + 1), np.bincount(pi, w, pi.max() + 1)
        return (num / np.where(den > 0, den, 1))[pi]
    boots = [np.ones(n)] + [G.twoway_weights(ui, pi, ui.max() + 1, pi.max() + 1, rng) for _ in range(nb)]
    rows = []
    for mode_b, s in sent.items():
        mode, b = mode_b
        for jname, jc in list(judges.items()) + [("predictor alone", None)]:
            flag = s & (g[jc].to_numpy(float) < 0.5) if jc else s
            full = (g[jc].to_numpy(float) < 0.5) if jc else None
            vals = []
            for w0 in boots:
                w = w0 * pw
                sh = realized(w, s, mode)
                F = (w * fail).sum()
                rec = (w * (flag & fail)).sum() / F
                prec = (w * (flag & fail)).sum() / max((w * flag).sum(), 1e-12)
                rnd = (w * sh * (full & fail)).sum() / F if jc else np.nan
                vals.append((rec, prec, rnd, rec / rnd if jc and rnd > 0 else np.nan))
            v = np.array(vals)
            r = dict(setting=setting, budget_mode=mode, budget_pct=b, judge=jname, programs=n, failures=int(fail.sum()),
                     budget_realized=round(float((pw * s).sum() / pw.sum()), 4))
            for j, m in enumerate(("recall", "precision", "random_recall", "ratio")):
                lo, hi = G.ci(v[1:, j])
                r[m], r[m + "_lo"], r[m + "_hi"] = round(float(v[0, j]), 4), round(float(lo), 4), round(float(hi), 4)
            rows.append(r)
    return rows


def cascade():
    import t65_llmextra as L
    rows = []
    budgets = (10, 20, 30, 50)
    d = L.load()
    for site in ("aoj", "atcoder"):
        g = d[d["site"] == site].reset_index(drop=True).copy()
        g["yy"] = g["y"]
        rows += cascade_rows(g, "esh", {"gpt-6.2-sol": "gpt-6.2-sol", "claude-sonnet-5-6": "claude-sonnet-5-6"},
                             budgets, f"CodeNet {site}", 1000, np.random.default_rng(SEED + 504), g["w"].to_numpy(float))
        log("cascade", site)
        pd.DataFrame(rows).to_csv(OUT / "review_cascade.csv", index=False)
    items = contest_items()
    J = {"gpt-6.2-sol": "gpt", "claude-sonnet-5-6": "sonnet", "claude-opus-5-6": "opus"}
    pops = [("PCK 2026 submissions", items["set"] == "pck26", "y"), ("PCK 2025 submissions", items["set"] == "pck25", "y"),
            ("AI answers passing this study's sample run, AOJ label", (items["set"] == "ai26") & (items["all_pass"] == 1), "y"),
            ("AI answers, all 341, AOJ label", items["set"] == "ai26", "y")]
    for name, m, lab in pops:
        g = items[m].dropna(subset=["esh", "gpt", "sonnet", "opus"]).reset_index(drop=True).copy()
        g["yy"] = g[lab].astype(int)
        rows += cascade_rows(g, "esh", J, budgets, name, 1000, np.random.default_rng(SEED + 505))
        log("cascade", name)
        pd.DataFrame(rows).to_csv(OUT / "review_cascade.csv", index=False)
    r = pd.DataFrame(rows)
    print(r[(r.budget_pct == 20)][["setting", "budget_mode", "judge", "recall", "precision", "random_recall", "ratio",
                                     "ratio_lo", "ratio_hi"]].to_string(index=False))


def evaluable():
    """Problems that contribute to the within-problem AUC (both outcomes present) in each contest population, the
    AOJ-by-oracle cross-tabulation of the AI answers, and their verdicts by oracle label (aggregate counts only)."""
    items = contest_items()
    pops = [("PCK 2026 submissions", items["set"] == "pck26", "y"), ("PCK 2025 submissions", items["set"] == "pck25", "y"),
            ("AI answers, AOJ label", (items["set"] == "ai26") & (items["all_pass"] == 1), "y"),
            ("AI answers, oracle label", (items["set"] == "ai26") & (items["all_pass"] == 1), "oracle_y")]
    rows = []
    for name, m, lab in pops:
        g = items[m]
        both = g.groupby("problem")[lab].nunique()
        ten = g.groupby("problem")[lab].agg(lambda s: min((s == 1).sum(), (s == 0).sum()) >= 10)
        rows.append(dict(population=name, programs=len(g), problems=int(g["problem"].nunique()),
                         problems_both_outcomes=int((both == 2).sum()), problems_ten_each=int(ten.sum()),
                         programs_in_both=int(g[g["problem"].isin(both[both == 2].index)].shape[0])))
    pd.DataFrame(rows).to_csv(OUT / "review_evaluable_problems.csv", index=False)
    a = items[(items["set"] == "ai26") & (items["all_pass"] == 1)]
    x = pd.crosstab([a["y"], a["verdict"]], a["oracle_y"]).reset_index()
    x.columns = ["aoj_accepted", "aoj_verdict", "oracle_fail", "oracle_pass"]
    x.to_csv(OUT / "review_ai_oracle_crosstab.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False)); print(x.to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] != "perproblem":
        {"verdicts": verdicts, "ftcodenet": ftcodenet, "contest": contest, "cascade": cascade,
         "evaluable": evaluable}[sys.argv[1]]()


def perproblem():
    """Per-problem ROC-AUC on the 4,000-program sample (aggregate per problem) and verdicts of the 287 AI answers."""
    import aoj_full as A
    import t65_perspectives as P
    d = P.load()
    rows = []
    for (site, q), g in d.groupby(["site", "problem"]):
        y = g["y"].to_numpy()
        for c in ("esh", "es", "h", "ft_code", "ft_stmt", "gpt", "claude"):
            rows.append(dict(site=site, problem=q, model=c, n=len(g), auc=round(A.fast_auc(y, g[c].to_numpy(float)), 4)))
    pd.DataFrame(rows).to_csv(OUT / "review_perproblem.csv", index=False)
    it = contest_items()
    ai = it[(it["set"] == "ai26") & (it["all_pass"] == 1)]
    ai["verdict"].value_counts().rename("n").to_csv(OUT / "review_ai287_verdicts.csv")
    print(ai["verdict"].value_counts())


if __name__ == "__main__" and sys.argv[1] == "perproblem":
    perproblem()
