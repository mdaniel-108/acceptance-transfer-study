"""T65 amendment 3: several perspectives on the 4,000 judged CodeNet programs (protocol entry 2026-12-23, 11:50).

  python code/t65_perspectives.py

Free: subgroups, operating points and curves, calibration, agreement and ensemble, error analysis of the reasons,
cost, spread over problems. Paid (already run): repeatability, prompt ablation, reasoning effort.
Output: results/tr_samplepass/perspectives_*.csv (aggregates). Local data on D:.
"""
from __future__ import annotations

import config as C  # data locations (see config.py)

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import aoj_full as A  # noqa: E402
import t65_llmjudge as J  # noqa: E402

W = Path(f"{C.TR_WORK}/llm")
OUT = ROOT / "results" / "tr_samplepass"
SEED = 20261223
NB = 300
MODELS = {"history predictor": "esh", "execution + structure": "es", "history only": "h",
          "fine-tuned, code only": "ft_code", "fine-tuned, statement + code": "ft_stmt",
          "gpt-6.2-sol": "gpt", "claude-sonnet-5-6": "claude", "gpt + claude average": "ens"}


def preds(key):
    return {r["id"]: r for r in map(json.loads, open(W / f"pred_{key}.jsonl", encoding="utf-8"))}


def load():
    rows = [json.loads(line) for line in open(W / "sample.jsonl", encoding="utf-8")][1:]
    d = pd.DataFrame(rows)
    d["length"] = d["code"].str.len()
    d = d.drop(columns="code")
    for pv, col in (("openai", "gpt"), ("anthropic", "claude")):
        p = preds(f"{pv}_full")
        d[col] = d["id"].map(lambda i: p[i]["p"])
        d[col + "_text"] = d["id"].map(lambda i: p[i]["text"])
        d[col + "_tok"] = d["id"].map(lambda i: (p[i].get("in_tok") or 0, p[i].get("out_tok") or 0))
    d["ens"] = (d["gpt"] + d["claude"]) / 2
    for v in ("code", "stmt"):
        mp = {}
        for s in ("aoj", "atcoder"):
            for k in range(1, 6):
                z = np.load(f"{C.TR_WORK}/ft/pred_{s}_f{k}_{v}.npz", allow_pickle=True)
                mp.update(zip(z["ids"].astype(str), z["p"]))
        d[f"ft_{v}"] = d["id"].map(mp)
    # metadata: verdict, date, problem acceptance share, earlier submissions of the submitter on the site
    plist = pd.read_csv(A.CN / "metadata" / "problem_list.csv").set_index("id")
    meta = []
    for site, ds in (("aoj", "AIZU"), ("atcoder", "AtCoder")):
        for p in plist.index[plist["dataset"] == ds]:
            f = A.CN / "metadata" / f"{p}.csv"
            if f.exists():
                m = pd.read_csv(f, dtype=str, usecols=["submission_id", "problem_id", "user_id", "date", "status"])
                m["site"] = site
                meta.append(m)
    m = pd.concat(meta, ignore_index=True)
    m["date"] = m["date"].astype(float)
    acc = m.groupby("problem_id")["status"].apply(lambda s: (s == "Accepted").mean())
    m = m.sort_values(["site", "user_id", "date", "submission_id"])
    m["earlier"] = m.groupby(["site", "user_id"]).cumcount()
    mi = m.set_index("submission_id")
    d["status"] = d["id"].map(mi["status"])
    d["year"] = d["id"].map(mi["date"]).map(lambda t: pd.Timestamp(t, unit="s").year)
    d["earlier"] = d["id"].map(mi["earlier"])
    d["acceptance"] = d["problem"].map(acc)
    d["contest_type"] = d["problem"].map(plist["name"]).map(
        lambda n: next((k for k, s in (("ABC", "Beginner"), ("ARC", "Regular"), ("AGC", "Grand")) if s in str(n)), "other"))
    # inclusion weight: population programs of the (problem, outcome) cell over the 10 drawn
    cnt = {}
    for s in ("aoj", "atcoder"):
        for k in range(1, 6):
            z = np.load(f"{C.TR_WORK}/ft/stage1_{s}_f{k}.npz", allow_pickle=True)
            for p, y in zip(z["problem"].astype(str), z["y"].astype(int)):
                cnt[(p, y)] = cnt.get((p, y), 0) + 1
    d["w"] = [cnt.get((p, y), 10) / 10 for p, y in zip(d["problem"], d["y"])]
    return d


def boot_auc(g, cols, rng, nb=NB):
    """Point and 95% interval of within-problem AUC for each column, two-way cluster bootstrap."""
    y, lab = g["y"].to_numpy(), g["problem"].to_numpy()
    ui, pi = pd.factorize(g["user"])[0], pd.factorize(lab)[0]
    reps = {c: [] for c in cols}
    for _ in range(nb):
        w = A.g.twoway_weights(ui, pi, ui.max() + 1, pi.max() + 1, rng)
        for c in cols:
            reps[c].append(A.within_auc(y, g[c].to_numpy(), lab, w))
    out = {}
    for c in cols:
        lo, hi = A.g.ci(np.array(reps[c]))
        out[c] = (A.within_auc(y, g[c].to_numpy(), lab), lo, hi, np.array(reps[c]))
    return out


def subgroups(d, rng):
    rows = []
    cols = list(MODELS.values())
    dims = {
        "language": lambda g: g["language"].where(g["language"].isin(["C++", "C", "Java", "Python"]), "other"),
        "problem acceptance tercile": lambda g: pd.qcut(g["acceptance"], 3, labels=["hard", "middle", "easy"]).astype(str),
        "program length tercile": lambda g: pd.qcut(g["length"], 3, labels=["short", "middle", "long"]).astype(str),
        "earlier submissions of the submitter": lambda g: pd.cut(g["earlier"], [-1, 0, 9, 99, 1e9],
                                                                 labels=["none", "1-9", "10-99", "100+"]).astype(str),
        "submission year": lambda g: pd.cut(g["year"], [0, 2011, 2015, 2018, 3000],
                                            labels=["to 2011", "2012-2015", "2016-2018", "2019+"]).astype(str),
        "contest type": lambda g: g["contest_type"],
    }
    for site in ("aoj", "atcoder"):
        s = d[d["site"] == site].copy()
        for dim, f in dims.items():
            if dim == "contest type" and site == "aoj":
                continue
            s["_lv"] = f(s)
            for lv, g in s.groupby("_lv"):
                g = g[g.groupby("problem")["y"].transform("nunique") == 2]
                if g["problem"].nunique() < 8:
                    continue
                b = boot_auc(g, cols, rng)
                for name, c in MODELS.items():
                    rows.append(dict(site=site, dimension=dim, level=lv, model=name, programs=len(g),
                                     problems=int(g["problem"].nunique()), within_problem_auc=round(b[c][0], 4),
                                     lo=round(b[c][1], 4), hi=round(b[c][2], 4)))
        print("subgroups", site, flush=True)
    return pd.DataFrame(rows)


def operating(d):
    """Recall of failures at fixed false-alarm rates, expected cost, precision-recall and risk-coverage curves.
    Risk = 1 - p(accept); weighted by the inclusion weight (population view)."""
    rows, curves = [], []
    for site in ("aoj", "atcoder"):
        s = d[d["site"] == site]
        fail, w = (s["y"] == 0).to_numpy(), s["w"].to_numpy()
        for name, c in MODELS.items():
            risk = 1 - s[c].to_numpy()
            order = np.argsort(-risk, kind="stable")
            wf, wa = (w * fail)[order], (w * ~fail)[order]
            tp, fp = np.cumsum(wf), np.cumsum(wa)
            rec, far = tp / wf.sum(), fp / wa.sum()
            prec = tp / np.maximum(tp + fp, 1e-12)
            for f in (0.05, 0.10, 0.20):
                k = np.searchsorted(far, f, side="right") - 1
                rows.append(dict(site=site, model=name, measure=f"failure recall at {int(f * 100)}% false alarms",
                                 value=round(float(rec[max(k, 0)]), 4)))
            if c in ("gpt", "claude", "ens", "esh"):
                p = s[c].to_numpy()
                for r in (1, 5, 10):
                    t = r / (1 + r)  # flag when risk > 1/(1+r), i.e. p(accept) < r/(1+r): Bayes rule for calibrated p
                    flag = p < t
                    cost = (r * (w * fail * ~flag).sum() + (w * ~fail * flag).sum()) / w.sum()
                    base = min(r * (w * fail).sum(), (w * ~fail).sum()) / w.sum()  # best of flag-none / flag-all
                    rows.append(dict(site=site, model=name, measure=f"expected cost per program, ratio {r}",
                                     value=round(float(cost), 4)))
                    rows.append(dict(site=site, model=name, measure=f"expected cost without a predictor, ratio {r}",
                                     value=round(float(base), 4)))
            cov = np.cumsum(w[order[::-1]]) / w.sum()  # accept the least risky first
            risk_acc = np.cumsum((w * fail)[order[::-1]]) / np.cumsum(w[order[::-1]])
            idx = np.unique(np.linspace(0, len(order) - 1, 101).astype(int))
            for i in idx:
                curves.append(dict(site=site, model=name, kind="precision-recall", x=round(float(rec[i]), 4),
                                   y=round(float(prec[i]), 4)))
                curves.append(dict(site=site, model=name, kind="risk-coverage", x=round(float(cov[i]), 4),
                                   y=round(float(risk_acc[i]), 4)))
    return pd.DataFrame(rows), pd.DataFrame(curves)


def calibration(d):
    rows, bins = [], []
    for site in ("aoj", "atcoder"):
        s = d[d["site"] == site]
        y = s["y"].to_numpy()
        for wt in (True, False):
            w = s["w"].to_numpy() if wt else np.ones(len(s))
            for name, c in MODELS.items():
                p = s[c].to_numpy()
                ob = (w * y).sum() / w.sum()
                b = np.minimum((p * 10).astype(int), 9)
                rel = res = ece = 0.0
                for k in range(10):
                    m = b == k
                    if not m.any():
                        continue
                    wk = w[m].sum()
                    pk, ok = (w[m] * p[m]).sum() / wk, (w[m] * y[m]).sum() / wk
                    rel += wk * (pk - ok) ** 2
                    res += wk * (ok - ob) ** 2
                    ece += wk * abs(pk - ok)
                    if wt:
                        bins.append(dict(site=site, model=name, bin=k, mean_predicted=round(pk, 4),
                                         observed_accept_rate=round(ok, 4), weight_share=round(wk / w.sum(), 4)))
                W_ = w.sum()
                rows.append(dict(site=site, weighted=wt, model=name, brier=round(float((w * (p - y) ** 2).sum() / W_), 4),
                                 reliability=round(rel / W_, 4), resolution=round(res / W_, 4),
                                 uncertainty=round(ob * (1 - ob), 4), ece=round(ece / W_, 4)))
    return pd.DataFrame(rows), pd.DataFrame(bins)


def agreement(d, rng):
    from scipy.stats import spearmanr
    from sklearn.metrics import cohen_kappa_score
    rows = []
    for site in ("aoj", "atcoder"):
        s = d[d["site"] == site]
        a, b = s["gpt"] >= 0.5, s["claude"] >= 0.5
        rows += [dict(site=site, measure="spearman gpt vs claude", value=round(spearmanr(s["gpt"], s["claude"])[0], 4)),
                 dict(site=site, measure="agreement at 0.5", value=round(float((a == b).mean()), 4)),
                 dict(site=site, measure="cohen kappa at 0.5", value=round(cohen_kappa_score(a, b), 4)),
                 dict(site=site, measure="disagreements", value=int((a != b).sum())),
                 dict(site=site, measure="gpt right when they disagree", value=round(float(((a == (s["y"] == 1)) & (a != b)).sum() / max((a != b).sum(), 1)), 4))]
        bb = boot_auc(s, ["ens", "claude", "gpt"], rng, 1000)
        for x, yv in (("ens", "claude"), ("ens", "gpt")):
            diff = bb[x][3] - bb[yv][3]
            lo, hi = A.g.ci(diff)
            rows.append(dict(site=site, measure=f"within-problem AUC difference {x} - {yv}",
                             value=round(bb[x][0] - bb[yv][0], 4), lo=round(lo, 4), hi=round(hi, 4)))
    return pd.DataFrame(rows)


CATS = [("time complexity", r"time limit|tle|too slow|complexit|o\(n\^?2|o\(n\*|timeout|efficien|quadratic|exponential"),
        ("overflow or precision", r"overflow|int32|32-bit|long long|precision|floating|double"),
        ("edge case", r"edge case|corner|boundary|n\s*=\s*0|n\s*=\s*1|empty|special case"),
        ("output format", r"format|newline|whitespace|trailing|presentation|print"),
        ("memory", r"memory|stack overflow|recursion depth"),
        ("logic", r"incorrect|wrong|logic|bug|fails to|does not handle|misread|misinterpret")]


def reasons(d):
    rows = []
    for col, name in (("gpt", "gpt-6.2-sol"), ("claude", "claude-sonnet-5-6")):
        def reason(t):
            try:
                return json.loads(t).get("reason", "")
            except Exception:
                return t or ""
        r = d[col + "_text"].map(reason).str.lower()
        cat = r.map(lambda x: next((k for k, pat in CATS if re.search(pat, x)), "other or none"))
        flagged = d[col] < 0.5
        for site in ("aoj", "atcoder"):
            s = d["site"] == site
            for k in [c for c, _ in CATS] + ["other or none"]:
                m = s & flagged & (cat == k)
                rows.append(dict(judge=name, site=site, reason_category=k, flagged=int(m.sum()),
                                 flagged_and_rejected=int((m & (d["y"] == 0)).sum()),
                                 rejected_as_time_limit=int((m & (d["status"] == "Time Limit Exceeded")).sum()),
                                 rejected_as_wrong_answer=int((m & (d["status"] == "Wrong Answer")).sum())))
            rows.append(dict(judge=name, site=site, reason_category="confident miss: p>=0.9 and rejected",
                             flagged=int((s & (d[col] >= 0.9) & (d["y"] == 0)).sum())))
            rows.append(dict(judge=name, site=site, reason_category="confident false alarm: p<=0.1 and accepted",
                             flagged=int((s & (d[col] <= 0.1) & (d["y"] == 1)).sum())))
    return pd.DataFrame(rows)


def cost(d):
    rows = []
    for col, pv in (("gpt", "openai"), ("claude", "anthropic")):
        pi, po = J.PRICE[pv]
        for site in ("aoj", "atcoder"):
            s = d[d["site"] == site]
            tin = sum(t[0] for t in s[col + "_tok"])
            tout = sum(t[1] for t in s[col + "_tok"])
            usd = tin / 1e6 * pi + tout / 1e6 * po
            caught = int(((s[col] < 0.5) & (s["y"] == 0)).sum())
            rows.append(dict(judge=J.MODELS[pv], site=site, programs=len(s), input_tokens=tin, output_tokens=tout,
                             usd=round(usd, 2), usd_per_program=round(usd / len(s), 5),
                             usd_per_caught_failure=round(usd / max(caught, 1), 4), caught_failures=caught))
    return pd.DataFrame(rows)


def spread(d):
    rows = []
    for site in ("aoj", "atcoder"):
        s = d[d["site"] == site]
        for name, c in MODELS.items():
            a = []
            for p, g in s.groupby("problem"):
                if g["y"].nunique() == 2:
                    a.append(A.within_auc(g["y"].to_numpy(), g[c].to_numpy(), g["problem"].to_numpy()))
            a = np.array(a)
            rows.append(dict(site=site, model=name, problems=len(a), q10=round(np.quantile(a, .1), 3),
                             median=round(np.median(a), 3), q90=round(np.quantile(a, .9), 3),
                             share_below_05=round(float((a < .5).mean()), 3), share_at_least_09=round(float((a >= .9).mean()), 3)))
    return pd.DataFrame(rows)


def paid(d, rng):
    from scipy.stats import spearmanr
    rows = []
    base = {"gpt": preds("openai_full"), "claude": preds("anthropic_full")}
    for col, pv in (("gpt", "openai"), ("claude", "anthropic")):
        # repeatability
        r1, r2 = preds(f"{pv}_rep1"), preds(f"{pv}_rep2")
        ids = [i for i in r1 if r1[i]["p"] is not None and r2[i]["p"] is not None]
        p0 = np.array([base[col][i]["p"] for i in ids])
        p1, p2 = np.array([r1[i]["p"] for i in ids]), np.array([r2[i]["p"] for i in ids])
        g = d.set_index("id").loc[ids].reset_index()
        g["r0"], g["r1"], g["r2"] = p0, p1, p2
        b = boot_auc(g, ["r0", "r1", "r2"], rng, 1000)
        rows += [dict(judge=J.MODELS[pv], analysis="repeatability", measure=f"within-problem AUC run {k}", programs=len(ids),
                      value=round(b[c][0], 4), lo=round(b[c][1], 4), hi=round(b[c][2], 4)) for k, c in ((0, "r0"), (1, "r1"), (2, "r2"))]
        for a_, b_, n in ((p0, p1, "0-1"), (p0, p2, "0-2"), (p1, p2, "1-2")):
            rows += [dict(judge=J.MODELS[pv], analysis="repeatability", measure=f"spearman runs {n}", programs=len(ids),
                          value=round(spearmanr(a_, b_)[0], 4)),
                     dict(judge=J.MODELS[pv], analysis="repeatability", measure=f"same side of 0.5, runs {n}",
                          programs=len(ids), value=round(float(((a_ >= .5) == (b_ >= .5)).mean()), 4)),
                     dict(judge=J.MODELS[pv], analysis="repeatability", measure=f"mean absolute difference, runs {n}",
                          programs=len(ids), value=round(float(np.abs(a_ - b_).mean()), 4))]
        # ablation and effort: paired within-problem AUC differences against the full prompt at medium effort
        for tag, analysis in (("nostmt", "prompt ablation: no statement, no limits"), ("nolimits", "prompt ablation: no limits"),
                              ("efflow", "reasoning effort low"), ("effhigh", "reasoning effort high")):
            v = preds(f"{pv}_{tag}")
            ids = [i for i in v if v[i]["p"] is not None]
            g = d.set_index("id").loc[ids].reset_index()
            g["alt"] = [v[i]["p"] for i in ids]
            g["ref"] = [base[col][i]["p"] for i in ids]
            b = boot_auc(g, ["alt", "ref"], rng, 1000)
            lo, hi = A.g.ci(b["alt"][3] - b["ref"][3])
            tin = sum(v[i].get("in_tok") or 0 for i in ids)
            tout = sum(v[i].get("out_tok") or 0 for i in ids)
            pi, po = J.PRICE[pv]
            rows += [dict(judge=J.MODELS[pv], analysis=analysis, measure="within-problem AUC", programs=len(ids),
                          value=round(b["alt"][0], 4), lo=round(b["alt"][1], 4), hi=round(b["alt"][2], 4)),
                     dict(judge=J.MODELS[pv], analysis=analysis, measure="within-problem AUC, full prompt medium effort",
                          programs=len(ids), value=round(b["ref"][0], 4), lo=round(b["ref"][1], 4), hi=round(b["ref"][2], 4)),
                     dict(judge=J.MODELS[pv], analysis=analysis, measure="paired difference", programs=len(ids),
                          value=round(b["alt"][0] - b["ref"][0], 4), lo=round(lo, 4), hi=round(hi, 4)),
                     dict(judge=J.MODELS[pv], analysis=analysis, measure="usd per 1000 programs", programs=len(ids),
                          value=round((tin / 1e6 * pi + tout / 1e6 * po) / len(ids) * 1000, 2))]
        print("paid", pv, flush=True)
    return pd.DataFrame(rows)


def main():
    rng = np.random.default_rng(SEED + 101)
    d = load()
    print("loaded", len(d), d["status"].isna().sum(), "without metadata", flush=True)
    op, curves = operating(d)
    op.to_csv(OUT / "perspectives_operating.csv", index=False)
    curves.to_csv(OUT / "perspectives_curves.csv", index=False)
    cal, bins = calibration(d)
    cal.to_csv(OUT / "perspectives_calibration.csv", index=False)
    bins.to_csv(OUT / "perspectives_reliability_bins.csv", index=False)
    agreement(d, rng).to_csv(OUT / "perspectives_agreement.csv", index=False)
    reasons(d).to_csv(OUT / "perspectives_reasons.csv", index=False)
    cost(d).to_csv(OUT / "perspectives_cost.csv", index=False)
    spread(d).to_csv(OUT / "perspectives_problem_spread.csv", index=False)
    paid(d, rng).to_csv(OUT / "perspectives_paid.csv", index=False)
    subgroups(d, rng).to_csv(OUT / "perspectives_subgroups.csv", index=False)
    print("done", flush=True)


if __name__ == "__main__":
    main()
