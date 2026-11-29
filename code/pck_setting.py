"""PCK setting features: information that only the controlled contest records.

  python code/pck_setting.py

Reads config.PCK_RECORDS and the audit linkage table (config.PCK_LINKAGE) locally (not released).
For every PCK 2026 judge submission (1,047), features use only records with a time stamp before the submission
(participant u, problem p, submission time t):
  stage    accepted chat attempts on p and on all problems (log1p); highest unlocked stage on p (0 = none); selected
           stage of the last attempt on p; share of attempts on p with a lower stage than unlocked; provider of the
           last attempt on p (one-hot). Unlock rule: a stronger model after every five accepted requests in a problem thread.
  pdf      PDF translations by u (any problem; the proxy records no problem for them): all earlier, last 15 min (log1p).
  route    edit proposals on p shown, applied, rejected (final outcome per proposal, audit precedence; log1p) and
           applied in the last 15 min; route of the submitted code from the audit linkage (AI-derived and best match a
           proposal = Apply; AI-derived and best match a chat code block = copy-paste; one-hot).
  thread   AI-derived code whose best match comes from a thread of another problem (off-problem
           thread use; audit linkage), and the number of the participant's earlier submissions with such a match (log1p).
Reference sets: process and AI-log features of `code/aoj_process.py`; execution features of `code/aoj_exec.py`.
Models: histogram gradient boosting with the inner grouped grid choice; unseen participant and unseen problem,
3 repeats of 5 outer folds; one two-way cluster bootstrap (2,000 replicates) per setting shared by all sets, so
differences are paired. Subgroups: ROC-AUC of the unseen-problem predictions by highest unlocked stage on p at
submission time and by route (disjoint subgroups; not paired). Observed values only; no causal reading.
Output: results/pck_setting/ (aggregates only).
"""
from __future__ import annotations

import collections
import json
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import aoj_full as A  # noqa: E402
import aoj_process as P  # noqa: E402
import atc_exec as X  # noqa: E402

HANDOFF = Path(config.PCK_RECORDS)
OUT = ROOT / "results" / "pck_setting"
SEED, NB, REP = A.SEED, 2000, 3
PRECEDENCE = ["applied", "rejected", "conflict", "invalid", "failed", "save-failed", "undone", "shown"]
PROVIDERS = ["openai", "anthropic", "google"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def utc(s):
    return pd.to_datetime(s, utc=True).timestamp()


def jsonl(z, suffix):
    name = next(n for n in z.namelist() if n.endswith(suffix))
    return [json.loads(line) for line in z.open(name)]


def pno(problem_id):
    """'provisional-problem-07' -> 7 (judge problem 794 + 7)."""
    return int(str(problem_id).rsplit("-", 1)[1])


def build(pck):
    z = zipfile.ZipFile(HANDOFF)
    att = pd.DataFrame([dict(u=r["participant"], p=pno(r["problem_id"]), t=utc(r["accepted_at"]), rid=r["chat_request_id"],
                             sel=int(r["selected_stage"]), unl=int(r["unlocked_stage"]), prov=r["provider"])
                        for r in jsonl(z, "data/ledger/2026-11-07/stage_progression.jsonl")])
    pdf = pd.DataFrame([dict(u=r["participant"], t=utc(r["created_at"]))
                        for r in jsonl(z, "data/analysis/proxy_calls.jsonl") if r.get("operation") == "pdf_translation"])
    outs = collections.defaultdict(list)
    for e in jsonl(z, "data/analysis/telemetry.jsonl"):
        if e["type"] == "edit_proposal" and e.get("problem_id"):
            q = e["payload"]
            outs[(e["participant"], pno(e["problem_id"]), q.get("message_id"), q.get("proposal_index"))].append(
                (utc(e.get("server_ts") or e["client_ts"]), q.get("outcome")))  # local records have client time only
    prop = []
    for (u, p, _, _), ev in outs.items():
        o = [x for _, x in ev]
        final = next((x for x in PRECEDENCE if x in o), o[-1])
        t_final = min(t for t, x in ev if x == final)  # the time the final outcome was first recorded
        prop.append(dict(u=u, p=p, t_shown=min(t for t, _ in ev), t_final=t_final, final=final))
    prop = pd.DataFrame(prop)
    info = dict(attempts=len(att), pdf_translations=len(pdf),
                proposals=len(prop))

    rows = []
    for s in pck.itertuples():
        u, p, t = s.user, int(s.problem) - 794, s.t
        a_p = att[(att.u == u) & (att.p == p) & (att.t < t)].sort_values("t")
        a_all = att[(att.u == u) & (att.t < t)]
        f = dict(att_p=np.log1p(len(a_p)), att_all=np.log1p(len(a_all)),
                 unl_p=a_p["unl"].max() if len(a_p) else 0, sel_last=a_p["sel"].iloc[-1] if len(a_p) else 0,
                 lower_share=(a_p["sel"] < a_p["unl"]).mean() if len(a_p) else 0)
        for pv in PROVIDERS:
            f[f"prov_{pv}"] = int(len(a_p) > 0 and a_p["prov"].iloc[-1] == pv)
        pu = pdf[(pdf.u == u) & (pdf.t < t)] if len(pdf) else pdf
        f.update(pdf_all=np.log1p(len(pu)), pdf_15=np.log1p(int((pu.t >= t - 900).sum())) if len(pu) else 0.0)
        pp = prop[(prop.u == u) & (prop.p == p)]
        shown = pp[pp.t_shown < t]
        done = pp[pp.t_final < t]
        f.update(prop_shown=np.log1p(len(shown)), prop_applied=np.log1p(int((done.final == "applied").sum())),
                 prop_rejected=np.log1p(int((done.final == "rejected").sum())),
                 applied_15=np.log1p(int(((done.final == "applied") & (done.t_final >= t - 900)).sum())))
        f.update(route_apply=int(s.route == "apply"), route_paste=int(s.route == "copy-paste"))
        f.update(off_thread=int(s.off_thread), off_thread_prior=np.log1p(int(((pck.user == u) & (pck.t < t) & (pck.off_thread == 1)).sum())))
        rows.append(f)
    F = pd.DataFrame(rows)
    groups = {"stage": ["att_p", "att_all", "unl_p", "sel_last", "lower_share"] + [f"prov_{v}" for v in PROVIDERS],
              "pdf": ["pdf_all", "pdf_15"],
              "route": ["prop_shown", "prop_applied", "prop_rejected", "applied_15", "route_apply", "route_paste"],
              "thread": ["off_thread", "off_thread_prior"]}
    return F, groups, info


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pck = A.load_pck()
    pck["submission_id"] = pck["submission_id"].astype(str)
    pck["t"] = [utc(s) for s in pck["submitted_at"]]  # epoch seconds (the datetime unit here is microseconds)
    link = pd.read_csv(A.LINK, encoding="utf-8-sig", dtype=str).set_index("submission_id").loc[pck["submission_id"]]
    der = link["derived_from_ai"].eq("True").to_numpy()
    src = link["best_match_source"].to_numpy()
    pck["off_thread"] = (der & link["match_in_same_problem_thread"].eq("False").to_numpy()).astype(int)
    pck["route"] = np.where(der & (src == "proposal"), "apply", np.where(der & (src == "chat"), "copy-paste", "none"))
    ex = X.exec_table(f"{config.WORK}/exec_out.jsonl", "pck").set_index("id")
    assert set(pck["submission_id"]) <= set(ex.index)
    Xex = ex.loc[pck["submission_id"], X.FEATS].to_numpy(float)
    pf = P.process_features(pck, "t", "verdict", pck["y"]).to_numpy(float)
    ai = np.c_[link["chat_calls_prior_15min"].astype(float).to_numpy(),
               link["chat_calls_prior_15min_same_problem"].astype(float).to_numpy(),
               link["best_ai_similarity"].astype(float).fillna(0).to_numpy()]
    F, groups, info = build(pck)
    log("features", F.shape, info)
    S = F[[c for g in groups.values() for c in g]].to_numpy(float)
    G = {k: F[v].to_numpy(float) for k, v in groups.items()}
    pa = np.c_[pf, ai]
    sets = {"AI-log": ai, "process + AI-log": pa, "setting (all groups)": S,
            "process + AI-log + setting": np.c_[pa, S]}
    for k, v in G.items():
        sets[f"process + AI-log + {k}"] = np.c_[pa, v]
    sets.update({"execution": Xex, "execution + process + AI-log": np.c_[Xex, pa],
                 "execution + process + AI-log + setting": np.c_[Xex, pa, S]})
    diffs = [("process + AI-log + setting", "process + AI-log"), ("setting (all groups)", "AI-log")]
    diffs += [(f"process + AI-log + {k}", "process + AI-log") for k in G]
    diffs += [("execution + process + AI-log + setting", "execution + process + AI-log"),
              ("execution + process + AI-log", "execution")]
    y, lab = pck["y"].to_numpy(), pck["problem"].to_numpy()
    ui, pi = pd.factorize(pck["user"])[0], pd.factorize(pck["problem"])[0]
    rows, sub = [], []
    for setting in ("participant", "problem"):
        preds = {}
        for k, Xs in sets.items():
            preds[k] = P.run_gb(pck, Xs, setting, REP)
            log(setting, k, round(A.fast_auc(y, preds[k]), 4))
        bs = A.boot(ui, pi, y, preds, lab, NB, SEED + 61)
        for k, p in preds.items():
            m = A.metric_set(y, p, lab)
            lo, hi = A.g.ci(bs[k]["roc_auc"])
            rows.append(dict(setting=setting, model=k, kind="level", n=len(y), roc_auc=round(m["roc_auc"], 4),
                             lo=round(lo, 4), hi=round(hi, 4), within_problem_auc=round(m["within_problem_auc"], 4),
                             cal_slope=round(m["cal_slope"], 4)))
        for a, b in diffs:
            d = bs[a]["roc_auc"] - bs[b]["roc_auc"]
            lo, hi = A.g.ci(d)
            rows.append(dict(setting=setting, model=f"{a} minus {b}", kind="difference", n=len(y),
                             roc_auc=round(A.fast_auc(y, preds[a]) - A.fast_auc(y, preds[b]), 4), lo=round(lo, 4),
                             hi=round(hi, 4), share_replicates_above_0=round(float((d > 0).mean()), 4)))
        if setting == "problem":
            strata = {"highest unlocked stage on the problem: none (no attempt yet)": F["unl_p"].to_numpy() == 0,
                      "highest unlocked stage on the problem: 1": F["unl_p"].to_numpy() == 1,
                      "highest unlocked stage on the problem: 2 or more": F["unl_p"].to_numpy() >= 2,
                      "route: no AI-derived code": pck["route"].to_numpy() == "none",
                      "route: copy-paste": pck["route"].to_numpy() == "copy-paste",
                      "route: Apply": pck["route"].to_numpy() == "apply",
                      "AI-derived, match from the same problem's thread": der & (pck["off_thread"].to_numpy() == 0),
                      "AI-derived, match from another problem's thread": pck["off_thread"].to_numpy() == 1}
            for name, msk in strata.items():
                if msk.sum() < 30 or y[msk].min() == y[msk].max():
                    sub.append(dict(subgroup=name, n=int(msk.sum()), accepted=int(y[msk].sum()), note="too few"))
                    continue
                keep = {k: preds[k][msk] for k in ("execution", "process + AI-log", "execution + process + AI-log + setting")}
                b2 = A.boot(pd.factorize(ui[msk])[0], pd.factorize(pi[msk])[0], y[msk], keep, lab[msk], NB, SEED + 71)
                r = dict(subgroup=name, n=int(msk.sum()), accepted=int(y[msk].sum()),
                         participants=int(len(set(ui[msk]))), problems=int(len(set(pi[msk]))))
                for k in keep:
                    lo, hi = A.g.ci(b2[k]["roc_auc"])
                    r[k] = f"{A.fast_auc(y[msk], keep[k]):.3f} ({lo:.3f}-{hi:.3f})"
                sub.append(r)
                log(r)
        pd.DataFrame(rows).to_csv(OUT / f"setting_features.csv", index=False)
    pd.DataFrame(sub).to_csv(OUT / f"setting_subgroups.csv", index=False)
    desc = dict(info, submissions=len(pck), accepted=int(y.sum()),
                route_counts=pck["route"].value_counts().to_dict(),
                route_accepted_share={k: round(float(y[pck["route"].to_numpy() == k].mean()), 4) for k in ("none", "copy-paste", "apply")},
                submissions_after_any_attempt_on_problem=int((F["unl_p"] > 0).sum()),
                submissions_with_unlocked_stage_2plus=int((F["unl_p"] >= 2).sum()),
                submissions_after_pdf_translation=int((F["pdf_all"] > 0).sum()),
                submissions_after_applied_proposal_on_problem=int((F["prop_applied"] > 0).sum()),
                off_thread_submissions=int(pck["off_thread"].sum()),
                off_thread_accepted_share=round(float(y[pck["off_thread"].to_numpy() == 1].mean()), 4),
                feature_groups={k: len(v) for k, v in groups.items()})
    (OUT / f"setting_summary.json").write_text(json.dumps(desc, indent=2, default=int), encoding="utf-8")
    log("done", json.dumps(desc, default=int))


if __name__ == "__main__":
    main()
