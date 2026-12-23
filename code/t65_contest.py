"""T65 stage 3: the contests (PCK 2026, PCK 2025) and the PCK 2026 AI answers, once, every setting frozen.

  python code/t65_contest.py build        # items, statements, limits, de-duplication
  python code/t65_contest.py execprep     # sample-run input for the AI answers
  wsl -d Ubuntu-22.04 -e python3 code/t65_contest.py execrun
  python code/t65_contest.py predictor    # history predictor trained on both judges
  (LLM judges: t65_llmjudge.py submit <provider> contest; collect <provider> contest)
  python code/t65_contest.py score

Populations (sample-passing only): PCK 2026 contest submissions (529), PCK 2025 contest submissions (388), and the
341 sample-passing runnable AI answers of the PCK 2026 session (labels: AOJ verdict; oracle as a sensitivity check).
An AI answer whose program is identical (whitespace removed) to a PCK 2026 submission keeps its own row but reuses the
submission's LLM answer; the two sets overlap and are not treated as independent. History of an AI answer = the
participant's record before the next submission (before the failed one if there is none). Protocol: amendments of
2026-12-23. Code and per-program tables stay on D:; outputs are aggregates.
"""
from __future__ import annotations

import config as C  # data locations (see config.py)

import csv
import hashlib
import html
import json
import os
import pickle
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
WIN, WSL = f"{C.TR_WORK}/contest", f"{C.TR_WORK_WSL}/contest"
S2 = C.STUDY2
T61 = Path(C.PCK_T61)
OUT = ROOT / "results" / "tr_samplepass"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def norm_code(c):
    return hashlib.sha256(re.sub(r"\s+", "", c).encode("utf-8", "replace")).hexdigest()


def strip_html(h):
    h = re.sub(r"(?is)<(script|style).*?</\1>", "", h)
    h = re.sub(r"(?i)<br\s*/?>|</p>|</h\d>|</li>|</pre>", "\n", h)
    return html.unescape(re.sub(r"<[^>]+>", "", h)).strip()


def statements():
    st = {}
    for k in range(1, 14):
        t = (T61 / f"statement_{k:02d}.en.md").read_text(encoding="utf-8")
        i = t.find("# Problem")
        st[f"pck26_{k}"] = t[i:] if i >= 0 else t
    for k in range(13):
        d = json.loads(Path(f"{C.TR_WORK}/pck25/desc_{4071 + k}.json").read_text(encoding="utf-8"))
        st[f"pck25_{770 + k}"] = strip_html(d["html"])
    return st


def limits():
    lim = {}
    for p in json.load(open(f"{C.AOJ_TESTS}/_problems.json")):
        lim[f"pck26_{int(p['id']) - 4095}"] = (int(float(p["problemTimeLimit"]) * 1000), int(p["problemMemoryLimit"]))
    for k in range(13):
        d = json.loads(Path(f"{C.TR_WORK}/pck25/desc_{4071 + k}.json").read_text(encoding="utf-8"))
        lim[f"pck25_{770 + k}"] = (int(float(d["time_limit"]) * 1000), int(d["memory_limit"]))
    return lim


def build():
    import aoj_full as A
    import atc_exec as X
    import pck25_transfer as P
    os.makedirs(WIN, exist_ok=True)
    st, lim = statements(), limits()
    items = []
    d = A.load_pck()
    d["submission_id"] = d["submission_id"].astype(str)
    d = d.merge(X.exec_table(f"{C.TR_WORK}/exec_out.jsonl", "pck"), left_on="submission_id", right_on="id")
    for r in d[d["all_pass"] == 1].itertuples():
        items.append(dict(id=f"pck26_{r.submission_id}", set="pck26", problem=f"pck26_{int(r.problem) - 794}", user=r.user,
                          y=int(r.y), verdict=r.verdict, language=r.language, code=r.code))
    d = P.load().merge(X.exec_table(f"{C.TR_WORK}/pck25/exec_out.jsonl", "pck25"), left_on="submission_id", right_on="id")
    for r in d[d["all_pass"] == 1].itertuples():
        items.append(dict(id=r.submission_id, set="pck25", problem=f"pck25_{r.problem}", user=r.user, y=int(r.y),
                          verdict=r.verdict, language=r.language, code=r.code))
    sc = {r["key"]: r for r in csv.DictReader(open(f"{S2}/answers_scores_aoj.csv"))}
    oc = {r["key"]: r for r in csv.DictReader(open(f"{S2}/answers_scores.csv"))}
    for a in pickle.load(open(f"{S2}/answers.pkl", "rb")):
        s = sc.get(a["rid"])
        if not s or s["compiles"] != "1" or s["sample_passed"] != s["sample_n"]:
            continue
        o = oc[a["rid"]]
        orc = all(int(o[k + "_passed"]) == int(o[k + "_n"]) for k in ("sample", "random", "edge", "large")) and o["large_timeouts"] == "0"
        items.append(dict(id=f"ai26_{a['rid']}", set="ai26", problem=f"pck26_{int(a['problem'])}", user=a["user"],
                          y=int(s["aoj_verdict_passed"] == "1"), verdict=s["verdict"], oracle_y=int(orc),
                          language=a["lang"], code=a["program"], stage=a["stage"], provider=a["provider"],
                          model=a["model"], fail=a["fail"], next=a["next"]))
    sub = {norm_code(i["code"]): i["id"] for i in items if i["set"] == "pck26"}
    for i in items:
        i["time_limit_ms"], i["memory_limit_kb"] = lim[i["problem"]]
        if i["set"] == "ai26":
            i["dup_of"] = sub.get(norm_code(i["code"]))
    seen, n_dup_ai = {}, 0
    for i in items:  # identical AI programs among themselves also share one LLM answer
        if i["set"] == "ai26" and not i["dup_of"]:
            h = norm_code(i["code"])
            if h in seen:
                i["dup_of"] = seen[h]
                n_dup_ai += 1
            else:
                seen[h] = i["id"]
    with open(f"{WIN}/items.jsonl", "w", encoding="utf-8") as f:
        for i in items:
            f.write(json.dumps(i) + "\n")
    with open(f"{C.TR_WORK}/llm/contest.jsonl", "w", encoding="utf-8") as f:  # judged rows: every row without dup_of
        f.write(json.dumps({"statements": st}) + "\n")
        for i in items:
            if not i.get("dup_of"):
                f.write(json.dumps({k: i[k] for k in ("id", "set", "problem", "user", "y", "language", "code",
                                                      "time_limit_ms", "memory_limit_kb")} | {"site": i["set"]}) + "\n")
    import collections
    c = collections.Counter(i["set"] for i in items)
    ai = [i for i in items if i["set"] == "ai26"]
    log("items", dict(c), "ai accepted", sum(i["y"] for i in ai), "ai oracle correct", sum(i["oracle_y"] for i in ai),
        "ai identical to a submission", sum(1 for i in ai if i["dup_of"] and i["dup_of"].startswith("pck26_")),
        "ai identical to an earlier ai answer", n_dup_ai,
        "judged rows", sum(1 for i in items if not i.get("dup_of")))


def execprep():
    cases = {}
    for line in open(f"{C.TR_WORK}/exec_in.jsonl", encoding="utf-8"):
        r = json.loads(line)
        if r["src"] == "pck":
            cases.setdefault(r["id"], r["cases"])
    import aoj_full as A
    d = A.load_pck()
    pc = {}
    for r in d.itertuples():
        if str(r.submission_id) in cases:
            pc.setdefault(f"pck26_{int(r.problem) - 794}", cases[str(r.submission_id)])  # judge IDs 795-807 = problems 1-13
    with open(f"{WIN}/exec_in.jsonl", "w", encoding="utf-8") as fo:
        n = 0
        for line in open(f"{WIN}/items.jsonl", encoding="utf-8"):
            i = json.loads(line)
            if i["set"] == "ai26":
                fo.write(json.dumps(dict(id=i["id"], src="ai26", lang=i["language"], code=i["code"], cases=pc[i["problem"]])) + "\n")
                n += 1
    log("exec input", n, "problems with cases", len(pc))


def execrun():
    from concurrent.futures import ThreadPoolExecutor
    import aoj_exec as E
    items = [json.loads(line) for line in open(f"{WSL}/exec_in.jsonl", encoding="utf-8")]
    outp = f"{WSL}/exec_out.jsonl"
    done = {json.loads(line)["id"] for line in open(outp, encoding="utf-8")} if os.path.exists(outp) else set()
    todo = [i for i in items if i["id"] not in done]
    print("todo", len(todo), flush=True)
    with open(outp, "a", encoding="utf-8") as fo, ThreadPoolExecutor(max_workers=4) as ex:
        for r in ex.map(E.run_one, todo):
            fo.write(json.dumps(r) + "\n")
    print("run done", flush=True)


def predictor():
    """History predictor (execution + structure + history) and execution + structure, trained on the sample-passing
    programs of both judges pooled, applied to every contest row."""
    import numpy as np
    import pandas as pd
    import aoj_full as A
    import atc_exec as X
    import pck25_transfer as P
    import transfer_predictor as T
    import t65_samplepass as SP
    src = {k: T.dataset(k) for k in ("aoj_e", "atcoder_e")}
    tgt = {"pck26": T.dataset("pck"), "pck25": P.dataset()}
    # AI answers: own execution and structure, history of the participant at the time of the answer
    items = [json.loads(line) for line in open(f"{WIN}/items.jsonl", encoding="utf-8")]
    ai = pd.DataFrame([i for i in items if i["set"] == "ai26"])
    ex = X.exec_table(f"{WIN}/exec_out.jsonl", "ai26")
    ai = ai.merge(ex, on="id", how="left")
    pk = tgt["pck26"]
    hidx = {s: k for k, s in enumerate(pk["d"]["submission_id"].astype(str))}
    H = np.vstack([pk["V"]["H"][hidx.get(str(n) if n not in (None, "None") else str(f), hidx[str(f)])]
                   for n, f in zip(ai["next"], ai["fail"])])
    tgt["ai26"] = dict(d=ai, V={"E": ai[X.FEATS].to_numpy(float), "S": A.struct_matrix(ai["code"], ai["language"]), "H": H})
    out = {}
    for view, key in (("execution + structure + history", "esh"), ("execution + structure", "es"), ("history", "h")):
        Xs = np.vstack([T.mat(src[k], view)[SP.passers(src[k])] for k in src])
        ys = np.concatenate([src[k]["d"]["y"].to_numpy()[SP.passers(src[k])] for k in src])
        for name, D in tgt.items():
            if name == "ai26":
                Xt = T.mat(D, view)
                ids = D["d"]["id"].tolist()
            else:
                idx = SP.passers(D)
                Xt = T.mat(D, view)[idx]
                ids = [(f"pck26_{s}" if name == "pck26" else s) for s in D["d"]["submission_id"].astype(str).to_numpy()[idx]]
            p = SP.gb(Xs, ys, Xt)
            for i, v in zip(ids, p):
                out.setdefault(i, {})[key] = float(v)
        log("predictor", view, "done")
    ai_exec_pass = int((ai["all_pass"] == 1).sum())
    json.dump(out, open(f"{WIN}/predictor.json", "w"))
    log("predictor scores", len(out), "ai answers passing the samples in our own run", ai_exec_pass, "of", len(ai))


def score():
    """Pooled and within-problem AUC with 2,000 two-way cluster bootstrap replicates, per population and label; failure
    type (Wrong Answer or Time Limit against Accepted); cascade at fixed budgets. Fine-tuned scores enter when present."""
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_auc_score
    import aoj_full as A
    items = pd.DataFrame([json.loads(line) for line in open(f"{WIN}/items.jsonl", encoding="utf-8")])
    pr = json.load(open(f"{WIN}/predictor.json"))
    for k in ("esh", "es", "h"):
        items[k] = items["id"].map(lambda i: pr.get(i, {}).get(k))
    # amendment 6 (2026-12-23, 19:15): an AI answer's history is taken at the answer's own time stamp
    # (t65_histtime.py); execution + structure has no history and is unchanged
    at = json.load(open(f"{WIN}/../review/predictor_answertime.json"))
    ai = items["id"].isin(list(at))
    for k in ("esh", "h"):
        items.loc[ai, k] = items.loc[ai, "id"].map(lambda i: at[i][k])
    cols = {"history predictor": "esh", "execution + structure": "es", "history only": "h"}
    for pv, col in (("openai", "gpt"), ("anthropic", "sonnet"), ("anthropic_flag", "opus")):
        f = Path(f"{C.TR_WORK}/llm/pred_{pv}_contest.jsonl")
        if f.exists():
            p = {r["id"]: r["p"] for r in map(json.loads, open(f, encoding="utf-8"))}
            items[col] = [p.get(d if isinstance(d, str) and d else i) for i, d in zip(items["id"], items.get("dup_of", [None] * len(items)))]
            cols[{"gpt": "gpt-6.2-sol", "sonnet": "claude-sonnet-5-6", "opus": "claude-opus-5-6"}[col]] = col
    if {"gpt", "sonnet"} <= set(items):
        items["ens"] = (items["gpt"] + items["sonnet"]) / 2
        cols["gpt + sonnet average"] = "ens"
    for v in ("code", "stmt"):
        f = Path(f"{C.TR_WORK}/ft/pred_all2contest_{v}.npz")
        if f.exists():
            z = np.load(f, allow_pickle=True)
            mp = dict(zip(z["ids"].astype(str), z["p"]))
            items[f"ft_{v}"] = items["id"].map(mp)
            cols[f"fine-tuned, {'code only' if v == 'code' else 'statement + code'}"] = f"ft_{v}"
    rng = np.random.default_rng(20261223 + 300)
    rows = []
    pops = [("PCK 2026 submissions", items["set"] == "pck26", "y"), ("PCK 2025 submissions", items["set"] == "pck25", "y"),
            ("PCK 2026 AI answers, AOJ label", items["set"] == "ai26", "y"),
            ("PCK 2026 AI answers, oracle label", items["set"] == "ai26", "oracle_y")]
    for name, m, lab in pops:
        for ftype in ("all failures", "Wrong Answer", "Time Limit Exceeded"):
            g = items[m].copy()
            g["yy"] = g[lab].astype(int)
            if ftype != "all failures":
                code = {"Wrong Answer": ("WA", "Wrong Answer"), "Time Limit Exceeded": ("TLE", "Time Limit Exceeded", "TimeLimitExceeded", "Time Limit")}[ftype]
                if lab == "oracle_y":
                    continue
                g = g[(g["yy"] == 1) | g["verdict"].isin(code)]
            g = g.dropna(subset=list(cols.values()))
            if g["yy"].nunique() < 2:
                continue
            y, pb = g["yy"].to_numpy(), g["problem"].to_numpy()
            ui, pi = pd.factorize(g["user"])[0], pd.factorize(pb)[0]
            reps = {c: ([], []) for c in cols.values()}
            for _ in range(2000):
                w = A.g.twoway_weights(ui, pi, ui.max() + 1, pi.max() + 1, rng)
                for c in cols.values():
                    reps[c][0].append(roc_auc_score(y, g[c], sample_weight=w) if w[y == 1].sum() > 0 and w[y == 0].sum() > 0 else np.nan)
                    reps[c][1].append(A.within_auc(y, g[c].to_numpy(), pb, w))
            for mname, c in cols.items():
                for kind, k in (("pooled AUC", 0), ("within-problem AUC", 1)):
                    r = np.array(reps[c][k], float)
                    r = r[~np.isnan(r)]
                    val = roc_auc_score(y, g[c]) if k == 0 else A.within_auc(y, g[c].to_numpy(), pb)
                    lo, hi = A.g.ci(r)
                    rows.append(dict(population=name, failures=ftype, model=mname, measure=kind, programs=len(g),
                                     failures_n=int((y == 0).sum()), problems=int(g["problem"].nunique()),
                                     value=round(float(val), 4), lo=round(float(lo), 4), hi=round(float(hi), 4)))
            if ftype == "all failures" and "gpt" in cols.values():
                base = cols.get("claude-opus-5-6", "sonnet")
                for c in ("gpt", "sonnet", "opus"):
                    if c not in g or c == base:
                        continue
                    d_ = np.array(reps[c][1]) - np.array(reps[base][1])
                    lo, hi = A.g.ci(d_[~np.isnan(d_)])
                    rows.append(dict(population=name, failures=ftype, model=f"{c} minus {base}", measure="within-problem AUC difference",
                                     programs=len(g), value=round(A.within_auc(y, g[c].to_numpy(), pb) - A.within_auc(y, g[base].to_numpy(), pb), 4),
                                     lo=round(float(lo), 4), hi=round(float(hi), 4)))
            print(name, ftype, "done", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "contest_stage3.csv", index=False)
    # cascade on the contests: send the riskiest share by the history predictor to each judge
    cas = []
    for name, m, lab in pops[:3]:
        g = items[m].dropna(subset=["esh"])
        fail = (g[lab] == 0).to_numpy()
        for c in [x for x in ("gpt", "sonnet", "opus") if x in g]:
            for b in (10, 20, 30, 50, 100):
                k = int(round(len(g) * b / 100))
                sent = np.argsort(g["esh"].to_numpy(), kind="stable")[:k]
                flag = np.zeros(len(g), bool)
                flag[sent] = g[c].to_numpy()[sent] < 0.5
                cas.append(dict(population=name, judge=c, budget_pct=b, failure_recall=round(float((flag & fail).sum() / fail.sum()), 4),
                                failure_precision=round(float((flag & fail).sum() / max(flag.sum(), 1)), 4)))
    pd.DataFrame(cas).to_csv(OUT / "contest_cascade.csv", index=False)
    print(out[out["measure"] == "within-problem AUC"].query("failures == 'all failures'")[["population", "model", "value", "lo", "hi"]].to_string(index=False))


if __name__ == "__main__":
    {"build": build, "execprep": execprep, "execrun": execrun, "predictor": predictor, "score": score}[sys.argv[1]]()
