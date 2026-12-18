"""RQ3 execution-behavior representation: compile and run submissions on the problem statement's sample inputs.

  python code/aoj_exec.py prepare     # choose 300 AOJ problems x up to 100 submissions + all PCK
  python code/aoj_exec.py prepare --all   # every AOJ problem with sample I/O (1,345) x up to 100
  python code/aoj_exec.py paired   # AOJ-to-PCK paired bootstrap differences
  wsl -d Ubuntu-22.04 -e python3 code/aoj_exec.py run
  python code/aoj_exec.py evaluate    # execution features alone and with structure

Sandbox: WSL Ubuntu 22.04 (gcc/g++ 11, OpenJDK), every compile and run inside `unshare -rn` (no network), run time
limit 2 s (Java 4 s), address-space limit 1 GB (Java 8 GB with a 512 MB heap: under a 4 GB limit the JVM
cannot create its 256 MB-stack thread, so no Java program runs), output capped at 1 MB, working directory a fresh temporary
folder per submission. Only statement sample inputs are used:
CodeNet derived/input_output for AOJ, the statement sample cases for PCK. Hidden or generated
tests are not used, so the features cannot reproduce the verdict. Inputs, outputs and code stay in config.WORK.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

WORK_WIN = config.WORK
WORK_WSL = config.WORK_WSL
SEED = 20261128
N_PROB, PER_PROB = 300, 100


def prepare():
    import numpy as np
    import sqlite3
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import aoj_full as A
    d = A.load_aoj()
    con = sqlite3.connect(A.DB)
    io = {}
    for p, kind, text in con.execute("SELECT problem_id, kind, text FROM sample_io"):
        io.setdefault(p, {})[kind] = text
    con.close()
    probs = sorted(p for p in d["problem"].unique() if "input" in io.get(p, {}) and "output" in io.get(p, {}))
    rng = np.random.default_rng(SEED)
    chosen = set(probs) if "--all" in sys.argv else set(rng.choice(probs, N_PROB, replace=False))
    sub = d[d["problem"].isin(chosen)].sample(frac=1, random_state=SEED)
    sub = sub[sub.groupby("problem").cumcount() < PER_PROB]
    oracle = json.load(open(config.PCK_SAMPLE_TESTS, encoding="utf-8"))
    pck = A.load_pck()
    with open(f"{WORK_WIN}/exec_in.jsonl", "w", encoding="utf-8") as fo:
        for r in sub.itertuples():
            fo.write(json.dumps(dict(id=r.submission_id, src="aoj", lang=r.language, code=r.code,
                                     cases=[[io[r.problem]["input"], io[r.problem]["output"]]])) + "\n")
        for r in pck.itertuples():
            k = str(int(r.problem) - 794)
            cases = [[c["input"], c["expected"]] for c in oracle[k]["kept"] if c["kind"] == "sample"]
            fo.write(json.dumps(dict(id=str(r.submission_id), src="pck", lang=r.language, code=r.code,
                                     cases=cases)) + "\n")
    print(json.dumps(dict(aoj_problems=len(chosen), aoj_submissions=len(sub), pck_submissions=len(pck),
                          aoj_problems_with_sample_io=len(probs))))


def norm(s):
    return "\n".join(line.rstrip() for line in s.strip().splitlines())


def run_one(item):
    lang, code = item["lang"], item["code"]
    res = dict(id=item["id"], src=item["src"], compile_ok=0, cases=len(item["cases"]), ran=0, passed=0,
               crashed=0, timeout=0, max_time=0.0, out_ratio=0.0)
    with tempfile.TemporaryDirectory() as td:
        if lang == "Java":
            import re
            m = re.search(r"public\s+(?:final\s+)?class\s+(\w+)", code)
            cls = m.group(1) if m else "Main"
            fn = os.path.join(td, f"{cls}.java")
            cmd = ["javac", "-nowarn", "-encoding", "UTF-8", "-d", td, fn]
            exe = ["java", "-Xss256m", "-Xmx512m", "-cp", td, cls]
            tl = 4
        else:
            fn = os.path.join(td, "a.c" if lang == "C" else "a.cpp")
            cc = ["gcc", "-std=gnu11"] if lang == "C" else ["g++", "-std=gnu++17"]
            cmd = cc + ["-O2", "-w", fn, "-o", os.path.join(td, "a.out"), "-lm"]
            exe = [os.path.join(td, "a.out")]
            tl = 2
        Path(fn).write_text(code, encoding="utf-8", errors="replace")
        try:
            c = subprocess.run(["unshare", "-rn"] + cmd, capture_output=True, timeout=60, cwd=td)
        except subprocess.TimeoutExpired:
            return res
        if c.returncode != 0:
            return res
        res["compile_ok"] = 1
        ratios = []
        for inp, exp in item["cases"]:
            lim = "ulimit -v 8000000; " if lang == "Java" else "ulimit -v 1048576; "  # Java: see docstring
            t0 = time.time()
            try:
                r = subprocess.run(["unshare", "-rn", "bash", "-c", lim + "exec " + " ".join(exe)],
                                   input=inp.encode(), capture_output=True, timeout=tl, cwd=td)
                dt = time.time() - t0
                res["ran"] += 1
                res["max_time"] = max(res["max_time"], dt)
                out = r.stdout[:1_000_000].decode("utf-8", errors="replace")
                if r.returncode != 0:
                    res["crashed"] += 1
                if norm(out) == norm(exp):
                    res["passed"] += 1
                ratios.append(len(norm(out)) / max(len(norm(exp)), 1))
            except subprocess.TimeoutExpired:
                res["timeout"] += 1
                res["max_time"] = max(res["max_time"], float(tl))
        res["out_ratio"] = float(sum(ratios) / len(ratios)) if ratios else 0.0
    return res


def run():
    items = [json.loads(line) for line in open(f"{WORK_WSL}/exec_in.jsonl", encoding="utf-8")]
    done = set()
    outp = f"{WORK_WSL}/exec_out.jsonl"
    if os.path.exists(outp):
        done = {json.loads(line)["id"] for line in open(outp, encoding="utf-8")}
    todo = [i for i in items if i["id"] not in done]
    print("todo", len(todo), flush=True)
    t0 = time.time()
    with open(outp, "a", encoding="utf-8") as fo, ThreadPoolExecutor(max_workers=8) as ex:
        for k, r in enumerate(ex.map(run_one, todo), 1):
            fo.write(json.dumps(r) + "\n")
            if k % 1000 == 0:
                fo.flush()
                print(k, f"{time.time() - t0:.0f}s", flush=True)
    print("run done", flush=True)


def evaluate():
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import aoj_full as A
    ex = pd.DataFrame([json.loads(line) for line in open(f"{WORK_WIN}/exec_out.jsonl", encoding="utf-8")])
    ex["pass_share"] = ex["passed"] / ex["cases"].clip(lower=1)
    ex["all_pass"] = (ex["passed"] == ex["cases"]).astype(int) * ex["compile_ok"]
    feats = ["compile_ok", "pass_share", "all_pass", "crashed", "timeout", "max_time", "out_ratio"]
    d = A.load_aoj()
    pck = A.load_pck()
    pck["submission_id"] = pck["submission_id"].astype(str)
    da = d.merge(ex[ex["src"] == "aoj"][["id"] + feats], left_on="submission_id", right_on="id").reset_index(drop=True)
    pa = pck.merge(ex[ex["src"] == "pck"][["id"] + feats], left_on="submission_id", right_on="id").reset_index(drop=True)
    sta = A.struct_matrix(da["code"], da["language"])
    stp = A.struct_matrix(pa["code"], pa["language"])
    reps = {"execution": (da[feats].to_numpy(float), pa[feats].to_numpy(float)),
            "execution+structure": (np.c_[da[feats].to_numpy(float), sta], np.c_[pa[feats].to_numpy(float), stp]),
            "structure": (sta, stp)}
    y, lab = da["y"].to_numpy(), da["problem"].to_numpy()
    yp, labp = pa["y"].to_numpy(), pa["problem"].to_numpy()
    rows = []
    for rep, (X, Xp) in reps.items():
        for setting in ("participant", "problem"):
            P = np.zeros(len(da))
            for tr, te in A.folds(da, setting, SEED):
                params = A.choose(A.GB, A.GB_GRID, X[tr], y[tr], A.inner_groups(da, setting)[tr], SEED + 7)
                P[te] = A.GB(**params).fit(X[tr], y[tr]).predict(X[te])
            m = A.metric_set(y, P, lab)
            bs = A.boot(pd.factorize(da["user"])[0], pd.factorize(da["problem"])[0], y, {"p": P}, lab, 1000, SEED)
            lo, hi = A.g.ci(bs["p"]["roc_auc"])
            rows.append(dict(representation=rep, target=f"aoj_{setting}", n=len(da),
                             **{k: round(v, 4) for k, v in m.items()}, roc_auc_lo=round(lo, 4), roc_auc_hi=round(hi, 4)))
        params = A.choose(A.GB, A.GB_GRID, X, y, lab, SEED + 7)
        pp = A.GB(**params).fit(X, y).predict(Xp)
        m = A.metric_set(yp, pp, labp)
        bs = A.boot(pd.factorize(pa["user"])[0], pd.factorize(pa["problem"])[0], yp, {"p": pp}, labp, 2000, SEED)
        lo, hi = A.g.ci(bs["p"]["roc_auc"])
        rows.append(dict(representation=rep, target="aoj_to_pck", n=len(pa), **{k: round(v, 4) for k, v in m.items()},
                         roc_auc_lo=round(lo, 4), roc_auc_hi=round(hi, 4)))
    desc = dict(aoj=dict(n=len(da), compile_ok=round(da["compile_ok"].mean(), 4),
                         all_pass=round(da["all_pass"].mean(), 4),
                         accepted_given_all_pass=round(da.loc[da["all_pass"] == 1, "y"].mean(), 4),
                         accepted_given_not_all_pass=round(da.loc[da["all_pass"] == 0, "y"].mean(), 4)),
                pck=dict(n=len(pa), compile_ok=round(pa["compile_ok"].mean(), 4),
                         all_pass=round(pa["all_pass"].mean(), 4),
                         accepted_given_all_pass=round(pa.loc[pa["all_pass"] == 1, "y"].mean(), 4),
                         accepted_given_not_all_pass=round(pa.loc[pa["all_pass"] == 0, "y"].mean(), 4)))
    pd.DataFrame(rows).to_csv(A.OUT / "rq3_execution.csv", index=False)
    (A.OUT / "execution_summary.json").write_text(json.dumps(desc, indent=2, default=float), encoding="utf-8")
    print(json.dumps(desc, default=float))


def paired():
    """AOJ-to-PCK paired differences (same PCK rows, same bootstrap replicates for every model).

    Refits the AOJ-to-PCK models of evaluate() (same parameter choice) and the RQ2 token model (all AOJ, modal
    unseen-problem alpha), plus a token model trained on the executed AOJ subset only. Writes rq3_execution_paired.csv.
    """
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import aoj_full as A
    ex = pd.DataFrame([json.loads(line) for line in open(f"{WORK_WIN}/exec_out.jsonl", encoding="utf-8")])
    ex["pass_share"] = ex["passed"] / ex["cases"].clip(lower=1)
    ex["all_pass"] = (ex["passed"] == ex["cases"]).astype(int) * ex["compile_ok"]
    feats = ["compile_ok", "pass_share", "all_pass", "crashed", "timeout", "max_time", "out_ratio"]
    d = A.load_aoj().reset_index(drop=True)
    d["row"] = np.arange(len(d))
    pck = A.load_pck()
    pck["submission_id"] = pck["submission_id"].astype(str)
    da = d.merge(ex[ex["src"] == "aoj"][["id"] + feats], left_on="submission_id", right_on="id").reset_index(drop=True)
    pa = pck.merge(ex[ex["src"] == "pck"][["id"] + feats], left_on="submission_id", right_on="id").reset_index(drop=True)
    assert len(pa) == len(pck)
    sta, stp = A.struct_matrix(da["code"], da["language"]), A.struct_matrix(pa["code"], pa["language"])
    y, lab, yp, labp = da["y"].to_numpy(), da["problem"].to_numpy(), pa["y"].to_numpy(), pa["problem"].to_numpy()
    preds = {}
    for rep, (X, Xp) in {"execution": (da[feats].to_numpy(float), pa[feats].to_numpy(float)),
                         "execution+structure": (np.c_[da[feats].to_numpy(float), sta], np.c_[pa[feats].to_numpy(float), stp]),
                         "structure": (sta, stp)}.items():
        params = A.choose(A.GB, A.GB_GRID, X, y, lab, SEED + 7)
        preds[rep] = A.GB(**params).fit(X, y).predict(Xp)
    Xtok = A.cache("aoj_tok", lambda: A.token_matrix(d["code"]))
    Ptok = A.token_matrix(pa["code"])
    tok_p = A.modal(A.OUT / "rq1_params.json", "problem|token_sgd")
    preds["tokens (all AOJ, RQ2)"] = A.TokenSGD(**tok_p).fit(Xtok, d["y"].to_numpy()).predict(Ptok)
    sub = da["row"].to_numpy()
    preds["tokens (executed AOJ subset)"] = A.TokenSGD(**tok_p).fit(Xtok[sub], y).predict(Ptok)
    bs = A.boot(pd.factorize(pa["user"])[0], pd.factorize(pa["problem"])[0], yp, preds, labp, 2000, SEED)
    rows = []
    for k, p in preds.items():
        lo, hi = A.g.ci(bs[k]["roc_auc"])
        rows.append(dict(comparison=k, kind="level", estimate=round(A.fast_auc(yp, p), 4), lo=round(lo, 4), hi=round(hi, 4)))
    pairs = [("execution", "tokens (all AOJ, RQ2)"), ("execution", "tokens (executed AOJ subset)"),
             ("execution+structure", "tokens (all AOJ, RQ2)"), ("execution+structure", "structure"),
             ("execution", "structure"), ("execution+structure", "execution")]
    for a, b in pairs:
        diff = bs[a]["roc_auc"] - bs[b]["roc_auc"]
        lo, hi = A.g.ci(diff)
        rows.append(dict(comparison=f"{a} minus {b}", kind="difference",
                         estimate=round(A.fast_auc(yp, preds[a]) - A.fast_auc(yp, preds[b]), 4),
                         lo=round(lo, 4), hi=round(hi, 4), share_replicates_above_0=round(float((diff > 0).mean()), 4)))
    out = pd.DataFrame(rows)
    out.to_csv(A.OUT / "rq3_execution_paired.csv", index=False)
    print(out.to_string(), flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "run": run, "evaluate": evaluate, "paired": paired}[sys.argv[1]]()
