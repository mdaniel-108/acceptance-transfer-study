"""execution behavior on AtCoder: the AOJ execution representation on a second judge.

  python code/atc_exec.py prepare     # every AtCoder problem with sample I/O x up to 100 submissions
  wsl -d Ubuntu-22.04 -e python3 code/atc_exec.py run
  python code/atc_exec.py evaluate    # AtCoder-E settings; AOJ-E <-> AtCoder-E; AtCoder-E -> PCK

Sandbox and features exactly as `code/aoj_exec.py` (WSL Ubuntu 22.04, `unshare -rn`, 2 s / Java 4 s, 1 GB, fresh
temporary folder; `run_one` is reused). Sample input and output: CodeNet derived/input_output for AtCoder (extracted by
`cn_scale.py build`). The AtCoder Library and other non-standard headers are not installed, so programs that use them
fail to compile; the compile rate of accepted submissions is reported. Submissions: the `atcoder` set of
`cn_scale.py` (users sampled per problem, whole trajectories up to 300), shuffled, up to 100 per problem.
Inputs, outputs and code stay in config.WORK_CN (not released). Output: results/codenet_scale/ (aggregates only).
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aoj_exec as E  # noqa: E402  (no heavy imports at module level)

WIN, WSL = config.WORK_CN, config.WORK_CN_WSL
SEED, PER_PROB = 20261129, 100
FEATS = ["compile_ok", "pass_share", "all_pass", "crashed", "timeout", "max_time", "out_ratio"]


def prepare():
    import sqlite3
    import cn_scale as C
    d = C.load("atcoder")
    con = sqlite3.connect(C.DBS["atcoder"])
    io = {}
    for p, kind, text in con.execute("SELECT problem_id, kind, text FROM sample_io"):
        io.setdefault(p, {})[kind] = text
    con.close()
    probs = {p for p in d["problem"].unique() if "input" in io.get(p, {}) and "output" in io.get(p, {})}
    sub = d[d["problem"].isin(probs)].sample(frac=1, random_state=SEED)
    sub = sub[sub.groupby("problem").cumcount() < PER_PROB]
    with open(f"{WIN}/atc_exec_in.jsonl", "w", encoding="utf-8") as fo:
        for r in sub.itertuples():
            fo.write(json.dumps(dict(id=r.submission_id, src="atc", lang=r.language, code=r.code,
                                     cases=[[io[r.problem]["input"], io[r.problem]["output"]]])) + "\n")
    print(json.dumps(dict(atcoder_problems=len(probs), atcoder_submissions=len(sub))))


def run():
    items = [json.loads(line) for line in open(f"{WSL}/atc_exec_in.jsonl", encoding="utf-8")]
    outp = f"{WSL}/atc_exec_out.jsonl"
    done = {json.loads(line)["id"] for line in open(outp, encoding="utf-8")} if os.path.exists(outp) else set()
    todo = [i for i in items if i["id"] not in done]
    print("todo", len(todo), flush=True)
    t0 = time.time()
    with open(outp, "a", encoding="utf-8") as fo, ThreadPoolExecutor(max_workers=12) as ex:
        for k, r in enumerate(ex.map(E.run_one, todo), 1):
            fo.write(json.dumps(r) + "\n")
            if k % 1000 == 0:
                fo.flush()
                print(k, f"{time.time() - t0:.0f}s", flush=True)
    print("run done", flush=True)


def exec_table(path, src):
    import pandas as pd
    ex = pd.DataFrame([json.loads(line) for line in open(path, encoding="utf-8")])
    ex = ex[ex["src"] == src].copy()
    ex["pass_share"] = ex["passed"] / ex["cases"].clip(lower=1)
    ex["all_pass"] = (ex["passed"] == ex["cases"]).astype(int) * ex["compile_ok"]
    return ex[["id"] + FEATS]


def evaluate():
    import numpy as np
    import pandas as pd
    import aoj_full as A
    import cn_scale as C
    OUT = C.OUT
    dt = C.load("atcoder")
    dt = dt.merge(exec_table(f"{WIN}/atc_exec_out.jsonl", "atc"), left_on="submission_id", right_on="id").reset_index(drop=True)
    da = A.load_aoj()
    da = da.merge(exec_table(f"{config.WORK}/exec_out.jsonl", "aoj"), left_on="submission_id", right_on="id").reset_index(drop=True)
    pck = A.load_pck()
    pck["submission_id"] = pck["submission_id"].astype(str)
    pck = pck.merge(exec_table(f"{config.WORK}/exec_out.jsonl", "pck"), left_on="submission_id", right_on="id").reset_index(drop=True)
    data = {}
    for k, d in (("atcoder_e", dt), ("aoj_e", da), ("pck", pck)):
        st = A.struct_matrix(d["code"], d["language"])
        ex = d[FEATS].to_numpy(float)
        data[k] = dict(d=d, X={"execution": ex, "execution+structure": np.c_[ex, st], "structure": st},
                       tok=A.token_matrix(d["code"]))
        print(time.strftime("%H:%M:%S"), "features", k, len(d), flush=True)
    tok_p = A.modal(A.OUT / "rq1_params.json", "problem|token_sgd")
    NBT = {"atcoder_e": 500, "aoj_e": 300, "pck": 2000}
    rows = []

    def report(d, preds, label, nb):
        y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
        bs = A.boot(pd.factorize(d["user"])[0], pd.factorize(d["problem"])[0], y, preds, lab, nb, SEED)
        for k, p in preds.items():
            mm = A.metric_set(y, p, lab)
            lo, hi = A.g.ci(bs[k]["roc_auc"])
            rows.append(dict(analysis=label, model=k, kind="level", n=len(d), roc_auc=round(mm["roc_auc"], 4),
                             lo=round(lo, 4), hi=round(hi, 4), within_problem_auc=round(mm["within_problem_auc"], 4),
                             cal_slope=round(mm["cal_slope"], 4), mean_prediction=round(float(p.mean()), 4),
                             target_accepted_share=round(float(y.mean()), 4)))
        for a, b in (("execution", "tokens"), ("execution+structure", "structure"), ("execution+structure", "execution")):
            diff = bs[a]["roc_auc"] - bs[b]["roc_auc"]
            lo, hi = A.g.ci(diff)
            rows.append(dict(analysis=label, model=f"{a} minus {b}", kind="difference", n=len(d),
                             roc_auc=round(A.fast_auc(y, preds[a]) - A.fast_auc(y, preds[b]), 4), lo=round(lo, 4),
                             hi=round(hi, 4), share_replicates_above_0=round(float((diff > 0).mean()), 4)))
        print(time.strftime("%H:%M:%S"), label, [(r["model"], r["roc_auc"]) for r in rows[-(len(preds) + 3):]], flush=True)

    # within AtCoder-E
    D = data["atcoder_e"]
    d, y = D["d"], D["d"]["y"].to_numpy()
    for setting in ("participant", "problem"):
        preds = {k: np.zeros(len(d)) for k in list(D["X"]) + ["tokens"]}
        for tr, te in A.folds(d, setting, SEED):
            ig = A.inner_groups(d, setting)[tr]
            for k, X in D["X"].items():
                pp = A.choose(A.GB, A.GB_GRID, X[tr], y[tr], ig, SEED + 7)
                preds[k][te] = A.GB(**pp).fit(X[tr], y[tr]).predict(X[te])
            preds["tokens"][te] = A.TokenSGD(**tok_p).fit(D["tok"][tr], y[tr]).predict(D["tok"][te])
        report(d, preds, f"atcoder_e_{setting}", NBT["atcoder_e"])
    # transfer
    for s, t in (("aoj_e", "atcoder_e"), ("atcoder_e", "aoj_e"), ("atcoder_e", "pck")):
        S, T = data[s], data[t]
        ys, labs = S["d"]["y"].to_numpy(), S["d"]["problem"].to_numpy()
        preds = {}
        for k, X in S["X"].items():
            pp = A.choose(A.GB, A.GB_GRID, X, ys, labs, SEED + 7)
            preds[k] = A.GB(**pp).fit(X, ys).predict(T["X"][k])
        preds["tokens"] = A.TokenSGD(**tok_p).fit(S["tok"], ys).predict(T["tok"])
        report(T["d"], preds, f"{s}_to_{t}", NBT[t])
    pd.DataFrame(rows).to_csv(OUT / "atcoder_execution.csv", index=False)
    desc = {}
    for k in ("atcoder_e", "aoj_e", "pck"):
        x = data[k]["d"]
        desc[k] = dict(n=len(x), problems=int(x["problem"].nunique()), compile_ok=round(x["compile_ok"].mean(), 4),
                       compile_ok_accepted=round(x.loc[x["y"] == 1, "compile_ok"].mean(), 4),
                       all_pass=round(x["all_pass"].mean(), 4),
                       accepted_given_all_pass=round(x.loc[x["all_pass"] == 1, "y"].mean(), 4),
                       accepted_given_not_all_pass=round(x.loc[x["all_pass"] == 0, "y"].mean(), 4))
    (OUT / "atcoder_execution_summary.json").write_text(json.dumps(desc, indent=2), encoding="utf-8")
    print(json.dumps(desc), flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "run": run, "evaluate": evaluate}[sys.argv[1]]()
