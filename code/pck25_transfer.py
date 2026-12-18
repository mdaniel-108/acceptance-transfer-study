"""Second AI-assisted target: the PCK 2025 session (participants consented to research use of their submissions).

The transferable predictor of code/transfer_predictor.py, trained on the two judges exactly as for PCK 2026, is
applied unchanged to the 517 submissions of the PCK 2025 session: no PCK 2025 label is used for fitting, tuning or
calibration.

  python code/pck25_transfer.py samples    # statement samples from AOJ 4071-4083 (public AOJ API, 1 request/s)
  python code/pck25_transfer.py prepare    # sandbox input for the 517 submissions
  wsl -d Ubuntu-22.04 -e python3 code/pck25_transfer.py run
  python code/pck25_transfer.py evaluate   # deploy_eval metrics, both judges -> PCK 2025
  python code/pck25_transfer.py languages  # compile and sample-pass rates per language on all four datasets

Data: the private PCK 2025 package (config.PCK25_PACKAGE, file codes.csv): 517 submissions, 15 participants,
13 problems (judge IDs 770-782), public on AOJ as problems 4071-4083 (same titles, same order). Only the sample
input/output pairs printed in the English statements are used, as for PCK 2026. Code, inputs and outputs stay in
config.WORK; output: results/pck25_transfer/ (aggregates only).
"""
from __future__ import annotations

import csv
import html
import io
import json
import os
import re
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import config  # noqa: E402

WIN, WSL = os.path.join(config.WORK, "pck25"), os.path.join(config.WORK_WSL, "pck25")
PKG = config.PCK25_PACKAGE
OUT = ROOT / "results" / "pck25_transfer"
AOJ = {str(770 + k): str(4071 + k) for k in range(13)}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def samples():
    os.makedirs(WIN, exist_ok=True)
    res = {}
    for judge, aoj in AOJ.items():
        f = Path(WIN) / f"desc_{aoj}.json"
        if not f.exists():
            req = urllib.request.Request(f"https://onlinejudge.u-aizu.ac.jp/api/resources/descriptions/en/{aoj}",
                                         headers={"User-Agent": "research-client"})
            f.write_bytes(urllib.request.urlopen(req, timeout=60).read())
            time.sleep(1)
        h = json.loads(f.read_text(encoding="utf-8"))["html"]
        # walk headings and <pre> blocks in order; a <pre> after a "Sample Input" heading is an input, after a
        # "Sample Output" heading an output
        toks = re.finditer(r"<h\d[^>]*>(.*?)</h\d>|<h\d[^>]*>([^<]*)|<pre[^>]*>(.*?)</pre>", h, re.S | re.I)
        state, ins, outs = None, [], []
        for m in toks:
            if m.group(3) is not None:
                txt = html.unescape(re.sub(r"<[^>]+>", "", m.group(3))).strip("\n") + "\n"  # as in the 2026 oracle
                if state == "in":
                    ins.append(txt)
                elif state == "out":
                    outs.append(txt)
                state = None
            else:
                head = (m.group(1) or m.group(2) or "").lower()
                if "sample input" in head and "output" not in head.replace("sample input and output", ""):
                    state = "in"
                elif "sample output" in head:
                    state = "out"
                elif "sample input and output" in head:
                    state = None
        res[judge] = dict(aoj=aoj, cases=[[i, o] for i, o in zip(ins, outs)], n_in=len(ins), n_out=len(outs))
        log(judge, aoj, len(ins), len(outs))
    (Path(WIN) / "samples.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def load():
    import pandas as pd
    raw = zipfile.ZipFile(PKG).read("codes.csv")
    d = pd.DataFrame(list(csv.DictReader(io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8-sig"))))
    d["submission_id"] = "p25_" + d["file_id"].astype(str)
    d["user"], d["problem"] = d["user_id"], d["problem_no"]
    d["t"] = d["submit_datetime"].astype(float) * 86400.0
    d["verdict"] = d["result"]
    d["y"] = (d["result"] == "Accept").astype(int)
    assert d["submission_id"].is_unique and set(d["problem"]) == set(AOJ)
    return d.sort_values(["user", "problem", "t", "submission_id"]).reset_index(drop=True)


def prepare():
    S = json.loads((Path(WIN) / "samples.json").read_text(encoding="utf-8"))
    d = load()
    with open(f"{WIN}/exec_in.jsonl", "w", encoding="utf-8") as fo:
        for r in d.itertuples():
            fo.write(json.dumps(dict(id=r.submission_id, src="pck25", lang=r.language, code=r.code,
                                     cases=S[r.problem]["cases"])) + "\n")
    log("prepared", len(d), d["language"].value_counts().to_dict())


def run():
    from concurrent.futures import ThreadPoolExecutor
    import aoj_exec as E
    items = [json.loads(line) for line in open(f"{WSL}/exec_in.jsonl", encoding="utf-8")]
    outp = f"{WSL}/exec_out.jsonl"
    done = {json.loads(line)["id"] for line in open(outp, encoding="utf-8")} if os.path.exists(outp) else set()
    todo = [i for i in items if i["id"] not in done]
    print("todo", len(todo), flush=True)
    with open(outp, "a", encoding="utf-8") as fo, ThreadPoolExecutor(max_workers=8) as ex:
        for r in ex.map(E.run_one, todo):
            fo.write(json.dumps(r) + "\n")
    print("run done", flush=True)


def dataset():
    import numpy as np
    import aoj_full as A
    import atc_exec as X
    import transfer_predictor as T
    d = load()
    H = T.with_history(d, "t", "verdict").loc[d["submission_id"]].to_numpy(float)
    d = d.assign(_h=list(H))
    d = d.merge(X.exec_table(f"{WIN}/exec_out.jsonl", "pck25"), left_on="submission_id", right_on="id")
    d = d.reset_index(drop=True)
    H = np.vstack(d.pop("_h").to_numpy())
    V = {"E": d[X.FEATS].to_numpy(float), "S": A.struct_matrix(d["code"], d["language"]), "H": H}
    log("dataset pck25", len(d), {k: v.shape[1] for k, v in V.items()})
    return dict(d=d, V=V, tok=A.token_matrix(d["code"]), t=d["t"].to_numpy(float))


def evaluate():
    import pandas as pd
    import deploy_eval as D
    import transfer_predictor as T
    OUT.mkdir(parents=True, exist_ok=True)
    D.NB["pck25"] = 2000
    data = {k: T.dataset(k) for k in ("aoj_e", "atcoder_e", "pck")}
    data["pck25"] = dataset()
    rows, prow, rel, perp = [], [], [], []
    for tgt in ("pck25", "pck"):  # PCK 2026 rerun: the same frozen model must reproduce the reported values
        r, p, rl, pp = D.evaluate(data, "pooled", tgt)
        rows += r
        prow += p
        rel += rl
        perp.append(pp)
        pd.DataFrame(rows).to_csv(OUT / "deploy_metrics.csv", index=False)
        pd.DataFrame(prow).to_csv(OUT / "cold_start.csv", index=False)
        pd.DataFrame(rel).to_csv(OUT / "reliability.csv", index=False)
        (OUT / "per_problem_calibration.json").write_text(json.dumps(perp, indent=1), encoding="utf-8")
    d = data["pck25"]["d"]
    info = dict(n=len(d), participants=int(d["user"].nunique()), problems=int(d["problem"].nunique()),
                accepted=int(d["y"].sum()), accepted_share=round(float(d["y"].mean()), 4),
                languages=d["language"].value_counts().to_dict(),
                compile_ok=int(d["compile_ok"].sum()), all_samples_passed=int(d["all_pass"].sum()),
                accepted_and_all_passed=int(((d["y"] == 1) & (d["all_pass"] == 1)).sum()),
                sample_cases_per_problem={k: len(v["cases"]) for k, v in json.loads(
                    (Path(WIN) / "samples.json").read_text(encoding="utf-8")).items()})
    (OUT / "pck25_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    log("done", info)


def languages():
    import pandas as pd
    import aoj_full as A
    import atc_exec as X
    import cn_scale as C
    rows = []

    def summ(name, d, ex):
        d = d.copy()
        d["submission_id"] = d["submission_id"].astype(str)
        m = d.merge(ex, left_on="submission_id", right_on="id")
        for lang, g in m.groupby("language"):
            acc = g[g["y"] == 1]
            rows.append(dict(dataset=name, language=lang, n=len(g), compile_ok=g.compile_ok.mean(),
                             all_pass=g.all_pass.mean(), crash_all=g.crashed.mean(), accepted=len(acc),
                             accepted_all_pass=acc.all_pass.mean()))
    summ("AOJ", A.load_aoj(), X.exec_table(os.path.join(config.WORK, "exec_out.jsonl"), "aoj"))
    summ("AtCoder", C.load("atcoder"), X.exec_table(f"{X.WIN}/atc_exec_out.jsonl", "atc"))
    summ("PCK 2026", A.load_pck(), X.exec_table(os.path.join(config.WORK, "exec_out.jsonl"), "pck"))
    summ("PCK 2025", load(), X.exec_table(f"{WIN}/exec_out.jsonl", "pck25"))
    out = pd.DataFrame(rows).round(3)
    out.to_csv(OUT / "execution_by_language.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    {"samples": samples, "prepare": prepare, "run": run, "evaluate": evaluate, "languages": languages}[sys.argv[1]]()
