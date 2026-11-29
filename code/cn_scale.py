"""scale-up: AOJ without the 300 cap, AtCoder as a second human-era judge, and transfer.

  python code/cn_scale.py build      # one pass over the CodeNet archive
  python code/cn_scale.py rq1 aoj_all
  python code/cn_scale.py rq1 atcoder
  python code/cn_scale.py transfer   # every source -> every other target, and -> PCK 2026
  python code/cn_scale.py process    # process/history features, incl. AtCoder uncapped
  python code/cn_scale.py paired     # paired differences between RQ1 settings (saved predictions)
  python code/cn_scale.py pooled     # AOJ uncapped + AtCoder pooled -> PCK 2026, against each alone

Datasets (same eligibility rule as the capped set: C, C++, Java; at least 100 submissions, 30 users and an accepted share in
[0.05, 0.95] per problem; 120 CodeNet problems used in an earlier project excluded):
  aoj_all       every eligible AOJ submission (no cap); contains the capped set (`config.WORK/full.csv`).
  atcoder       eligible AtCoder problems, users sampled per problem with whole trajectories up to 300 submissions
                (the capped-set rule), because the uncapped set (about 7.4 million) does not fit the token pipeline.
  atcoder_all   every eligible AtCoder submission, metadata only (no code): process and history features only.
Repeats: one. aoj_all uses the modal RQ1 parameters of the capped run (fixed); atcoder chooses them by grouped inner
cross-validation, as RQ1. Two-way cluster bootstrap (replicate counts in the outputs). Outputs:
results/codenet_scale/ (aggregates only); work data in config.WORK_CN/ (not released).
"""
from __future__ import annotations

import collections
import csv
import json
import random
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
import aoj_full as A  # noqa: E402
import aoj_process as P  # noqa: E402

CN, TAR, SEED = A.CN, A.TAR, A.SEED
W = Path(config.WORK_CN)
OUT = ROOT / "results" / "codenet_scale"
FILES = {"aoj_all": W / "aoj_all.csv", "atcoder": W / "atcoder.csv", "atcoder_all": W / "atcoder_all.csv",
         "aoj_cap": A.FULL}
DBS = {"aoj_all": A.DB, "aoj_cap": A.DB, "atcoder": W / "atcoder_code.sqlite"}
NB = {"aoj_all": 300, "atcoder": 500, "aoj_cap": 500, "atcoder_all": 200, "pck": 2000}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def eligible(ds, excluded):
    for r in csv.DictReader(open(CN / "metadata" / "problem_list.csv", encoding="utf-8")):
        pid = r["id"]
        if r["dataset"] != ds or pid in excluded:
            continue
        try:
            subs = [x for x in csv.DictReader(open(CN / "metadata" / f"{pid}.csv", encoding="utf-8"))
                    if x["language"] in A.LANGS]
        except FileNotFoundError:
            continue
        if not subs:
            continue
        users = sorted({x["user_id"] for x in subs})
        ac = sum(x["status"] == "Accepted" for x in subs) / len(subs)
        if len(subs) < A.MIN_SUBS or len(users) < A.MIN_USERS or not (A.AC_LO <= ac <= A.AC_HI):
            continue
        yield pid, subs, users


def rows_for(pid, subs, users, cap, rng):
    by = collections.defaultdict(list)
    for x in subs:
        by[x["user_id"]].append(x)
    users = list(users)
    if cap:
        rng.shuffle(users)
    out, n = [], 0
    for u in users:
        if cap and n >= cap:
            break
        traj = sorted(by[u], key=lambda x: (int(x["date"]), x["submission_id"]))
        if cap:
            traj = traj[: cap - n]
        for k, x in enumerate(traj, 1):
            out.append(dict(submission_id=x["submission_id"], problem_id=pid, user_id=u, date=x["date"],
                            language=x["language"], ext=x["filename_ext"], status=x["status"], attempt=k))
        n += len(traj)
    return out


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def build():
    W.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    excluded = {r["problem_id"] for r in csv.DictReader(open(A.EXCLUDED_PROBLEMS, encoding="utf-8"))}
    rng = random.Random(SEED)
    aoj, atc, atc_all = [], [], []
    for pid, subs, users in eligible("AIZU", excluded):
        aoj += rows_for(pid, subs, users, None, rng)
    log("aoj_all rows", len(aoj))
    for pid, subs, users in eligible("AtCoder", excluded):
        atc += rows_for(pid, subs, users, A.CAP, rng)
        atc_all += [{k: v for k, v in r.items() if k != "ext"} for r in rows_for(pid, subs, users, None, rng)]
    log("atcoder rows", len(atc), "atcoder_all rows", len(atc_all))
    write_csv(FILES["aoj_all"], aoj)
    write_csv(FILES["atcoder"], atc)
    write_csv(FILES["atcoder_all"], atc_all)
    del atc_all
    cons = {"aoj": sqlite3.connect(A.DB), "atc": sqlite3.connect(DBS["atcoder"])}
    for c in cons.values():
        c.execute("CREATE TABLE IF NOT EXISTS code (submission_id TEXT PRIMARY KEY, code TEXT)")
        c.execute("CREATE TABLE IF NOT EXISTS sample_io (problem_id TEXT, kind TEXT, text TEXT, "
                  "PRIMARY KEY (problem_id, kind))")
    want = {}
    for key, rows in (("aoj", aoj), ("atc", atc)):
        have = {r[0] for r in cons[key].execute("SELECT submission_id FROM code")}
        for r in rows:
            if r["submission_id"] not in have:
                want[f"Project_CodeNet/data/{r['problem_id']}/{r['language']}/{r['submission_id']}.{r['ext']}"] = \
                    (key, r["submission_id"])
    io_want = {f"Project_CodeNet/derived/input_output/data/{p}/{f}": "atc"
               for p in {r["problem_id"] for r in atc} for f in ("input.txt", "output.txt")}
    log("to extract", len(want))
    got, io = collections.Counter(), 0
    with tarfile.open(TAR, "r|gz") as t:
        for m in t:
            if not m.isfile():
                continue
            if m.name in want:
                key, sid = want[m.name]
                cons[key].execute("INSERT OR REPLACE INTO code VALUES (?, ?)",
                                  (sid, t.extractfile(m).read().decode("utf-8", errors="replace")))
                got[key] += 1
                if sum(got.values()) % 50000 == 0:
                    for c in cons.values():
                        c.commit()
                    log("extracted", dict(got))
            elif m.name in io_want:
                parts = m.name.split("/")
                cons["atc"].execute("INSERT OR REPLACE INTO sample_io VALUES (?, ?, ?)",
                                    (parts[-2], parts[-1][:-4], t.extractfile(m).read().decode("utf-8", errors="replace")))
                io += 1
    for c in cons.values():
        c.commit()
        c.close()
    info = {}
    for name, rows in (("aoj_all", aoj), ("atcoder", atc)):
        d = pd.DataFrame(rows)
        info[name] = dict(problems=int(d["problem_id"].nunique()), submissions=len(d),
                          users=int(d["user_id"].nunique()),
                          trajectories=int(d.groupby(["user_id", "problem_id"]).ngroups),
                          accepted_share=round(float((d["status"] == "Accepted").mean()), 4),
                          language=d["language"].value_counts().to_dict(),
                          years=[int(pd.to_datetime(d["date"].astype(int).min(), unit="s").year),
                                 int(pd.to_datetime(d["date"].astype(int).max(), unit="s").year)])
    d = pd.read_csv(FILES["atcoder_all"], dtype=str, usecols=["problem_id", "user_id", "status"])
    info["atcoder_all"] = dict(problems=int(d["problem_id"].nunique()), submissions=len(d),
                               users=int(d["user_id"].nunique()),
                               accepted_share=round(float((d["status"] == "Accepted").mean()), 4), code="not used")
    info["extracted"] = dict(got)
    info["atcoder_problems_with_sample_io"] = io // 2
    (OUT / "data_summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log(json.dumps(info))


def load(name, with_code=True):
    d = pd.read_csv(FILES[name], dtype=str)
    if with_code:
        con = sqlite3.connect(DBS[name])
        ids = set(d["submission_id"])
        code = {k: v for k, v in con.execute("SELECT submission_id, code FROM code") if k in ids}
        con.close()
        d["code"] = d["submission_id"].map(code)
        d = d[d["code"].notna()].reset_index(drop=True)
    d["y"] = (d["status"] == "Accepted").astype(int)
    d["user"], d["problem"] = d["user_id"], d["problem_id"]
    return d


def cached(name, kind, d):
    p = W / f"{name}_{kind}"
    if kind == "tok":
        import scipy.sparse as sp
        if p.with_suffix(".npz").exists():
            return sp.load_npz(p.with_suffix(".npz"))
        X = A.token_matrix(d["code"])
        sp.save_npz(p.with_suffix(".npz"), X)
        return X
    if p.with_suffix(".npy").exists():
        return np.load(p.with_suffix(".npy"))
    X = A.struct_matrix(d["code"], d["language"])
    np.save(p.with_suffix(".npy"), X)
    return X


def rq1(name):
    OUT.mkdir(parents=True, exist_ok=True)
    d = load(name)
    log("loaded", name, len(d))
    Xtok, Xst = cached(name, "tok", d), cached(name, "struct", d)
    log("features")
    y = d["y"].to_numpy()
    fixed = name == "aoj_all"
    rows, params_log = [], collections.defaultdict(list)
    for setting in A.SETTINGS:
        preds = {m: np.full(len(d), np.nan) for m in A.MODELS}
        for tr, te in A.folds(d, setting, SEED):
            for m in A.MODELS:
                if fixed and m == "token_sgd":
                    pp = A.modal(A.OUT / "rq1_params.json", f"{setting}|token_sgd")
                    preds[m][te] = A.TokenSGD(**pp).fit(Xtok[tr], y[tr]).predict(Xtok[te])
                elif fixed and m == "struct_gb":
                    pp = A.modal(A.OUT / "rq1_params.json", f"{setting}|struct_gb")
                    preds[m][te] = A.GB(**pp).fit(Xst[tr], y[tr]).predict(Xst[te])
                else:
                    preds[m][te], pp = A.fit_predict(m, d, Xtok, Xst, tr, te, setting, SEED)
                if pp:
                    params_log[f"{setting}|{m}"].append(json.dumps(pp))
            log(setting, "fold", len(te))
        keep = np.isfinite(preds["token_sgd"])
        sub = d[keep].reset_index(drop=True)
        rows += P.summarize(sub, {k: v[keep] for k, v in preds.items()}, f"{name}_{setting}", NB[name])
        np.save(W / f"{name}_{setting}_preds.npy", np.vstack([preds[m] for m in A.MODELS]))
    pd.DataFrame(rows).to_csv(OUT / f"rq1_{name}.csv", index=False)
    (OUT / f"rq1_{name}_params.json").write_text(
        json.dumps({k: collections.Counter(v) for k, v in params_log.items()}, indent=1), encoding="utf-8")
    log("rq1 done", name)


def transfer():
    OUT.mkdir(parents=True, exist_ok=True)
    srcs = {k: load(k) for k in ("aoj_cap", "aoj_all", "atcoder")}
    pck = A.load_pck()
    tgts = {"pck": pck, "atcoder": srcs["atcoder"], "aoj_cap": srcs["aoj_cap"]}
    feats = {}
    for k, d in srcs.items():
        feats[k] = (cached(k, "tok", d) if k != "aoj_cap" else A.cache("aoj_tok", lambda: A.token_matrix(d["code"])),
                    cached(k, "struct", d) if k != "aoj_cap" else A.cache("aoj_struct", lambda: A.struct_matrix(d["code"], d["language"])))
    feats["pck"] = (A.token_matrix(pck["code"]), A.struct_matrix(pck["code"], pck["language"]))
    tok_p = A.modal(A.OUT / "rq1_params.json", "problem|token_sgd")
    gb_p = A.modal(A.OUT / "rq1_params.json", "problem|struct_gb")
    rows = []
    for s, ds in srcs.items():
        Xt, Xs = feats[s]
        y = ds["y"].to_numpy()
        mt, ms = A.TokenSGD(**tok_p).fit(Xt, y), A.GB(**gb_p).fit(Xs, y)
        for t, dt in tgts.items():
            if t == s or (s.startswith("aoj") and t.startswith("aoj")):
                continue
            Tt, Ts = feats[t]
            preds = {"tokens": mt.predict(Tt), "structure": ms.predict(Ts)}
            r = P.summarize(dt, preds, f"{s}_to_{t}", NB[t])
            for row in r:
                row["mean_prediction"] = round(float(preds[row["features"]].mean()), 4)
                row["target_accepted_share"] = round(float(dt["y"].mean()), 4)
            rows += r
            log(s, "->", t, [(x["features"], x["roc_auc"]) for x in r])
    pd.DataFrame(rows).to_csv(OUT / "transfer.csv", index=False)
    log("transfer done")


def pf(d, verdict_col="status"):
    return P.process_features(d, "date", verdict_col, d["y"]).to_numpy(float)


def process():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    data = {}
    for name in ("aoj_all", "atcoder", "atcoder_all"):
        d = load(name, with_code=False)
        d["date"] = d["date"].astype(float)
        data[name] = (d, pf(d))
        log("process features", name, len(d))
        for setting in ("participant", "problem", "crossed"):
            preds = {"process": P.run_gb(d, data[name][1], setting, 1, P.AOJ_GB)}
            keep = np.isfinite(preds["process"])
            rows += P.summarize(d[keep].reset_index(drop=True), {"process": preds["process"][keep]},
                                f"{name}_{setting}", NB[name])
    # transfer of process models across judges and to PCK
    pck = A.load_pck()
    pck["t"] = [pd.to_datetime(s, utc=True).timestamp() for s in pck["submitted_at"]]  # epoch seconds (datetime unit is microseconds)
    Xp = P.process_features(pck, "t", "verdict", pck["y"]).to_numpy(float)
    aoj_cap = A.load_aoj()
    aoj_cap["date"] = aoj_cap["date"].astype(float)
    data["aoj_cap"] = (aoj_cap, pf(aoj_cap))
    tg = {"pck": (pck, Xp), "atcoder": data["atcoder"], "aoj_cap": data["aoj_cap"]}
    for s in ("aoj_cap", "aoj_all", "atcoder", "atcoder_all"):
        ds, Xs = data[s]
        m = A.GB(**P.AOJ_GB).fit(Xs, ds["y"].to_numpy())
        for t, (dt, Xt) in tg.items():
            if t == s or (s.startswith("aoj") and t.startswith("aoj")) or (s.startswith("atcoder") and t == "atcoder"):
                continue
            p = m.predict(Xt)
            r = P.summarize(dt, {"process": p}, f"{s}_to_{t}", NB[t])
            r[0]["mean_prediction"] = round(float(p.mean()), 4)
            r[0]["target_accepted_share"] = round(float(dt["y"].mean()), 4)
            rows += r
    pd.DataFrame(rows).to_csv(OUT / "process.csv", index=False)
    log("process done")


def pooled():
    """Training on AOJ uncapped and AtCoder pooled, against each alone, tested on PCK 2026 (tokens, structure,
    process). Parameters as `transfer` and `process`. One PCK bootstrap shared by all predictions, so the pooled minus
    single-source differences are paired."""
    OUT.mkdir(parents=True, exist_ok=True)
    import scipy.sparse as sp
    pck = A.load_pck()
    pck["t"] = [pd.to_datetime(s, utc=True).timestamp() for s in pck["submitted_at"]]  # epoch seconds (datetime unit is microseconds)
    T = {"tokens": A.token_matrix(pck["code"]), "structure": A.struct_matrix(pck["code"], pck["language"]),
         "process": P.process_features(pck, "t", "verdict", pck["y"]).to_numpy(float)}
    tok_p = A.modal(A.OUT / "rq1_params.json", "problem|token_sgd")
    gb_p = A.modal(A.OUT / "rq1_params.json", "problem|struct_gb")
    F, Y = {}, {}
    for k in ("aoj_all", "atcoder"):
        d = load(k)
        d["date"] = d["date"].astype(float)
        F[k] = {"tokens": cached(k, "tok", d), "structure": cached(k, "struct", d), "process": pf(d)}
        Y[k] = d["y"].to_numpy()
        del d
        log("features", k)
    F["pooled"] = {v: (sp.vstack([F["aoj_all"][v], F["atcoder"][v]]).tocsr() if v == "tokens"
                       else np.vstack([F["aoj_all"][v], F["atcoder"][v]])) for v in T}
    Y["pooled"] = np.r_[Y["aoj_all"], Y["atcoder"]]
    preds = {}
    for s in ("aoj_all", "atcoder", "pooled"):
        for v in T:
            m = (A.TokenSGD(**tok_p) if v == "tokens" else A.GB(**(gb_p if v == "structure" else P.AOJ_GB)))
            preds[f"{s}|{v}"] = m.fit(F[s][v], Y[s]).predict(T[v])
            log(s, v, round(A.fast_auc(pck["y"].to_numpy(), preds[f"{s}|{v}"]), 4))
    y, lab = pck["y"].to_numpy(), pck["problem"].to_numpy()
    bs = A.boot(pd.factorize(pck["user"])[0], pd.factorize(pck["problem"])[0], y, preds, lab, NB["pck"], SEED + 61)
    rows = []
    for k, p in preds.items():
        mm = A.metric_set(y, p, lab)
        lo, hi = A.g.ci(bs[k]["roc_auc"])
        rows.append(dict(source=k.split("|")[0], features=k.split("|")[1], kind="level", roc_auc=round(mm["roc_auc"], 4),
                         lo=round(lo, 4), hi=round(hi, 4), within_problem_auc=round(mm["within_problem_auc"], 4),
                         cal_slope=round(mm["cal_slope"], 4), mean_prediction=round(float(p.mean()), 4),
                         training_n=int(len(Y[k.split("|")[0]]))))
    for v in T:
        for b in ("aoj_all", "atcoder"):
            diff = bs[f"pooled|{v}"]["roc_auc"] - bs[f"{b}|{v}"]["roc_auc"]
            lo, hi = A.g.ci(diff)
            rows.append(dict(source=f"pooled minus {b}", features=v, kind="difference",
                             roc_auc=round(A.fast_auc(y, preds[f"pooled|{v}"]) - A.fast_auc(y, preds[f"{b}|{v}"]), 4),
                             lo=round(lo, 4), hi=round(hi, 4)))
    pd.DataFrame(rows).to_csv(OUT / "pooled_to_pck.csv", index=False)
    log("pooled done", rows)


def paired():
    """Paired differences between settings on the same rows, from the saved RQ1 predictions (one repeat each):
    random minus unseen participant, random minus unseen problem, and unseen participant minus unseen problem,
    for the token and structure models; one two-way cluster bootstrap per dataset shared by all predictions."""
    rows = []
    for name in ("aoj_all", "atcoder"):
        d = load(name).drop(columns="code").reset_index(drop=True)  # same row filter as rq1
        y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
        P_ = {s: np.load(W / f"{name}_{s}_preds.npy") for s in ("random", "participant", "problem")}
        assert all(v.shape[1] == len(d) for v in P_.values())
        preds = {f"{s}|{m}": P_[s][A.MODELS.index(m)] for s in P_ for m in ("token_sgd", "struct_gb")}
        bs = A.boot(pd.factorize(d["user"])[0], pd.factorize(d["problem"])[0], y, preds, lab, NB[name], SEED + 41)
        for m in ("token_sgd", "struct_gb"):
            for a, b in (("random", "participant"), ("random", "problem"), ("participant", "problem")):
                diff = bs[f"{a}|{m}"]["roc_auc"] - bs[f"{b}|{m}"]["roc_auc"]
                lo, hi = A.g.ci(diff)
                rows.append(dict(dataset=name, model=m, difference=f"{a} minus {b}",
                                 roc_auc=round(A.fast_auc(y, preds[f"{a}|{m}"]) - A.fast_auc(y, preds[f"{b}|{m}"]), 4),
                                 lo=round(lo, 4), hi=round(hi, 4), share_replicates_above_0=round(float((diff > 0).mean()), 4),
                                 replicates=NB[name]))
        log(name, rows[-6:])
    pd.DataFrame(rows).to_csv(OUT / "rq1_setting_paired.csv", index=False)
    log("paired done")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "rq1":
        rq1(sys.argv[2])
    else:
        {"build": build, "transfer": transfer, "process": process, "paired": paired, "pooled": pooled}[cmd]()
