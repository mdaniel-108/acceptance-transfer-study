"""T65 stage 2: fine-tuned code model on sample-passing programs (protocol: docs/tr_protocol.md).

  python code/t65_ft.py export aoj_f1   # local: passers, split, stage-1 predictions
  (tags: aoj_f1..aoj_f5, atcoder_f1..atcoder_f5, aoj2atcoder, atcoder2aoj)
  (copy $ACCEPT_TR_WORK/ft/aoj_f1.jsonl.gz to the lab PC the GPU machine)
  python t65_ft.py train aoj_f1.jsonl.gz code      # lab PC: code only
  python t65_ft.py train aoj_f1.jsonl.gz stmt      # lab PC: statement + code
  (copy the two pred_*.npz back to $ACCEPT_TR_WORK/ft/)
  python code/t65_ft.py score aoj_f1    # local: paired comparison, aggregates only

Settings fixed in the protocol (2026-12-22): Qwen2.5-Coder-0.5B, full fine-tuning, classification head on the last
token, one epoch, AdamW 2e-5, 3% warm-up then linear decay, effective batch 32, bfloat16 autocast, seed fixed. Code only:
the program up to 1,024 tokens. Statement + code: statement up to 384 tokens, then the program, 1,024 tokens in total.
Data are public CodeNet AOJ submissions; outputs in results/tr_samplepass/ are aggregates only.
"""
from __future__ import annotations

import config as C  # data locations (see config.py)

import gzip
import json
import os
import re
import sys
import time
from pathlib import Path

SEED = 20261128
MAXLEN, STMT_MAX = 1024, 384
MODEL = "Qwen/Qwen2.5-Coder-0.5B"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- local side
JUDGE = {"aoj": "aoj_e", "atcoder": "atcoder_e"}


def statements(problems):
    import aoj_full as A
    stmt = {}
    for p in sorted(set(problems)):
        f = A.CN / "problem_descriptions" / f"{p}.html"
        t = f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""
        stmt[str(p)] = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)).strip()
    log("statements", len(stmt), "missing", sum(1 for v in stmt.values() if not v))
    return stmt


def write_rows(path, stmt, parts):
    with gzip.open(path, "wt", encoding="utf-8") as fo:
        fo.write(json.dumps({"statements": stmt}) + "\n")
        for d, split in parts:
            for i in range(len(d)):
                fo.write(json.dumps(dict(id=str(d["submission_id"].iat[i]), problem=str(d["problem"].iat[i]),
                                         y=int(d["y"].iat[i]), test=int(split[i]), code=d["code"].iat[i])) + "\n")


_DATA = {}


def export(tag):
    """tag: aoj_f1..aoj_f5, atcoder_f1..atcoder_f5 (unseen problems), aoj2atcoder, atcoder2aoj (unseen judge)."""
    import numpy as np
    from sklearn.model_selection import StratifiedGroupKFold
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "tools"))
    import aoj_full as A
    import transfer_predictor as T
    load = lambda k: _DATA.setdefault(k, T.dataset(k)) if k not in _DATA else _DATA[k]  # noqa: E731
    out = Path(f"{C.TR_WORK}/ft")
    out.mkdir(parents=True, exist_ok=True)
    views = {"esh": "execution + structure + history", "es": "execution + structure", "h": "history"}
    gb = lambda Xs, ys, Xt: T.predict(T.learner("gradient boosting"), Xs, ys, Xt)  # noqa: E731
    if tag in ("aoj2atcoder", "atcoder2aoj"):  # one judge to the other: train on all source passers, test on all target passers
        src, tgt = tag.split("2")
        S, Tt = load(JUDGE[src]), load(JUDGE[tgt])
        si = np.flatnonzero(S["d"]["all_pass"].to_numpy() == 1)
        ti = np.flatnonzero(Tt["d"]["all_pass"].to_numpy() == 1)
        ds, dt = S["d"].iloc[si].reset_index(drop=True), Tt["d"].iloc[ti].reset_index(drop=True)
        ys = ds["y"].to_numpy()
        pr = {k: gb(T.mat(S, v)[si], ys, T.mat(Tt, v)[ti]) for k, v in views.items()}
        np.savez(out / f"stage1_{tag}.npz", ids=dt["submission_id"].to_numpy().astype(str), y=dt["y"].to_numpy(),
                 problem=dt["problem"].to_numpy().astype(str), user=dt["user"].to_numpy().astype(str), **pr)
        stmt = statements(list(ds["problem"]) + list(dt["problem"]))
        write_rows(out / f"{tag}.jsonl.gz", stmt, [(ds, np.zeros(len(ds), int)), (dt, np.ones(len(dt), int))])
        log("exported", tag, "train", len(ds), "test", len(dt))
        return
    judge, fold = tag.split("_f")
    fold = int(fold)
    Dt = load(JUDGE[judge])
    idx = np.flatnonzero(Dt["d"]["all_pass"].to_numpy() == 1)
    d = Dt["d"].iloc[idx].reset_index(drop=True)
    y, grp = d["y"].to_numpy(), d["problem"].to_numpy()
    sp = list(StratifiedGroupKFold(5, shuffle=True, random_state=A.SEED).split(np.zeros(len(y)), y, grp))
    tr, te = sp[fold - 1]
    pr = {}
    for k, v in views.items():
        M = T.mat(Dt, v)[idx]
        pr[k] = gb(M[tr], y[tr], M[te])
    np.savez(out / f"stage1_{tag}.npz", ids=d["submission_id"].to_numpy()[te].astype(str), y=y[te],
             problem=grp[te].astype(str), user=d["user"].to_numpy()[te].astype(str), **pr)
    split = np.zeros(len(y), dtype=int)
    split[te] = 1
    write_rows(out / f"{tag}.jsonl.gz", statements(grp), [(d, split)])
    log("exported", tag, len(d), "train", len(tr), "test", len(te))


def score(tag):
    import numpy as np
    import pandas as pd
    ROOT = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(ROOT / "tools"))
    import aoj_full as A
    import deploy_eval as D
    tags = [f"{tag}_f{k}" for k in range(1, 6)] if tag in JUDGE else [tag]  # a judge name pools its five folds
    parts = [np.load(f"{C.TR_WORK}/ft/stage1_{t}.npz", allow_pickle=True) for t in tags]
    s1 = {k: np.concatenate([z[k] for z in parts]) for k in ("ids", "y", "problem", "user", "esh", "es", "h")}
    ids = s1["ids"]
    preds = {"execution + structure + history": s1["esh"], "execution + structure": s1["es"], "history": s1["h"]}
    for v in ("code", "stmt"):
        fs = [Path(f"{C.TR_WORK}/ft/pred_{t}_{v}.npz") for t in tags]
        if all(f.exists() for f in fs):
            m = {}
            for f in fs:
                z = np.load(f, allow_pickle=True)
                m.update(zip(z["ids"].astype(str), z["p"]))
            preds["fine-tuned, code only" if v == "code" else "fine-tuned, statement + code"] = np.array([m[i] for i in ids])
    y, lab = s1["y"], s1["problem"]
    ui, pi = pd.factorize(s1["user"])[0], pd.factorize(lab)[0]
    names = list(preds)
    for k in names[3:]:
        preds[f"execution + structure + history + {k}"] = None  # placeholder, filled below
    rows, rng = [], np.random.default_rng(SEED + 211)
    # stacked: average of ranks is not fitted on test rows; we report the fine-tuned models alone and paired diffs
    preds = {k: v for k, v in preds.items() if v is not None}
    reps = {k: {"auc": [], "within": []} for k in preds}
    for _ in range(300):
        w = A.g.twoway_weights(ui, pi, ui.max() + 1, pi.max() + 1, rng)
        for k, p in preds.items():
            reps[k]["auc"].append(A.fast_auc(y, p, w))
            reps[k]["within"].append(A.within_auc(y, p, lab, w))
    for k, p in preds.items():
        lo, hi = A.g.ci(np.array(reps[k]["within"]))
        r, pr = D.triage(y, 1 - p, np.ones(len(y)), 0.20)
        rows.append(dict(setting=tag, model=k, n=len(y), roc_auc=round(A.fast_auc(y, p), 4),
                         within_problem_auc=round(A.within_auc(y, p, lab), 4), within_lo=round(lo, 4),
                         within_hi=round(hi, 4), failure_recall_20=round(r, 4), failure_precision_20=round(pr, 4)))
    base = "execution + structure + history"
    C, S_, ES = "fine-tuned, code only", "fine-tuned, statement + code", "execution + structure"
    pairs = [(k, base) for k in preds if k != base] + [(a, b) for a, b in ((S_, C), (C, ES), (S_, ES)) if a in preds and b in preds]
    for k, base in pairs:
        dd = np.array(reps[k]["within"]) - np.array(reps[base]["within"])
        lo, hi = A.g.ci(dd)
        rows.append(dict(setting=tag, model=f"{k} minus {base}", n=len(y),
                         within_problem_auc=round(A.within_auc(y, preds[k], lab) - A.within_auc(y, preds[base], lab), 4),
                         within_lo=round(lo, 4), within_hi=round(hi, 4)))
    out = ROOT / "results" / "tr_samplepass"
    pd.DataFrame(rows).to_csv(out / f"stage2_{tag}.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


# ---------------------------------------------------------------- lab side
def train(path, variant):
    import random
    import numpy as np
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        stmt = json.loads(f.readline())["statements"]
        rows = [json.loads(line) for line in f]
    if os.environ.get("T65_LIMIT"):  # smoke test only
        rows = rows[:int(os.environ["T65_LIMIT"])]
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def encode(r):
        code = tok("Program:\n" + r["code"], add_special_tokens=False)["input_ids"]
        if variant == "stmt":
            s = tok("Problem:\n" + stmt.get(r["problem"], ""), add_special_tokens=False)["input_ids"][:STMT_MAX]
            ids = s + tok("\n\n", add_special_tokens=False)["input_ids"] + code
        else:
            ids = code
        return ids[:MAXLEN]

    t0 = time.time()
    enc = []
    for r in rows:  # int32 arrays and no code strings kept: same tokens, far less memory on the 31 GB lab PC
        enc.append(np.array(encode(r), dtype=np.int32))
        r.pop("code")
    log("encoded", len(enc), "in", round(time.time() - t0), "s; mean length", int(np.mean([len(e) for e in enc])))
    tr = [i for i, r in enumerate(rows) if r["test"] == 0]
    te = [i for i, r in enumerate(rows) if r["test"] == 1]
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2, torch_dtype=torch.float32)
    model.config.pad_token_id = tok.pad_token_id
    model.cuda()
    if os.environ.get("T65_CKPT") == "1":  # memory-saving recomputation; off from atcoder_f5 stmt on (same training)
        model.gradient_checkpointing_enable()
    BS, ACC = 16, 2
    opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.0)
    steps = (len(tr) + BS * ACC - 1) // (BS * ACC)
    sch = get_linear_schedule_with_warmup(opt, int(0.03 * steps), steps)

    def batches(index, shuffle):
        index = list(index)
        if shuffle:
            random.shuffle(index)
        chunks = [sorted(index[k:k + BS * 50], key=lambda i: len(enc[i])) for k in range(0, len(index), BS * 50)]
        bl = [c[k:k + BS] for c in chunks for k in range(0, len(c), BS)]
        if shuffle:
            random.shuffle(bl)
        return bl

    def collate(b):
        L = max(len(enc[i]) for i in b)
        ids = torch.full((len(b), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(b), L), dtype=torch.long)
        for j, i in enumerate(b):
            ids[j, :len(enc[i])] = torch.from_numpy(enc[i]).long()
            att[j, :len(enc[i])] = 1
        return ids.cuda(), att.cuda()

    model.train()
    bl = batches(tr, True)
    t0 = time.time()
    for s, b in enumerate(bl):
        ids, att = collate(b)
        lab = torch.tensor([rows[i]["y"] for i in b]).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = torch.nn.functional.cross_entropy(model(input_ids=ids, attention_mask=att).logits.float(), lab) / ACC
        loss.backward()
        if (s + 1) % ACC == 0 or s + 1 == len(bl):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
        if (s + 1) % 200 == 0:
            el = time.time() - t0
            log(variant, "batch", s + 1, "of", len(bl), "loss", round(loss.item() * ACC, 4),
                "eta min", round(el / (s + 1) * (len(bl) - s - 1) / 60))
    model.eval()
    P = {}
    with torch.no_grad():
        for b in batches(te, False):
            ids, att = collate(b)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pr = torch.softmax(model(input_ids=ids, attention_mask=att).logits.float(), -1)[:, 1]
            for i, v in zip(b, pr.tolist()):
                P[rows[i]["id"]] = v
    tag = Path(path).name.replace(".jsonl.gz", "")
    np.savez(f"pred_{tag}_{variant}.npz", ids=np.array(list(P)), p=np.array(list(P.values())))
    log("saved", len(P), "test predictions")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "export":
        for t in sys.argv[2:]:
            export(t)
    elif cmd == "score":
        score(sys.argv[2])
    else:
        train(sys.argv[2], sys.argv[3])
