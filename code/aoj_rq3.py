"""RQ3: representations and learners for problem shift (AOJ unseen problems and AOJ -> PCK).

  python code/aoj_rq3.py embed   # frozen Qwen2.5-Coder-0.5B mean-pooled embeddings (cached locally)
  python code/aoj_rq3.py learn   # standard, domain-adversarial, GroupDRO; few-shot; grouped conformal

Representation: last-layer mean-pooled hidden states of Qwen2.5-Coder-0.5B (already in the local Hugging Face cache,
config.HF_HOME), max 512 tokens, fp16; the same model embeds problem statements (AOJ descriptions as text; PCK statements
from config.PCK_STATEMENTS). Embeddings stay in config.WORK.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

os.environ.setdefault("HF_HOME", config.HF_HOME)
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import aoj_full as A  # noqa: E402

MODEL = "Qwen/Qwen2.5-Coder-0.5B"
MODEL_DIR = Path(config.QWEN_DIR)
MAXLEN = 512
WORK, OUT, SEED = A.WORK, A.OUT, A.SEED


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def statement_text(p):
    f = A.CN / "problem_descriptions" / f"{p}.html"
    t = f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", t)).strip()


def pck_statements():
    out = {}
    for k in range(1, 14):
        f = Path(config.PCK_STATEMENTS) / f"{k}.md"
        out[str(794 + k)] = f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""
    return out


def embed_texts(texts, tok, model, bs=32):
    import torch
    texts = [t if t.strip() else "(empty)" for t in texts]
    order = np.argsort([len(t) for t in texts])
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float16)
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=MAXLEN,
                      return_tensors="pt").to("cuda")
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
            out[idx] = ((h * m).sum(1) / m.sum(1).clamp(min=1)).float().cpu().numpy().astype(np.float16)
            if (i // bs) % 500 == 0:
                log("embedded", i, "of", len(texts))
    return out


def embed():
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.cuda.set_per_process_memory_fraction(0.6)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(MODEL_DIR, torch_dtype=torch.float16).cuda().eval()
    d = A.load_aoj()
    pck = A.load_pck()
    if not (WORK / "pck_emb.npy").exists():
        np.save(WORK / "pck_emb.npy", embed_texts(list(pck["code"]), tok, model))
    probs = sorted(d["problem"].unique())
    np.save(WORK / "aoj_stmt_emb.npy", embed_texts([statement_text(p) for p in probs], tok, model, bs=8))
    pd.Series(probs).to_csv(WORK / "aoj_stmt_ids.csv", index=False)
    ps = pck_statements()
    pids = sorted(ps)
    np.save(WORK / "pck_stmt_emb.npy", embed_texts([ps[p] for p in pids], tok, model, bs=4))
    pd.Series(pids).to_csv(WORK / "pck_stmt_ids.csv", index=False)
    np.save(WORK / "aoj_emb.npy", embed_texts(list(d["code"]), tok, model))
    (OUT / "embedding_info.json").write_text(json.dumps(dict(
        model=MODEL, max_tokens=MAXLEN, pooling="mean of last hidden layer", aoj_codes=len(d), pck_codes=len(pck),
        aoj_statements=len(probs), pck_statements=len(pids),
        pck_statements_missing=[p for p in pids if not ps[p]]), indent=2), encoding="utf-8")
    log("embed done")


# ---------------------------------------------------------------- learners
def standardize(Xtr, *others):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    return [(Xtr - mu) / sd] + [(o - mu) / sd for o in others]


def train_net(X, y, dom, method, epochs=8, seed=SEED, lam=0.1, eta=0.01):
    """method: erm | dann | dro. dom: integer problem index per row (training problems)."""
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    dev = "cuda"
    Xt = torch.tensor(X, dtype=torch.float32, device=dev)
    yt = torch.tensor(y, dtype=torch.float32, device=dev)
    dt = torch.tensor(dom, dtype=torch.long, device=dev)
    nd = int(dom.max()) + 1
    feat = nn.Sequential(nn.Linear(X.shape[1], 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 128), nn.ReLU()).to(dev)
    head = nn.Linear(128, 1).to(dev)
    dhead = nn.Linear(128, nd).to(dev)
    params = list(feat.parameters()) + list(head.parameters()) + (list(dhead.parameters()) if method == "dann" else [])
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    q = torch.ones(nd, device=dev) / nd
    bce = nn.BCEWithLogitsLoss(reduction="none")
    n = len(y)
    g = torch.Generator(device="cpu").manual_seed(seed)

    lam_now = [0.0]

    class GRL(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.view_as(x)

        @staticmethod
        def backward(ctx, gr):
            return -lam_now[0] * gr

    for ep in range(epochs):
        lam_now[0] = lam * (2 / (1 + np.exp(-10 * ep / max(epochs - 1, 1))) - 1)
        perm = torch.randperm(n, generator=g).to(dev)
        for i in range(0, n, 1024):
            b = perm[i:i + 1024]
            z = feat(Xt[b])
            loss_i = bce(head(z).squeeze(1), yt[b])
            if method == "dro":
                gl = torch.zeros(nd, device=dev).index_add_(0, dt[b], loss_i)
                gc = torch.zeros(nd, device=dev).index_add_(0, dt[b], torch.ones_like(loss_i))
                present = gc > 0
                gm = torch.where(present, gl / gc.clamp(min=1), torch.zeros_like(gl))
                with torch.no_grad():
                    q = q * torch.exp(eta * gm * present)
                    q = q / q.sum()
                loss = (q[present] * gm[present]).sum() / q[present].sum()
            else:
                loss = loss_i.mean()
                if method == "dann":
                    loss = loss + nn.functional.cross_entropy(dhead(GRL.apply(z)), dt[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    feat.eval(); head.eval()

    def predict(Xn):
        with torch.no_grad():
            out = []
            for i in range(0, len(Xn), 8192):
                z = feat(torch.tensor(Xn[i:i + 8192], dtype=torch.float32, device=dev))
                out.append(torch.sigmoid(head(z).squeeze(1)).cpu().numpy())
            return np.concatenate(out), None

    def embed_z(Xn):
        with torch.no_grad():
            return np.concatenate([feat(torch.tensor(Xn[i:i + 8192], dtype=torch.float32, device=dev)).cpu().numpy()
                                   for i in range(0, len(Xn), 8192)])
    return predict, embed_z


def fewshot(p, y, lab, ks=(0, 5, 10, 20), seed=SEED):
    """Per held-out problem, k labeled submissions shift the logit intercept (fitted on those k) and the
    remaining submissions (excluding the first 20 drawn, for every k) are scored."""
    rng = np.random.default_rng(seed)
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
    adj = {k: np.full(len(p), np.nan) for k in ks}
    for q in np.unique(lab):
        idx = np.where(lab == q)[0]
        if len(idx) < 40:
            continue
        perm = rng.permutation(idx)
        sup, ev = perm[:20], perm[20:]
        for k in ks:
            a = 0.0
            if k:
                s = sup[:k]
                for _ in range(50):
                    mu = 1 / (1 + np.exp(-(lp[s] + a)))
                    gr = np.sum(y[s] - mu) - 0.5 * a      # weak prior on the shift
                    a += gr / max(np.sum(mu * (1 - mu)) + 0.5, 1e-9)
            adj[k][ev] = 1 / (1 + np.exp(-(lp[ev] + a)))
    return adj


def conformal(p_cal, y_cal, p_test, alpha=0.1):
    s = np.where(y_cal == 1, 1 - p_cal, p_cal)
    qh = np.quantile(s, min(1.0, np.ceil((len(s) + 1) * (1 - alpha)) / len(s)), method="higher")
    inc1, inc0 = (1 - p_test) <= qh, p_test <= qh
    return inc1, inc0


def learn():
    d = A.load_aoj()
    pck = A.load_pck()
    E = np.load(WORK / "aoj_emb.npy").astype(np.float32)
    bad = ~np.isfinite(E)
    nonfinite = dict(values=int(bad.sum()), rows=int(bad.any(1).sum()))   # float16 overflow in storage
    E[bad] = 0.0
    Ep = np.nan_to_num(np.load(WORK / "pck_emb.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    S = np.load(WORK / "aoj_stmt_emb.npy").astype(np.float32)
    nonfinite["statement_values"] = int((~np.isfinite(S)).sum())
    S = np.nan_to_num(S, nan=0.0, posinf=0.0, neginf=0.0)
    sid = pd.read_csv(WORK / "aoj_stmt_ids.csv").iloc[:, 0].astype(str).tolist()
    Sp = np.nan_to_num(np.load(WORK / "pck_stmt_emb.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    spid = pd.read_csv(WORK / "pck_stmt_ids.csv").iloc[:, 0].astype(str).tolist()
    Srow = S[pd.Series(d["problem"]).map({p: i for i, p in enumerate(sid)}).to_numpy()]
    Sprow = Sp[pck["problem"].astype(str).map({p: i for i, p in enumerate(spid)}).to_numpy()]
    Xst = A.cache("aoj_struct", lambda: A.struct_matrix(d["code"], d["language"]))
    Pst = A.struct_matrix(pck["code"], pck["language"])
    reps = {"code_emb": (E, Ep), "code_emb+statement": (np.c_[E, Srow], np.c_[Ep, Sprow]),
            "code_emb+structure": (np.c_[E, Xst], np.c_[Ep, Pst])}
    y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
    yp, labp = pck["y"].to_numpy(), pck["problem"].to_numpy()
    dom_all = pd.factorize(d["problem"])[0]
    rows, few_rows, conf_rows = [], [], []
    for rep, (X, Xp) in reps.items():
        for method in ("erm", "dann", "dro"):
            P = np.full(len(d), np.nan)
            for k, (tr, te) in enumerate(A.folds(d, "problem", SEED)):
                Xa, Xb = standardize(X[tr], X[te])
                dom = pd.factorize(d["problem"].to_numpy()[tr])[0]
                pred, _ = train_net(Xa, y[tr], dom, method, seed=SEED + k)
                P[te] = pred(Xb)[0]
            Xa, Xb = standardize(X, Xp)
            predf, _ = train_net(Xa, y, dom_all, method, seed=SEED)
            pp = predf(Xb)[0]
            for target, yy, pr, lb in [("aoj_unseen_problem", y, P, lab), ("aoj_to_pck", yp, pp, labp)]:
                m = A.metric_set(yy, pr, lb)
                rows.append(dict(representation=rep, learner=method, target=target,
                                 **{kk: round(v, 4) for kk, v in m.items()}))
            log(rep, method, rows[-2]["roc_auc"], rows[-1]["roc_auc"])
            if method == "erm":
                adj = fewshot(P, y, lab)
                for kshot, pa in adj.items():
                    ok = np.isfinite(pa)
                    few_rows.append(dict(representation=rep, k=kshot, n_eval=int(ok.sum()),
                                         roc_auc=round(A.fast_auc(y[ok], pa[ok]), 4),
                                         within_problem_auc=round(A.within_auc(y[ok], pa[ok], lab[ok]), 4),
                                         brier=round(float(np.mean((pa[ok] - y[ok]) ** 2)), 4),
                                         cal_slope=round(A.g.calibration(y[ok], np.clip(pa[ok], 1e-6, 1 - 1e-6),
                                                                         np.ones(ok.sum()))[1], 4)))
                # grouped split conformal: calibrate on half of the unseen-problem predictions by problem,
                # test on the other half and on PCK
                rng = np.random.default_rng(SEED)
                probs_ = np.unique(lab)
                calp = set(rng.choice(probs_, len(probs_) // 2, replace=False))
                cm = np.array([q in calp for q in lab])
                for target, pt, yt, lt in [("aoj_unseen_problem", P[~cm], y[~cm], lab[~cm]),
                                           ("pck", pp, yp, labp)]:
                    inc1, inc0 = conformal(P[cm], y[cm], pt)
                    cover = np.where(yt == 1, inc1, inc0)
                    per = pd.Series(cover).groupby(lt).mean()
                    conf_rows.append(dict(representation=rep, target=target, nominal=0.9,
                                          coverage=round(float(cover.mean()), 4),
                                          per_problem_coverage_min=round(float(per.min()), 4),
                                          per_problem_share_below_0_85=round(float((per < 0.85).mean()), 4),
                                          mean_set_size=round(float((inc1.astype(int) + inc0).mean()), 4)))
    pd.DataFrame(rows).to_csv(OUT / "rq3_learners.csv", index=False)
    pd.DataFrame(few_rows).to_csv(OUT / "rq3_fewshot.csv", index=False)
    pd.DataFrame(conf_rows).to_csv(OUT / "rq3_conformal.csv", index=False)
    (OUT / "rq3_info.json").write_text(json.dumps(dict(aoj_embedding_nonfinite_set_to_zero=nonfinite,
                                                       folds="unseen problem, 5 folds, one repeat", epochs=8),
                                                  indent=2), encoding="utf-8")
    log("learn done")


if __name__ == "__main__" and sys.argv[1] in ("embed", "learn"):
    {"embed": embed, "learn": learn}[sys.argv[1]]()


def dann_sensitivity():
    """DANN with smaller reversal weights (code embedding only), unseen-problem folds and AOJ -> PCK."""
    d = A.load_aoj()
    pck = A.load_pck()
    E = np.load(WORK / "aoj_emb.npy").astype(np.float32)
    E[~np.isfinite(E)] = 0.0
    Ep = np.nan_to_num(np.load(WORK / "pck_emb.npy").astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    y, lab = d["y"].to_numpy(), d["problem"].to_numpy()
    rows = []
    for lam in (0.001, 0.01, 0.03):
        P = np.full(len(d), np.nan)
        for k, (tr, te) in enumerate(A.folds(d, "problem", SEED)):
            Xa, Xb = standardize(E[tr], E[te])
            pred, _ = train_net(Xa, y[tr], pd.factorize(lab[tr])[0], "dann", seed=SEED + k, lam=lam)
            P[te] = pred(Xb)[0]
        Xa, Xb = standardize(E, Ep)
        pf, _ = train_net(Xa, y, pd.factorize(lab)[0], "dann", seed=SEED, lam=lam)
        pp = pf(Xb)[0]
        rows.append(dict(lam=lam, aoj_unseen_problem=round(A.fast_auc(y, P), 4),
                         aoj_to_pck=round(A.fast_auc(pck["y"].to_numpy(), pp), 4)))
        log(rows[-1])
    pd.DataFrame(rows).to_csv(OUT / "rq3_dann_sensitivity.csv", index=False)


if __name__ == "__main__" and sys.argv[1] == "dann_sens":
    dann_sensitivity()
