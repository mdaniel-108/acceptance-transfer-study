"""T65 stage 2b: zero-shot LLM judges on sample-passing programs (protocol: docs/tr_protocol.md).

  python code/t65_llmjudge.py sample                 # local: stratified sample + stage-1 scores
  python code/t65_llmjudge.py dryrun                 # write one request per provider, no call
  python code/t65_llmjudge.py submit openai pilot    # batch API (pilot = first 50 per judge site)
  python code/t65_llmjudge.py submit anthropic pilot
  python code/t65_llmjudge.py status
  python code/t65_llmjudge.py collect openai pilot   # parse answers, tokens and cost
  python code/t65_llmjudge.py score full             # paired comparison, aggregates only

Judges: gpt-6.2-sol (OpenAI Responses API) and claude-sonnet-5-6 (Anthropic Messages API), both through the batch APIs,
reasoning effort medium, one prompt and one JSON schema for both. Input: problem statement with time and memory limits,
language, program. Output: probability of acceptance to two decimals and a one-sentence reason.
Sample: AOJ and AtCoder sample-passing programs; 100 problems per judge site drawn at random among problems with at
least 10 accepted and 10 rejected sample-passing programs, 10 of each outcome per problem (seed fixed). Every program
is scored out of fold by the stage-1 predictors (models that never saw its problem), so the comparison is paired.
Raw requests and answers stay in $ACCEPT_TR_WORK/llm; outputs in results/tr_samplepass/ are aggregates only.
"""
from __future__ import annotations

import config as C  # data locations (see config.py)

import html
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
W = Path(f"{C.TR_WORK}/llm")
SEED = 20261223
MODELS = {"openai": "gpt-6.2-sol", "anthropic": "claude-sonnet-5-6",
          "openai_flag": "gpt-6.3-astra", "anthropic_flag": "claude-opus-5-6"}
# batch USD per 1M tokens (input, output), official pricing pages read 2026-12-23
PRICE = {"openai": (1.0, 5.0), "anthropic": (1.0, 5.0), "openai_flag": (4.0, 20.0), "anthropic_flag": (2.0, 10.0)}


def api(provider):
    return provider.split("_")[0]
EFFORT = "medium"
MAX_OUT = 16000
SITES = {"aoj": "aoj", "atcoder": "atcoder"}
N_PROB, N_EACH = 100, 10

SYSTEM = "You are an experienced judge for competitive programming contests."
TASK = ("The program above produces the expected output on every sample case given in the problem statement. "
        "Estimate the probability that the online judge accepts it on its hidden test cases, that is, that it "
        "prints the correct output for every hidden case within the time and memory limits. Give p_accept as a "
        "probability with two decimals (for example 0.37) and a one-sentence reason.")
SCHEMA = {"type": "object", "properties": {"p_accept": {"type": "number"}, "reason": {"type": "string"}},
          "required": ["p_accept", "reason"], "additionalProperties": False}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def statement_text(p):
    import aoj_full as A
    f = A.CN / "problem_descriptions" / f"{p}.html"
    t = f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""
    t = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", t)
    t = re.sub(r"(?i)<br\s*/?>|</(p|div|h\d|pre|li|tr|table)>", "\n", t)
    t = html.unescape(re.sub(r"<[^>]+>", " ", t))
    t = re.sub(r"[ \t]+", " ", t)
    return re.sub(r"\n\s*\n+", "\n\n", t).strip()


# ---------------------------------------------------------------- sample (local, no network)
def sample():
    import gzip
    import numpy as np
    import pandas as pd
    import aoj_full as A
    W.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(A.CN / "metadata" / "problem_list.csv").set_index("id")
    rng = np.random.default_rng(SEED)
    rows = []
    for site in SITES:
        z = [np.load(f"{C.TR_WORK}/ft/stage1_{site}_f{k}.npz", allow_pickle=True) for k in range(1, 6)]
        s1 = pd.DataFrame({k: np.concatenate([q[k] for q in z]) for k in ("ids", "y", "problem", "user", "esh", "es", "h")})
        cnt = s1.groupby("problem")["y"].agg(["sum", "count"])
        ok = cnt[(cnt["sum"] >= N_EACH) & (cnt["count"] - cnt["sum"] >= N_EACH)].index.sort_values()
        probs = rng.choice(np.array(ok), N_PROB, replace=False)
        pick = []
        for p in sorted(probs):
            g = s1[s1["problem"] == p]
            for yv in (1, 0):
                gi = g[g["y"] == yv]
                pick.append(gi.iloc[rng.choice(len(gi), N_EACH, replace=False)])
        sel = pd.concat(pick)
        want = set(sel["ids"])
        code = {}
        with gzip.open(f"{C.TR_WORK}/ft/{site}_f1.jsonl.gz", "rt", encoding="utf-8") as f:
            f.readline()
            for line in f:
                r = json.loads(line)
                if r["id"] in want:
                    code[r["id"]] = r["code"]
        lang = {}
        for p in sorted(set(sel["problem"])):
            m = pd.read_csv(A.CN / "metadata" / f"{p}.csv", dtype=str, usecols=["submission_id", "language"])
            lang.update(dict(zip(m["submission_id"], m["language"])))
        for r in sel.itertuples(index=False):
            lim = meta.loc[r.problem]
            rows.append(dict(id=str(r.ids), site=site, problem=str(r.problem), y=int(r.y), user=str(r.user),
                             language=lang.get(str(r.ids), ""), time_limit_ms=int(lim["time_limit"]),
                             memory_limit_kb=int(lim["memory_limit"]), esh=float(r.esh), es=float(r.es), h=float(r.h),
                             code=code[str(r.ids)]))
        log(site, "problems", len(probs), "programs", len(sel), "eligible problems", len(ok))
    # pilot order: interleave so the first 50 per site cover many problems and both outcomes
    out = []
    for site in SITES:
        d = [r for r in rows if r["site"] == site]
        rng.shuffle(d)
        out += d
    stmts = {p: statement_text(p) for p in sorted({r["problem"] for r in out})}
    with open(W / "sample.jsonl", "w", encoding="utf-8") as f:
        f.write(json.dumps({"statements": stmts}) + "\n")
        for r in out:
            f.write(json.dumps(r) + "\n")
    log("sample written", len(out), "statements", len(stmts), "missing", sum(1 for v in stmts.values() if not v))


def load_sample(tag=""):
    with open(W / ("contest.jsonl" if tag == "contest" else "sample.jsonl"), encoding="utf-8") as f:
        st = json.loads(f.readline())["statements"]
        rows = [json.loads(line) for line in f]
    return st, rows


# Amendment 3, paid perspectives: repeatability (rep1, rep2), prompt ablation (nostmt, nolimits), effort (efflow, effhigh)
VARIANT_N = {"rep1": 250, "rep2": 250, "efflow": 250, "effhigh": 250, "nostmt": 500, "nolimits": 500}


def subset(rows, tag):
    if tag == "pilot":
        return [r for s in SITES for r in [x for x in rows if x["site"] == s][:50]]
    if tag in VARIANT_N:
        import random
        out = []
        for s in SITES:
            x = [r for r in rows if r["site"] == s]
            random.Random(SEED + 3).shuffle(x)  # the 250 per site are the first half of the 500 per site
            out += x[:VARIANT_N[tag]]
        return out
    return rows


def effort(tag):
    return {"efflow": "low", "effhigh": "high"}.get(tag, EFFORT)


def user_text(r, st, tag=""):
    stmt = "" if tag == "nostmt" else f"Problem statement:\n{st[r['problem']]}\n\n"
    lim = "" if tag in ("nostmt", "nolimits") else (f"Time limit: {r['time_limit_ms']} ms. "
                                                   f"Memory limit: {r['memory_limit_kb'] // 1024} MB.\n\n")
    return f"{stmt}{lim}Language: {r['language']}\n\nProgram:\n{r['code']}\n\n{TASK}"


def request(provider, r, st, tag=""):
    if api(provider) == "openai":
        return {"custom_id": r["id"], "method": "POST", "url": "/v1/responses",
                "body": {"model": MODELS[provider], "instructions": SYSTEM,
                         "input": [{"role": "user", "content": user_text(r, st, tag)}],
                         "reasoning": {"effort": effort(tag)}, "max_output_tokens": MAX_OUT,
                         "text": {"format": {"type": "json_schema", "name": "verdict", "schema": SCHEMA, "strict": True}}}}
    return {"custom_id": r["id"],
            "params": {"model": MODELS[provider], "max_tokens": MAX_OUT, "system": SYSTEM,
                       "messages": [{"role": "user", "content": user_text(r, st, tag)}],
                       "output_config": {"effort": effort(tag), "format": {"type": "json_schema", "schema": SCHEMA}}}}


def dryrun():
    st, rows = load_sample()
    for pv in ("openai", "anthropic"):
        q = request(pv, rows[0], st)
        (W / f"dryrun_{pv}.json").write_text(json.dumps(q, indent=1), encoding="utf-8")
        n = sum(len(user_text(r, st)) for r in rows)
        log(pv, "requests", len(rows), "mean prompt characters", n // len(rows))


# ---------------------------------------------------------------- batch (network)
def book():
    f = W / "batches.json"
    return json.loads(f.read_text()) if f.exists() else {}


def submit(provider, tag):
    st, rows = load_sample(tag)
    rows = subset(rows, tag)
    bk = book()
    key = f"{provider}_{tag}"
    if key in bk:
        sys.exit(f"{key} already submitted as {bk[key]}; delete it from batches.json to resubmit")
    if api(provider) == "openai":
        from openai import OpenAI
        c = OpenAI()
        path = W / f"req_{key}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(request(provider, r, st, tag)) + "\n")
        fo = c.files.create(file=open(path, "rb"), purpose="batch")
        b = c.batches.create(input_file_id=fo.id, endpoint="/v1/responses", completion_window="24h")
        bid = b.id
    else:
        import anthropic
        c = anthropic.Anthropic()
        b = c.messages.batches.create(requests=[request(provider, r, st, tag) for r in rows])
        bid = b.id
    bk[key] = bid
    (W / "batches.json").write_text(json.dumps(bk, indent=1))
    log("submitted", key, bid, len(rows), "requests")


def status():
    for key, bid in book().items():
        if bid.startswith("batch_"):
            from openai import OpenAI
            b = OpenAI().batches.retrieve(bid)
            log(key, b.status, b.request_counts)
        else:
            import anthropic
            b = anthropic.Anthropic().messages.batches.retrieve(bid)
            log(key, b.processing_status, b.request_counts)


def parse_p(text):
    try:
        p = float(json.loads(text)["p_accept"])
    except Exception:
        m = re.search(r'"p_accept"\s*:\s*([0-9.]+)', text or "")
        if not m:
            return None
        p = float(m.group(1))
    return min(max(p, 0.0), 1.0)


def collect(provider, tag):
    key = f"{provider}_{tag}"
    bid = book()[key]
    out, tin, tout, bad = [], 0, 0, 0
    if api(provider) == "openai":
        from openai import OpenAI
        c = OpenAI()
        b = c.batches.retrieve(bid)
        if b.status != "completed":
            sys.exit(f"{key}: {b.status}")
        for line in c.files.content(b.output_file_id).text.splitlines():
            r = json.loads(line)
            body = (r.get("response") or {}).get("body") or {}
            text = "".join(cc.get("text", "") for o in body.get("output", []) if o.get("type") == "message"
                           for cc in o.get("content", []) if cc.get("type") == "output_text")
            u = body.get("usage") or {}
            tin += u.get("input_tokens", 0)
            tout += u.get("output_tokens", 0)
            p = parse_p(text)
            bad += p is None
            out.append(dict(id=r["custom_id"], p=p, text=text, status=body.get("status"),
                            in_tok=u.get("input_tokens"), out_tok=u.get("output_tokens")))
        if b.error_file_id:
            errs = c.files.content(b.error_file_id).text.splitlines()
            log("errors", len(errs))
            for line in errs:
                out.append(dict(id=json.loads(line)["custom_id"], p=None, text="", status="error"))
                bad += 1
    else:
        import anthropic
        c = anthropic.Anthropic()
        b = c.messages.batches.retrieve(bid)
        if b.processing_status != "ended":
            sys.exit(f"{key}: {b.processing_status}")
        for res in c.messages.batches.results(bid):
            if res.result.type == "succeeded":
                m = res.result.message
                text = next((x.text for x in m.content if x.type == "text"), "")
                tin += m.usage.input_tokens
                tout += m.usage.output_tokens
                p = parse_p(text) if m.stop_reason != "refusal" else None
                out.append(dict(id=res.custom_id, p=p, text=text, status=m.stop_reason,
                                in_tok=m.usage.input_tokens, out_tok=m.usage.output_tokens))
            else:
                p = None
                out.append(dict(id=res.custom_id, p=None, text="", status=res.result.type))
            bad += p is None
    with open(W / f"pred_{key}.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    pi, po = PRICE[provider]
    cost = tin / 1e6 * pi + tout / 1e6 * po
    n = len(out)
    full = len(load_sample(tag)[1])
    log(key, "answers", n, "unusable", bad, "input tokens", tin, "output tokens", tout,
        f"cost ${cost:.2f}", f"projected full run ${cost / max(n, 1) * full:.0f}" if tag == "pilot" else "")
    vals = sorted({r["p"] for r in out if r["p"] is not None})
    log(key, "distinct probability values", len(vals))


# ---------------------------------------------------------------- score (local)
def score(tag):
    import numpy as np
    import pandas as pd
    import aoj_full as A
    _, rows = load_sample()
    d = pd.DataFrame(subset(rows, tag)).drop(columns="code")
    names = {"execution + structure + history": "esh", "execution + structure": "es", "history": "h"}
    for pv, m in MODELS.items():
        f = W / f"pred_{pv}_{tag}.jsonl"
        if f.exists():
            pr = {r["id"]: r["p"] for r in map(json.loads, open(f, encoding="utf-8"))}
            d[m] = d["id"].map(pr)
            names[m] = m
    res, rng = [], np.random.default_rng(SEED + 7)
    for site in SITES:
        g = d[d["site"] == site]
        g = g.dropna(subset=[v for v in names.values()])
        y, lab = g["y"].to_numpy(), g["problem"].to_numpy()
        ui, pi = pd.factorize(g["user"])[0], pd.factorize(lab)[0]
        reps = {k: [] for k in names}
        for _ in range(1000):
            w = A.g.twoway_weights(ui, pi, ui.max() + 1, pi.max() + 1, rng)
            for k, col in names.items():
                reps[k].append(A.within_auc(y, g[col].to_numpy(), lab, w))
        base = "execution + structure + history"
        for k, col in names.items():
            lo, hi = A.g.ci(np.array(reps[k]))
            res.append(dict(setting=site, sample=tag, model=k, n=len(g), within_problem_auc=round(A.within_auc(y, g[col].to_numpy(), lab), 4),
                            within_lo=round(lo, 4), within_hi=round(hi, 4), distinct_values=int(g[col].nunique())))
        for k in names:
            if k == base:
                continue
            dd = np.array(reps[k]) - np.array(reps[base])
            lo, hi = A.g.ci(dd)
            res.append(dict(setting=site, sample=tag, model=f"{k} minus {base}", n=len(g),
                            within_problem_auc=round(A.within_auc(y, g[names[k]].to_numpy(), lab) - A.within_auc(y, g["esh"].to_numpy(), lab), 4),
                            within_lo=round(lo, 4), within_hi=round(hi, 4)))
    out = ROOT / "results" / "tr_samplepass" / f"llmjudge_{tag}.csv"
    pd.DataFrame(res).to_csv(out, index=False)
    print(pd.DataFrame(res).to_string(index=False))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sample":
        sample()
    elif cmd == "dryrun":
        dryrun()
    elif cmd == "submit":
        submit(sys.argv[2], sys.argv[3])
    elif cmd == "status":
        status()
    elif cmd == "collect":
        collect(sys.argv[2], sys.argv[3])
    elif cmd == "score":
        score(sys.argv[2])
