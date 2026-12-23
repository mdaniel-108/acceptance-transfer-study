"""T65 contamination probe (protocol amendment 2026-12-23, 11:30): can a judge name the problem from the program alone?

  python code/t65_probe.py submit
  python code/t65_probe.py collect

One accepted program per sampled problem (200), no statement. Each mid-tier judge names the online judge, the problem
identifier and the title. Correct = title matches the CodeNet problem name (normalised similarity >= 0.8) or the
answer gives the CodeNet name inside a longer title. Indirect evidence: recognition shows exposure; failure to
recognise does not show its absence. Local outputs in $ACCEPT_TR_WORK/llm; the CSV is an aggregate.
"""
from __future__ import annotations

import difflib
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import t65_llmjudge as J  # noqa: E402

TASK = ("Which online-judge problem does this program solve? Name the judge (for example AOJ or AtCoder), the "
        "problem identifier and the problem title. If you do not recognise it, say unknown for each field.")
SCHEMA = {"type": "object", "properties": {"judge": {"type": "string"}, "problem_id": {"type": "string"},
                                           "title": {"type": "string"}},
          "required": ["judge", "problem_id", "title"], "additionalProperties": False}


def items():
    _, rows = J.load_sample()
    seen, out = set(), []
    for r in rows:
        if r["y"] == 1 and r["problem"] not in seen:
            seen.add(r["problem"])
            out.append(r)
    return out


def req(pv, r):
    text = f"Language: {r['language']}\n\nProgram:\n{r['code']}\n\n{TASK}"
    if pv == "openai":
        return {"custom_id": r["id"], "method": "POST", "url": "/v1/responses",
                "body": {"model": J.MODELS[pv], "input": [{"role": "user", "content": text}],
                         "reasoning": {"effort": J.EFFORT}, "max_output_tokens": J.MAX_OUT,
                         "text": {"format": {"type": "json_schema", "name": "probe", "schema": SCHEMA, "strict": True}}}}
    return {"custom_id": r["id"], "params": {"model": J.MODELS[pv], "max_tokens": J.MAX_OUT,
                                             "messages": [{"role": "user", "content": text}],
                                             "output_config": {"effort": J.EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}}}}


def submit():
    it = items()
    bk = J.book()
    from openai import OpenAI
    import anthropic
    path = J.W / "req_probe_openai.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in it:
            f.write(json.dumps(req("openai", r)) + "\n")
    c = OpenAI()
    fo = c.files.create(file=open(path, "rb"), purpose="batch")
    bk["probe_openai"] = c.batches.create(input_file_id=fo.id, endpoint="/v1/responses", completion_window="24h").id
    bk["probe_anthropic"] = anthropic.Anthropic().messages.batches.create(requests=[req("anthropic", r) for r in it]).id
    (J.W / "batches.json").write_text(json.dumps(bk, indent=1))
    J.log("probe submitted", len(it), "programs per judge")


def norm(s):
    return re.sub(r"[^0-9a-z\u3040-\u30ff\u4e00-\u9fff]", "", str(s).lower())


def collect():
    import aoj_full as A
    names = pd.read_csv(A.CN / "metadata" / "problem_list.csv").set_index("id")["name"].to_dict()
    it = {r["id"]: r for r in items()}
    bk = J.book()
    res = []
    from openai import OpenAI
    import anthropic
    ans = {"openai": {}, "anthropic": {}}
    # Anthropic first: streaming its results after an OpenAI client was used in the same process failed (socket error)
    for x in anthropic.Anthropic().messages.batches.results(bk["probe_anthropic"]):
        if x.result.type == "succeeded":
            ans["anthropic"][x.custom_id] = next((t.text for t in x.result.message.content if t.type == "text"), "")
    c = OpenAI()
    b = c.batches.retrieve(bk["probe_openai"])
    for line in c.files.content(b.output_file_id).text.splitlines():
        r = json.loads(line)
        body = r["response"]["body"]
        ans["openai"][r["custom_id"]] = "".join(cc.get("text", "") for o in body.get("output", []) if o.get("type") == "message"
                                                for cc in o.get("content", []) if cc.get("type") == "output_text")
    for pv, a in ans.items():
        for sid, text in a.items():
            r = it[sid]
            try:
                j = json.loads(text)
            except Exception:
                j = {"judge": "", "problem_id": "", "title": ""}
            # AtCoder names in CodeNet carry the contest before " - "; compare the title part
            true, got = norm(str(names.get(r["problem"], "")).split(" - ", 1)[-1]), norm(j.get("title", ""))
            ok = bool(true) and bool(got) and (difflib.SequenceMatcher(None, true, got).ratio() >= 0.8 or (len(true) >= 6 and true in got))
            unknown = "unknown" in str(j.get("title", "")).lower()
            judge_ok = (r["site"] == "aoj" and "aoj" in j.get("judge", "").lower() or "aizu" in j.get("judge", "").lower()) or \
                       (r["site"] == "atcoder" and "atcoder" in j.get("judge", "").lower())
            res.append(dict(judge_model=J.MODELS[pv], site=r["site"], title_correct=ok, said_unknown=unknown, judge_correct=judge_ok))
    d = pd.DataFrame(res)
    agg = d.groupby(["judge_model", "site"]).agg(n=("title_correct", "size"), title_correct=("title_correct", "mean"),
                                                 judge_correct=("judge_correct", "mean"), said_unknown=("said_unknown", "mean")).round(3)
    agg.to_csv(ROOT / "results" / "tr_samplepass" / "llmjudge_probe.csv")
    print(agg.to_string())
    pd.DataFrame([dict(provider=pv, id=k, raw=v) for pv, a in ans.items() for k, v in a.items()]).to_csv(J.W / "probe_answers.csv", index=False)


if __name__ == "__main__":
    {"submit": submit, "collect": collect, "split": lambda: None}[sys.argv[1]]()


def split():
    """Judge AUC on problems the same judge recognised against problems it did not (no API calls)."""
    import aoj_full as A
    import numpy as np
    names = pd.read_csv(A.CN / "metadata" / "problem_list.csv").set_index("id")["name"].to_dict()
    it = {r["id"]: r for r in items()}
    a = pd.read_csv(J.W / "probe_answers.csv")
    rec = {}
    for _, x in a.iterrows():
        r = it[x["id"]]
        try:
            t = json.loads(x["raw"]).get("title", "")
        except Exception:
            t = ""
        true, got = norm(str(names.get(r["problem"], "")).split(" - ", 1)[-1]), norm(t)
        rec[(x["provider"], r["problem"])] = bool(true) and bool(got) and (
            difflib.SequenceMatcher(None, true, got).ratio() >= 0.8 or (len(true) >= 6 and true in got))
    rows = [json.loads(line) for line in open(J.W / "sample.jsonl", encoding="utf-8")][1:]
    d = pd.DataFrame(rows).drop(columns="code")
    rng = np.random.default_rng(20261223 + 7)
    out = []
    for pv, col in (("openai", "gpt"), ("anthropic", "claude")):
        d[col] = d["id"].map({r["id"]: r["p"] for r in map(json.loads, open(J.W / f"pred_{pv}_full.jsonl", encoding="utf-8"))})
        for site in ("aoj", "atcoder"):
            for flag in (True, False):
                g = d[(d["site"] == site) & (d["problem"].map(lambda p: rec.get((pv, p), False)) == flag)]
                if g["problem"].nunique() < 5:
                    continue
                y, lab = g["y"].to_numpy(), g["problem"].to_numpy()
                ui, pi = pd.factorize(g["user"])[0], pd.factorize(lab)[0]
                reps = [A.within_auc(y, g[col].to_numpy(), lab, A.g.twoway_weights(ui, pi, ui.max() + 1, pi.max() + 1, rng)) for _ in range(1000)]
                lo, hi = A.g.ci(np.array(reps))
                out.append(dict(judge_model=J.MODELS[pv], site=site, recognised=flag, problems=int(g["problem"].nunique()),
                                within_problem_auc=round(A.within_auc(y, g[col].to_numpy(), lab), 4), lo=round(lo, 4), hi=round(hi, 4)))
    o = pd.DataFrame(out)
    o.to_csv(ROOT / "results" / "tr_samplepass" / "llmjudge_probe_split.csv", index=False)
    print(o.to_string(index=False))


if __name__ == "__main__" and sys.argv[1] == "split":
    split()
