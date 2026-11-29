"""Exports the code-free feature tables in data/ from the private work files.

  python code/export_features.py .

Judge tables keep the public CodeNet submission, problem and user IDs. The contest table is pseudonymised: new
participant IDs (P01-P21), problems numbered 1-13, no submission IDs or times, rows shuffled."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aoj_full as A  # noqa: E402
import aoj_process as P  # noqa: E402
import pck_setting as PS  # noqa: E402
import transfer_predictor as TP  # noqa: E402

OUT = Path(sys.argv[1]) / "data"
OUT.mkdir(parents=True, exist_ok=True)
EX = ["compile_ok", "pass_share", "all_pass", "crashed", "timeout", "max_time", "out_ratio"]
ST = ["log_chars", "log_lines", "n_for", "n_while", "n_if", "n_else", "n_switch", "n_return", "n_break_continue",
      "max_brace_depth", "n_functions", "n_index_brackets", "uses_sort", "uses_map_set", "uses_queue_stack",
      "uses_vector_list", "uses_long", "uses_double", "fast_io", "comment_share", "lang_c", "lang_java"]
HI = ["attempt", "log_dt_problem", "log_dt_user", "log_user_prev_n", "user_prev_acc",
      "prev_none", "prev_WA", "prev_TLE", "prev_RE", "prev_CE", "prev_other"]


def table(D, keys):
    V = D["V"]
    assert V["E"].shape[1] == len(EX) and V["H"].shape[1] == len(HI), (V["E"].shape, V["H"].shape)
    st = ST if V["S"].shape[1] == len(ST) else [f"struct_{i:02d}" for i in range(V["S"].shape[1])]
    t = pd.concat([keys.reset_index(drop=True),
                   pd.DataFrame(V["E"], columns=[f"exec_{c}" for c in EX]),
                   pd.DataFrame(V["S"], columns=[f"struct_{c}" for c in st]) if st is ST else pd.DataFrame(V["S"], columns=st),
                   pd.DataFrame(V["H"], columns=[f"hist_{c}" for c in HI])], axis=1)
    return t


for name, fn in (("aoj_e", "aoj_executed_features.csv.gz"), ("atcoder_e", "atcoder_executed_features.csv.gz")):
    D = TP.dataset(name)
    d = D["d"]
    keys = pd.DataFrame({"submission_id": d["submission_id"].astype(str), "problem_id": d["problem"].astype(str),
                         "user_id": d["user"].astype(str), "language": d["language"].astype(str),
                         "accepted": d["y"].astype(int)})
    table(D, keys).to_csv(OUT / fn, index=False, float_format="%.6g", compression="gzip")
    print(name, len(d))

# PCK 2026: pseudonymised, no submission IDs, no times, rows shuffled
D = TP.dataset("pck")
d = D["d"]
pck = A.load_pck()
pck["submission_id"] = pck["submission_id"].astype(str)
pck["t"] = [pd.to_datetime(s, utc=True).timestamp() for s in pck["submitted_at"]]
link = pd.read_csv(A.LINK, encoding="utf-8-sig", dtype=str).set_index("submission_id").loc[pck["submission_id"]]
der = link["derived_from_ai"].eq("True").to_numpy()
src = link["best_match_source"].to_numpy()
pck["off_thread"] = (der & link["match_in_same_problem_thread"].eq("False").to_numpy()).astype(int)
pck["route"] = np.where(der & (src == "proposal"), "apply", np.where(der & (src == "chat"), "copy-paste", "none"))
F, groups, _ = PS.build(pck)
setting = F[[c for g in groups.values() for c in g]].copy()
setting.columns = [f"setting_{g}_{c}" for g, cols in groups.items() for c in cols]
setting.index = pck["submission_id"].to_numpy()
ai = pd.DataFrame({"ai_calls_15min": link["chat_calls_prior_15min"].astype(float).to_numpy(),
                   "ai_calls_15min_same_problem": link["chat_calls_prior_15min_same_problem"].astype(float).to_numpy(),
                   "ai_best_similarity": link["best_ai_similarity"].astype(float).fillna(0).to_numpy()},
                  index=pck["submission_id"].to_numpy())
rng = np.random.default_rng(20261130)
users = sorted(d["user"].unique())
pid = dict(zip(rng.permutation(users), [f"P{i:02d}" for i in range(1, len(users) + 1)]))
keys = pd.DataFrame({"participant": d["user"].map(pid).to_numpy(), "problem": (d["problem"].astype(int) - 794).to_numpy(),
                     "language": d["language"].astype(str).to_numpy(), "accepted": d["y"].astype(int).to_numpy()})
t = table(D, keys)
sid = d["submission_id"].astype(str).to_numpy()
t = pd.concat([t, ai.loc[sid].reset_index(drop=True), setting.loc[sid].reset_index(drop=True)], axis=1)
t = t.sample(frac=1, random_state=20261130).reset_index(drop=True)
t.insert(0, "row_id", [f"S{i:04d}" for i in range(1, len(t) + 1)])
t.to_csv(OUT / "pck2026_features.csv", index=False, float_format="%.6g")
print("pck", t.shape, t.columns.tolist()[:8])
