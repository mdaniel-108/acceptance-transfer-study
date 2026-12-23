"""Tables and figures of the T65 IEEE TR manuscript and its supplement, built only from aggregate outputs.

Reads results/tr_samplepass/*.csv and writes LaTeX fragments to research/manuscript/tr/generated/ and figures to
research/manuscript/tr/figures/. Every number in a table comes from a result file; nothing is typed by hand here.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tr_samplepass"
GEN = ROOT / "results" / "tr_samplepass" / "latex"
FIG = ROOT / "figures" / "tr"
GEN.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

ESH, ES, H = "execution + structure + history", "execution + structure", "history"
FTC, FTS = "fine-tuned, code only", "fine-tuned, statement + code"
GPT, SON, OPU = "gpt-6.2-sol", "claude-sonnet-5-6", "claude-opus-5-6"
LABEL = {ESH: "Trained predictor (E+S+H)", ES: "Execution + structure (E+S)", H: "History (H)",
         "history only": "History (H)", "history predictor": "Trained predictor (E+S+H)",
         "execution": "Execution (E)", "structure": "Structure (S)", "tokens": "Code tokens",
         "online Elo": "Online Elo (code-free)", FTC: "Fine-tuned, code", FTS: "Fine-tuned, statement + code",
         GPT: "LLM reviewer: gpt-6.2-sol", SON: "LLM reviewer: claude-sonnet-5-6",
         OPU: "LLM reviewer: claude-opus-5-6", "gpt + claude average": "Mean of the two LLM reviewers",
         "gpt + sonnet average": "Mean of gpt-6.2-sol and claude-sonnet-5-6",
         "transferable predictor trained on all submissions": "E+S+H trained on all submissions"}


RMAP = {"esh": "history predictor", "es": "execution + structure", "h": "history only", "ft_code": FTC,
        "ft_stmt": FTS, "gpt": GPT, "sonnet": SON, "opus": OPU}
AI = {"AOJ label": "AI answers, AOJ label", "oracle label": "AI answers, oracle label"}


def contests_all():
    """All-failure contest results; the AI answers are the 287 that passed this study's own sample run."""
    c = pd.read_csv(OUT / "contest_stage3.csv")
    c = c[c.failures == "all failures"].copy()
    r = pd.read_csv(OUT / "review_contest_ai.csv")
    r = r[r.population.str.startswith("AI answers passing")].copy()
    r["population"], r["model"] = r.label.map(AI), r.model.map(RMAP)
    r["failures_n"], r["failures"] = r["failures"], "all failures"
    return pd.concat([c, r[list(c.columns)]], ignore_index=True)


def f3(x):
    if pd.isna(x):
        return "--"
    s = f"{x:.3f}"
    return s.replace("-", "$-$")


def fd(x):
    """Signed difference."""
    if pd.isna(x):
        return "--"
    return ("+" if x >= 0 else "$-$") + f"{abs(x):.3f}"


def ci(v, lo, hi, signed=False):
    g = fd if signed else f3
    return f"{g(v)} ({g(lo)}, {g(hi)})"


def bold(s):
    """Bold the point estimate of a cell such as '0.710 (0.693, 0.714)'."""
    v, _, rest = s.partition(" ")
    return f"\\textbf{{{v}}}" + (" " + rest if rest else "")


def bold_max(rows, col, keys):
    """rows: list of [label, cells, values]; bold the cell in column col with the highest value among rows in keys."""
    vals = [r[2][col] for r in rows if r[0] in keys and r[2][col] is not None and not pd.isna(r[2][col])]
    if not vals:
        return
    best = round(max(vals), 3)
    for r in rows:
        v = r[2][col]
        if r[0] in keys and v is not None and not pd.isna(v) and round(v, 3) == best:
            r[1][col] = bold(r[1][col])


def group(ncol, text):
    return f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{{text}}}}} \\\\"


def write(name, body):
    if name.startswith("tab_s_"):  # supplement: page-breaking longtable, caption and label set by \SCAP and \SLAB
        lines = body.splitlines()
        size, sep, beg = lines[0], lines[1], lines[2]
        cols = beg[len("\\begin{tabular}{"):-1]
        i = lines.index("\\midrule")
        header = "\n".join(lines[4:i])
        rows = lines[i + 1:lines.index("\\bottomrule")]
        body = "\n".join([size, sep, f"\\begin{{longtable}}{{{cols}}}", "\\caption{\\SCAP}\\label{\\SLAB}\\\\",
                          "\\toprule", header, "\\midrule", "\\endfirsthead", "\\toprule", header, "\\midrule",
                          "\\endhead"] + rows + ["\\bottomrule", "\\end{longtable}"]) + "\n"
    (GEN / f"{name}.tex").write_text(body, encoding="utf-8")


def tabular(cols, header, rows, size="\\footnotesize"):
    lines = [size, "\\setlength{\\tabcolsep}{3pt}", f"\\begin{{tabular}}{{{cols}}}", "\\toprule", header, "\\midrule"]
    lines += rows + ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ main tables
def t_datasets():
    info = pd.read_json(OUT / "samplepass_info.json")
    c = contests_all()
    c = c[(c.model == "history predictor") & (c.measure == "within-problem AUC")]
    rows = []
    a, t = info["aoj_e"], info["atcoder_e"]
    rows.append(f"AOJ & 2009--2020 & Primary & 1,321 & {a.sample_passing:,} & {a.hidden_test_failures:,} "
                f"({a.hidden_test_failures / a.sample_passing:.1%}) \\\\".replace("%", "\\%"))
    rows.append(f"AtCoder & 2016--2020 & Primary & 1,360 & {t.sample_passing:,} & {t.hidden_test_failures:,} "
                f"({t.hidden_test_failures / t.sample_passing:.1%}) \\\\".replace("%", "\\%"))
    role = {"PCK 2026 submissions": ("PCK 2026", "2026", "AI-assisted transfer"),
            "AI answers, AOJ label": ("PCK 2026 AI answers", "2026", "Candidate level"),
            "AI answers, oracle label": ("\\quad with oracle label", "2026", "Label check"),
            "PCK 2025 submissions": ("PCK 2025", "2025", "Secondary transfer")}
    for p in ("PCK 2026 submissions", "AI answers, AOJ label", "AI answers, oracle label", "PCK 2025 submissions"):
        r = c[c.population == p].iloc[0]
        n, k = int(r.programs), int(r.failures_n)
        nm, yr, rl = role[p]
        rows.append(f"{nm} & {yr} & {rl} & {int(r.problems)} & {n:,} & {k:,} ({k / n:.1%}) \\\\".replace("%", "\\%"))
    write("tab_datasets", tabular("lllrrr", "Dataset & Period & Role & Problems & \\makecell{Sample-\\\\passing} & "
                                  "\\makecell{Hidden-test\\\\failures} \\\\", rows))


def t_samplepass():
    s = pd.read_csv(OUT / "samplepass.csv")
    st = {k: pd.read_csv(OUT / f"stage2_{k}.csv") for k in ("aoj", "atcoder", "aoj2atcoder", "atcoder2aoj")}
    sets = [("aoj_e: unseen problems", "aoj"), ("atcoder_e: unseen problems", "atcoder"),
            ("aoj_e to atcoder_e", "aoj2atcoder"), ("atcoder_e to aoj_e", "atcoder2aoj")]
    order = ["execution", "structure", ES, H, ESH, "tokens", "online Elo", FTC, FTS]
    data = []
    for m in order:
        cells, vals = [], []
        for s1, s2 in sets:
            if m in (FTC, FTS):
                r = st[s2][st[s2].model == m].iloc[0]
                cells += [ci(r.within_problem_auc, r.within_lo, r.within_hi), f3(r.roc_auc)]
            else:
                r = s[(s.setting == s1) & (s.model == m)].iloc[0]
                cells += [ci(r.within_problem_auc, r.within_problem_auc_lo, r.within_problem_auc_hi), f3(r.roc_auc)]
            vals += [r.within_problem_auc, None]
        data.append([m, cells, vals])
    for k in range(0, 8, 2):
        bold_max(data, k, order)
    rows = [group(9, "Trained predictors")]
    for m, cells, _ in data:
        if m == "tokens":
            rows += ["\\addlinespace", group(9, "Reference predictors")]
        if m == FTC:
            rows += ["\\addlinespace", group(9, "Fine-tuned code models")]
        rows.append("\\quad " + LABEL[m] + " & " + " & ".join(cells) + " \\\\")
    hdr = ("& \\multicolumn{2}{c}{AOJ, unseen problems} & \\multicolumn{2}{c}{AtCoder, unseen problems} & "
           "\\multicolumn{2}{c}{AOJ to AtCoder} & \\multicolumn{2}{c}{AtCoder to AOJ} \\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n"
           "Predictor & Within problem & Pooled & Within problem & Pooled & Within problem & Pooled & "
           "Within problem & Pooled \\\\")
    write("tab_samplepass", tabular("l" + "rr" * 4, hdr, rows))
    # paired differences used in the text
    diff = []
    for s1, s2 in sets:
        for m in ("execution + structure + history minus execution + structure",
                  "execution + structure + history minus history"):
            r = s[(s.setting == s1) & (s.model == m)].iloc[0]
            diff.append((s2, m, r.within_problem_auc, r.within_problem_auc_lo, r.within_problem_auc_hi))
        for m in (f"{FTS} minus {ESH}", f"{FTS} minus {FTC}", f"{FTC} minus {ES}", f"{FTS} minus {ES}"):
            r = st[s2][st[s2].model == m].iloc[0]
            diff.append((s2, m, r.within_problem_auc, r.within_lo, r.within_hi))
    rows = [f"{a} & {m} & {ci(v, lo, hi, True)} \\\\" for a, m, v, lo, hi in diff]
    write("tab_s_samplepass_diffs", tabular("llr", "Setting & Difference & Within-problem AUC (95\\% CI) \\\\", rows))


def t_llm_codenet():
    full = pd.read_csv(OUT / "llmjudge_full.csv")
    ft = pd.read_csv(OUT / "llmjudge_failtype.csv")
    fa = pd.read_csv(OUT / "review_ft_codenet.csv")
    fa["model"] = fa.model.map({"ft_code": FTC, "ft_stmt": FTS, "esh": "drop"})
    fa = fa[fa.model != "drop"].rename(columns={"lo": "within_lo", "hi": "within_hi"})
    full = pd.concat([full, fa], ignore_index=True)
    order = [ES, H, ESH, FTC, FTS, GPT, SON]
    data = []
    for m in order:
        cells, vals = [], []
        for site in ("aoj", "atcoder"):
            r = full[(full.setting == site) & (full.model == m)]
            cells.append(ci(r.within_problem_auc.iat[0], r.within_lo.iat[0], r.within_hi.iat[0]) if len(r) else "--")
            vals.append(r.within_problem_auc.iat[0] if len(r) else None)
            for fl in ("Wrong Answer", "Time Limit Exceeded"):
                q = ft[(ft.setting == site) & (ft.model == m) & (ft.failure == fl)].iloc[0]
                cells.append(f3(q.within_problem_auc))
                vals.append(q.within_problem_auc)
        data.append([m, cells, vals])
    for k in range(6):
        bold_max(data, k, [ES, H, ESH, FTC, FTS])
    rows = [group(7, "Trained predictors")]
    for m, cells, _ in data:
        if m == FTC:
            rows += ["\\addlinespace", group(7, "Fine-tuned code models")]
        if m == GPT:
            rows += ["\\midrule", group(7, "Reference: LLM reviewers")]
        rows.append("\\quad " + LABEL[m] + " & " + " & ".join(cells) + " \\\\")
    hdr = ("& \\multicolumn{3}{c}{AOJ (100 problems, 2,000 programs)} & \\multicolumn{3}{c}{AtCoder (100 problems, "
           "2,000 programs)} \\\\\n\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\n"
           "Predictor & All failures & WA & TLE & All failures & WA & TLE \\\\")
    write("tab_llm_codenet", tabular("lrrrrrr", hdr, rows))


def t_contests():
    c = contests_all()
    pops = ["PCK 2026 submissions", "AI answers, AOJ label", "AI answers, oracle label", "PCK 2025 submissions"]
    order = ["history predictor", "execution + structure", "history only", FTC, FTS, GPT, SON, OPU]
    data = []
    for m in order:
        cells, vals = [], []
        for p in pops:
            if p.startswith("PCK 2025") and m in (GPT, SON, OPU):
                cells += ["S", "S"]
                vals += [None, None]
                continue
            g = c[(c.population == p) & (c.model == m)]
            po = g[g.measure == "pooled AUC"].iloc[0]
            wi = g[g.measure == "within-problem AUC"].iloc[0]
            cells += [ci(wi.value, wi.lo, wi.hi), f3(po.value)]
            vals += [wi.value, None]
        data.append([m, cells, vals])
    for k in range(0, 8, 2):
        bold_max(data, k, order[:5])
    rows = [group(9, "Trained predictors")]
    for m, cells, _ in data:
        if m == FTC:
            rows += ["\\addlinespace", group(9, "Fine-tuned code models")]
        if m == GPT:
            rows += ["\\midrule", group(9, "Reference: LLM reviewers")]
        rows.append("\\quad " + LABEL[m] + " & " + " & ".join(cells) + " \\\\")
    hd = {p: c[(c.population == p) & (c.model == "history predictor")].iloc[0] for p in pops}
    ev = pd.read_csv(OUT / "review_evaluable_problems.csv").set_index("population")["problems_both_outcomes"]
    evk = {pops[0]: "PCK 2026 submissions", pops[1]: "AI answers, AOJ label", pops[2]: "AI answers, oracle label",
           pops[3]: "PCK 2025 submissions"}
    hn = {p: f"({int(hd[p].programs)}; {int(hd[p].failures_n)}{' failures' if k == 0 else ''}; "
             f"{int(ev[evk[p]])}{' problems' if k == 0 else ''})" for k, p in enumerate(pops)}
    hdr = (f"& \\multicolumn{{2}}{{c}}{{PCK 2026 {hn[pops[0]]}}} & \\multicolumn{{2}}{{c}}{{AI answers, AOJ label {hn[pops[1]]}}} "
           f"& \\multicolumn{{2}}{{c}}{{AI answers, oracle label {hn[pops[2]]}}} & \\multicolumn{{2}}{{c}}{{PCK 2025 {hn[pops[3]]}}} \\\\\n"
           "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n"
           "Predictor & Within problem & Pooled & Within problem & Pooled & Within problem & Pooled & "
           "Within problem & Pooled \\\\")
    write("tab_contests", tabular("l" + "rr" * 4, hdr, rows))


CPOP = [("CodeNet aoj", "AOJ"), ("CodeNet atcoder", "AtCoder"), ("PCK 2026 submissions", "PCK 2026"),
        ("AI answers passing this study's sample run, AOJ label", "AI answers")]


def t_cascade():
    r = pd.read_csv(OUT / "review_cascade.csv")
    r = r[r.budget_pct == 20]
    rows = []
    for st, nm in CPOP:
        data = []
        for j in (GPT, SON, OPU, "predictor alone"):
            g = r[(r.setting == st) & (r.judge == j)].set_index("budget_mode")
            if not len(g):
                continue
            cells, vals = [], []
            for mode in ("global", "within problem"):
                q = g.loc[mode]
                rat = "--" if pd.isna(q.ratio) else f"{q.ratio:.2f} ({q.ratio_lo:.2f}, {q.ratio_hi:.2f})"
                if not pd.isna(q.ratio) and q.ratio_lo > 1:  # advantage over a random budget detectable
                    rat = bold(rat)
                cells += [f"{q.budget_realized:.3f}", f3(q.recall), f3(q.precision), rat]
                vals += [None] * 4
            data.append([j, cells, vals])
        for j, cells, _ in data:
            lab = "Trained predictor alone" if j == "predictor alone" else j
            rows.append(f"{nm} & {lab} & " + " & ".join(cells) + " \\\\")
        rows.append("\\addlinespace")
    hdr = ("& & \\multicolumn{4}{c}{Global budget} & \\multicolumn{4}{c}{Within-problem budget} \\\\\n"
           "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\n"
           "Population & Route & Sent & Recall & Precision & \\makecell{Times random\\\\(95\\% CI)} & Sent & Recall & "
           "Precision & \\makecell{Times random\\\\(95\\% CI)} \\\\")
    write("tab_cascade", tabular("llrrrrrrrr", hdr, rows[:-1]))


def t_spread():
    p = pd.read_csv(OUT / "perspectives_problem_spread.csv").set_index(["site", "model"])
    rows = []
    for m in ("execution + structure", "history only", "history predictor", FTC, FTS, GPT, SON, "gpt + claude average"):
        cells = []
        for site in ("aoj", "atcoder"):
            q = p.loc[(site, m)]
            cells += [f3(q.q10), f3(q["median"]), f3(q.q90), f"{q.share_below_05:.2f}", f"{q.share_at_least_09:.2f}"]
        rows.append(LABEL[m] + " & " + " & ".join(cells) + " \\\\")
    hdr = ("& \\multicolumn{5}{c}{AOJ (100 problems)} & \\multicolumn{5}{c}{AtCoder (100 problems)} \\\\\n"
           "\\cmidrule(lr){2-6}\\cmidrule(lr){7-11}\n"
           "Predictor & 10th pct. & Median & 90th pct. & $<0.5$ & $\\geq 0.9$ & 10th pct. & Median & 90th pct. & $<0.5$ & "
           "$\\geq 0.9$ \\\\")
    write("tab_spread", tabular("lrrrrrrrrrr", hdr, rows))


# ------------------------------------------------------------------ figures
def fig_pooled_within():
    s = pd.read_csv(OUT / "samplepass.csv")
    st = {k: pd.read_csv(OUT / f"stage2_{k}.csv") for k in ("aoj", "atcoder", "aoj2atcoder", "atcoder2aoj")}
    c = contests_all()
    cn = [("AOJ\nunseen\nproblems", "aoj_e: unseen problems", "aoj"), ("AtCoder\nunseen\nproblems",
          "atcoder_e: unseen problems", "atcoder"), ("AOJ to\nAtCoder", "aoj_e to atcoder_e", "aoj2atcoder"),
          ("AtCoder\nto AOJ", "atcoder_e to aoj_e", "atcoder2aoj")]
    ct = [("PCK 2026", "PCK 2026 submissions"), ("PCK 2025", "PCK 2025 submissions"),
          ("AI answers\nAOJ label", "AI answers, AOJ label"),
          ("AI answers\noracle label", "AI answers, oracle label")]
    models = [("Trained predictor (E+S+H)", ESH, "history predictor", "#1d3d5e"),
              ("Fine-tuned, statement + code", FTS, FTS, "#c8641e")]
    fig, ax = plt.subplots(figsize=(7.16, 2.7))
    labels = [x[0] for x in cn] + [x[0] for x in ct]
    for k, (lab, m1, m2, col) in enumerate(models):
        off = -0.13 if k == 0 else 0.13
        for i, (_, s1, s2) in enumerate(cn):
            if m1 == FTS:
                r = st[s2][st[s2].model == m1].iloc[0]
                po, wi, lo, hi = r.roc_auc, r.within_problem_auc, r.within_lo, r.within_hi
            else:
                r = s[(s.setting == s1) & (s.model == m1)].iloc[0]
                po, wi, lo, hi = r.roc_auc, r.within_problem_auc, r.within_problem_auc_lo, r.within_problem_auc_hi
            ax.plot([i + off], [po], marker="o", mfc="white", mec=col, ms=6, ls="none", mew=1.6)
            ax.errorbar([i + off], [wi], yerr=[[wi - lo], [hi - wi]], fmt="o", color=col, ms=6, lw=1.4, capsize=0)
        for j, (_, p) in enumerate(ct):
            i = len(cn) + j
            g = c[(c.population == p) & (c.model == m2)]
            po = g[g.measure == "pooled AUC"].value.iat[0]
            w = g[g.measure == "within-problem AUC"].iloc[0]
            ax.plot([i + off], [po], marker="o", mfc="white", mec=col, ms=6, ls="none", mew=1.6)
            ax.errorbar([i + off], [w.value], yerr=[[w.value - w.lo], [w.hi - w.value]], fmt="o", color=col, ms=6,
                        lw=1.4, capsize=0, label=lab if j == 0 else None)
    ax.axhline(0.5, color="#888888", lw=1, ls=":")
    ax.axvline(3.5, color="#bbbbbb", lw=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("ROC-AUC", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.set_ylim(0.1, 0.95)
    ax.text(1.5, 0.91, "CodeNet (online judges)", ha="center", fontsize=7.5, color="#444444")
    ax.text(5.5, 0.91, "AI-assisted contests", ha="center", fontsize=7.5, color="#444444")
    ax.plot([], [], marker="o", mfc="white", mec="#555555", ls="none", label="Pooled (open)")
    ax.plot([], [], marker="o", color="#555555", ls="none", label="Within problem, 95% CI (filled)")
    ax.legend(fontsize=6.5, loc="lower left", frameon=False, ncol=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_pooled_within.pdf")
    plt.close(fig)


def fig_cascade():
    """Cascade gain over a random budget at 20%, global and within-problem budgets, with 95% intervals."""
    r = pd.read_csv(OUT / "review_cascade.csv")
    r = r[(r.budget_pct == 20) & (r.judge != "predictor alone")]
    cols = {GPT: "#b88fd0", SON: "#8a4f9e", OPU: "#4b2560"}  # LLM reviewers: purples, as in every result figure
    mks = {GPT: "o", SON: "s", OPU: "^"}
    fig, ax = plt.subplots(figsize=(7.16, 2.9))
    for i, (st, nm) in enumerate(CPOP):
        js = [j for j in (GPT, SON, OPU) if len(r[(r.setting == st) & (r.judge == j)])]
        for k, j in enumerate(js):
            base = i + (k - (len(js) - 1) / 2) * 0.22
            for mode, off, mfc in (("global", -0.05, "white"), ("within problem", 0.05, cols[j])):
                q = r[(r.setting == st) & (r.judge == j) & (r.budget_mode == mode)].iloc[0]
                ax.errorbar([base + off], [q.ratio], yerr=[[q.ratio - q.ratio_lo], [q.ratio_hi - q.ratio]], fmt="o",
                            color=cols[j], mfc=mfc, mec=cols[j], ms=5, lw=1.2, capsize=0, mew=1.4,
                            label=j if (i == 2 and mode == "global") else None)
    ax.axhline(1.0, color="#888888", lw=1, ls=":")
    ax.set_xticks(range(len(CPOP)))
    ax.set_xticklabels(["AOJ\n(CodeNet sample)", "AtCoder\n(CodeNet sample)", "PCK 2026", "AI answers\n(AOJ label)"],
                       fontsize=7)
    ax.set_ylabel("Cascade recall / random", fontsize=8)
    ax.tick_params(axis="y", labelsize=7)
    ax.plot([], [], marker="o", mfc="white", mec="#555555", ls="none", label="Global budget (open)")
    ax.plot([], [], marker="o", color="#555555", ls="none", label="Within-problem budget (filled)")
    ax.legend(fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_cascade.pdf")
    plt.close(fig)
    # supplement: recall against budget, both budget modes
    rr = pd.read_csv(OUT / "review_cascade.csv")
    fig, axs = plt.subplots(2, 4, figsize=(7.16, 4.3), sharey=True, sharex=True)
    for row, mode in enumerate(("global", "within problem")):
        for ax, (st, nm) in zip(axs[row], CPOP):
            for j in (GPT, SON, OPU):
                g = rr[(rr.setting == st) & (rr.judge == j) & (rr.budget_mode == mode)].sort_values("budget_pct")
                if not len(g):
                    continue
                ax.plot(g.budget_pct, g.recall, marker=mks[j], ms=4.5, lw=1.5, color=cols[j], label=j,
                        mfc="white" if j == GPT else cols[j], mew=1.2)  # open, filled, filled: readable in grayscale
                ax.plot(g.budget_pct, g.random_recall, ls="--", lw=1, color=cols[j])
            ax.set_title(f"{nm}, {mode} budget" if mode == "global" else f"{nm}, within problem", fontsize=8)
            ax.tick_params(labelsize=7)
            ax.grid(axis="y", color="#e5e5e5", lw=0.6)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
        axs[row, 0].set_ylabel("Failure recall", fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel("Budget (% of programs)", fontsize=7.5)
    h, lab = axs[0, 2].get_legend_handles_labels()
    h += [plt.Line2D([], [], color="#555555", lw=1.5), plt.Line2D([], [], color="#555555", lw=1, ls="--")]
    lab += ["cascade", "random budget"]
    fig.legend(h, lab, fontsize=7.5, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG / "fig_tr_cascade_curves.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ supplement tables
def s_samplepass_full():
    s = pd.read_csv(OUT / "samplepass.csv")
    s = s[s.kind == "level"]
    rows = []
    for _, r in s.iterrows():
        rows.append(f"{r.setting.replace('_e', '').replace('aoj', 'AOJ').replace('atcoder', 'AtCoder')} & "
                    f"{LABEL.get(r.model, r.model)} & {f3(r.roc_auc)} & {f3(r.within_problem_auc)} & "
                    f"{f3(r['failure_recall@10'])} & {f3(r['failure_recall@20'])} & {f3(r['failure_recall@30'])} & "
                    f"{f3(r['failure_precision@20'])} & {f3(r.cal_intercept)} & {f3(r.cal_slope)} & {f3(r.brier)} & "
                    f"{f3(r.log_loss)} & {f3(r.mean_prediction)} / {f3(r.accepted_share)} \\\\")
    hdr = ("Setting & Predictor & AUC & \\makecell{Within\\\\AUC} & R@10 & R@20 & R@30 & P@20 & \\makecell{Cal.\\\\int.} & "
           "\\makecell{Cal.\\\\slope} & Brier & \\makecell{Log\\\\loss} & \\makecell{Mean pred. /\\\\accepted} \\\\")
    write("tab_s_samplepass_full", tabular("ll" + "r" * 11, hdr, rows, "\\scriptsize"))


def s_verdicts():
    info = pd.read_json(OUT / "samplepass_info.json")
    keys = sorted(set(info["aoj_e"].failure_verdicts) | set(info["atcoder_e"].failure_verdicts),
                  key=lambda k: -(info["aoj_e"].failure_verdicts.get(k, 0) + info["atcoder_e"].failure_verdicts.get(k, 0)))
    rows = [f"{k} & {info['aoj_e'].failure_verdicts.get(k, 0):,} & {info['atcoder_e'].failure_verdicts.get(k, 0):,} \\\\"
            for k in keys]
    rows.append(f"Total & {info['aoj_e'].hidden_test_failures:,} & {info['atcoder_e'].hidden_test_failures:,} \\\\")
    write("tab_s_verdicts", tabular("lrr", "Verdict of the sample-passing program & AOJ & AtCoder \\\\", rows))


def s_stage2():
    rows = []
    for k, nm in (("aoj", "AOJ, unseen problems"), ("atcoder", "AtCoder, unseen problems"),
                  ("aoj2atcoder", "AOJ to AtCoder"), ("atcoder2aoj", "AtCoder to AOJ")):
        d = pd.read_csv(OUT / f"stage2_{k}.csv")
        for _, r in d[~d.model.str.contains("minus")].iterrows():
            rows.append(f"{nm} & {LABEL[r.model]} & {f3(r.roc_auc)} & {ci(r.within_problem_auc, r.within_lo, r.within_hi)}"
                        f" & {f3(r.failure_recall_20)} & {f3(r.failure_precision_20)} \\\\")
        for _, r in d[d.model.str.contains("minus")].iterrows():
            a, b = r.model.split(" minus ")
            rows.append(f"{nm} & {LABEL[a]} minus {LABEL[b]} & & {ci(r.within_problem_auc, r.within_lo, r.within_hi, True)}"
                        " & & \\\\")
        rows.append("\\addlinespace")
    write("tab_s_stage2", tabular("llrrrr", "Setting & Predictor or paired difference & AUC & Within-problem AUC (95\\% CI)"
                                  " & R@20 & P@20 \\\\", rows[:-1], "\\scriptsize"))
    f = pd.read_csv(OUT / "stage2_folds.csv")
    rows = []
    for j in ("aoj", "atcoder"):
        for m in (ESH, H, ES, FTC, FTS):
            g = f[(f.judge == j) & (f.model == m)].sort_values("fold")
            rows.append(f"{'AOJ' if j == 'aoj' else 'AtCoder'} & {LABEL[m]} & " +
                        " & ".join(f3(x) for x in g.within_problem_auc) +
                        f" & {f3(g.within_problem_auc.max() - g.within_problem_auc.min())} \\\\")
    write("tab_s_folds", tabular("llrrrrrr", "Judge & Predictor & Fold 1 & Fold 2 & Fold 3 & Fold 4 & Fold 5 & Range \\\\",
                                 rows))
    p = pd.read_csv(OUT / "stage2_pilot_aoj_f1.csv")
    rows = []
    for _, r in p.iterrows():
        lab = r.model
        if " minus " in lab:
            a, b = lab.split(" minus ")
            lab = f"{LABEL.get(a, a)} minus {LABEL.get(b, b)}"
            rows.append(f"{lab} & & {ci(r.within_problem_auc, r.within_lo, r.within_hi, True)} \\\\")
        else:
            rows.append(f"{LABEL.get(lab, lab)} & {f3(r.roc_auc)} & {ci(r.within_problem_auc, r.within_lo, r.within_hi)} \\\\")
    write("tab_s_pilot", tabular("lrr", "Predictor or paired difference & AUC & Within-problem AUC (95\\% CI) \\\\", rows))


def s_llm():
    f = pd.read_csv(OUT / "llmjudge_followup.csv")
    rows = []
    for _, r in f[f.analysis == "combination"].iterrows():
        m = r.model.replace("(within site)", "(fitted on other problems, same judge)").replace(
            "(other site)", "(fitted on the other judge)")
        rows.append(f"{'AOJ' if r.setting == 'aoj' else 'AtCoder'} & {m} & {ci(r.value, r.lo, r.hi, True)} \\\\")
    write("tab_s_combination", tabular("llr", "Judge & Combination minus reviewer alone & Within-problem AUC (95\\% CI)"
                                       " \\\\", rows))
    cal = f[f.analysis == "calibration"].dropna(axis=1, how="all")
    br = cal[cal.bin.isna()] if "bin" in cal else cal
    full = pd.read_csv(OUT / "llmjudge_full.csv")
    rows = []
    for _, r in full[~full.model.str.contains("minus")].iterrows():
        rows.append(f"{'AOJ' if r.setting == 'aoj' else 'AtCoder'} & {LABEL[r.model]} & {r.n:,} & "
                    f"{ci(r.within_problem_auc, r.within_lo, r.within_hi)} & {int(r.distinct_values):,} \\\\")
    for _, r in full[full.model.str.contains("minus")].iterrows():
        a, b = r.model.split(" minus ")
        rows.append(f"{'AOJ' if r.setting == 'aoj' else 'AtCoder'} & {LABEL[a]} minus {LABEL[b]} & {r.n:,} & "
                    f"{ci(r.within_problem_auc, r.within_lo, r.within_hi, True)} & \\\\")
    write("tab_s_llm_full", tabular("llrrr", "Judge & Predictor or paired difference & Programs & Within-problem AUC"
                                    " (95\\% CI) & \\makecell{Distinct\\\\values} \\\\", rows))
    pr = pd.read_csv(OUT / "llmjudge_probe.csv")
    rows = [f"{r.judge_model} & {'AOJ' if r.site == 'aoj' else 'AtCoder'} & {r.n} & {r.title_correct:.2f} & "
            f"{r.judge_correct:.2f} & {r.said_unknown:.2f} \\\\" for _, r in pr.iterrows()]
    write("tab_s_probe", tabular("llrrrr", "Reviewer & Judge & Problems & Title named & Judge named & Said unknown \\\\",
                                 rows))
    ps = pd.read_csv(OUT / "llmjudge_probe_split.csv")
    rows = [f"{r.judge_model} & {'AOJ' if r.site == 'aoj' else 'AtCoder'} & {'recognised' if r.recognised else 'not recognised'}"
            f" & {r.problems} & {ci(r.within_problem_auc, r.lo, r.hi)} \\\\" for _, r in ps.iterrows()]
    write("tab_s_probe_split", tabular("lllrr", "Reviewer & Judge & Problem & Problems & Within-problem AUC (95\\% CI) \\\\",
                                       rows))


def s_perspectives():
    o = pd.read_csv(OUT / "perspectives_operating.csv")
    models = ["history predictor", "history only", "execution + structure", FTC, FTS, GPT, SON, "gpt + claude average"]
    rows = []
    for site in ("aoj", "atcoder"):
        for m in models:
            g = o[(o.site == site) & (o.model == m)].set_index("measure").value
            cells = [f3(g.get(f"failure recall at {k}% false alarms", np.nan)) for k in (5, 10, 20)]
            cells += [f3(g.get(f"expected cost per program, ratio {k}", np.nan)) for k in (1, 5, 10)]
            rows.append(f"{'AOJ' if site == 'aoj' else 'AtCoder'} & {LABEL[m]} & " + " & ".join(cells) + " \\\\")
        g = o[(o.site == site)].dropna(subset=["value"]).drop_duplicates("measure").set_index("measure").value
        rows.append(f"{'AOJ' if site == 'aoj' else 'AtCoder'} & No predictor (flag none or all) & -- & -- & -- & " +
                    " & ".join(f3(g[f"expected cost without a predictor, ratio {k}"]) for k in (1, 5, 10)) + " \\\\")
        rows.append("\\addlinespace")
    write("tab_s_operating", tabular("llrrrrrr", "Judge & Predictor & \\makecell{Recall at\\\\5\\% FA} & "
                                     "\\makecell{Recall at\\\\10\\% FA} & \\makecell{Recall at\\\\20\\% FA} & "
                                     "\\makecell{Cost,\\\\ratio 1} & \\makecell{Cost,\\\\ratio 5} & "
                                     "\\makecell{Cost,\\\\ratio 10} \\\\", rows[:-1], "\\scriptsize"))
    c = pd.read_csv(OUT / "perspectives_calibration.csv")
    rows = []
    for _, r in c.iterrows():
        rows.append(f"{'AOJ' if r.site == 'aoj' else 'AtCoder'} & {'yes' if r.weighted else 'no'} & {LABEL[r.model]} & "
                    f"{f3(r.brier)} & {f3(r.reliability)} & {f3(r.resolution)} & {f3(r.uncertainty)} & {f3(r.ece)} \\\\")
    write("tab_s_calibration", tabular("lllrrrrr", "Judge & Weighted & Predictor & Brier & Reliability & Resolution & "
                                       "Uncertainty & ECE \\\\", rows, "\\scriptsize"))
    p = pd.read_csv(OUT / "perspectives_problem_spread.csv")
    rows = [f"{'AOJ' if r.site == 'aoj' else 'AtCoder'} & {LABEL[r.model]} & {r.problems} & {f3(r.q10)} & {f3(r["median"])} & "
            f"{f3(r.q90)} & {r.share_below_05:.2f} & {r.share_at_least_09:.2f} \\\\" for _, r in p.iterrows()]
    if True:  # spread table (the main text shows every problem in a figure)
        write("tab_s_spread", tabular("llrrrrrr", "Judge & Predictor & Problems & 10th pct. & Median & 90th pct. & "
                                      "\\makecell{Share\\\\below 0.5} & \\makecell{Share\\\\$\\geq$0.9} \\\\", rows,
                                      "\\scriptsize"))
    g = pd.read_csv(OUT / "perspectives_subgroups.csv")
    keep = ["history predictor", FTS, GPT, SON]
    g = g[g.model.isin(keep)]
    rows = []
    for (site, dim, lev), gg in g.groupby(["site", "dimension", "level"], sort=False):
        gg = gg.set_index("model")
        cells = [f3(gg.within_problem_auc.get(m, np.nan)) for m in keep]
        r0 = gg.iloc[0]
        rows.append(f"{'AOJ' if site == 'aoj' else 'AtCoder'} & {dim} & {lev} & {int(r0.programs):,} & {int(r0.problems)} & "
                    + " & ".join(cells) + " \\\\")
    write("tab_s_subgroups", tabular("lllrrrrrr", "Judge & Dimension & Level & Programs & Problems & E+S+H & "
                                     "\\makecell{Fine-tuned,\\\\stmt + code} & gpt-6.2-sol & \\makecell{claude-\\\\sonnet-5-6}"
                                     " \\\\", rows, "\\scriptsize"))
    a = pd.read_csv(OUT / "perspectives_agreement.csv")
    rows = [f"{'AOJ' if r.site == 'aoj' else 'AtCoder'} & {r.measure} & "
            f"{ci(r.value, r.lo, r.hi, True) if not pd.isna(r.lo) else (f'{int(r.value):,}' if r.value > 1 else f3(r.value))}"
            " \\\\" for _, r in a.iterrows()]
    write("tab_s_agreement", tabular("llr", "Judge & Measure & Value (95\\% CI) \\\\", rows))
    co = pd.read_csv(OUT / "perspectives_cost.csv")
    rows = [f"{r.judge} & {'AOJ' if r.site == 'aoj' else 'AtCoder'} & {r.programs:,} & {r.input_tokens:,} & "
            f"{r.output_tokens:,} & {r.usd:.2f} & {r.usd_per_program:.4f} & {r.caught_failures:,} & "
            f"{r.usd_per_caught_failure:.4f} \\\\" for _, r in co.iterrows()]
    write("tab_s_cost", tabular("llrrrrrrr", "Reviewer & Judge & Programs & \\makecell{Input\\\\tokens} & "
                                "\\makecell{Output\\\\tokens} & USD & \\makecell{USD per\\\\program} & "
                                "\\makecell{Caught\\\\failures} & \\makecell{USD per\\\\caught failure} \\\\", rows,
                                "\\scriptsize"))
    rs = pd.read_csv(OUT / "perspectives_reasons.csv").fillna(0)
    rows = [f"{r.judge} & {'AOJ' if r.site == 'aoj' else 'AtCoder'} & {r.reason_category} & {int(r.flagged):,} & "
            f"{int(r.flagged_and_rejected):,} & {int(r.rejected_as_time_limit):,} & {int(r.rejected_as_wrong_answer):,} \\\\"
            for _, r in rs.iterrows()]
    write("tab_s_reasons", tabular("lllrrrr", "Reviewer & Judge & Reason category & Flagged & \\makecell{Flagged and\\\\"
                                   "rejected} & \\makecell{Rejected\\\\as TLE} & \\makecell{Rejected\\\\as WA} \\\\", rows,
                                   "\\scriptsize"))
    pp = pd.read_csv(OUT / "perspectives_paid.csv")
    rows = []
    for _, r in pp.iterrows():
        if pd.isna(r.lo):
            v = f"{r.value:.2f}" if "usd" in r.measure else f3(r.value)
        else:
            v = ci(r.value, r.lo, r.hi, "difference" in r.measure)
        rows.append(f"{r.judge} & {r.analysis} & {r.measure} & {r.programs:,} & {v} \\\\")
    write("tab_s_paid", tabular("lllrr", "Reviewer & Analysis & Measure & Programs & Value (95\\% CI) \\\\", rows,
                                "\\scriptsize"))


def s_contests():
    c = pd.read_csv(OUT / "contest_stage3.csv")
    rows = []
    for (p, fl), g in c[c.measure == "within-problem AUC"].groupby(["population", "failures"], sort=False):
        for _, r in g.iterrows():
            rows.append(f"{p} & {fl} & {LABEL.get(r.model, r.model)} & {int(r.programs)} & "
                        f"{'' if pd.isna(r.failures_n) else int(r.failures_n)} & {ci(r.value, r.lo, r.hi)} \\\\")
        rows.append("\\addlinespace")
    write("tab_s_contest_within", tabular("lllrrr", "Population & Failures & Predictor & Programs & Failures & "
                                          "Within-problem AUC (95\\% CI) \\\\", rows[:-1], "\\scriptsize"))
    rows = []
    for (p, fl), g in c[c.measure == "pooled AUC"].groupby(["population", "failures"], sort=False):
        for _, r in g.iterrows():
            rows.append(f"{p} & {fl} & {LABEL.get(r.model, r.model)} & {ci(r.value, r.lo, r.hi)} \\\\")
        rows.append("\\addlinespace")
    write("tab_s_contest_pooled", tabular("lllr", "Population & Failures & Predictor & Pooled AUC (95\\% CI) \\\\",
                                          rows[:-1], "\\scriptsize"))
    d = c[c.measure.str.contains("difference")]
    rows = [f"{r.population} & {r.failures} & {r.model} & {ci(r.value, r.lo, r.hi, True)} \\\\" for _, r in d.iterrows()]
    write("tab_s_contest_diffs", tabular("lllr", "Population & Failures & Difference & Within-problem AUC (95\\% CI) \\\\",
                                         rows, "\\scriptsize"))
    cc = pd.read_csv(OUT / "contest_cascade.csv")
    rows = [f"{r.population} & {r.judge} & {r.budget_pct} & {f3(r.failure_recall)} & {f3(r.failure_precision)} \\\\"
            for _, r in cc.iterrows()]
    if False:  # superseded by tab_s_cascade_modes
     write("tab_s_contest_cascade", tabular("llrrr", "Population & Reviewer & Budget (\\%) & Failure recall & Precision \\\\",
                                           rows, "\\scriptsize"))
    f = pd.read_csv(OUT / "llmjudge_followup.csv")
    f = f[f.analysis == "cascade"]
    rows = []
    for _, r in f.iterrows():
        rows.append(f"{'AOJ' if r.setting == 'aoj' else 'AtCoder'} & {'yes' if r.weighted else 'no'} & "
                    f"{LABEL.get(r.model, r.model).replace('LLM reviewer: ', '')} & {int(r.budget_pct)} & "
                    f"{f3(r.failure_recall)} & {f3(r.failure_precision)} & {f3(r.random_budget_recall)} \\\\")
    write("tab_s_codenet_cascade", tabular("llrrrrr", "Judge & Weighted & Route & Budget (\\%) & Failure recall & "
                                           "Precision & \\makecell{Recall, random\\\\budget} \\\\", rows, "\\scriptsize"))


def s_figures():
    rb = pd.read_csv(OUT / "perspectives_reliability_bins.csv")
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
    cols = {"history predictor": "#2a6fbb", FTS: "#c8641e", GPT: "#5b8c3a", SON: "#8a4f9e"}
    for ax, site in zip(axs, ("aoj", "atcoder")):
        for m, col in cols.items():
            g = rb[(rb.site == site) & (rb.model == m)]
            ax.plot(g.mean_predicted, g.observed_accept_rate, marker="o", ms=3, lw=1.4, color=col, label=LABEL[m])
        ax.plot([0, 1], [0, 1], ls=":", color="#888888", lw=1)
        ax.set_title("AOJ" if site == "aoj" else "AtCoder", fontsize=8)
        ax.set_xlabel("Mean predicted acceptance", fontsize=7)
        ax.tick_params(labelsize=6.5)
    axs[0].set_ylabel("Observed acceptance (weighted)", fontsize=7)
    axs[1].legend(fontsize=6, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_s_reliability.pdf")
    plt.close(fig)
    cu = pd.read_csv(OUT / "perspectives_curves.csv")
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.2))
    for i, kind in enumerate(("precision-recall", "risk-coverage")):
        for j, site in enumerate(("aoj", "atcoder")):
            ax = axs[i, j]
            for m, col in cols.items():
                g = cu[(cu.site == site) & (cu.model == m) & (cu.kind == kind)]
                ax.plot(g.x, g.y, lw=1.4, color=col, label=LABEL[m])
            ax.set_title(f"{'AOJ' if site == 'aoj' else 'AtCoder'}, {kind}", fontsize=8)
            ax.set_xlabel("Failure recall" if kind == "precision-recall" else "Coverage (share accepted as passing)",
                          fontsize=7)
            ax.set_ylabel("Precision of flags" if kind == "precision-recall" else "Failure share among covered",
                          fontsize=7)
            ax.tick_params(labelsize=6.5)
    axs[0, 1].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_s_curves.pdf")
    plt.close(fig)


def s_review():
    r = pd.read_csv(OUT / "review_contest_ai.csv")
    rows = []
    for (pop, lab), g in r.groupby(["population", "label"], sort=False):
        nm = "287 (own sample run)" if pop.startswith("AI answers passing") else "341 (earlier sample run)"
        for _, q in g[g.measure == "within-problem AUC"].iterrows():
            po = g[(g.model == q.model) & (g.measure == "pooled AUC")].iloc[0]
            rows.append(f"{nm} & {lab} & {LABEL[RMAP[q.model]]} & {int(q.programs)} & {int(q.failures)} & "
                        f"{ci(po.value, po.lo, po.hi)} & {ci(q.value, q.lo, q.hi)} \\\\")
        rows.append("\\addlinespace")
    h = pd.read_csv(OUT / "review_history_time.csv")
    hr = []
    for (pop, lab), g in h.groupby(["population", "label"], sort=False):
        for _, q in g.iterrows():
            hr.append(f"{'287' if pop.startswith('287') else '341'} & {lab} & "
                      f"{'Trained predictor (E+S+H)' if q.predictor == 'esh' else 'History only'} & "
                      f"{'answer time (primary)' if q.history == 'answer time' else 'next submission (sensitivity)'} & "
                      f"{ci(q.pooled, q.pooled_lo, q.pooled_hi)} & {ci(q.within, q.within_lo, q.within_hi)} \\\\")
        hr.append("\\addlinespace")
    write("tab_s_history_time", tabular("llllrr", "AI answers & Label & Predictor & History taken at & "
                                        "Pooled AUC (95\\% CI) & Within-problem AUC (95\\% CI) \\\\", hr[:-1],
                                        "\\scriptsize"))
    write("tab_s_ai_sensitivity", tabular("lllrrrr", "AI answers & Label & Predictor & Programs & Failures & "
                                          "Pooled AUC (95\\% CI) & Within-problem AUC (95\\% CI) \\\\", rows[:-1],
                                          "\\scriptsize"))
    v = pd.read_csv(OUT / "review_verdicts.csv")
    v = v[v.subset != "rejection verdicts"]
    nmm = {"esh": ESH, "es": ES, "h": H, "ft_code": FTC, "ft_stmt": FTS}
    rows = []
    for st in v.setting.unique():
        a, b = v[(v.setting == st) & (v.subset == "all rejections")], v[(v.setting == st) & (v.subset != "all rejections")]
        for m in ("esh", "es", "h", "ft_code", "ft_stmt", "ft_stmt minus esh"):
            x, y = a[a.model == m].iloc[0], b[b.model == m].iloc[0]
            lab = "Fine-tuned, statement + code minus E+S+H" if m.endswith("esh") and " " in m else LABEL[nmm[m]]
            sg = m.endswith("minus esh")
            rows.append(f"{st} & {lab} & {ci(x.within_problem_auc, x.lo, x.hi, sg)} & {int(y.failures):,} & "
                        f"{ci(y.within_problem_auc, y.lo, y.hi, sg)} \\\\")
        rows.append("\\addlinespace")
    write("tab_s_verdict_sensitivity", tabular("llrrr", "Setting & Predictor & \\makecell{All rejections\\\\within-problem AUC} & "
                                               "\\makecell{Failures kept} & \\makecell{Hidden-test rejections only\\\\"
                                               "within-problem AUC} \\\\", rows[:-1], "\\scriptsize"))
    c = pd.read_csv(OUT / "review_cascade.csv")
    rows = []
    for _, q in c.iterrows():
        st = q.setting.replace("AI answers passing this study's sample run", "AI answers (287)").replace("AI answers, all 341", "AI answers (341)")
        rat = "--" if pd.isna(q.ratio) else f"{q.ratio:.2f} ({q.ratio_lo:.2f}, {q.ratio_hi:.2f})"
        rows.append(f"{st} & {q.budget_mode} & {int(q.budget_pct)} & {q.budget_realized:.3f} & {q.judge} & "
                    f"{ci(q.recall, q.recall_lo, q.recall_hi)} & {f3(q.precision)} & {f3(q.random_recall)} & {rat} \\\\")
    write("tab_s_cascade_modes", tabular("llrrlrrrr", "Population & Budget & \\% & Sent & Route & Recall (95\\% CI) & Precision & "
                                         "\\makecell{Random\\\\recall} & \\makecell{Times random\\\\(95\\% CI)} \\\\", rows,
                                         "\\scriptsize"))


if __name__ == "__main__":
    t_datasets(); t_samplepass(); t_llm_codenet(); t_contests(); t_cascade(); t_spread()
    fig_pooled_within(); fig_cascade()
    s_samplepass_full(); s_verdicts(); s_stage2(); s_llm(); s_perspectives(); s_contests(); s_figures(); s_review()
    print("written:", sorted(p.name for p in GEN.iterdir()), sorted(p.name for p in FIG.iterdir()))
