"""Process diagrams and additional result figures of the T65 IEEE TR manuscript, from aggregate outputs only.

  python code/t65_tr_figures.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "tr_samplepass"
FIG = ROOT / "figures" / "tr"
BLUE, ORANGE, GREY, GREEN, PURPLE = "#dbe7f4", "#f9e0cc", "#eeeeee", "#e1eed8", "#e9dff0"
EDGE = {BLUE: "#2a6fbb", ORANGE: "#c8641e", GREY: "#777777", GREEN: "#5b8c3a", PURPLE: "#8a4f9e"}
plt.rcParams.update({"font.family": "serif", "font.size": 7})
# one colour family per predictor type, used in every result figure: blues for the trained predictors,
# oranges for the fine-tuned code models, purples for the LLM reviewers
FAM = {"es": "#7aa6d6", "h": "#2a6fbb", "esh": "#1d3d5e", "ft_code": "#e8a33d", "ft_stmt": "#c8641e",
       "gpt": "#b88fd0", "claude": "#8a4f9e", "sonnet": "#8a4f9e", "opus": "#4b2560"}


def box(ax, x, y, w, h, title, body="", fc=GREY, tsize=7, bsize=6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", fc=fc, ec=EDGE[fc],
                                lw=0.9))
    if body:
        ax.text(x + w / 2, y + h - 0.012, title, ha="center", va="top", fontsize=tsize, weight="bold")
        ax.text(x + w / 2, y + h / 2 - 0.018, body, ha="center", va="center", fontsize=bsize, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=tsize, linespacing=1.25)


def arrow(ax, x0, y0, x1, y1, style="-|>", color="#555555"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=8, lw=0.9, color=color))


# ------------------------------------------------------------------ process diagrams
def card(ax, x, y, w, h, title, body, col, tsize=6.6, bsize=5.7, tag=""):
    """Square card: white body, thin colored frame, colored title strip with white text and an optional tag."""
    from matplotlib.patches import Rectangle
    sh = 0.052
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=col, lw=0.9))
    ax.add_patch(Rectangle((x, y + h - sh), w, sh, fc=col, ec=col, lw=0.9))
    ax.text(x + 0.008, y + h - sh / 2, title, ha="left", va="center", fontsize=tsize, color="white", weight="bold")
    ax.text(x + 0.008, y + h - sh - 0.012, body, ha="left", va="top", fontsize=bsize, linespacing=1.3)
    if tag:
        ax.text(x + w - 0.006, y + h - sh / 2, tag, ha="right", va="center", fontsize=5.6, color="white",
                style="italic")


def fig_method():
    from matplotlib.patches import Polygon
    fig = plt.figure(figsize=(6.85, 3.65))  # drawn smaller than the page width so its text prints larger
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    B, O, G, P, K = EDGE[BLUE], EDGE[ORANGE], EDGE[GREEN], EDGE[PURPLE], "#555555"
    cols = [(0.010, 0.190, "Programs"), (0.225, 0.125, "Sample run"), (0.385, 0.200, "Predictors"),
            (0.620, 0.190, "Evaluation"), (0.845, 0.145, "Measures")]
    for x, w, lab in cols:
        ax.text(x + w / 2, 0.975, lab, ha="center", va="top", fontsize=7.5, style="italic", color="#333333")
        ax.plot([x, x + w], [0.925, 0.925], color="#999999", lw=0.6)
    h4, y4 = 0.205, [0.705, 0.475, 0.245, 0.015]
    src = [("AOJ", "CodeNet, 2009 to 2020\n1,345 problems\n151,542 programs run", B, "train + test"),
           ("AtCoder", "CodeNet, 2016 to 2020\n1,387 problems\n138,700 programs run", B, "train + test"),
           ("PCK 2026", "13 new problems\n21 participants, 1,047\nsubmissions, 341 AI answers", O, "test only"),
           ("PCK 2025", "13 problems\n15 participants\n517 submissions", O, "test only")]
    for (t_, b_, c, tg), y in zip(src, y4):
        card(ax, 0.010, y, 0.190, h4, t_, b_, c, tag=tg)
        arrow(ax, 0.200, y + h4 / 2, 0.226, y + h4 / 2)
    ax.plot([0.004, 0.206], [0.4625, 0.4625], color="#555555", lw=0.8, ls=(0, (3, 2)))
    ax.add_patch(Polygon([(0.225, 0.89), (0.350, 0.70), (0.350, 0.24), (0.225, 0.05)], closed=True, fc="#f4f4f4",
                         ec=K, lw=0.9))
    ax.text(0.2875, 0.70, "compile and run\nevery program\non the samples\nof its statement", ha="center",
            va="center", fontsize=5.7, linespacing=1.3)
    ax.text(0.2875, 0.465, "keep programs\nthat pass all:\nAOJ 117,478\nAtCoder 111,411\nPCK 2026 529\n"
            "AI answers 287\nPCK 2025 388", ha="center", va="center", fontsize=5.6, linespacing=1.3)
    ax.text(0.2875, 0.215, "outcome:\nresidual\nfailure", ha="center", va="center", fontsize=5.6,
            linespacing=1.3, style="italic")
    pred = [("Trained predictors", "execution (sample run), structure\n(22 features), history (earlier\n"
             "verdicts); gradient boosting", B),
            ("Fine-tuned code models", "Qwen2.5-Coder-0.5B, code only\nand statement + code; one epoch,\nno tuning", B),
            ("Reference predictors", "online Elo of submitter and\nproblem; hashed code tokens;\nlogistic regression",
             "#777777"),
            ("Reference LLM reviewers", "gpt-6.2-sol, claude-sonnet-5-6,\nclaude-opus-5-6; 4,000-program\n"
             "CodeNet sample, all contest rows", P)]
    for (t_, b_, c), y in zip(pred, y4):
        card(ax, 0.385, y, 0.200, h4, t_, b_, c)
    ax.plot([0.368, 0.368], [y4[-1] + h4 / 2, y4[0] + h4 / 2], color=K, lw=0.9)
    arrow(ax, 0.350, 0.47, 0.368, 0.47, style="-")
    for y in y4:
        arrow(ax, 0.368, y + h4 / 2, 0.385, y + h4 / 2)
    ev = [("RQ1  unseen problems", "five folds grouped by problem\non each judge", B),
          ("RQ1  unseen judge", "train on one judge,\ntest on the other", B),
          ("RQ2  frozen transfer", "train on both judges; apply\nonce to PCK 2026, AI answers\nand PCK 2025; nothing fitted", O),
          ("RQ3  review cascade", "riskiest share to a reviewer;\nglobal or within-problem\nbudget", G)]
    for (t_, b_, c), y in zip(ev, y4):
        card(ax, 0.620, y, 0.190, h4, t_, b_, c)
    ax.plot([0.6025, 0.6025], [y4[-1] + h4 / 2, y4[0] + h4 / 2], color=K, lw=0.9)
    arrow(ax, 0.585, 0.47, 0.6025, 0.47, style="-")
    for y in y4:
        arrow(ax, 0.6025, y + h4 / 2, 0.620, y + h4 / 2)
    ax.add_patch(FancyBboxPatch((0.845, 0.015), 0.145, 0.895, boxstyle="round,pad=0,rounding_size=0.02", fc="#f7f7f7",
                                ec=K, lw=0.9, ls="--"))
    ax.text(0.853, 0.80, "within-problem\nROC-AUC (main)\n\npooled ROC-AUC\n\nfailure types\n\nper-problem\nspread\n\n"
            "recall and\nprecision of flags\n\nexpected cost\n\n95% two-way\ncluster bootstrap\n(submitter by\n"
            "problem)\n\nrules fixed in a\ndated protocol", ha="left", va="top", fontsize=5.8, linespacing=1.2)
    for y in y4:
        arrow(ax, 0.810, y + h4 / 2, 0.845, y + h4 / 2)
    fig.savefig(FIG / "fig_tr_method.pdf")
    plt.close(fig)


def fig_cascade_process():
    fig = plt.figure(figsize=(7.16, 2.35))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.01, 0.36, 0.13, 0.30, "Sample-passing\nprograms\n(all problems)", fc=GREY)
    box(ax, 0.175, 0.36, 0.14, 0.30, "Trained predictor", "risk = 1 minus\npredicted acceptance\n(E+S+H, out of fold\n"
        "or frozen)", BLUE)
    box(ax, 0.355, 0.62, 0.20, 0.30, "Global budget", "send the riskiest share b\nof all programs\n(can exploit problem\n"
        "difficulty)", GREEN)
    box(ax, 0.355, 0.10, 0.20, 0.30, "Within-problem budget", "send the riskiest share b\nof each problem's programs\n"
        "(at least one per problem)", GREEN)
    box(ax, 0.595, 0.36, 0.15, 0.30, "LLM reviewer", "reads statement, limits\nand program; returns\nprobability p", PURPLE)
    box(ax, 0.785, 0.55, 0.205, 0.37, "Flag if p < 0.5", "recall: share of all failures\nflagged; precision of flags;\n"
        "cost per caught failure", GREY)
    box(ax, 0.785, 0.08, 0.205, 0.37, "Random budget", "same share chosen at random:\nexpected recall = share sent\n"
        "times recall of reviewing\nevery program", GREY)
    arrow(ax, 0.14, 0.51, 0.175, 0.51)
    arrow(ax, 0.315, 0.55, 0.355, 0.74)
    arrow(ax, 0.315, 0.47, 0.355, 0.27)
    arrow(ax, 0.555, 0.77, 0.595, 0.58)
    arrow(ax, 0.555, 0.25, 0.595, 0.44)
    arrow(ax, 0.745, 0.55, 0.785, 0.70)
    ax.add_patch(FancyArrowPatch((0.887, 0.45), (0.887, 0.55), arrowstyle="<|-|>", mutation_scale=7, lw=0.8,
                                 color="#555555", ls="--"))
    ax.text(0.893, 0.50, "ratio", fontsize=5.8, va="center", color="#555555")
    fig.savefig(FIG / "fig_tr_cascade_process.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ result figures
def fig_verdicts():
    info = json.loads((OUT / "samplepass_info.json").read_text(encoding="utf-8"))
    cv = pd.read_csv(OUT / "review_contest_verdicts.csv")
    ai = pd.read_csv(OUT / "review_ai287_verdicts.csv")
    norm = {"Accepted": "Accepted", "AC": "Accepted", "Accept": "Accepted", "Wrong Answer": "Wrong Answer",
            "WA": "Wrong Answer", "WA: Presentation Error": "Other", "PE": "Other", "Time Limit Exceeded": "Time Limit",
            "TLE": "Time Limit", "Runtime Error": "Runtime Error", "RE": "Runtime Error",
            "Memory Limit Exceeded": "Memory Limit", "MLE": "Memory Limit", "Compile Error": "Judge compile error",
            "CE": "Judge compile error"}
    pops = []
    for k, nm in (("aoj_e", "AOJ"), ("atcoder_e", "AtCoder")):
        v = {"Accepted": info[k]["accepted"]}
        for a, n in info[k]["failure_verdicts"].items():
            c = norm.get(a, "Other")
            v[c] = v.get(c, 0) + n
        pops.append((nm, v))
    for s, nm in (("pck26", "PCK 2026"), ("pck25", "PCK 2025")):
        v = {}
        for _, r in cv[cv.set == s].iterrows():
            c = norm.get(r.verdict, "Other")
            v[c] = v.get(c, 0) + int(r.n)
        pops.append((nm, v))
    v = {}
    for _, r in ai.iterrows():
        c = norm.get(r.verdict, "Other")
        v[c] = v.get(c, 0) + int(r.n)
    pops.append(("AI answers", v))
    cats = ["Accepted", "Wrong Answer", "Time Limit", "Runtime Error", "Memory Limit", "Judge compile error", "Other"]
    cols = ["#9cc3e4", "#c8641e", "#e8a33d", "#8a4f9e", "#5b8c3a", "#777777", "#c9c9c9"]
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    for i, (nm, v) in enumerate(pops[::-1]):
        tot = sum(v.values())
        left = 0
        for c, col in zip(cats, cols):
            w = v.get(c, 0) / tot
            ax.barh(i, w, left=left, color=col, edgecolor="white", lw=0.6, height=0.7,
                    label=c if i == 0 else None)
            if w > 0.08:
                ax.text(left + w / 2, i, f"{w:.0%}", ha="center", va="center", fontsize=5.5,
                        color="white" if c != "Accepted" else "#1d3d5e")
            left += w
        ax.text(1.01, i, f"n={tot:,}", va="center", fontsize=5.5)
    ax.set_yticks(range(len(pops)))
    ax.set_yticklabels([p[0] for p in pops[::-1]], fontsize=6.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of sample-passing programs", fontsize=6.5)
    ax.tick_params(axis="x", labelsize=6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=5.3, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.25))
    fig.tight_layout()
    fig.savefig(FIG / "fig_tr_verdicts.pdf")
    plt.close(fig)


def fig_perproblem():
    p = pd.read_csv(OUT / "review_perproblem.csv")
    order = [("es", "E+S"), ("h", "H"), ("esh", "E+S+H"), ("ft_code", "FT code"), ("ft_stmt", "FT stmt+code"),
             ("gpt", "gpt-6.2-sol"), ("claude", "claude-sonnet-5-6")]
    col = FAM
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.6), sharey=True)
    rng = np.random.default_rng(1)
    for ax, site in zip(axs, ("aoj", "atcoder")):
        data = [p[(p.site == site) & (p.model == m)].auc.dropna().to_numpy() for m, _ in order]
        bp = ax.boxplot(data, widths=0.5, showfliers=False, patch_artist=True, medianprops=dict(color="black", lw=1))
        for patch, (m, _) in zip(bp["boxes"], order):
            patch.set(facecolor="white", edgecolor=col[m], lw=1)
        for k, (d, (m, _)) in enumerate(zip(data, order)):
            ax.scatter(k + 1 + rng.uniform(-0.18, 0.18, len(d)), d, s=4, color=col[m], alpha=0.55, lw=0)
        ax.axhline(0.5, color="#888888", lw=0.8, ls=":")
        ax.set_xticks(range(1, len(order) + 1))
        ax.set_xticklabels([o[1] for o in order], fontsize=7, rotation=25, ha="right")
        ax.set_title(f"{'AOJ' if site == 'aoj' else 'AtCoder'} (100 problems, 20 programs each)", fontsize=8)
        ax.tick_params(axis="y", labelsize=7)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("ROC-AUC within one problem", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_tr_perproblem.pdf")
    plt.close(fig)


def fig_forest():
    s = pd.read_csv(OUT / "samplepass.csv")
    st = {k: pd.read_csv(OUT / f"stage2_{k}.csv") for k in ("aoj", "atcoder", "aoj2atcoder", "atcoder2aoj")}
    sets = [("aoj_e: unseen problems", "aoj", "AOJ, unseen problems"),
            ("atcoder_e: unseen problems", "atcoder", "AtCoder, unseen problems"),
            ("aoj_e to atcoder_e", "aoj2atcoder", "AOJ to AtCoder"), ("atcoder_e to aoj_e", "atcoder2aoj", "AtCoder to AOJ")]
    ESH, ES, H = "execution + structure + history", "execution + structure", "history"
    FTC, FTS = "fine-tuned, code only", "fine-tuned, statement + code"
    comps = [("E+S+H minus E+S (history added)", "s", f"{ESH} minus {ES}"),
             ("E+S+H minus H (code features added)", "s", f"{ESH} minus {H}"),
             ("FT code minus E+S", "t", f"{FTC} minus {ES}"),
             ("FT stmt+code minus FT code (statement added)", "t", f"{FTS} minus {FTC}"),
             ("FT stmt+code minus E+S+H", "t", f"{FTS} minus {ESH}")]
    cols = ["#222222", "#8a8a8a", "#222222", "#8a8a8a"]
    mks = ["o", "o", "s", "s"]
    fig, ax = plt.subplots(figsize=(7.16, 2.5))
    for i, (lab, src, m) in enumerate(comps):
        for k, (s1, s2, nm) in enumerate(sets):
            if src == "s":
                r = s[(s.setting == s1) & (s.model == m)].iloc[0]
                v, lo, hi = r.within_problem_auc, r.within_problem_auc_lo, r.within_problem_auc_hi
            else:
                r = st[s2][st[s2].model == m].iloc[0]
                v, lo, hi = r.within_problem_auc, r.within_lo, r.within_hi
            yy = len(comps) - 1 - i + (1.5 - k) * 0.16
            ax.errorbar([v], [yy], xerr=[[v - lo], [hi - v]], fmt=mks[k], ms=3.6, color=cols[k], lw=1, capsize=0,
                        label=nm if i == 0 else None)
    ax.axvline(0, color="#888888", lw=0.8, ls=":")
    ax.set_yticks(range(len(comps)))
    ax.set_yticklabels([c[0] for c in comps][::-1], fontsize=7.5)
    ax.set_xlabel("Paired difference in within-problem AUC (95% CI)", fontsize=7.5)
    ax.tick_params(axis="x", labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=7, frameon=False, ncol=1, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(FIG / "fig_tr_forest.pdf", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_tradeoff():
    r = pd.read_csv(OUT / "review_cascade.csv")
    r = r[r.budget_pct == 20]
    pops = [("CodeNet aoj", "AOJ"), ("CodeNet atcoder", "AtCoder"), ("PCK 2026 submissions", "PCK 2026"),
            ("AI answers passing this study's sample run, AOJ label", "AI answers")]
    mk = {"predictor alone": ("s", FAM["esh"]), "gpt-6.2-sol": ("o", FAM["gpt"]), "claude-sonnet-5-6": ("s", FAM["sonnet"]),
          "claude-opus-5-6": ("^", FAM["opus"])}
    fig, axs = plt.subplots(1, 4, figsize=(7.16, 2.2), sharey=True, sharex=True)
    for ax, (st, nm) in zip(axs, pops):
        for j, (m, c) in mk.items():
            g = r[(r.setting == st) & (r.judge == j)].set_index("budget_mode")
            if not len(g):
                continue
            a, b = g.loc["global"], g.loc["within problem"]
            ax.plot([a.recall, b.recall], [a.precision, b.precision], color=c, lw=0.8, alpha=0.6)
            ax.scatter([a.recall], [a.precision], marker=m, s=22, facecolor="white", edgecolor=c, lw=1.2,
                       label=("Trained predictor alone" if j == "predictor alone" else j))
            ax.scatter([b.recall], [b.precision], marker=m, s=22, color=c)
        ax.set_title(nm, fontsize=7)
        ax.set_xlabel("Failure recall", fontsize=6.5)
        ax.tick_params(labelsize=6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].set_ylabel("Precision of flags", fontsize=6.5)
    h, lab = axs[2].get_legend_handles_labels()
    h += [plt.Line2D([], [], marker="o", ls="none", mfc="white", mec="#555555"),
          plt.Line2D([], [], marker="o", ls="none", color="#555555")]
    lab += ["Global budget (open)", "Within-problem budget (filled)"]
    fig.legend(h, lab, fontsize=6, frameon=False, ncol=6, loc="lower center", bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIG / "fig_tr_tradeoff.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_method(); fig_cascade_process(); fig_verdicts(); fig_perproblem(); fig_forest(); fig_tradeoff()
    print("done")
