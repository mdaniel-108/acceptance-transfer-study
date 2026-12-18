"""Figures from the released aggregate results (results/) into figures/ (PDF and PNG).

  python code/make_figures.py

Needs NumPy, pandas and Matplotlib only; no private data.
"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"      # categorical slots 1-3 (validated pair 1-2)
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})
SETTINGS = ["random", "participant", "problem", "crossed"]
SET_LABEL = {"random": "Random", "participant": "New\nparticip.", "problem": "New\nproblem", "crossed": "Crossed"}


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def fig_holdouts():
    b = pd.read_csv(RES / "codenet_scale" / "baselines.csv")
    b = b[b["kind"] == "level"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, (ds, title) in zip(axes, (("aoj_all", "Aizu Online Judge"), ("atcoder", "AtCoder"), ("pck", "Contest"))):
        sts = [s for s in SETTINGS if ((b["dataset"] == ds) & (b["setting"] == s)).any()]
        series = [("token model", C1, "Token model, all data", -0.18 if ds == "aoj_all" else -0.12),
                  ("online Elo", C2, "Online Elo (no code)", 0.0 if ds == "aoj_all" else 0.12)]
        for k, (model, col, lab, dx) in enumerate(series):
            r = b[(b["dataset"] == ds) & (b["model"] == model)].set_index("setting").loc[sts]
            x = [i + dx for i in range(len(sts))]
            ax.errorbar(x, r["roc_auc"], yerr=[r["roc_auc"] - r["lo"], r["hi"] - r["roc_auc"]], fmt="o", ms=4.5,
                        color=col, ecolor=col, elinewidth=1.2, capsize=0, label=lab)
        if ds == "aoj_all":  # capped sample (300 submissions per problem): the sampling sensitivity
            c = pd.read_csv(RES / "aoj_full" / "rq1_performance.csv")
            c = c[c["model"] == "token_sgd"].set_index("setting").loc[sts]
            x = [i + 0.18 for i in range(len(sts))]
            ax.errorbar(x, c["roc_auc"], yerr=[c["roc_auc"] - c["roc_auc_lo"], c["roc_auc_hi"] - c["roc_auc"]],
                        fmt="s", ms=4, color=C3, ecolor=C3, elinewidth=1.2, capsize=0,
                        label="Token model, capped sample")
        ax.set_xticks(range(len(sts)), [SET_LABEL[s] for s in sts], fontsize=7)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.axhline(0.5, color=MUTED, linewidth=0.6, linestyle=":")
        grid(ax)
    axes[0].set_ylabel("ROC-AUC (95% interval)")
    axes[0].set_ylim(0.45, 0.95)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, fontsize=7, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.17))
    save(fig, "fig1_holdouts")


def fig_history():
    c = pd.read_csv(RES / "deploy_eval" / "cold_start.csv")
    c = c[(c["kind"] == "difference") & c["model"].str.endswith("minus execution + structure")]
    positions = ["participant's first submission", "first attempt on a problem (not the first submission)",
                 "second attempt on a problem", "third or later attempt on a problem"]
    labels = ["First\nsubmission", "First attempt on\na further problem", "Second\nattempt", "Third or\nlater"]
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    for (target, col, lab, dx) in (("aoj_e_to_atcoder_e", C1, "AtCoder (trained on AOJ)", -0.2),
                                   ("atcoder_e_to_aoj_e", C2, "AOJ (trained on AtCoder)", 0.0),
                                   ("pooled_to_pck", C3, "Contest (trained on both)", 0.2)):
        r = c[c["target"] == target].set_index("position").loc[positions]
        x = [i + dx for i in range(len(positions))]
        ax.errorbar(x, r["roc_auc"], yerr=[r["roc_auc"] - r["lo"], r["hi"] - r["roc_auc"]], fmt="o", ms=4.5,
                    color=col, ecolor=col, elinewidth=1.2, label=lab)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(range(len(positions)), labels, fontsize=7)
    ax.set_ylabel("Added ROC-AUC of history\n(paired, 95% interval)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    grid(ax)
    save(fig, "fig6_history_by_attempt")


def l1(df, analysis, view, learner):
    r = df[(df["analysis"] == analysis) & (df["model"] == f"L1 {view} | {learner}")].iloc[0]
    return r["roc_auc"], r["lo"], r["hi"]


def fig_information():
    rows = []
    for ds, f, an, title in (("AOJ", "stack_aoje.csv", "aoje_problem", "AOJ (executed)"),
                             ("AtCoder", "stack_atce.csv", "atce_problem", "AtCoder (executed)"),
                             ("Contest", "stack_pck.csv", "pck_problem", "Contest")):
        df = pd.read_csv(RES / "combination" / f)
        items = [("Tokens", l1(df, an, "tokens", "sgd")), ("Structure", l1(df, an, "structure", "gb")),
                 ("Code embedding", l1(df, an, "code_emb", "lr")), ("Execution", l1(df, an, "execution", "gb")),
                 ("History", l1(df, an, "process", "gb"))]
        ef = df[(df["analysis"] == an) & df["model"].str.startswith("L2 early fusion")].iloc[0]
        items.append(("All combined\n(early fusion)", (ef["roc_auc"], ef["lo"], ef["hi"])))
        rows.append((title, items))
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharex=True, sharey=True)
    for ax, (title, items) in zip(axes, rows):
        names = [n for n, _ in items][::-1]
        vals = [v for _, v in items][::-1]
        cols = [C2 if n.startswith("All") else C1 for n in names]
        y = range(len(names))
        for yy, v, c in zip(y, vals, cols):
            ax.errorbar([v[0]], [yy], xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", ms=5, color=c, ecolor=c,
                        elinewidth=1.2)
            ax.text(min(v[2], 0.93) + 0.01, yy, f"{v[0]:.2f}", va="center", fontsize=6.5, color=INK)
        ax.set_yticks(list(y), names)
        if ax is not axes[0]:
            ax.tick_params(labelleft=False)
        ax.axvline(0.5, color=MUTED, linewidth=0.6, linestyle=":")
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlim(0.38, 1.0)
        grid(ax, "x")
    axes[1].set_xlabel("ROC-AUC for unseen problems (95% interval)")
    save(fig, "fig2_information_types")


def fig_transfer():
    t = pd.read_csv(RES / "transfer_predictor" / "transfer_predictor.csv")
    t = t[t["kind"] == "level"]
    e = pd.read_csv(RES / "pck25_transfer" / "deploy_metrics.csv")
    e = e[(e["kind"] == "level") & (e["metric"] == "roc_auc")]
    panels = (("aoj_e_to_atcoder_e", "", "AOJ to AtCoder"), ("atcoder_e_to_aoj_e", "", "AtCoder to AOJ"),
              ("to_pck", "pooled: ", "Both judges to contest\n(no contest fitting)"),
              ("pck25", "", "Both judges to earlier\nsession (no fitting)"))
    feats = [("tokens", "Tokens"), ("history, gradient boosting", "History"),
             ("execution + structure, gradient boosting", "Execution + structure"),
             ("execution + structure + history, gradient boosting", "Execution + structure\n+ history")]
    e_name = {"tokens": "tokens", "history, gradient boosting": "history",
              "execution + structure, gradient boosting": "execution + structure",
              "execution + structure + history, gradient boosting": "transferable predictor (execution + structure + history)"}
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.3), sharex=True, sharey=True)
    for ax, (target, prefix, title) in zip(axes, panels):
        vals, names = [], []
        for f, lab in feats:
            if target == "pck25":
                r = e[e["model"] == e_name[f]].iloc[0]
                vals.append((r["value"], r["lo"], r["hi"]))
            else:
                m = (prefix + f) if not (target == "to_pck" and f == "tokens") else "atcoder_e: tokens"
                r = t[(t["target"] == target) & (t["model"] == m)].iloc[0]
                vals.append((r["roc_auc"], r["lo"], r["hi"]))
            names.append(lab)
        names, vals = names[::-1], vals[::-1]
        y = range(len(names))
        cols = [C2 if n.startswith("Execution + structure\n+") else C1 for n in names]
        for yy, v, c in zip(y, vals, cols):
            ax.errorbar([v[0]], [yy], xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt="o", ms=5, color=c, ecolor=c,
                        elinewidth=1.2)
            ax.text(min(v[2], 0.93) + 0.01, yy, f"{v[0]:.2f}", va="center", fontsize=6.5, color=INK)
        ax.set_yticks(list(y), names)
        if ax is not axes[0]:
            ax.tick_params(labelleft=False)
        ax.axvline(0.5, color=MUTED, linewidth=0.6, linestyle=":")
        ax.set_title(title, fontsize=7.5, color=INK)
        ax.set_xlim(0.38, 1.0)
        grid(ax, "x")
    fig.supxlabel("ROC-AUC on the target (95% interval)", fontsize=8, y=-0.04)
    save(fig, "fig3_transfer")


def fig_contest_records():
    s = pd.read_csv(RES / "pck_setting" / "setting_features.csv")
    s = s[s["kind"] == "difference"]
    groups = [("stage", "Staged access"), ("pdf", "PDF translations"), ("route", "Route of AI code"),
              ("thread", "Off-problem thread use")]
    rows = [(f"process + AI-log + {g} minus process + AI-log", lab) for g, lab in groups]
    rows.append(("process + AI-log + setting minus process + AI-log", "All four groups"))
    fig, ax = plt.subplots(figsize=(4.2, 2.2))
    for k, (setting, col, lab, dy) in enumerate((("participant", C1, "Unseen participant", -0.13),
                                                 ("problem", C2, "Unseen problem", 0.13))):
        vals = [s[(s["setting"] == setting) & (s["model"] == m)].iloc[0] for m, _ in rows]
        y = [i + dy for i in range(len(rows))][::-1]
        ax.errorbar([v["roc_auc"] for v in vals], y, xerr=[[v["roc_auc"] - v["lo"] for v in vals],
                                                           [v["hi"] - v["roc_auc"] for v in vals]],
                    fmt="o", ms=4.5, color=col, ecolor=col, elinewidth=1.2, label=lab)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_yticks(range(len(rows))[::-1], [lab for _, lab in rows])
    ax.set_xlabel("Added ROC-AUC over history + AI log (paired, 95% interval)")
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, -0.28), ncol=2)
    grid(ax, "x")
    save(fig, "fig4_contest_records")


def fig_reliability():
    r = pd.concat([pd.read_csv(RES / "deploy_eval" / "reliability.csv"),
                   pd.read_csv(RES / "pck25_transfer" / "reliability.csv")]).drop_duplicates(["target", "bin"])
    panels = (("aoj_e_to_atcoder_e", "AOJ to AtCoder"), ("atcoder_e_to_aoj_e", "AtCoder to AOJ"),
              ("pooled_to_pck", "Both judges to contest"), ("pooled_to_pck25", "Both judges to\nearlier session"))
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.2), sharex=True, sharey=True)
    for ax, (target, title) in zip(axes, panels):
        d = r[r["target"] == target]
        ax.plot([0, 1], [0, 1], color=MUTED, linewidth=0.8, linestyle=":")
        ax.plot(d["mean_prediction"], d["accepted_share"], "-o", color=C1, ms=4, linewidth=1.6)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        grid(ax, "both")
    axes[0].set_ylabel("Observed accepted share")
    fig.supxlabel("Mean predicted probability (ten equal-count bins)", fontsize=8, y=0.02)
    save(fig, "fig5_reliability")


if __name__ == "__main__":
    fig_holdouts()
    fig_information()
    fig_transfer()
    fig_contest_records()
    fig_reliability()
    fig_history()
    print("figures written to", FIG)
