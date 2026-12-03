"""Manuscript-ready tables (CSV + LaTeX + Markdown) and figures (PNG + PDF)."""
from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
from sklearn.calibration import calibration_curve

# Validated reference palette (categorical slots 1-3 pass all-pairs CVD checks)
FS_COLORS = {"FS1_base": "#2a78d6", "FS2_signal": "#eb6834", "FS3_combined": "#1baf7a",
             "FS0_demo": "#6250d6", "FS1_noTE": "#e87ba4", "FS3_noTE": "#008300"}
FS_LABEL = {"FS0_demo": "FS0 Demographics", "FS1_base": "FS1 Base", "FS2_signal": "FS2 Signal",
            "FS3_combined": "FS3 Combined", "FS1_noTE": "FS1 without TE", "FS3_noTE": "FS3 without TE"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#a9c8ef", "#2a78d6", "#0d3a73"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 2,
})


def save_table(df: pd.DataFrame, path: Path, caption: str = "", index=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path.with_suffix(".csv"), index=index)
    try:  # LaTeX export needs jinja2; never let a missing optional package stop the run
        tex = df.to_latex(index=index, escape=True, caption=caption or None, float_format="%.3f")
        with open(path.with_suffix(".tex"), "w", encoding="utf-8") as f:
            f.write(tex)
    except ImportError as e:
        logging.getLogger("adrsev").warning("Skipped %s.tex (%s). Run: python -m pip install jinja2", path.name, e)
    try:
        md = df.to_markdown(index=index, floatfmt=".3f")
        with open(path.with_suffix(".md"), "w", encoding="utf-8") as f:
            if caption:
                f.write(f"**{caption}**\n\n")
            f.write(md)
    except ImportError as e:
        logging.getLogger("adrsev").warning("Skipped %s.md (%s). Run: python -m pip install tabulate", path.name, e)


def _save(fig, path: Path, dpi):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def _valid(o):
    return o["yhat"] >= 0


def fig_binary_curves(res, targets, tasks_models: dict, fss, path, dpi, titles=None):
    tasks = [t for t in tasks_models if len(targets[t][1]) == 2]
    fig, axes = plt.subplots(len(tasks), 2, figsize=(8, 3.6 * len(tasks)), squeeze=False)
    for i, t in enumerate(tasks):
        y = targets[t][0]
        m = tasks_models[t]
        for fs in fss:
            o = res["oof"].get((t, fs, m))
            if not o:
                continue
            v = _valid(o)
            p = o["P"][v, 1].astype(float)
            fpr, tpr, _ = roc_curve(y[v], p)
            pr, rc, _ = precision_recall_curve(y[v], p)
            from sklearn.metrics import auc, average_precision_score
            axes[i, 0].plot(fpr, tpr, color=FS_COLORS[fs], label=f"{FS_LABEL[fs]} (AUC {auc(fpr, tpr):.3f})")
            axes[i, 1].plot(rc, pr, color=FS_COLORS[fs], label=f"{FS_LABEL[fs]} (AP {average_precision_score(y[v], p):.3f})")
        axes[i, 0].plot([0, 1], [0, 1], ls="--", lw=1, color=INK2)
        axes[i, 1].axhline(y.mean(), ls="--", lw=1, color=INK2)
        ttl = (titles or {}).get(t, t)
        axes[i, 0].set(xlabel="1 − Specificity", ylabel="Sensitivity", title=f"{ttl}: ROC ({m})")
        axes[i, 1].set(xlabel="Recall (sensitivity)", ylabel="Precision", title=f"{ttl}: precision–recall ({m})")
        for a in axes[i]:
            a.legend(loc="lower right" if a is axes[i, 0] else "upper right", fontsize=8)
            a.set_xlim(0, 1)
            a.set_ylim(0, 1.01)
    fig.tight_layout()
    _save(fig, path, dpi)


def fig_confusion(res, targets, task, model, fss, path, dpi):
    y, names = targets[task]
    fig, axes = plt.subplots(1, len(fss), figsize=(4.4 * len(fss), 4), squeeze=False)
    for a, fs in zip(axes[0], fss):
        o = res["oof"][(task, fs, model)]
        v = _valid(o)
        cm = confusion_matrix(y[v], o["yhat"][v], labels=range(len(names)), normalize="true")
        a.imshow(cm, cmap=SEQ, vmin=0, vmax=1)
        a.grid(False)
        for i in range(len(names)):
            for j in range(len(names)):
                a.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                       color="white" if cm[i, j] > 0.55 else INK)
        short = [n if len(n) < 14 else n[:12] + "…" for n in names]
        a.set_xticks(range(len(names)), short, rotation=30, ha="right")
        a.set_yticks(range(len(names)), short)
        a.set(xlabel="Predicted", ylabel="Observed", title=f"{FS_LABEL[fs]} ({model})")
    fig.tight_layout()
    _save(fig, path, dpi)


def fig_ablation_forest(abl: pd.DataFrame, comparison: str, metric: str, path, dpi, task_titles=None):
    d = abl[(abl.comparison == comparison) & (abl.metric == metric)].copy()
    if d.empty:
        return
    d["label"] = d.task.map(lambda t: (task_titles or {}).get(t, t)) + " · " + d.model
    d = d.sort_values(["task", "model"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(d) + 1.2))
    yy = np.arange(len(d))[::-1]
    ax.hlines(yy, d.ci_lo_corrected_t, d.ci_hi_corrected_t, color=FS_COLORS["FS3_combined"], lw=2)
    ax.plot(d.delta_mean, yy, "o", ms=6, color=FS_COLORS["FS3_combined"], mec="white", mew=1.5)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(yy, d.label)
    ax.set_xlabel(f"Δ {metric.replace('_', ' ')} ({comparison}), mean and 95% CI (corrected resampled t)")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, path, dpi)


def fig_signal_consensus(byc: pd.DataFrame, path, dpi):
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for out, col, off in (("Death", "#2a78d6", -0.08), ("Death or life-threatening", "#eb6834", 0.08)):
        d = byc[byc.outcome == out]
        ax.errorbar(d.n_methods + off, d.proportion, yerr=[d.proportion - d.ci_lo, d.ci_hi - d.proportion],
                    fmt="o-", color=col, ms=6, capsize=0, label=out, mec="white", mew=1.2)
    ax.set_xticks(sorted(byc.n_methods.unique()))
    ax.set(xlabel="Number of DPA methods flagging the pair (n ≥ 3 reports)",
           ylabel="Proportion of reports (95% CI)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, path, dpi)


def fig_importance(imp: pd.DataFrame, task, path, dpi, top=15):
    d = imp[imp.task == task].head(top).iloc[::-1]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(5.5, 0.3 * len(d) + 1))
    ax.barh(d.feature, d.importance_mean, xerr=d.importance_sd, color="#2a78d6", height=0.6,
            error_kw={"ecolor": INK2, "lw": 1})
    ax.set_xlabel(f"Permutation importance (drop in {d.scoring.iloc[0].replace('_', ' ')})")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    _save(fig, path, dpi)


def fig_calibration(res, targets, tasks_models, fss, path, dpi):
    tasks = [t for t in tasks_models if len(targets[t][1]) == 2]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4 * len(tasks), 3.6), squeeze=False)
    for a, t in zip(axes[0], tasks):
        y = targets[t][0]
        for fs in fss:
            o = res["oof"].get((t, fs, tasks_models[t]))
            if not o:
                continue
            v = _valid(o)
            fp, mp = calibration_curve(y[v], o["P"][v, 1], n_bins=10, strategy="quantile")
            a.plot(mp, fp, "o-", ms=4, color=FS_COLORS[fs], label=FS_LABEL[fs])
        a.plot([0, 1], [0, 1], ls="--", lw=1, color=INK2)
        a.set(xlabel="Predicted probability", ylabel="Observed proportion", title=f"{t} ({tasks_models[t]})")
        a.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, path, dpi)


def fig_fuzzy(fz, path, dpi):
    """(a) FOU: lower vs upper aggregate membership, coloured by crisp all-4 status;
    (b) crisp all-4 flip rate vs fuzzy flip rate by fuzzy category."""
    p = fz["pairs"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.9))
    for flag, col, lab in ((0, "#eb6834", "Crisp: < 4 methods"), (1, "#2a78d6", "Crisp: all 4 methods")):
        q = p[p.sig_all4 == flag]
        a.scatter(q.A_L, q.A_U, s=6, alpha=0.35, color=col, label=lab, linewidths=0)
    a.axvline(0.5, color=INK2, lw=1, ls="--")
    a.axhline(0.5, color=INK2, lw=1, ls="--")
    a.fill_between([0, 1.02], [0, 1.02], -0.02, color=GRID, alpha=0.6, lw=0, zorder=0)
    a.text(0.78, 0.22, "not possible\n(A_U < A_L)", ha="center", color=INK2, fontsize=7, style="italic")
    a.text(0.75, 0.86, "Robust\n(A_L ≥ 0.5)", ha="center", color=INK, fontsize=8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    a.text(0.25, 0.68, "Uncertain", ha="center", color=INK, fontsize=8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    a.text(0.24, 0.38, "No signal", ha="center", color=INK, fontsize=8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
    a.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel="Lower aggregate membership A_L",
          ylabel="Upper aggregate membership A_U", title="(a) IT2 fuzzy consensus per drug–ADR pair")
    a.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.02, 0.93), markerscale=2.5, framealpha=0.9, frameon=True)
    bc = fz["by_category"].dropna(subset=["pairs"])
    x = np.arange(len(bc))
    w = 0.38
    b.bar(x - w / 2 - 0.01, bc.crisp_flip_rate, w, color="#2a78d6", label="Crisp all-4 status")
    b.bar(x + w / 2 + 0.01, bc.fuzzy_flip_rate, w, color="#1baf7a", label="Fuzzy robust status")
    for i, r in enumerate(bc.itertuples()):
        b.text(i - w / 2 - 0.01, r.crisp_flip_rate, f"{r.crisp_flip_rate:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
        b.text(i + w / 2 + 0.01, r.fuzzy_flip_rate, f"{r.fuzzy_flip_rate:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    b.set_xticks(x, [f"{c}\n(n={int(n):,})" for c, n in zip(bc.fuzzy_category, bc.pairs)])
    b.set(ylabel="Mean bootstrap flip rate", title="(b) Status instability by fuzzy category")
    b.grid(axis="x", visible=False)
    b.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, path, dpi)
