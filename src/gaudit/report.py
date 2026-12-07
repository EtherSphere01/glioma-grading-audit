"""Tables and figures. Figures: vector PDF with embedded TrueType fonts (fonttype 42) + 600-dpi PNG with the same stem.
Okabe-Ito palette; >= 7 pt text at the final print width (single column 3.5 in / double 7.16 in)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "font.family": "DejaVu Sans"})
OKABE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]


def save_fig(fig, stem: Path) -> list[Path]:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)
    return [stem.with_suffix(".pdf"), stem.with_suffix(".png")]


def save_table(df: pd.DataFrame, stem: Path, floatfmt: str = "%.3f") -> list[Path]:
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".tex").write_text(df.to_latex(index=False, float_format=lambda v: floatfmt % v, escape=True))
    return [stem.with_suffix(".csv"), stem.with_suffix(".tex")]


def fig_split_lottery(lottery: pd.DataFrame, stem: Path):
    """One row per pipeline (ids only): distribution of single-split accuracy over random stratified 80/20 splits (box + points),
    with that pipeline's reported accuracy as a diamond. Approximate re-implementations are marked with an asterisk."""
    pids = list(dict.fromkeys(lottery.pipeline))
    fig, ax = plt.subplots(figsize=(3.5, 0.55 * len(pids) + 0.9))
    for i, pid in enumerate(pids):
        g = lottery[lottery.pipeline == pid]
        ax.boxplot(g.acc, positions=[i], vert=False, widths=0.5, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor=OKABE[5], alpha=0.5), medianprops=dict(color=OKABE[0]))
        ax.plot(g.reported.iloc[0], i, marker="D", color=OKABE[3], ms=5, ls="none", label="reported" if i == 0 else None)
    ax.set_yticks(range(len(pids)))
    ax.set_yticklabels([p.split("_")[0] + ("*" if lottery[lottery.pipeline == p].approximate.iloc[0] else "") for p in pids])
    ax.set_xlabel("test accuracy over random stratified 80/20 splits"); ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower right")
    return save_fig(fig, stem)


def fig_forest(df: pd.DataFrame, est: str, lo: str, hi: str, label: str, stem: Path, xlabel: str, ref: float = 0.0):
    fig, ax = plt.subplots(figsize=(3.5, 0.25 * len(df) + 0.8))
    y = np.arange(len(df))
    ax.errorbar(df[est], y, xerr=[df[est] - df[lo], df[hi] - df[est]], fmt="o", color=OKABE[0], ms=3, capsize=2)
    ax.axvline(ref, color="grey", lw=0.8, ls=":")
    ax.set_yticks(y); ax.set_yticklabels(df[label]); ax.invert_yaxis(); ax.set_xlabel(xlabel)
    return save_fig(fig, stem)


def fig_heatmap(mat: pd.DataFrame, stem: Path, fmt="{:.3f}", cmap="viridis", title=""):
    fig, ax = plt.subplots(figsize=(3.5, 3.0))
    im = ax.imshow(mat.values, cmap=cmap)
    ax.set_xticks(range(mat.shape[1])); ax.set_xticklabels(mat.columns, rotation=45, ha="right")
    ax.set_yticks(range(mat.shape[0])); ax.set_yticklabels(mat.index)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if pd.notna(v):
                ax.text(j, i, fmt.format(v), ha="center", va="center", color="white" if v < np.nanmean(mat.values) else "black", fontsize=6.5)
    fig.colorbar(im, ax=ax, fraction=0.046); ax.set_title(title)
    return save_fig(fig, stem)


def fig_sign_stability(share_pos: dict, stem: Path):
    s = pd.Series(share_pos).sort_values()
    fig, ax = plt.subplots(figsize=(3.5, 0.18 * len(s) + 0.8))
    ax.barh(s.index, s.values, color=[OKABE[3] if 0.2 <= v <= 0.8 else OKABE[0] for v in s.values])
    ax.axvline(0.5, color="grey", lw=0.8, ls=":"); ax.set_xlim(0, 1)
    ax.set_xlabel("share of near-equal models where mutation raises P(GBM)")
    return save_fig(fig, stem)


def fig_reliability(curves: dict, stem: Path, title: str = ""):
    """curves: label -> (y, p). Equal-width 10-bin reliability diagram, one panel per label."""
    n = len(curves)
    fig, axes = plt.subplots(1, n, figsize=(min(7.16, 2.0 * n + 0.5), 2.2), squeeze=False)
    for ax, (lab, (y, p)) in zip(axes[0], curves.items()):
        y, p = np.asarray(y), np.clip(np.asarray(p, float), 0, 1)
        bins = np.minimum((p * 10).astype(int), 9)
        xs = [p[bins == b].mean() for b in range(10) if (bins == b).sum() >= 5]
        ys = [y[bins == b].mean() for b in range(10) if (bins == b).sum() >= 5]
        ax.plot([0, 1], [0, 1], color="grey", lw=0.8, ls=":"); ax.plot(xs, ys, "o-", color=OKABE[0], ms=3)
        ax.set_title(lab, fontsize=7); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xlabel("predicted P(GBM)")
    axes[0][0].set_ylabel("observed GBM rate")
    if title:
        fig.suptitle(title, fontsize=8)
    return save_fig(fig, stem)


def fig_dca(tables: dict, stem: Path):
    """tables: label -> DataFrame(threshold, net_benefit, treat_all)."""
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for i, (lab, t) in enumerate(tables.items()):
        ax.plot(t.threshold, t.net_benefit, color=OKABE[i % len(OKABE)], lw=1.2, label=lab)
    t0 = next(iter(tables.values()))
    ax.plot(t0.threshold, t0.treat_all, color="grey", lw=0.8, ls="--", label="treat all"); ax.axhline(0, color="black", lw=0.6, label="treat none")
    ax.set_xlabel("threshold probability"); ax.set_ylabel("net benefit"); ax.set_ylim(bottom=-0.05); ax.legend(frameon=False, fontsize=6)
    return save_fig(fig, stem)


def kaplan_meier(t, e):
    t, e = np.asarray(t, float), np.asarray(e, int)
    order = np.argsort(t); t, e = t[order], e[order]
    times, surv, s, n = [0.0], [1.0], 1.0, len(t)
    for ut in np.unique(t):
        d = int(e[t == ut].sum()); at_risk = int((t >= ut).sum())
        if d:
            s *= 1 - d / at_risk; times.append(ut); surv.append(s)
    return np.asarray(times), np.asarray(surv)


def fig_km(groups: dict, stem: Path):
    """groups: panel title -> {label: (t, e)}; one panel per cohort."""
    n = len(groups)
    fig, axes = plt.subplots(1, n, figsize=(min(7.16, 2.3 * n + 0.4), 2.3), squeeze=False)
    for ax, (title, g) in zip(axes[0], groups.items()):
        for i, (lab, (t, e)) in enumerate(g.items()):
            x, s = kaplan_meier(t, e)
            ax.step(x, s, where="post", color=OKABE[i % len(OKABE)], lw=1.1, label=f"{lab} (n={len(t)})")
        ax.set_title(title, fontsize=7); ax.set_xlabel("months"); ax.set_ylim(0, 1.02); ax.legend(frameon=False, fontsize=5.5)
    axes[0][0].set_ylabel("overall survival")
    return save_fig(fig, stem)


def fig_bars(df: pd.DataFrame, x: str, y: str, stem: Path, xlabel: str, ref: float | None = None):
    fig, ax = plt.subplots(figsize=(3.5, 0.2 * len(df) + 0.8))
    ax.barh(df[y], df[x], color=OKABE[0]); ax.invert_yaxis(); ax.set_xlabel(xlabel)
    if ref is not None:
        ax.axvline(ref, color="grey", lw=0.8, ls=":")
    return save_fig(fig, stem)


def fig_literature_protocol(df: pd.DataFrame, band: tuple[float, float, float], stem: Path):
    """Reported accuracy of published studies by evaluation protocol (one dot per study, study ids only - no paper singled out),
    against the single-split accuracy distribution of the reference pipeline (shaded 2.5-97.5 %, line = mean)."""
    order = ["cross-validation", "single split", "not stated"]
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    lo, mean, hi = band
    ax.axhspan(lo, hi, color="0.88", zorder=0, label="single-split range of one pipeline (2.5-97.5 %)")
    ax.axhline(mean, color="0.45", lw=0.8, ls="--", zorder=1, label="its mean")
    rs = np.random.RandomState(0)
    for i, p in enumerate(order):
        g = df[df.protocol == p]
        x = i + rs.uniform(-0.12, 0.12, len(g))
        ax.scatter(x, g.accuracy, s=14, color=OKABE[i % len(OKABE)], edgecolor="black", linewidth=0.3, zorder=3)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{p}\n({int((df.protocol == p).sum())} reports)" for p in order])
    ax.set_ylabel("reported accuracy"); ax.set_xlim(-0.5, len(order) - 0.5)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), fontsize=6, frameon=False, ncol=1, borderaxespad=0)
    return save_fig(fig, stem)
