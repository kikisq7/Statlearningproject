"""Figures in the style of the original project figures, for the final runs.

For each final run writes three figures (PNG at 200 dpi and PDF) to
docs/latex/figures_new/:

  <key>_endpoints        loss | test distance | shifted distance | complexity vs shift
  <key>_onset_robustness attraction by checkpoint per pair | branch shifted acc. vs spurious sens.
  <key>_swap_depth       attraction vs continuation steps | loss during continuations

The final runs record each swap branch at its stopping points only (two loss
fractions per run), so the "swap_depth" lines have three points each: the
checkpoint (step 0, attraction 0 by definition) and the two stopping points,
placed at the median number of steps taken to reach them.

Usage (from the Project directory):  python scripts/make_paper_figures.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DEST = ROOT / "docs" / "latex" / "figures_new"

RUNS = [
    ("orcd-relu-hard", "hard_relu", "Hard ReLU", 0.9),
    ("orcd-relu-fixedloss-v2", "simple_relu", "Simple ReLU", 0.9),
    ("orcd-linear-separable-v2", "linear", "Separable linear", 0.9),
    ("orcd-gpt-small", "gpt", "Small GPT", 0.5),
]
OPTS = ["sgd", "adam", "muon"]
PAIRS = [f"{a}→{b}" for a in OPTS for b in OPTS if a != b]
CKPTS = ["early", "middle", "late"]
OPT_COLORS = dict(zip(OPTS, sns.color_palette("deep", 3)))
PAIR_COLORS = dict(zip(PAIRS, sns.color_palette("deep", 6)))
MARKERS = {"early": "o", "middle": "X", "late": "s"}
DASHES = {"early": "", "middle": (5, 2), "late": (1, 1.5)}


def ckpt_names(endpoints: pd.DataFrame) -> dict[str, str]:
    t = endpoints.groupby("checkpoint")["target_loss"].first()
    return {k: f"{k} ({t[k]:g})" for k in CKPTS if k in t}


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(DEST / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def log_if_wide(ax: plt.Axes, values: pd.Series, axis: str = "x") -> None:
    v = values[values > 0]
    if len(v) and v.max() / v.min() > 30:
        (ax.set_xscale if axis == "x" else ax.set_yscale)("log")


def mean_ci(x: pd.Series) -> tuple[float, float]:
    x = x.dropna()
    if len(x) < 2:
        return float(x.mean()), 0.0
    return float(x.mean()), float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


# ------------------------------------------------------------------ figure 1

def fig_endpoints(run: str, key: str, title: str) -> None:
    ends = pd.read_csv(OUT / run / "endpoints.csv")
    names = ckpt_names(ends)
    pw = pd.read_csv(OUT / run / "endpoint_pairwise_distances.csv")
    pw = pw[pw.seed_a != pw.seed_b].copy()          # different-seed pairs only
    pw["pair type"] = np.where(pw.same_optimizer, "same optimizer", "different optimizer")

    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    sns.boxplot(data=ends, x="checkpoint", y="train_loss", hue="optimizer", order=CKPTS,
                hue_order=OPTS, palette=OPT_COLORS, ax=axes[0], fliersize=3)
    axes[0].set_title("Matched empirical loss")
    for ax, col, ttl in [(axes[1], "output_distance", "Function-space distance (test)"),
                         (axes[2], "shifted_output_distance", "Function-space distance (shifted)")]:
        sns.boxplot(data=pw, x="checkpoint", y=col, hue="pair type", order=CKPTS,
                    hue_order=["different optimizer", "same optimizer"], ax=ax, fliersize=2)
        ax.set_title(ttl)
        ax.legend(title=None, fontsize=9)
    sns.scatterplot(data=ends, x="input_sensitivity", y="shifted_accuracy", hue="optimizer",
                    style="checkpoint", hue_order=OPTS, style_order=CKPTS, markers=MARKERS,
                    palette=OPT_COLORS, ax=axes[3], s=40, alpha=0.85)
    log_if_wide(axes[3], ends.input_sensitivity)
    axes[3].set_title("Complexity and shift")
    axes[3].legend(fontsize=8, loc="best")
    for ax in axes[:3]:
        ax.set_xticks(range(3), [names[c] for c in CKPTS])
        ax.set_xlabel("checkpoint (target loss)")
    fig.suptitle(f"{title}: models at matched training loss (20 seeds per optimizer)", y=1.02)
    save(fig, f"{key}_endpoints")


# ------------------------------------------------------------------ figure 2

def branch_scores(run: str) -> pd.DataFrame:
    b = pd.read_csv(OUT / run / "followup_branch_scores.csv")
    if "eligible" in b:
        b = b[b.eligible.astype(str) == "True"]
    b["pair"] = b.source_optimizer + "→" + b.target_optimizer
    return b


def fig_onset(run: str, key: str, title: str, fraction: float) -> None:
    names = ckpt_names(pd.read_csv(OUT / run / "endpoints.csv"))
    b = branch_scores(run)
    b = b[np.isclose(b.loss_fraction, fraction)]

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
    ax = axes[0]
    offsets = np.linspace(-0.25, 0.25, len(PAIRS))
    for off, pair in zip(offsets, PAIRS):
        g = b[b.pair == pair]
        pts = [mean_ci(g[g.checkpoint == c].attraction_target) for c in CKPTS]
        xs = np.arange(3) + off
        ax.errorbar(xs, [m for m, _ in pts], yerr=[h for _, h in pts], marker="o", ms=7, lw=2,
                    capsize=3, color=PAIR_COLORS[pair], label=pair)
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(range(3), [names[c] for c in CKPTS])
    ax.set_xlabel("swap checkpoint (target loss)")
    ax.set_ylabel("attraction to target bank (95% t CI)")
    ax.set_title(f"Onset across loss checkpoints (stop at {fraction:g}× loss)")
    ax.legend(title="pair", fontsize=9, ncol=2)

    ax = axes[1]
    sns.scatterplot(data=b, x="switched_spurious_sensitivity", y="switched_shifted_accuracy",
                    hue="pair", style="checkpoint", hue_order=PAIRS, style_order=CKPTS,
                    markers=MARKERS, palette=PAIR_COLORS, ax=ax, s=28, alpha=0.8)
    log_if_wide(ax, b.switched_spurious_sensitivity)
    ax.set_xlabel("spurious sensitivity after swap")
    ax.set_ylabel("shifted accuracy after swap")
    ax.set_title("Spurious sensitivity and robustness (swapped branches)")
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.suptitle(f"{title}: swap interventions", y=1.02)
    save(fig, f"{key}_onset_robustness")


# ------------------------------------------------------------------ figure 3

def fig_depth(run: str, key: str, title: str) -> None:
    names = ckpt_names(pd.read_csv(OUT / run / "endpoints.csv"))
    b = branch_scores(run)
    fractions = sorted(b.loss_fraction.unique(), reverse=True)   # e.g. 0.75 then 0.5

    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for pair in PAIRS:
        for ck in CKPTS:
            g = b[(b.pair == pair) & (b.checkpoint == ck)]
            if g.empty:
                continue
            start_loss = g.start_train_loss.median()
            xs, ys, lo, hi, loss = [0.0], [0.0], [0.0], [0.0], [start_loss]
            for f in fractions:
                h = g[np.isclose(g.loss_fraction, f)]
                m, ci = mean_ci(h.attraction_target)
                xs.append(h.step.median()); ys.append(m); lo.append(m - ci); hi.append(m + ci)
                loss.append(h.train_loss.median())
            kw = dict(color=PAIR_COLORS[pair], dashes=DASHES[ck] or (None, None), lw=1.8, marker=MARKERS[ck], ms=5)
            if not DASHES[ck]:
                kw.pop("dashes")
            axes[0].plot(xs, ys, **kw)
            axes[0].fill_between(xs, lo, hi, color=PAIR_COLORS[pair], alpha=0.07, lw=0)
            axes[1].plot(xs, loss, **kw)
    axes[0].axhline(0, color="black", lw=1)
    axes[0].set_xlabel("continuation step (median at each stopping point)")
    axes[0].set_ylabel("attraction to target bank")
    axes[0].set_title("Target-bank attraction vs. control")
    axes[1].set_xlabel("continuation step (median at each stopping point)")
    axes[1].set_ylabel("train loss")
    axes[1].set_title(f"Loss during continuations (stops at {', '.join(f'{f:g}' for f in fractions)}× checkpoint loss)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=PAIR_COLORS[p], lw=2, label=p) for p in PAIRS]
    handles += [Line2D([], [], color="black", lw=1.5, marker=MARKERS[c], ms=5,
                       dashes=DASHES[c] or (None, None), label=names[c]) for c in CKPTS]
    axes[1].legend(handles=handles, fontsize=8, ncol=2, title="pair / checkpoint", title_fontsize=9)
    fig.suptitle(f"{title}: how far swapped branches move as they keep training", y=1.02)
    save(fig, f"{key}_swap_depth")


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    for run, key, title, fraction in RUNS:
        fig_endpoints(run, key, title)
        fig_onset(run, key, title, fraction)
        fig_depth(run, key, title)
        print("done", key)


if __name__ == "__main__":
    main()
