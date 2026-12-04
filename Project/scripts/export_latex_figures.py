"""Write pgfplots versions of the deck's figures, with data inline.

Usage (from Project/):
    python3 scripts/export_latex_figures.py [--out docs/latex]

Creates <out>/figures/*.tex. Each file is one tikzpicture that main.tex
\\input's; no external data files are needed, so the folder compiles on
Overleaf as is. Plot data come straight from the run outputs:
    outputs/orcd-relu-hard           (MLP Figures 1 and 2, f = 0.90)
    outputs/orcd-gpt-small           (GPT Figures 1 and 2, f = 0.50)
    outputs/orcd-relu-fixedloss-v2, outputs/orcd-linear-separable-v2
                                     (cluster-ratio summary chart)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
CHECKPOINTS = ["early", "middle", "late"]
OPTIMIZERS = ["sgd", "adam", "muon"]
OPT_LABEL = {"sgd": "SGD", "adam": "Adam", "muon": "Muon"}
OPT_COLOR = {"sgd": "cSGD", "adam": "cAdam", "muon": "cMuon"}
CK_MARK = {"early": "*", "middle": "x", "late": "square*"}
PAIRS = ["adam-muon", "adam-sgd", "muon-adam", "muon-sgd", "sgd-adam", "sgd-muon"]


def fmt(x: float) -> str:
    return f"{x:.6g}"


def box_stats(values: np.ndarray) -> tuple[dict[str, float], np.ndarray]:
    """Tukey box (1.5 IQR whiskers), as seaborn draws it."""
    v = np.sort(np.asarray(values, dtype=float))
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    inside = v[(v >= q1 - 1.5 * iqr) & (v <= q3 + 1.5 * iqr)]
    stats = {
        "lower whisker": inside.min(),
        "lower quartile": q1,
        "median": med,
        "upper quartile": q3,
        "upper whisker": inside.max(),
    }
    outliers = v[(v < q1 - 1.5 * iqr) | (v > q3 + 1.5 * iqr)]
    return stats, outliers


def boxplot(position: float, values: np.ndarray, color: str, extend: float) -> str:
    stats, outliers = box_stats(values)
    prepared = ", ".join(f"{k}={fmt(v)}" for k, v in stats.items())
    head = (
        f"\\addplot+[boxplot prepared={{draw position={fmt(position)}, "
        f"box extend={extend}, {prepared}}}, draw={color}, fill={color}!45, "
        f"solid, mark=o, mark size=1.1pt, mark options={{draw=black!60, fill=none}}] "
    )
    if len(outliers) == 0:
        return head + "coordinates {};\n"
    # Outliers as a one-column table (header row "y"), the pgfplots manual's form.
    rows = "".join(f"{fmt(o)}\\\\ " for o in outliers)
    return head + f"table[row sep=\\\\, y index=0] {{y\\\\ {rows}}};\n"


def figure1(run: str, name: str, title: str, f_label: str) -> str:
    out = OUTPUTS / run
    endpoints = pd.read_csv(out / "endpoints.csv")
    pairs = pd.read_csv(out / "endpoint_pairwise_distances.csv")
    offsets = {"sgd": -0.27, "adam": 0.0, "muon": 0.27}
    lines = [
        f"% {title}. Generated from outputs/{run} by scripts/export_latex_figures.py.\n",
        "\\begin{tikzpicture}\n",
        "\\begin{groupplot}[group style={group size=3 by 1, horizontal sep=1.55cm},\n",
        "  width=0.36\\textwidth, height=0.31\\textwidth, grid=major, grid style={black!12},\n",
        "  tick label style={font=\\scriptsize}, label style={font=\\small}, title style={font=\\small}]\n",
    ]
    # Panel 1: matched training loss.
    lines.append(
        "\\nextgroupplot[title={Matched training loss}, ylabel={training loss}, "
        "xtick={0,1,2}, xticklabels={0.20,0.12,0.05}, xlabel={checkpoint}, "
        "xmin=-0.6, xmax=2.6, legend style={font=\\scriptsize, at={(0.98,0.98)}, anchor=north east}]\n"
    )
    lines[-1] = lines[-1].replace("{0.20,0.12,0.05}", "{" + ",".join(
        f"{endpoints.loc[endpoints.checkpoint == c, 'target_loss'].iloc[0]:.2f}" for c in CHECKPOINTS
    ) + "}")
    for opt in OPTIMIZERS:
        lines.append(f"\\addlegendimage{{area legend, draw={OPT_COLOR[opt]}, fill={OPT_COLOR[opt]}!45}}\n")
        lines.append(f"\\addlegendentry{{{OPT_LABEL[opt]}}}\n")
    for i, ck in enumerate(CHECKPOINTS):
        for opt in OPTIMIZERS:
            vals = endpoints.loc[(endpoints.checkpoint == ck) & (endpoints.optimizer == opt), "train_loss"]
            lines.append(boxplot(i + offsets[opt], vals.to_numpy(), OPT_COLOR[opt], 0.22))
    # Panel 2: shifted output distance, same vs different optimizer.
    lines.append(
        "\\nextgroupplot[title={Shifted function distance}, ylabel={shifted output distance}, "
        "xtick={0,1,2}, xticklabels={early,middle,late}, xlabel={checkpoint}, xmin=-0.6, xmax=2.6, "
        "legend style={font=\\scriptsize, at={(0.02,0.98)}, anchor=north west}]\n"
    )
    lines.append("\\addlegendimage{area legend, draw=cDiff, fill=cDiff!45}\\addlegendentry{different optimizer}\n")
    lines.append("\\addlegendimage{area legend, draw=cSame, fill=cSame!45}\\addlegendentry{same optimizer}\n")
    for i, ck in enumerate(CHECKPOINTS):
        for same, off, col in [(False, -0.18, "cDiff"), (True, 0.18, "cSame")]:
            vals = pairs.loc[(pairs.checkpoint == ck) & (pairs.same_optimizer == same), "shifted_output_distance"]
            lines.append(boxplot(i + off, vals.to_numpy(), col, 0.32))
    # Panel 3: shifted accuracy vs input sensitivity.
    lines.append(
        "\\nextgroupplot[title={Complexity and shift}, xlabel={input sensitivity}, "
        "ylabel={shifted accuracy}, scaled x ticks=true, "
        "legend style={font=\\scriptsize, at={(0.98,0.98)}, anchor=north east}, legend cell align=left]\n"
    )
    for opt in OPTIMIZERS:
        lines.append(f"\\addlegendimage{{only marks, mark=*, {OPT_COLOR[opt]}}}\\addlegendentry{{{OPT_LABEL[opt]}}}\n")
    for ck in CHECKPOINTS:
        lines.append(f"\\addlegendimage{{only marks, mark={CK_MARK[ck]}, black}}\\addlegendentry{{{ck}}}\n")
    for opt in OPTIMIZERS:
        for ck in CHECKPOINTS:
            sub = endpoints[(endpoints.optimizer == opt) & (endpoints.checkpoint == ck)]
            coords = " ".join(f"({fmt(x)},{fmt(y)})" for x, y in zip(sub.input_sensitivity, sub.shifted_accuracy))
            lines.append(
                f"\\addplot[only marks, mark={CK_MARK[ck]}, mark size=1.4pt, {OPT_COLOR[opt]}, "
                f"fill opacity=0.85, forget plot] coordinates {{{coords}}};\n"
            )
    lines.append("\\end{groupplot}\n\\end{tikzpicture}\n")
    return "".join(lines)


def figure2(run: str, fraction: float, title: str) -> str:
    branch = pd.read_csv(OUTPUTS / run / "followup_branch_scores.csv")
    branch = branch[branch.eligible & np.isclose(branch.loss_fraction, fraction)].copy()
    branch["pair"] = branch.source_optimizer + "-" + branch.target_optimizer
    labels = ",".join(f"{{{OPT_LABEL[p.split('-')[0]]}$\\to${OPT_LABEL[p.split('-')[1]]}}}" for p in PAIRS)
    lines = [
        f"% {title}. Generated from outputs/{run} (loss fraction {fraction}) by scripts/export_latex_figures.py.\n",
        "\\begin{tikzpicture}\n",
        "\\begin{groupplot}[group style={group size=3 by 1, horizontal sep=1.1cm},\n",
        "  width=0.37\\textwidth, height=0.31\\textwidth, ymajorgrids, grid style={black!12},\n",
        f"  xtick={{0,...,5}}, xticklabels={{{labels}}}, xticklabel style={{rotate=45, anchor=north east, font=\\scriptsize}},\n",
        "  xmin=-0.6, xmax=5.6, tick label style={font=\\scriptsize}, title style={font=\\small}, label style={font=\\small}]\n",
    ]
    width = 0.38
    for k, ck in enumerate(CHECKPOINTS):
        opts = f"title={{{ck}: attraction at {fraction:g}$\\times$ checkpoint loss}}"
        if k == 0:
            opts += (", ylabel={control distance $-$ switched distance}, "
                     "legend style={font=\\scriptsize, at={(0.02,0.98)}, anchor=north west}")
        lines.append(f"\\nextgroupplot[{opts}]\n")
        if k == 0:
            lines.append("\\addlegendimage{area legend, draw=cTarget, fill=cTarget!70}\\addlegendentry{toward target bank}\n")
            lines.append("\\addlegendimage{area legend, draw=cThird, fill=cThird!70}\\addlegendentry{toward third bank}\n")
        sub = branch[branch.checkpoint == ck]
        for offset, col, color in [(-width / 2, "attraction_target", "cTarget"), (width / 2, "attraction_third", "cThird")]:
            bars = " ".join(
                f"({fmt(i + offset)},{fmt(sub.loc[sub.pair == p, col].mean())})" for i, p in enumerate(PAIRS)
            )
            lines.append(
                f"\\addplot[ybar, bar width={width * 0.95:.3f}, bar shift=0pt, draw={color}, "
                f"fill={color}!70, forget plot] coordinates {{{bars}}};\n"
            )
        for offset, col in [(-width / 2, "attraction_target"), (width / 2, "attraction_third")]:
            dots = " ".join(
                f"({fmt(i + offset)},{fmt(v)})" for i, p in enumerate(PAIRS) for v in sub.loc[sub.pair == p, col]
            )
            lines.append(f"\\addplot[only marks, mark=*, mark size=0.7pt, black, forget plot] coordinates {{{dots}}};\n")
        lines.append("\\draw[black, thin] (axis cs:-0.6,0) -- (axis cs:5.6,0);\n")
    lines.append("\\end{groupplot}\n\\end{tikzpicture}\n")
    return "".join(lines)


def shifted_accuracy_paths() -> str:
    """Mean shifted accuracy with 95% t intervals, MLP hard vs GPT."""
    from scipy import stats

    lines = [
        "% Shifted accuracy by checkpoint, hard MLP vs small GPT (mean, 95% t CI over 20 seeds).\n",
        "\\begin{tikzpicture}\n",
        "\\begin{groupplot}[group style={group size=2 by 1, horizontal sep=1.6cm},\n",
        "  width=0.47\\textwidth, height=0.34\\textwidth, grid=major, grid style={black!12},\n",
        "  xtick={0,1,2}, xmin=-0.3, xmax=2.3, xlabel={checkpoint (training loss)},\n",
        "  tick label style={font=\\scriptsize}, label style={font=\\small}, title style={font=\\small},\n",
        "  legend style={font=\\scriptsize, at={(0.02,0.98)}, anchor=north west}, legend cell align=left]\n",
    ]
    for run, title in [("orcd-relu-hard", "Two-layer ReLU, hard task"), ("orcd-gpt-small", "Small GPT, sequence task")]:
        e = pd.read_csv(OUTPUTS / run / "endpoints.csv")
        ticks = ",".join(f"{e.loc[e.checkpoint == c, 'target_loss'].iloc[0]:.2f}" for c in CHECKPOINTS)
        lines.append(f"\\nextgroupplot[title={{{title}}}, ylabel={{shifted accuracy}}, xticklabels={{{ticks}}}]\n")
        for opt in OPTIMIZERS:
            pts = []
            for i, ck in enumerate(CHECKPOINTS):
                v = e.loc[(e.optimizer == opt) & (e.checkpoint == ck), "shifted_accuracy"].to_numpy()
                half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
                pts.append(f"({i},{fmt(v.mean())}) +- (0,{fmt(half)})")
            lines.append(
                f"\\addplot+[{OPT_COLOR[opt]}, thick, mark=*, mark options={{fill={OPT_COLOR[opt]}}}, "
                f"error bars/.cd, y dir=both, y explicit] coordinates {{{' '.join(pts)}}};\n"
                f"\\addlegendentry{{{OPT_LABEL[opt]}}}\n"
            )
    lines.append("\\end{groupplot}\n\\end{tikzpicture}\n")
    return "".join(lines)


def cluster_ratios() -> str:
    """Between/within ratio of shifted output distance, all four runs."""
    runs = [
        ("orcd-relu-hard", "Hard ReLU", "cSGD", "*"),
        ("orcd-relu-fixedloss-v2", "Simple ReLU", "cAdam", "triangle*"),
        ("orcd-linear-separable-v2", "Linear separable", "black!60", "diamond*"),
        ("orcd-gpt-small", "Small GPT", "cMuon", "square*"),
    ]
    lines = [
        "% Between/within ratio of shifted output distance (different-seed pairs).\n",
        "\\begin{tikzpicture}\n",
        "\\begin{axis}[width=0.62\\textwidth, height=0.4\\textwidth, grid=major, grid style={black!12},\n",
        "  xtick={0,1,2}, xticklabels={early,middle,late}, xmin=-0.3, xmax=2.3, xlabel={checkpoint},\n",
        "  ylabel={between / within ratio}, tick label style={font=\\scriptsize}, label style={font=\\small},\n",
        "  legend style={font=\\scriptsize, at={(1.03,1)}, anchor=north west}, legend cell align=left]\n",
        "\\draw[black!50, dashed] (axis cs:-0.3,1) -- (axis cs:2.3,1);\n",
    ]
    for run, label, color, mark in runs:
        c = pd.read_csv(OUTPUTS / run / "followup_cluster_tests.csv")
        c = c[c.distance == "shifted_output_distance"].set_index("checkpoint")
        coords = " ".join(f"({i},{fmt(c.loc[ck, 'ratio'])})" for i, ck in enumerate(CHECKPOINTS))
        lines.append(f"\\addplot+[{color}, thick, mark={mark}, mark options={{fill={color}}}] coordinates {{{coords}}};\n")
        lines.append(f"\\addlegendentry{{{label}}}\n")
    lines.append("\\end{axis}\n\\end{tikzpicture}\n")
    return "".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "latex")
    args = parser.parse_args()
    figures = args.out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    files = {
        "mlp_fig1_endpoints.tex": figure1("orcd-relu-hard", "mlp1", "Hard ReLU Figure 1", ""),
        "mlp_fig2_swaps.tex": figure2("orcd-relu-hard", 0.9, "Hard ReLU Figure 2"),
        "gpt_fig1_endpoints.tex": figure1("orcd-gpt-small", "gpt1", "Small GPT Figure 1", ""),
        "gpt_fig2_swaps.tex": figure2("orcd-gpt-small", 0.5, "Small GPT Figure 2"),
        "shifted_accuracy_paths.tex": shifted_accuracy_paths(),
        "cluster_ratios.tex": cluster_ratios(),
    }
    for name, text in files.items():
        (figures / name).write_text(text, encoding="utf-8")
        print(f"wrote {figures / name} ({len(text) // 1024} KB)")


if __name__ == "__main__":
    main()
