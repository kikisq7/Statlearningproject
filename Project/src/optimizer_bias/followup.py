"""Statistical analysis of matched-loss banks and optimizer swaps.

Swap scoring
------------
* fixed_loss (primary design): every branch from a checkpoint, including the
  same-optimizer control, is trained with fresh optimizer state until its train
  loss first reaches `fraction * checkpoint loss`. Branches and banks are
  compared at that common loss, so each branch performs the same relative
  descent regardless of optimizer speed or checkpoint.
* fixed_steps (original design, kept for old runs): last step within 5 % of the
  control's loss along a 300-step trajectory. Different pairs then perform very
  different amounts of descent after the swap; see docs/EVALUATION.md.

Statistics
----------
* Attraction to bank k: d(control, bank k) - d(switched, bank k).
* Specificity: attraction to target bank - attraction to third optimizer's bank.
* Swap tests: one-sided t-test over source seeds, Holm across the 18 pairs
  (per loss fraction). Two-sided t intervals.
* Endpoint differences: paired t-tests across seeds (seed k shares
  initialization and batch order across optimizers), Holm-corrected.
* Clusters: between-optimizer (different seeds only) minus within-optimizer
  distance; optimizer labels permuted within seed blocks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .config import Config

CHECKPOINT_ORDER = ["early", "middle", "late"]


def _varies(values: pd.Series, relative: float = 1e-6) -> bool:
    """False for metrics that are constant up to floating-point noise
    (e.g. effective rank 1 and nonlinearity 0 for a linear network)."""

    values = values.dropna()
    if len(values) < 2:
        return False
    scale = max(1.0, float(values.abs().mean()))
    return float(values.max() - values.min()) > relative * scale
SENSITIVITY_COLUMNS = [
    "shifted_accuracy",
    "input_sensitivity",
    "spurious_sensitivity",
    "robust_sensitivity",
]
OPTIONAL_COLUMNS = [
    "test_accuracy",
    "nuisance_sensitivity",
    "jacobian_effective_rank",
    "gradient_nonlinearity",
]
# Per-model metrics examined for redundancy and optimizer dependence.
ENDPOINT_METRICS = [
    "shifted_accuracy",
    "test_accuracy",
    "spurious_sensitivity",
    "robust_sensitivity",
    "nuisance_sensitivity",
    "input_sensitivity",
    "jacobian_effective_rank",
    "gradient_nonlinearity",
    "hessian_top_eigenvalue",
    "hessian_top_eigenvalue_balanced",
]


def _holm(p_values: np.ndarray) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p, np.nan)
    finite = np.isfinite(p)
    order = np.argsort(np.where(finite, p, np.inf))
    m = int(finite.sum())
    running = 0.0
    for rank, index in enumerate(order[:m]):
        running = max(running, min(1.0, (m - rank) * p[index]))
        adjusted[index] = running
    return adjusted


def _t_summary(values: np.ndarray, confidence: float) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = values.size
    mean = float(values.mean()) if n else float("nan")
    if n < 2:
        return {"mean": mean, "t_low": np.nan, "t_high": np.nan, "p_one_sided": np.nan}
    se = float(values.std(ddof=1) / np.sqrt(n))
    half = float(stats.t.ppf(0.5 + confidence / 2, n - 1) * se)
    if se == 0:
        p = 0.0 if mean > 0 else 1.0
    else:
        p = float(stats.t.sf(mean / se, n - 1))
    return {"mean": mean, "t_low": mean - half, "t_high": mean + half, "p_one_sided": p}


def _branch_row(
    source: str,
    target: str,
    optimizers: list[str],
    switched: pd.Series,
    control: pd.Series,
    bank_suffix: str,
) -> dict[str, Any]:
    third = [k for k in optimizers if k not in (source, target)][0]
    out: dict[str, Any] = {
        "source_optimizer": source,
        "target_optimizer": target,
        "third_optimizer": third,
        "step": switched["step"],
        "control_step": control["step"],
        "train_loss": switched["train_loss"],
        "control_train_loss": control["train_loss"],
    }
    for bank in optimizers:
        col = f"distance_to_{bank}_bank{bank_suffix}"
        out[f"attraction_to_{bank}"] = control[col] - switched[col]
    out["attraction_target"] = out[f"attraction_to_{target}"]
    out["attraction_third"] = out[f"attraction_to_{third}"]
    out["attraction_source"] = out[f"attraction_to_{source}"]
    out["specificity"] = out["attraction_target"] - out["attraction_third"]
    for col in SENSITIVITY_COLUMNS + [c for c in OPTIONAL_COLUMNS if c in switched]:
        out[f"delta_{col}"] = switched[col] - control[col]
        out[f"switched_{col}"] = switched[col]
    disagreement_cols = [f"disagreement_to_{bank}_bank{bank_suffix}" for bank in optimizers]
    if all(c in switched for c in disagreement_cols):
        for bank in optimizers:
            col = f"disagreement_to_{bank}_bank{bank_suffix}"
            out[f"disagreement_attraction_to_{bank}"] = control[col] - switched[col]
        out["disagreement_attraction_target"] = out[f"disagreement_attraction_to_{target}"]
        out["disagreement_specificity"] = (
            out[f"disagreement_attraction_to_{target}"] - out[f"disagreement_attraction_to_{third}"]
        )
    for col in (
        "distance_to_control",
        "distance_to_control_shifted",
        "disagreement_with_control",
        "disagreement_with_control_shifted",
    ):
        if col in switched:
            out[col] = switched[col]
    for col in ("drift_from_checkpoint", "drift_from_checkpoint_shifted"):
        if col in switched:
            out[f"switched_{col}"] = switched[col]
            out[f"control_{col}"] = control[col]
    return out


def fixed_loss_branches(
    swaps: pd.DataFrame,
    config: Config,
    bank_suffix: str = "_shifted",
) -> pd.DataFrame:
    """One row per switched branch, compared with its control at the same loss."""

    optimizers = list(config.training.optimizers)
    rows: list[dict[str, Any]] = []
    keys = ["source_optimizer", "source_seed", "checkpoint", "loss_fraction"]
    for (source, seed, checkpoint, fraction), group in swaps.groupby(keys, sort=False):
        control = group[group["continuation_optimizer"] == source]
        if control.empty or not bool(control.iloc[0]["reached"]):
            continue
        control = control.iloc[0]
        for _, switched in group.iterrows():
            target = switched["continuation_optimizer"]
            if target == source or not bool(switched["reached"]):
                continue
            row = _branch_row(source, target, optimizers, switched, control, bank_suffix)
            row.update(
                {
                    "source_seed": seed,
                    "checkpoint": checkpoint,
                    "loss_fraction": fraction,
                    "start_train_loss": switched["start_train_loss"],
                    "target_train_loss": switched["target_train_loss"],
                }
            )
            rows.append(row)
    branch = pd.DataFrame(rows)
    if branch.empty:
        return branch
    distance_cols = [f"attraction_to_{k}" for k in optimizers]
    branch["eligible"] = np.isfinite(branch[distance_cols]).all(axis=1)
    branch["relative_loss_gap"] = (
        (branch["train_loss"] - branch["control_train_loss"]).abs()
        / branch["control_train_loss"]
    )
    return branch


def fixed_step_branches(
    swaps: pd.DataFrame,
    config: Config,
    bank_suffix: str = "_shifted",
) -> pd.DataFrame:
    """Original scoring: last step within tolerance of the control's loss."""

    optimizers = list(config.training.optimizers)
    tolerance = config.training.matched_loss_relative_tolerance
    rows: list[dict[str, Any]] = []
    for (source, seed, checkpoint), group in swaps.groupby(
        ["source_optimizer", "source_seed", "checkpoint"], sort=False
    ):
        control = group[group["continuation_optimizer"] == source]
        if control.empty:
            continue
        control_losses = control["train_loss"].to_numpy()
        for target in optimizers:
            if target == source:
                continue
            best = None
            col = f"distance_to_{target}_bank{bank_suffix}"
            for _, row in group[group["continuation_optimizer"] == target].sort_values("step").iterrows():
                c = control.iloc[int(np.abs(control_losses - row["train_loss"]).argmin())]
                if (
                    row["step"] > 0
                    and abs(row["train_loss"] - c["train_loss"]) <= tolerance * abs(c["train_loss"])
                    and np.isfinite(row[col])
                    and np.isfinite(c[col])
                ):
                    best = (row, c)
            if best is None:
                continue
            out = _branch_row(source, target, optimizers, best[0], best[1], bank_suffix)
            out.update({"source_seed": seed, "checkpoint": checkpoint, "loss_fraction": np.nan})
            rows.append(out)
    branch = pd.DataFrame(rows)
    if not branch.empty:
        branch["eligible"] = True
    return branch


def within_spread(pairs: pd.DataFrame, column: str) -> pd.DataFrame:
    within = pairs[pairs["same_optimizer"]]
    return (
        within.groupby(["optimizer_a", "checkpoint"])[column]
        .mean()
        .rename("within_distance")
        .reset_index()
        .rename(columns={"optimizer_a": "target_optimizer"})
    )


def summarize_swaps(branch: pd.DataFrame, spread: pd.DataFrame, confidence: float) -> pd.DataFrame:
    if branch.empty:
        return pd.DataFrame()
    branch = branch[branch["eligible"]].copy()
    branch["loss_fraction"] = branch["loss_fraction"].fillna(-1.0)
    rows = []
    for (fraction, source, target, checkpoint), group in branch.groupby(
        ["loss_fraction", "source_optimizer", "target_optimizer", "checkpoint"], sort=False
    ):
        a = _t_summary(group["attraction_target"].to_numpy(), confidence)
        s = _t_summary(group["specificity"].to_numpy(), confidence)
        d = _t_summary(group["delta_shifted_accuracy"].to_numpy(), confidence)
        rows.append(
            {
                "loss_fraction": fraction,
                "source_optimizer": source,
                "target_optimizer": target,
                "checkpoint": checkpoint,
                "n_seeds": len(group),
                "median_step": float(group["step"].median()),
                "median_control_step": float(group["control_step"].median()),
                "attraction_mean": a["mean"],
                "attraction_t_low": a["t_low"],
                "attraction_t_high": a["t_high"],
                "attraction_p": a["p_one_sided"],
                "seeds_positive": int((group["attraction_target"] > 0).sum()),
                "attraction_third_mean": float(group["attraction_third"].mean()),
                "attraction_source_mean": float(group["attraction_source"].mean()),
                "specificity_mean": s["mean"],
                "specificity_t_low": s["t_low"],
                "specificity_t_high": s["t_high"],
                "specificity_p": s["p_one_sided"],
                "delta_shifted_accuracy_mean": d["mean"],
                "delta_shifted_accuracy_t_low": d["t_low"],
                "delta_shifted_accuracy_t_high": d["t_high"],
                "delta_spurious_sensitivity_mean": float(group["delta_spurious_sensitivity"].mean()),
            }
        )
        if "disagreement_attraction_target" in group:
            da = _t_summary(group["disagreement_attraction_target"].to_numpy(), confidence)
            ds = _t_summary(group["disagreement_specificity"].to_numpy(), confidence)
            rows[-1].update(
                {
                    "disagreement_attraction_mean": da["mean"],
                    "disagreement_attraction_p": da["p_one_sided"],
                    "disagreement_specificity_mean": ds["mean"],
                    "disagreement_specificity_p": ds["p_one_sided"],
                }
            )
        if "disagreement_with_control" in group:
            rows[-1]["disagreement_with_control_mean"] = float(group["disagreement_with_control"].mean())
            rows[-1]["disagreement_with_control_shifted_mean"] = float(
                group["disagreement_with_control_shifted"].mean()
            )
    summary = pd.DataFrame(rows).merge(spread, on=["target_optimizer", "checkpoint"], how="left")
    summary["attraction_relative_to_within"] = summary["attraction_mean"] / summary["within_distance"]
    alpha = 1 - confidence
    parts = []
    for _, part in summary.groupby("loss_fraction", sort=False):
        part = part.copy()
        part["attraction_p_holm"] = _holm(part["attraction_p"].to_numpy())
        part["specificity_p_holm"] = _holm(part["specificity_p"].to_numpy())
        # Negative direction, tested separately (one-sided, Holm).
        neg = np.where(np.isfinite(part["attraction_p"]), 1 - part["attraction_p"], np.nan)
        part["attraction_negative_p_holm"] = _holm(neg)
        if "disagreement_attraction_p" in part:
            part["disagreement_attraction_p_holm"] = _holm(part["disagreement_attraction_p"].to_numpy())
            part["disagreement_specificity_p_holm"] = _holm(part["disagreement_specificity_p"].to_numpy())
        parts.append(part)
    summary = pd.concat(parts)
    summary["attraction_positive_holm"] = summary["attraction_p_holm"] < alpha
    summary["attraction_negative_holm"] = summary["attraction_negative_p_holm"] < alpha
    summary["specific_positive_holm"] = summary["attraction_positive_holm"] & (
        summary["specificity_p_holm"] < alpha
    )
    if "disagreement_attraction_p_holm" in summary:
        summary["disagreement_specific_positive_holm"] = (
            summary["disagreement_attraction_p_holm"] < alpha
        ) & (summary["disagreement_specificity_p_holm"] < alpha)
    summary["checkpoint"] = pd.Categorical(summary["checkpoint"], CHECKPOINT_ORDER, ordered=True)
    summary["loss_fraction"] = summary["loss_fraction"].replace(-1.0, np.nan)
    return summary.sort_values(
        ["loss_fraction", "source_optimizer", "target_optimizer", "checkpoint"]
    ).reset_index(drop=True)


def onset_table(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    frame = summary.copy()
    frame["loss_fraction"] = frame["loss_fraction"].fillna(-1.0)
    for (fraction, source, target), group in frame.groupby(
        ["loss_fraction", "source_optimizer", "target_optimizer"], sort=False, observed=True
    ):
        group = group.sort_values("checkpoint")

        def first(mask: pd.Series) -> str:
            hits = group.loc[mask, "checkpoint"]
            return str(hits.iloc[0]) if len(hits) else "none"

        rows.append(
            {
                "loss_fraction": np.nan if fraction == -1.0 else fraction,
                "source_optimizer": source,
                "target_optimizer": target,
                "onset_attraction_holm": first(group["attraction_positive_holm"]),
                "onset_specific_holm": first(group["specific_positive_holm"]),
            }
        )
    return pd.DataFrame(rows)


def robustness_link(branch: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if branch.empty:
        return pd.DataFrame()
    branch = branch[branch["eligible"]]
    candidates = [
        "attraction_target",
        "specificity",
        "disagreement_attraction_target",
        "delta_input_sensitivity",
        "delta_spurious_sensitivity",
        "delta_robust_sensitivity",
        "delta_nuisance_sensitivity",
        "delta_jacobian_effective_rank",
        "delta_gradient_nonlinearity",
    ]
    pairs = [(x, "delta_shifted_accuracy") for x in candidates if x in branch]
    frame_all = branch.copy()
    frame_all["loss_fraction"] = frame_all["loss_fraction"].fillna(-1.0)
    for fraction, frame in frame_all.groupby("loss_fraction"):
        scopes = [("all", frame)] + [(c, frame[frame.checkpoint == c]) for c in CHECKPOINT_ORDER]
        for scope, sub in scopes:
            for x, y in pairs:
                data = sub[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
                if len(data) < 4 or data[x].nunique() < 2 or data[y].nunique() < 2:
                    continue
                rho, p = stats.spearmanr(data[x], data[y])
                rows.append(
                    {
                        "loss_fraction": np.nan if fraction == -1.0 else fraction,
                        "scope": scope,
                        "x": x,
                        "y": y,
                        "n": len(data),
                        "spearman_rho": float(rho),
                        "p_value": float(p),
                    }
                )
    return pd.DataFrame(rows)


def endpoint_tests(endpoints: pd.DataFrame, confidence: float) -> pd.DataFrame:
    """Paired t-tests between optimizers (paired by seed), Holm-corrected."""

    metrics = ENDPOINT_METRICS
    optimizers = sorted(endpoints["optimizer"].unique())
    rows = []
    for checkpoint in CHECKPOINT_ORDER:
        sub = endpoints[endpoints["checkpoint"] == checkpoint]
        for metric in metrics:
            if metric not in sub or not np.isfinite(sub[metric]).any() or not _varies(sub[metric]):
                continue
            wide = sub.pivot(index="seed", columns="optimizer", values=metric)
            for i, a in enumerate(optimizers):
                for b in optimizers[i + 1 :]:
                    pair = wide[[a, b]].dropna()
                    if len(pair) < 2:
                        continue
                    diff = pair[a] - pair[b]
                    t, p = stats.ttest_rel(pair[a], pair[b])
                    rows.append(
                        {
                            "checkpoint": checkpoint,
                            "metric": metric,
                            "optimizer_a": a,
                            "optimizer_b": b,
                            "n_pairs": len(pair),
                            "mean_a": float(pair[a].mean()),
                            "mean_b": float(pair[b].mean()),
                            "difference": float(diff.mean()),
                            "t": float(t),
                            "p_two_sided": float(p),
                        }
                    )
    table = pd.DataFrame(rows)
    if not table.empty:
        table["p_holm"] = _holm(table["p_two_sided"].to_numpy())
        table["significant_holm"] = table["p_holm"] < 1 - confidence
    return table


def cluster_permutation_test(
    pairs: pd.DataFrame,
    column: str,
    permutations: int = 5000,
    seed: int = 0,
) -> pd.DataFrame:
    """Between-optimizer minus within-optimizer distance, block permutation.

    Same-seed pairs share initialization and batch order, so they are excluded
    from the between-optimizer mean (within-optimizer pairs never share a seed).
    The null permutes optimizer labels within each seed's block of models.
    """

    rng = np.random.default_rng(seed)
    rows = []
    for checkpoint in CHECKPOINT_ORDER:
        sub = pairs[pairs["checkpoint"] == checkpoint]
        if sub.empty:
            continue
        models = sorted(set(zip(sub.optimizer_a, sub.seed_a)) | set(zip(sub.optimizer_b, sub.seed_b)))
        index = {m: k for k, m in enumerate(models)}
        n = len(models)
        distance = np.full((n, n), np.nan)
        for a_opt, a_seed, b_opt, b_seed, d in zip(
            sub.optimizer_a, sub.seed_a, sub.optimizer_b, sub.seed_b, sub[column]
        ):
            i, j = index[(a_opt, a_seed)], index[(b_opt, b_seed)]
            distance[i, j] = distance[j, i] = d
        labels = np.array([m[0] for m in models])
        seeds = np.array([m[1] for m in models])
        upper = np.triu_indices(n, 1)
        values = distance[upper]
        different_seed = (seeds[:, None] != seeds[None, :])[upper]
        blocks = [np.flatnonzero(seeds == s) for s in np.unique(seeds)]

        def statistic(lab: np.ndarray) -> tuple[float, float, float]:
            same = (lab[:, None] == lab[None, :])[upper]
            between = values[~same & different_seed]
            within = values[same & different_seed]
            if between.size == 0 or within.size == 0:
                return np.nan, np.nan, np.nan
            return between.mean() - within.mean(), between.mean(), within.mean()

        observed, between, within = statistic(labels)
        if not np.isfinite(observed):
            continue
        null = np.empty(permutations)
        for k in range(permutations):
            permuted = labels.copy()
            for block in blocks:
                permuted[block] = labels[rng.permutation(block)]
            null[k] = statistic(permuted)[0]
        rows.append(
            {
                "checkpoint": checkpoint,
                "distance": column,
                "between_different_seed": between,
                "within": within,
                "ratio": between / within,
                "difference": observed,
                "p_permutation": float((1 + (null >= observed).sum()) / (1 + permutations)),
            }
        )
    table = pd.DataFrame(rows)
    if not table.empty:
        table["p_holm"] = _holm(table["p_permutation"].to_numpy())
    return table


def _mds_axis(pairs: pd.DataFrame, checkpoint: str, column: str, keys: list[tuple[str, int]]) -> np.ndarray:
    """First classical-MDS coordinate of the pairwise distance matrix."""

    index = {k: i for i, k in enumerate(keys)}
    n = len(keys)
    distance = np.zeros((n, n))
    sub = pairs[pairs["checkpoint"] == checkpoint]
    for a_opt, a_seed, b_opt, b_seed, d in zip(sub.optimizer_a, sub.seed_a, sub.optimizer_b, sub.seed_b, sub[column]):
        i, j = index[(a_opt, a_seed)], index[(b_opt, b_seed)]
        distance[i, j] = distance[j, i] = d
    centering = np.eye(n) - 1.0 / n
    gram = -0.5 * centering @ (distance**2) @ centering
    values, vectors = np.linalg.eigh(gram)
    return vectors[:, -1] * np.sqrt(max(values[-1], 0.0))


def metric_redundancy(endpoints: pd.DataFrame, pairs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How related the per-model metrics are, and how much optimizer explains.

    Returns (Spearman correlations between metrics at each checkpoint,
    eta-squared of a one-way optimizer ANOVA per metric and checkpoint).
    Function-space position enters as the first MDS coordinate of the
    output-distance and disagreement matrices.
    """

    corr_rows, eta_rows = [], []
    for checkpoint in CHECKPOINT_ORDER:
        sub = endpoints[endpoints["checkpoint"] == checkpoint].reset_index(drop=True)
        if len(sub) < 4:
            continue
        frame = sub[
            [m for m in ENDPOINT_METRICS if m in sub and np.isfinite(sub[m]).sum() >= 4 and _varies(sub[m])]
        ].copy()
        keys = list(zip(sub.optimizer, sub.seed))
        for column, name in (("output_distance", "distance_mds1"), ("disagreement", "disagreement_mds1")):
            if column in pairs:
                frame[name] = _mds_axis(pairs, checkpoint, column, keys)
        names = list(frame.columns)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                data = frame[[a, b]].dropna()
                if len(data) < 4 or data[a].nunique() < 2 or data[b].nunique() < 2:
                    continue
                rho = stats.spearmanr(data[a], data[b])[0]
                corr_rows.append({"checkpoint": checkpoint, "metric_a": a, "metric_b": b, "spearman_rho": float(rho)})
        for metric in names:
            values = frame[metric]
            if metric.endswith("_mds1") or values.isna().all():
                continue
            total = float(((values - values.mean()) ** 2).sum())
            between = float(
                sum(len(g) * (g.mean() - values.mean()) ** 2 for _, g in values.groupby(sub["optimizer"]))
            )
            eta_rows.append(
                {"checkpoint": checkpoint, "metric": metric, "eta_squared_optimizer": between / total if total > 0 else np.nan}
            )
    return pd.DataFrame(corr_rows), pd.DataFrame(eta_rows)


def _plot_target_vs_third(branch: pd.DataFrame, output: Path, filename: str, title: str) -> None:
    frame = branch[branch["eligible"]].copy()
    if frame.empty:
        return
    frame["pair"] = frame["source_optimizer"] + r"$\to$" + frame["target_optimizer"]
    pairs = sorted(frame["pair"].unique())
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    width = 0.38
    for ax, checkpoint in zip(axes, CHECKPOINT_ORDER):
        sub = frame[frame.checkpoint == checkpoint]
        x = np.arange(len(pairs))
        for offset, col, label in [
            (-width / 2, "attraction_target", "toward target bank"),
            (width / 2, "attraction_third", "toward third bank"),
        ]:
            means = [sub.loc[sub.pair == p, col].mean() for p in pairs]
            ax.bar(x + offset, means, width, label=label, alpha=0.8)
            for i, p in enumerate(pairs):
                vals = sub.loc[sub.pair == p, col]
                ax.scatter(np.full(len(vals), x[i] + offset), vals, color="black", s=4, zorder=3)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(pairs, rotation=45, ha="right")
        ax.set_title(f"{checkpoint}: {title}")
    axes[0].set_ylabel("control distance - switched distance")
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / filename, dpi=180)
    plt.close(figure)


def _plot_onset_robustness(summary: pd.DataFrame, branch: pd.DataFrame, output: Path) -> None:
    if summary.empty:
        return
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    summary = summary.copy()
    summary["pair"] = summary["source_optimizer"] + r"$\to$" + summary["target_optimizer"]
    x_map = {c: i for i, c in enumerate(CHECKPOINT_ORDER)}
    pairs = sorted(summary["pair"].unique())
    for k, pair in enumerate(pairs):
        sub = summary[summary.pair == pair].sort_values("checkpoint")
        x = np.array([x_map[str(c)] for c in sub.checkpoint]) + (k - len(pairs) / 2) * 0.05
        axes[0].errorbar(
            x,
            sub["specificity_mean"],
            yerr=[sub["specificity_mean"] - sub["specificity_t_low"], sub["specificity_t_high"] - sub["specificity_mean"]],
            marker="o",
            capsize=3,
            label=pair,
        )
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_xticks(range(3))
    axes[0].set_xticklabels(CHECKPOINT_ORDER)
    axes[0].set_ylabel("specificity (95% t CI)")
    axes[0].set_title("Optimizer-specific attraction by swap checkpoint")
    axes[0].legend(fontsize=7)
    frame = branch[branch["eligible"]]
    for checkpoint, marker in zip(CHECKPOINT_ORDER, ["o", "s", "^"]):
        sub = frame[frame.checkpoint == checkpoint]
        axes[1].scatter(
            sub["delta_spurious_sensitivity"], sub["delta_shifted_accuracy"], s=8, marker=marker, alpha=0.6, label=checkpoint
        )
    axes[1].axhline(0, color="black", linewidth=0.5)
    axes[1].axvline(0, color="black", linewidth=0.5)
    axes[1].set_xlabel("Δ spurious sensitivity (switched - control)")
    axes[1].set_ylabel("Δ shifted accuracy")
    axes[1].set_title("Swap effect on robustness")
    axes[1].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(output / "figure3_onset_robustness.png", dpi=180)
    plt.close(figure)


def run_followup(config: Config, output: Path) -> dict[str, pd.DataFrame]:
    swaps = pd.read_csv(output / "swap_trajectories.csv")
    pairs = pd.read_csv(output / "endpoint_pairwise_distances.csv")
    endpoints = pd.read_csv(output / "endpoints.csv")
    shifted = "distance_to_sgd_bank_shifted" in swaps.columns
    suffix = "_shifted" if shifted else ""
    spread = within_spread(pairs, "shifted_output_distance" if shifted else "output_distance")
    fixed_loss = "loss_fraction" in swaps.columns
    if fixed_loss:
        branch = fixed_loss_branches(swaps, config, suffix)
    else:
        branch = fixed_step_branches(swaps, config, suffix)
    summary = summarize_swaps(branch, spread, config.analysis.confidence_level)
    onset = onset_table(summary) if not summary.empty else pd.DataFrame()
    link = robustness_link(branch)
    endpoint = endpoint_tests(endpoints, config.analysis.confidence_level)
    clusters = pd.concat(
        [
            cluster_permutation_test(pairs, c)
            for c in ("output_distance", "shifted_output_distance", "disagreement", "shifted_disagreement")
            if c in pairs
        ]
    )
    correlations, eta = metric_redundancy(endpoints, pairs)
    correlations.to_csv(output / "followup_metric_correlations.csv", index=False)
    eta.to_csv(output / "followup_metric_eta2.csv", index=False)
    endpoint.to_csv(output / "followup_endpoint_tests.csv", index=False)
    clusters.to_csv(output / "followup_cluster_tests.csv", index=False)
    branch.to_csv(output / "followup_branch_scores.csv", index=False)
    summary.to_csv(output / "followup_summary.csv", index=False)
    onset.to_csv(output / "followup_onset.csv", index=False)
    link.to_csv(output / "followup_robustness_link.csv", index=False)
    if not branch.empty:
        if fixed_loss:
            primary = config.swap.loss_fractions[0]
            primary_branch = branch[np.isclose(branch["loss_fraction"], primary)]
            primary_summary = summary[np.isclose(summary["loss_fraction"], primary)]
            _plot_target_vs_third(
                primary_branch, output, "figure2_swap_attraction.png", f"attraction at {primary:g}x checkpoint loss"
            )
            _plot_onset_robustness(primary_summary, primary_branch, output)
        else:
            _plot_target_vs_third(branch, output, "figure4_specificity.png", "attraction vs. control")
    return {
        "branch": branch,
        "summary": summary,
        "onset": onset,
        "link": link,
        "endpoint": endpoint,
        "clusters": clusters,
    }
