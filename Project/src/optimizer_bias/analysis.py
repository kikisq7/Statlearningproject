from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from .config import Config


def bootstrap_mean_interval(
    values: np.ndarray,
    samples: int,
    confidence: float,
    seed: int = 0,
) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return float("nan"), float("nan"), float("nan")
    if values.size == 1:
        return float(values.mean()), float("nan"), float("nan")
    if samples <= 0:
        value = float(values.mean())
        return value, value, value
    generator = np.random.default_rng(seed)
    draws = generator.choice(values, size=(samples, values.size), replace=True)
    means = draws.mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return (
        float(values.mean()),
        float(np.quantile(means, alpha)),
        float(np.quantile(means, 1.0 - alpha)),
    )


def compute_attraction_scores(
    swaps: pd.DataFrame,
    config: Config,
    bank_suffix: str = "",
) -> pd.DataFrame:
    """Compute target-bank attraction relative to A-to-A controls.

    Optimizers descend at different speeds, so each switched measurement is
    paired with the control measurement nearest its training loss, not the
    one at the same step. `bank_suffix` selects the distance columns, for
    example `_shifted` for distances on the reversed-spurious split.
    """

    rows: list[dict[str, Any]] = []
    grouping = ["source_optimizer", "source_seed", "checkpoint"]
    for keys, group in swaps.groupby(grouping, sort=False):
        source, seed, checkpoint = keys
        control = group[group["continuation_optimizer"] == source]
        if control.empty:
            continue
        control_losses = control["train_loss"].to_numpy()
        for _, switched in group.iterrows():
            target = switched["continuation_optimizer"]
            if target == source:
                continue
            control_row = control.iloc[
                int(np.abs(control_losses - switched["train_loss"]).argmin())
            ]
            distance_column = f"distance_to_{target}_bank{bank_suffix}"
            rows.append(
                {
                    "source_optimizer": source,
                    "target_optimizer": target,
                    "source_seed": seed,
                    "checkpoint": checkpoint,
                    "step": switched["step"],
                    "control_step": control_row["step"],
                    "switched_distance": switched[distance_column],
                    "control_distance": control_row[distance_column],
                    "attraction_score": control_row[distance_column]
                    - switched[distance_column],
                    "train_loss": switched["train_loss"],
                    "control_train_loss": control_row["train_loss"],
                    "shifted_accuracy": switched["shifted_accuracy"],
                    "input_sensitivity": switched["input_sensitivity"],
                    "spurious_sensitivity": switched[
                        "spurious_sensitivity"
                    ],
                }
            )
    scores = pd.DataFrame(rows)
    if scores.empty:
        return scores
    scores["within_loss_tolerance"] = (
        (scores["train_loss"] - scores["control_train_loss"]).abs()
        <= config.training.matched_loss_relative_tolerance
        * scores["control_train_loss"].abs().clip(lower=1e-12)
    )
    scores["reference_matched"] = (
        np.isfinite(scores["switched_distance"])
        & np.isfinite(scores["control_distance"])
    )
    # The switched run's step 0 is the shared snapshot, so it scores zero.
    scores["eligible"] = (
        scores["within_loss_tolerance"]
        & scores["reference_matched"]
        & (scores["step"] > 0)
    )
    return scores


def _final_eligible(scores: pd.DataFrame) -> pd.DataFrame:
    eligible = scores[scores["eligible"]]
    if eligible.empty:
        return eligible
    return eligible.loc[
        eligible.groupby(
            ["source_optimizer", "target_optimizer", "source_seed", "checkpoint"]
        )["step"].idxmax()
    ].copy()


def summarize_final_attraction(
    scores: pd.DataFrame,
    config: Config,
) -> pd.DataFrame:
    if scores.empty:
        return pd.DataFrame()
    final = _final_eligible(scores)
    if final.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    group_columns = ["source_optimizer", "target_optimizer", "checkpoint"]
    for keys, group in final.groupby(group_columns, sort=False):
        mean, low, high = bootstrap_mean_interval(
            group["attraction_score"].to_numpy(),
            config.analysis.bootstrap_samples,
            config.analysis.confidence_level,
        )
        rows.append(
            {
                "source_optimizer": keys[0],
                "target_optimizer": keys[1],
                "checkpoint": keys[2],
                "mean_attraction": mean,
                "ci_low": low,
                "ci_high": high,
                "evidence_positive": len(group) >= 2 and low > 0,
                "n_seeds": len(group),
                "median_final_step": float(group["step"].median()),
            }
        )
    return pd.DataFrame(rows)


def _plot_endpoints(output: Path) -> None:
    endpoints = pd.read_csv(output / "endpoints.csv")
    pairs = pd.read_csv(output / "endpoint_pairwise_distances.csv")
    sns.set_theme(style="whitegrid")
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    sns.boxplot(
        data=endpoints,
        x="checkpoint",
        y="train_loss",
        hue="optimizer",
        ax=axes[0],
    )
    axes[0].set_title("Matched empirical loss")
    distance_column = (
        "shifted_output_distance"
        if "shifted_output_distance" in pairs.columns
        else "output_distance"
    )
    sns.boxplot(
        data=pairs,
        x="checkpoint",
        y=distance_column,
        hue="same_optimizer",
        ax=axes[1],
    )
    axes[1].set_title(
        "Shifted function distance"
        if distance_column == "shifted_output_distance"
        else "Function-space distance"
    )
    sns.scatterplot(
        data=endpoints,
        x="input_sensitivity",
        y="shifted_accuracy",
        hue="optimizer",
        style="checkpoint",
        ax=axes[2],
    )
    axes[2].set_title("Complexity and shift")
    figure.tight_layout()
    figure.savefig(output / "figure1_endpoints.png", dpi=180)
    plt.close(figure)


def _plot_swaps(
    scores: pd.DataFrame,
    output: Path,
    attraction_title: str = "Target-bank attraction vs. control",
) -> None:
    if scores.empty:
        return
    scores = scores[scores["eligible"] | (scores["step"] == 0)].copy()
    if scores.empty:
        return
    scores["pair"] = (
        scores["source_optimizer"]
        + r"$\to$"
        + scores["target_optimizer"]
    )
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.lineplot(
        data=scores,
        x="step",
        y="attraction_score",
        hue="pair",
        style="checkpoint",
        errorbar=("ci", 95),
        ax=axes[0],
    )
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_title(attraction_title)
    sns.lineplot(
        data=scores,
        x="step",
        y="train_loss",
        hue="pair",
        style="checkpoint",
        errorbar=("ci", 95),
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Loss during continuations")
    figure.tight_layout()
    figure.savefig(output / "figure2_swap_trajectories.png", dpi=180)
    plt.close(figure)


def _plot_onset_and_robustness(
    scores: pd.DataFrame,
    summary: pd.DataFrame,
    output: Path,
    onset_title: str = "Onset across loss checkpoints",
) -> None:
    if scores.empty or summary.empty:
        return
    final = _final_eligible(scores)
    if final.empty:
        return
    final["pair"] = (
        final["source_optimizer"] + r"$\to$" + final["target_optimizer"]
    )
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.pointplot(
        data=final,
        x="checkpoint",
        y="attraction_score",
        hue="pair",
        order=["early", "middle", "late"],
        errorbar=("ci", 95),
        dodge=True,
        ax=axes[0],
    )
    axes[0].axhline(0, color="black", linewidth=1)
    axes[0].set_title(onset_title)
    sns.scatterplot(
        data=final,
        x="spurious_sensitivity",
        y="shifted_accuracy",
        hue="pair",
        style="checkpoint",
        ax=axes[1],
    )
    axes[1].set_title("Spurious sensitivity and robustness")
    figure.tight_layout()
    figure.savefig(output / "figure3_onset_robustness.png", dpi=180)
    plt.close(figure)


def analyze_and_plot(config: Config, output: Path) -> None:
    _plot_endpoints(output)
    swap_path = output / "swap_trajectories.csv"
    if not swap_path.exists():
        return
    swaps = pd.read_csv(swap_path)
    if "loss_fraction" in swaps.columns:
        # Fixed-loss swap design: all swap statistics and figures 2-3 come
        # from the follow-up module.
        from .followup import run_followup

        run_followup(config, output)
        return
    scores = compute_attraction_scores(swaps, config)
    scores.to_csv(output / "attraction_scores.csv", index=False)
    summary = summarize_final_attraction(scores, config)
    summary.to_csv(output / "attraction_summary.csv", index=False)
    shifted_column = "distance_to_sgd_bank_shifted"
    if shifted_column in swaps.columns:
        shifted_scores = compute_attraction_scores(
            swaps, config, bank_suffix="_shifted"
        )
        shifted_scores.to_csv(
            output / "attraction_scores_shifted.csv", index=False
        )
        shifted_summary = summarize_final_attraction(shifted_scores, config)
        shifted_summary.to_csv(
            output / "attraction_summary_shifted.csv", index=False
        )
        _plot_swaps(
            shifted_scores,
            output,
            attraction_title="Shifted-bank attraction vs. control",
        )
        _plot_onset_and_robustness(
            shifted_scores,
            shifted_summary,
            output,
            onset_title="Shifted-bank onset across checkpoints",
        )
    else:
        _plot_swaps(scores, output)
        _plot_onset_and_robustness(scores, summary, output)
    if (output / "endpoint_pairwise_distances.csv").exists():
        from .followup import run_followup

        run_followup(config, output)
