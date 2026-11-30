from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import yaml

from .config import Config
from .data import make_data
from .train import bundle_to_device, resolve_device, train_base_model


def tune_learning_rates(
    config: Config,
    output: Path,
    factors: list[float],
    steps: int,
) -> Path:
    """Select each optimizer's LR under the same seeds, budget, and criterion."""

    if not factors or any(factor <= 0 for factor in factors):
        raise ValueError("learning-rate factors must be positive")
    device = resolve_device(config.experiment.device)
    data = bundle_to_device(make_data(config.data), device)
    rows: list[dict[str, float | int | str]] = []

    for optimizer_name in config.training.optimizers:
        base_lr = config.training.learning_rates[optimizer_name]
        for factor in factors:
            candidate = base_lr * factor
            learning_rates = {
                **config.training.learning_rates,
                optimizer_name: candidate,
            }
            tuning_config = replace(
                config,
                training=replace(
                    config.training,
                    steps=steps,
                    learning_rates=learning_rates,
                ),
            )
            for seed in config.experiment.seeds:
                result = train_base_model(
                    tuning_config,
                    data,
                    optimizer_name,
                    seed,
                    device,
                )
                best_validation = min(
                    float(row["validation_loss"])
                    for row in result.trajectory
                )
                rows.append(
                    {
                        "optimizer": optimizer_name,
                        "learning_rate": candidate,
                        "seed": seed,
                        "best_validation_loss": best_validation,
                    }
                )

    results = pd.DataFrame(rows)
    means = (
        results.groupby(["optimizer", "learning_rate"], as_index=False)[
            "best_validation_loss"
        ]
        .mean()
        .rename(columns={"best_validation_loss": "mean_validation_loss"})
    )
    selected = {
        optimizer: float(
            group.loc[group["mean_validation_loss"].idxmin(), "learning_rate"]
        )
        for optimizer, group in means.groupby("optimizer")
    }
    tuned = replace(
        config,
        training=replace(config.training, learning_rates=selected),
    )
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "lr_tuning_runs.csv", index=False)
    means.to_csv(output / "lr_tuning_summary.csv", index=False)
    tuned_path = output / "tuned_config.yaml"
    with tuned_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(tuned.to_dict(), file, sort_keys=False)
    return tuned_path
