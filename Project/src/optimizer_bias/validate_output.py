"""Check that a finished run matches the full research protocol."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import yaml

REQUIRED_ARTIFACTS = (
    "manifest.json",
    "resolved_config.yaml",
    "endpoints.csv",
    "endpoint_pairwise_distances.csv",
    "base_trajectories.csv",
    "swap_trajectories.csv",
    "attraction_scores.csv",
    "attraction_summary.csv",
    "figure1_endpoints.png",
    "figure2_swap_trajectories.png",
    "figure3_onset_robustness.png",
)

def verify_research_output(output_dir: Path) -> list[str]:
    """Return a list of validation errors; empty means the run looks complete."""

    root = output_dir.resolve()
    errors: list[str] = []
    if not root.is_dir():
        return [f"not a directory: {root}"]

    required = list(REQUIRED_ARTIFACTS)
    swap_path = root / "swap_trajectories.csv"
    fixed_loss = False
    if swap_path.is_file():
        fixed_loss = "loss_fraction" in pd.read_csv(swap_path, nrows=1).columns
    if fixed_loss:
        required = [
            name
            for name in required
            if name not in {"attraction_scores.csv", "attraction_summary.csv", "figure2_swap_trajectories.png"}
        ] + ["followup_summary.csv", "followup_endpoint_tests.csv", "followup_cluster_tests.csv", "figure2_swap_attraction.png"]
    for name in required:
        path = root / name
        if not path.is_file():
            errors.append(f"missing artifact: {name}")
        elif path.suffix == ".png" and path.stat().st_size < 1024:
            errors.append(f"artifact too small (likely empty): {name}")

    # Expected counts follow the run's own config (5 seeds -> 15 / 45 / 135).
    n_runs, n_ckpt, n_swaps = 15, 45, 135
    config_path = root / "resolved_config.yaml"
    if config_path.is_file():
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        n_seeds = len(raw.get("experiment", {}).get("seeds", [0] * 5))
        n_opt = len(raw.get("training", {}).get("optimizers", [0] * 3))
        n_labels = len(raw.get("training", {}).get("target_losses", {}) or {"a": 0, "b": 0, "c": 0})
        swap = raw.get("swap", {})
        n_runs = n_opt * n_seeds
        n_ckpt = n_runs * n_labels
        n_swaps = (
            len(swap.get("source_optimizers", []))
            * len(swap.get("target_optimizers", []))
            * n_seeds
            * len(swap.get("checkpoint_labels", []))
            if swap.get("enabled", True)
            else 0
        )

    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"manifest.json is not valid JSON: {exc}")
            manifest = {}
        if manifest.get("run_kind") != "research_run":
            errors.append(
                f"run_kind is {manifest.get('run_kind')!r}, expected 'research_run'"
            )
        for key, expected in (
            ("base_runs", n_runs),
            ("checkpoint_models", n_ckpt),
            ("swap_branches", n_swaps),
        ):
            value = manifest.get(key)
            if value != expected:
                errors.append(f"manifest {key}={value!r}, expected {expected}")

    endpoints_path = root / "endpoints.csv"
    if endpoints_path.is_file():
        endpoints = pd.read_csv(endpoints_path)
        if len(endpoints) != n_ckpt:
            errors.append(f"endpoints.csv has {len(endpoints)} rows, expected {n_ckpt}")
        if "within_tolerance" in endpoints.columns:
            if not endpoints["within_tolerance"].astype(bool).all():
                bad = int((~endpoints["within_tolerance"].astype(bool)).sum())
                errors.append(
                    f"{bad} endpoint(s) outside matched-loss tolerance"
                )
        for col in ("optimizer", "checkpoint", "seed"):
            if col not in endpoints.columns:
                errors.append(f"endpoints.csv missing column {col!r}")

    checkpoint_dir = root / "checkpoints"
    if checkpoint_dir.is_dir():
        checkpoints = list(checkpoint_dir.glob("*.pt"))
        if len(checkpoints) != n_ckpt:
            errors.append(
                f"checkpoints/ has {len(checkpoints)} .pt files, expected {n_ckpt}"
            )
    else:
        errors.append("missing checkpoints/ directory")

    summary_path = root / ("followup_summary.csv" if fixed_loss else "attraction_summary.csv")
    if summary_path.is_file():
        summary = pd.read_csv(summary_path)
        # 3 checkpoints × 3×3 optimizer pairs (excluding same→same in summary?)
        if len(summary) < 18:
            errors.append(
                f"attraction_summary.csv has {len(summary)} rows, expected ≥18"
            )

    return errors
