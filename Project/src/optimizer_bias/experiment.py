from __future__ import annotations

import json
import os
import platform
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from .analysis import analyze_and_plot
from .config import Config
from .data import DataBundle, TensorSplit, make_data
from .metrics import (
    balanced_copy,
    distance_to_bank,
    distance_to_matched_bank,
    matched_bank_metrics,
    prediction_disagreement,
    input_sensitivity,
    logits_in_batches,
    loss_and_accuracy,
    output_distance,
    top_hessian_eigenvalue,
)
from .models import TwoLayerClassifier, build_model
from .train import (
    bundle_to_device,
    continue_from_checkpoint,
    continue_to_losses,
    resolve_device,
    train_base_model,
)


def _model_from_state(
    config: Config,
    state: dict[str, torch.Tensor],
    device: torch.device,
) -> TwoLayerClassifier:
    model = build_model(config).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def _endpoint_metrics(
    config: Config,
    data: DataBundle,
    model: TwoLayerClassifier,
    include_hessian: bool,
) -> dict[str, float]:
    batch_size = config.analysis.metric_batch_size
    test_loss, test_accuracy = loss_and_accuracy(model, data.test, batch_size)
    shifted_loss, shifted_accuracy = loss_and_accuracy(
        model, data.shifted, batch_size
    )
    metrics = {
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "shifted_loss": shifted_loss,
        "shifted_accuracy": shifted_accuracy,
    }
    metrics.update(
        input_sensitivity(
            model, data.test, batch_size, data.feature_groups, data.rotation
        )
    )
    if model.activation_name == "linear":
        end_to_end = model.end_to_end_weight().detach()
        if data.rotation is not None:
            # f = beta_x . x with x = z Q, so the feature-space weight is Q beta_x.
            end_to_end = data.rotation @ end_to_end
        metrics.update(
            {
                "end_to_end_weight_norm": float(end_to_end.norm()),
                "end_to_end_robust_weight": float(end_to_end[0]),
                "end_to_end_spurious_weight": float(end_to_end[1]),
            }
        )
    metrics["hessian_top_eigenvalue"] = float("nan")
    metrics["hessian_top_eigenvalue_balanced"] = float("nan")
    if include_hessian and config.analysis.hessian_power_iterations > 0:
        subset = type(data.train)(
            data.train.x[: config.analysis.hessian_samples],
            data.train.y[: config.analysis.hessian_samples],
        )
        metrics["hessian_top_eigenvalue"] = top_hessian_eigenvalue(
            model,
            subset,
            config.analysis.hessian_power_iterations,
        )
        # Rescaling-invariant version: same function, balanced layers. The
        # per-neuron balancing is defined only for the two-layer network.
        if isinstance(model, TwoLayerClassifier):
            metrics["hessian_top_eigenvalue_balanced"] = top_hessian_eigenvalue(
                balanced_copy(model),
                subset,
                config.analysis.hessian_power_iterations,
            )
    return metrics


def _save_checkpoint(
    path: Path,
    state: dict[str, torch.Tensor],
    metadata: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": state, "metadata": metadata}, path)


def _bank_members(
    config: Config,
    reference_bank: dict[str, list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]],
    target: str,
    source: str,
    seed: int,
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], list[tuple[torch.Tensor, torch.Tensor]]]:
    members, shifted_members = [], []
    for member_seed, losses, member_logits, member_shifted in reference_bank[target]:
        if member_seed == seed and (
            target == source or config.analysis.exclude_shared_seed
        ):
            continue
        members.append((losses, member_logits))
        shifted_members.append((losses, member_shifted))
    return members, shifted_members


def _fixed_loss_swaps(
    config: Config,
    data: DataBundle,
    state: dict[str, torch.Tensor],
    source: str,
    seed: int,
    label: str,
    schedule_seed: int,
    device: torch.device,
    reference_bank: dict[str, list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]],
    evaluation_split: TensorSplit,
    logits_on: Any,
) -> list[dict[str, Any]]:
    """Continue the checkpoint with every optimizer to common loss targets."""

    batch_size = config.analysis.metric_batch_size
    start_model = _model_from_state(config, state, device)
    start_loss, _ = loss_and_accuracy(start_model, data.train, batch_size)
    fractions = list(config.swap.loss_fractions)
    targets = [fraction * start_loss for fraction in fractions]
    rows: list[dict[str, Any]] = []
    branch_logits: dict[tuple[float, str], tuple[torch.Tensor, torch.Tensor]] = {}
    for continuation in config.swap.target_optimizers:
        records = continue_to_losses(
            config, data, state, continuation, schedule_seed, device, targets
        )
        for fraction, target_loss, record in zip(fractions, targets, records):
            row: dict[str, Any] = {
                "source_optimizer": source,
                "continuation_optimizer": continuation,
                "source_seed": seed,
                "checkpoint": label,
                "loss_fraction": fraction,
                "target_train_loss": target_loss,
                "start_train_loss": start_loss,
                "reached": record is not None,
            }
            if record is None:
                rows.append(row)
                continue
            model = _model_from_state(config, record.pop("state_dict"), device)
            row.update(record)
            logits = logits_on(model, evaluation_split)
            shifted_logits = logits_on(model, data.shifted)
            row["shifted_loss"], row["shifted_accuracy"] = loss_and_accuracy(
                model, data.shifted, batch_size
            )
            row.update(
                input_sensitivity(
                    model, evaluation_split, batch_size, data.feature_groups, data.rotation
                )
            )
            branch_logits[(fraction, continuation)] = (logits, shifted_logits)
            # Function change since the shared checkpoint.
            row["drift_from_checkpoint"] = output_distance(
                logits, logits_on(start_model, evaluation_split)
            )
            row["drift_from_checkpoint_shifted"] = output_distance(
                shifted_logits, logits_on(start_model, data.shifted)
            )
            for target in config.training.optimizers:
                members, shifted_members = _bank_members(
                    config, reference_bank, target, source, seed
                )
                tolerance = config.training.matched_loss_relative_tolerance
                test_bank = matched_bank_metrics(
                    logits, float(record["train_loss"]), members, tolerance
                )
                shifted_bank = matched_bank_metrics(
                    shifted_logits, float(record["train_loss"]), shifted_members, tolerance
                )
                row[f"distance_to_{target}_bank"] = test_bank["distance"]
                row[f"disagreement_to_{target}_bank"] = test_bank["disagreement"]
                row[f"{target}_bank_members_matched"] = test_bank["matched"]
                row[f"distance_to_{target}_bank_shifted"] = shifted_bank["distance"]
                row[f"disagreement_to_{target}_bank_shifted"] = shifted_bank["disagreement"]
                row[f"{target}_shifted_bank_members_matched"] = shifted_bank["matched"]
            rows.append(row)
    # Direct comparison of each branch with the same-optimizer control at the
    # same loss target.
    for row in rows:
        key = (row["loss_fraction"], row["continuation_optimizer"])
        control_key = (row["loss_fraction"], source)
        if key in branch_logits and control_key in branch_logits:
            (logits, shifted_logits), (c_logits, c_shifted) = (
                branch_logits[key],
                branch_logits[control_key],
            )
            row["distance_to_control"] = output_distance(logits, c_logits)
            row["distance_to_control_shifted"] = output_distance(shifted_logits, c_shifted)
            row["disagreement_with_control"] = prediction_disagreement(logits, c_logits)
            row["disagreement_with_control_shifted"] = prediction_disagreement(
                shifted_logits, c_shifted
            )
    return rows


def run_experiment(config: Config) -> Path:
    started_at = time.time()
    output = Path(config.experiment.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "resolved_config.yaml").open("w", encoding="utf-8") as file:
        yaml.safe_dump(config.to_dict(), file, sort_keys=False)

    device = resolve_device(config.experiment.device)
    cpu_data = make_data(config.data)
    data = bundle_to_device(cpu_data, device)
    evaluation_split = data.split(config.analysis.evaluation_split)
    batch_size = config.analysis.metric_batch_size

    def logits_on(model: TwoLayerClassifier, split: TensorSplit) -> torch.Tensor:
        return logits_in_batches(model, split.x, batch_size)

    base_rows: list[dict[str, Any]] = []
    endpoint_rows: list[dict[str, Any]] = []
    checkpoints: dict[tuple[str, int, str], dict[str, torch.Tensor]] = {}
    bank_logits: dict[tuple[str, str], list[torch.Tensor]] = {}
    bank_shifted_logits: dict[tuple[str, str], list[torch.Tensor]] = {}
    endpoint_logits: dict[tuple[str, int, str], torch.Tensor] = {}
    endpoint_shifted_logits: dict[tuple[str, int, str], torch.Tensor] = {}
    reference_bank: dict[
        str, list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]
    ] = {}

    for optimizer_name in config.training.optimizers:
        for seed in config.experiment.seeds:
            result = train_base_model(
                config, data, optimizer_name, seed, device
            )
            missed = {
                label: float(checkpoint["record"]["train_loss"])
                for label, checkpoint in result.checkpoints.items()
                if not checkpoint["within_tolerance"]
            }
            if missed:
                raise ValueError(
                    f"{optimizer_name} seed {seed} has no snapshot within "
                    f"{config.training.matched_loss_relative_tolerance:.0%} of "
                    f"target losses {config.training.target_losses}; nearest "
                    f"train losses {missed}"
                )
            base_rows.extend(result.trajectory)
            reference_losses = torch.tensor(
                [loss for loss, _ in result.reference], dtype=torch.float64
            )
            reference_models = [
                _model_from_state(config, state, device)
                for _, state in result.reference
            ]
            reference_logits = torch.stack(
                [logits_on(model, evaluation_split) for model in reference_models]
            )
            reference_shifted_logits = torch.stack(
                [logits_on(model, data.shifted) for model in reference_models]
            )
            reference_bank.setdefault(optimizer_name, []).append(
                (
                    seed,
                    reference_losses,
                    reference_logits,
                    reference_shifted_logits,
                )
            )
            for label, checkpoint in result.checkpoints.items():
                state = checkpoint["state_dict"]
                key = (optimizer_name, seed, label)
                checkpoints[key] = state
                metadata = {
                    "optimizer": optimizer_name,
                    "seed": seed,
                    "checkpoint": label,
                    **{
                        field: value
                        for field, value in checkpoint.items()
                        if field != "state_dict"
                    },
                }
                _save_checkpoint(
                    output
                    / "checkpoints"
                    / f"{optimizer_name}_seed{seed}_{label}.pt",
                    state,
                    metadata,
                )
                model = _model_from_state(config, state, device)
                logits = logits_on(model, evaluation_split)
                shifted_logits = logits_on(model, data.shifted)
                bank_logits.setdefault((optimizer_name, label), []).append(
                    logits
                )
                bank_shifted_logits.setdefault(
                    (optimizer_name, label), []
                ).append(shifted_logits)
                endpoint_logits[key] = logits
                endpoint_shifted_logits[key] = shifted_logits
                row = {
                    "optimizer": optimizer_name,
                    "seed": seed,
                    "checkpoint": label,
                    "target_loss": checkpoint["target_loss"],
                    "relative_error": checkpoint["relative_error"],
                    "within_tolerance": checkpoint["within_tolerance"],
                    **checkpoint["record"],
                }
                row.update(
                    _endpoint_metrics(
                        config,
                        data,
                        model,
                        include_hessian=(
                            config.analysis.hessian_all_checkpoints
                            or label == "late"
                        ),
                    )
                )
                endpoint_rows.append(row)

    for row in endpoint_rows:
        label = str(row["checkpoint"])
        logits = endpoint_logits[
            (str(row["optimizer"]), int(row["seed"]), label)
        ]
        shifted_logits = endpoint_shifted_logits[
            (str(row["optimizer"]), int(row["seed"]), label)
        ]
        for target in config.training.optimizers:
            candidates = bank_logits[(target, label)]
            shifted_candidates = bank_shifted_logits[(target, label)]
            if target == row["optimizer"] or config.analysis.exclude_shared_seed:
                keep = [
                    config.experiment.seeds[candidate_index] != row["seed"]
                    for candidate_index in range(len(candidates))
                ]
                candidates = [
                    candidate
                    for candidate, included in zip(candidates, keep)
                    if included
                ]
                shifted_candidates = [
                    candidate
                    for candidate, included in zip(shifted_candidates, keep)
                    if included
                ]
            row[f"distance_to_{target}_bank"] = (
                distance_to_bank(logits, candidates) if candidates else float("nan")
            )
            row[f"disagreement_to_{target}_bank"] = (
                float(np.mean([prediction_disagreement(logits, c) for c in candidates]))
                if candidates
                else float("nan")
            )
            row[f"distance_to_{target}_bank_shifted"] = (
                distance_to_bank(shifted_logits, shifted_candidates)
                if shifted_candidates
                else float("nan")
            )

    pairwise_rows: list[dict[str, Any]] = []
    keys = list(endpoint_logits)
    for index, key_a in enumerate(keys):
        for key_b in keys[index + 1 :]:
            if key_a[2] != key_b[2]:
                continue
            pairwise_rows.append(
                {
                    "optimizer_a": key_a[0],
                    "seed_a": key_a[1],
                    "optimizer_b": key_b[0],
                    "seed_b": key_b[1],
                    "checkpoint": key_a[2],
                    "same_optimizer": key_a[0] == key_b[0],
                    "output_distance": output_distance(
                        endpoint_logits[key_a], endpoint_logits[key_b]
                    ),
                    "shifted_output_distance": output_distance(
                        endpoint_shifted_logits[key_a],
                        endpoint_shifted_logits[key_b],
                    ),
                    "disagreement": prediction_disagreement(
                        endpoint_logits[key_a], endpoint_logits[key_b]
                    ),
                    "shifted_disagreement": prediction_disagreement(
                        endpoint_shifted_logits[key_a],
                        endpoint_shifted_logits[key_b],
                    ),
                }
            )

    pd.DataFrame(base_rows).to_csv(output / "base_trajectories.csv", index=False)
    pd.DataFrame(endpoint_rows).to_csv(output / "endpoints.csv", index=False)
    pd.DataFrame(pairwise_rows).to_csv(
        output / "endpoint_pairwise_distances.csv", index=False
    )

    if config.swap.enabled:
        swap_rows: list[dict[str, Any]] = []
        labels = [
            label
            for label in config.swap.checkpoint_labels
            if label in config.training.target_losses
        ]
        for source in config.swap.source_optimizers:
            for seed in config.experiment.seeds:
                for label_index, label in enumerate(labels):
                    state = checkpoints[(source, seed, label)]
                    # Identical schedule seed for every continuation optimizer.
                    schedule_seed = 1_000_000 + seed * 100 + label_index
                    if config.swap.scoring == "fixed_loss":
                        swap_rows.extend(
                            _fixed_loss_swaps(
                                config,
                                data,
                                state,
                                source,
                                seed,
                                label,
                                schedule_seed,
                                device,
                                reference_bank,
                                evaluation_split,
                                logits_on,
                            )
                        )
                        continue
                    for continuation in config.swap.target_optimizers:
                        records = continue_from_checkpoint(
                            config,
                            data,
                            state,
                            continuation,
                            schedule_seed,
                            device,
                        )
                        for record in records:
                            model = _model_from_state(
                                config, record.pop("state_dict"), device
                            )
                            logits = logits_on(model, evaluation_split)
                            shifted_logits = logits_on(model, data.shifted)
                            shifted_loss, shifted_accuracy = loss_and_accuracy(
                                model,
                                data.shifted,
                                batch_size,
                            )
                            sensitivities = input_sensitivity(
                                model,
                                evaluation_split,
                                config.analysis.metric_batch_size,
                                data.feature_groups,
                                data.rotation,
                            )
                            row = {
                                "source_optimizer": source,
                                "continuation_optimizer": continuation,
                                "source_seed": seed,
                                "checkpoint": label,
                                **record,
                                "shifted_loss": shifted_loss,
                                "shifted_accuracy": shifted_accuracy,
                                **sensitivities,
                            }
                            for target in config.training.optimizers:
                                members = []
                                shifted_members = []
                                for (
                                    member_seed,
                                    losses,
                                    member_logits,
                                    member_shifted,
                                ) in reference_bank[target]:
                                    if member_seed == seed and (
                                        target == source
                                        or config.analysis.exclude_shared_seed
                                    ):
                                        continue
                                    members.append((losses, member_logits))
                                    shifted_members.append((losses, member_shifted))
                                distance, matched = distance_to_matched_bank(
                                    logits,
                                    float(record["train_loss"]),
                                    members,
                                    config.training.matched_loss_relative_tolerance,
                                )
                                shifted_distance, shifted_matched = (
                                    distance_to_matched_bank(
                                        shifted_logits,
                                        float(record["train_loss"]),
                                        shifted_members,
                                        config.training.matched_loss_relative_tolerance,
                                    )
                                )
                                row[f"distance_to_{target}_bank"] = distance
                                row[f"{target}_bank_members_matched"] = matched
                                row[f"distance_to_{target}_bank_shifted"] = (
                                    shifted_distance
                                )
                                row[f"{target}_shifted_bank_members_matched"] = (
                                    shifted_matched
                                )
                            swap_rows.append(row)
        pd.DataFrame(swap_rows).to_csv(
            output / "swap_trajectories.csv", index=False
        )

    manifest = {
        "experiment_name": config.experiment.name,
        "run_kind": (
            "smoke_test"
            if config.experiment.name.lower() == "smoke"
            else "research_run"
        ),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None
        ),
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "base_runs": len(config.training.optimizers)
        * len(config.experiment.seeds),
        "checkpoint_models": len(checkpoints),
        "reference_snapshots": {
            name: sum(len(losses) for _, losses, _, _ in members)
            for name, members in reference_bank.items()
        },
        "swap_branches": (
            len(config.swap.source_optimizers)
            * len(config.swap.target_optimizers)
            * len(config.experiment.seeds)
            * len(config.swap.checkpoint_labels)
            if config.swap.enabled
            else 0
        ),
        "elapsed_seconds": time.time() - started_at,
    }
    with (output / "manifest.json").open("w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
    analyze_and_plot(config, output)
    return output
