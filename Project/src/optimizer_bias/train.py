from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config
from .data import DataBundle, TensorSplit, make_batch_schedule
from .metrics import loss_and_accuracy
from .models import TwoLayerClassifier
from .optimizers import make_optimizer

@dataclass
class TrainingResult:
    trajectory: list[dict[str, Any]]
    checkpoints: dict[str, dict[str, Any]]
    # (train_loss, state_dict) pairs at least `reference_spacing` apart in
    # relative loss, used to compare continuations with this run at their loss.
    reference: list[tuple[float, dict[str, torch.Tensor]]]


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)


def split_to_device(split: TensorSplit, device: torch.device) -> TensorSplit:
    return TensorSplit(x=split.x.to(device), y=split.y.to(device))


def bundle_to_device(data: DataBundle, device: torch.device) -> DataBundle:
    return DataBundle(
        train=split_to_device(data.train, device),
        validation=split_to_device(data.validation, device),
        test=split_to_device(data.test, device),
        shifted=split_to_device(data.shifted, device),
        mean=data.mean.to(device),
        scale=data.scale.to(device),
        feature_groups=data.feature_groups,
        rotation=None if data.rotation is None else data.rotation.to(device),
    )


def cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def _evaluate_step(
    model: TwoLayerClassifier,
    data: DataBundle,
    batch_size: int,
    step: int,
) -> dict[str, float | int]:
    train_loss, train_accuracy = loss_and_accuracy(
        model, data.train, batch_size
    )
    validation_loss, validation_accuracy = loss_and_accuracy(
        model, data.validation, batch_size
    )
    return {
        "step": step,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
    }


def _select_checkpoints(
    snapshots: list[tuple[dict[str, Any], dict[str, torch.Tensor]]],
    targets: dict[str, float],
    relative_tolerance: float,
) -> dict[str, dict[str, Any]]:
    selected: dict[str, dict[str, Any]] = {}
    for label, target in targets.items():
        record, state = min(
            snapshots,
            key=lambda item: abs(float(item[0]["train_loss"]) - target),
        )
        error = abs(float(record["train_loss"]) - target)
        selected[label] = {
            "state_dict": state,
            "record": copy.deepcopy(record),
            "target_loss": target,
            "relative_error": error / max(abs(target), 1e-12),
            "within_tolerance": error
            <= relative_tolerance * max(abs(target), 1e-12),
        }
    return selected


def _thin_by_loss(
    snapshots: list[tuple[dict[str, Any], dict[str, torch.Tensor]]],
    relative_spacing: float,
) -> list[tuple[float, dict[str, torch.Tensor]]]:
    kept: list[tuple[float, dict[str, torch.Tensor]]] = []
    for record, state in snapshots:
        loss = float(record["train_loss"])
        if not kept or abs(loss - kept[-1][0]) >= relative_spacing * kept[-1][0]:
            kept.append((loss, state))
    last_record, last_state = snapshots[-1]
    if kept[-1][1] is not last_state:
        kept.append((float(last_record["train_loss"]), last_state))
    return kept


def train_base_model(
    config: Config,
    data: DataBundle,
    optimizer_name: str,
    seed: int,
    device: torch.device,
) -> TrainingResult:
    """Train one bank member and select snapshots nearest common loss targets."""

    seed_everything(seed, config.experiment.deterministic)
    model = TwoLayerClassifier(config.data.input_dim, config.model).to(device)
    optimizer = make_optimizer(optimizer_name, model, config.training)
    schedule = make_batch_schedule(
        n_examples=data.train.x.shape[0],
        batch_size=config.training.batch_size,
        steps=config.training.steps,
        seed=seed + 10_000,
    )

    trajectory: list[dict[str, Any]] = []
    snapshots: list[tuple[dict[str, Any], dict[str, torch.Tensor]]] = []

    def save_evaluation(step: int) -> None:
        record = _evaluate_step(
            model,
            data,
            config.analysis.metric_batch_size,
            step,
        )
        record.update({"optimizer": optimizer_name, "seed": seed})
        trajectory.append(record)
        snapshots.append((record, cpu_state_dict(model)))

    save_evaluation(0)
    model.train()
    for step, cpu_indices in enumerate(schedule, start=1):
        indices = cpu_indices.to(device)
        optimizer.zero_grad()
        logits = model(data.train.x[indices])
        loss = F.binary_cross_entropy_with_logits(
            logits, data.train.y[indices]
        )
        loss.backward()
        optimizer.step()
        if step % config.training.eval_every == 0 or step == config.training.steps:
            save_evaluation(step)
            model.train()

    checkpoints = _select_checkpoints(
        snapshots,
        config.training.target_losses,
        config.training.matched_loss_relative_tolerance,
    )
    return TrainingResult(
        trajectory=trajectory,
        checkpoints=checkpoints,
        reference=_thin_by_loss(snapshots, config.training.reference_spacing),
    )


def continue_from_checkpoint(
    config: Config,
    data: DataBundle,
    state_dict: dict[str, torch.Tensor],
    optimizer_name: str,
    seed: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Continue a model with fresh optimizer state and a fixed batch schedule."""

    seed_everything(seed, config.experiment.deterministic)
    model = TwoLayerClassifier(config.data.input_dim, config.model).to(device)
    model.load_state_dict(state_dict)
    optimizer = make_optimizer(optimizer_name, model, config.training)
    schedule = make_batch_schedule(
        n_examples=data.train.x.shape[0],
        batch_size=config.training.batch_size,
        steps=config.swap.steps,
        seed=seed,
    )

    records: list[dict[str, Any]] = []

    def save_evaluation(step: int) -> None:
        record = _evaluate_step(
            model,
            data,
            config.analysis.metric_batch_size,
            step,
        )
        record["state_dict"] = cpu_state_dict(model)
        records.append(record)

    save_evaluation(0)
    model.train()
    for step, cpu_indices in enumerate(schedule, start=1):
        indices = cpu_indices.to(device)
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            model(data.train.x[indices]),
            data.train.y[indices],
        )
        loss.backward()
        optimizer.step()
        if step % config.swap.eval_every == 0 or step == config.swap.steps:
            save_evaluation(step)
            model.train()
    return records


def continue_to_losses(
    config: Config,
    data: DataBundle,
    state_dict: dict[str, torch.Tensor],
    optimizer_name: str,
    seed: int,
    device: torch.device,
    target_losses: list[float],
) -> list[dict[str, Any] | None]:
    """Continue with fresh optimizer state until train loss reaches each target.

    The full training loss is evaluated after every step. For each target the
    first step with train loss <= target is recorded (with its state). A target
    not reached within `swap.max_steps` yields None. The minibatch schedule is
    fixed by `seed`, so all continuation optimizers see the same batches.
    """

    seed_everything(seed, config.experiment.deterministic)
    model = TwoLayerClassifier(config.data.input_dim, config.model).to(device)
    model.load_state_dict(state_dict)
    optimizer = make_optimizer(optimizer_name, model, config.training)
    schedule = make_batch_schedule(
        n_examples=data.train.x.shape[0],
        batch_size=config.training.batch_size,
        steps=config.swap.max_steps,
        seed=seed,
    )
    batch_size = config.analysis.metric_batch_size
    results: list[dict[str, Any] | None] = [None] * len(target_losses)
    pending = set(range(len(target_losses)))
    start_loss, _ = loss_and_accuracy(model, data.train, batch_size)

    def capture(step: int, train_loss: float) -> None:
        for index in sorted(pending):
            if train_loss <= target_losses[index]:
                record = _evaluate_step(model, data, batch_size, step)
                record["target_train_loss"] = target_losses[index]
                record["start_train_loss"] = start_loss
                record["state_dict"] = cpu_state_dict(model)
                results[index] = record
                pending.discard(index)

    capture(0, start_loss)
    model.train()
    for step, cpu_indices in enumerate(schedule, start=1):
        if not pending:
            break
        indices = cpu_indices.to(device)
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(
            model(data.train.x[indices]),
            data.train.y[indices],
        )
        loss.backward()
        optimizer.step()
        train_loss, _ = loss_and_accuracy(model, data.train, batch_size)
        capture(step, train_loss)
        model.train()
    return results
