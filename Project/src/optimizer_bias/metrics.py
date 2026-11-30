from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .data import TensorSplit


@torch.no_grad()
def logits_in_batches(
    model: nn.Module,
    x: torch.Tensor,
    batch_size: int,
) -> torch.Tensor:
    model.eval()
    outputs = [
        model(x[start : start + batch_size]).detach().cpu()
        for start in range(0, x.shape[0], batch_size)
    ]
    return torch.cat(outputs)


def normalized_logits(logits: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return logits / logits.square().mean().sqrt().clamp_min(eps)


def output_distance(logits_a: torch.Tensor, logits_b: torch.Tensor) -> float:
    a = normalized_logits(logits_a.float())
    b = normalized_logits(logits_b.float())
    return float((a - b).square().mean().sqrt())


@torch.no_grad()
def loss_and_accuracy(
    model: nn.Module,
    split: TensorSplit,
    batch_size: int,
) -> tuple[float, float]:
    logits = logits_in_batches(model, split.x, batch_size)
    labels = split.y.detach().cpu()
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    accuracy = ((logits >= 0) == (labels >= 0.5)).float().mean()
    return float(loss), float(accuracy)


def prediction_disagreement(logits_a: torch.Tensor, logits_b: torch.Tensor) -> float:
    """Fraction of inputs on which the two models predict different labels."""

    return float(((logits_a >= 0) != (logits_b >= 0)).float().mean())


def input_sensitivity(
    model: nn.Module,
    split: TensorSplit,
    batch_size: int,
    feature_groups: dict[str, list[int]] | None = None,
    rotation: torch.Tensor | None = None,
    eps: float = 1e-8,
) -> dict[str, float]:
    """Input-gradient metrics of the logit, in feature coordinates.

    * input_sensitivity: E||grad f||^2 / E f^2 (scale-normalized), split into
      robust, spurious, and nuisance feature groups (same denominator).
    * jacobian_effective_rank: entropy effective rank (Roy & Vetterli, 2007)
      of the n x d matrix of input gradients; 1 for a linear function, larger
      when the function uses different input directions in different regions.
    * gradient_nonlinearity: 1 - ||E grad f||^2 / E||grad f||^2, the share of
      gradient energy that varies across inputs; 0 for a linear function.
    Both added measures are invariant to output scale and input rotation.
    """

    groups = feature_groups or {"robust": [0], "spurious": [1]}
    model.eval()
    gradients = []
    denominator = 0.0
    count = 0
    for start in range(0, split.x.shape[0], batch_size):
        x = split.x[start : start + batch_size].detach().clone()
        x.requires_grad_(True)
        logits = model(x)
        gradient = torch.autograd.grad(logits.sum(), x)[0].detach()
        if rotation is not None:
            gradient = gradient @ rotation.T
        gradients.append(gradient.double().cpu())
        denominator += float(logits.detach().square().sum())
        count += x.shape[0]
    g = torch.cat(gradients)
    denominator = max(denominator, eps)
    energy = g.square().sum(dim=0)
    robust = float(energy[groups["robust"]].sum())
    spurious = float(energy[groups["spurious"]].sum())
    total = float(energy.sum())
    singular = torch.linalg.svdvals(g)
    weights = singular / singular.sum().clamp_min(eps)
    weights = weights[weights > 0]
    effective_rank = float(torch.exp(-(weights * weights.log()).sum()))
    mean_energy = float(g.square().sum(dim=1).mean())
    nonlinearity = 1.0 - float(g.mean(dim=0).square().sum()) / max(mean_energy, eps)
    return {
        "input_sensitivity": total / denominator,
        "robust_sensitivity": robust / denominator,
        "spurious_sensitivity": spurious / denominator,
        "nuisance_sensitivity": (total - robust - spurious) / denominator,
        "mean_logit_square": denominator / max(count, 1),
        "jacobian_effective_rank": effective_rank,
        "gradient_nonlinearity": nonlinearity,
    }


def distance_to_bank(
    logits: torch.Tensor,
    bank_logits: Iterable[torch.Tensor],
) -> float:
    distances = [output_distance(logits, candidate) for candidate in bank_logits]
    if not distances:
        raise ValueError("bank must contain at least one predictor")
    return float(sum(distances) / len(distances))


def distance_to_matched_bank(
    logits: torch.Tensor,
    loss: float,
    members: Iterable[tuple[torch.Tensor, torch.Tensor]],
    relative_tolerance: float,
) -> tuple[float, int]:
    """Mean distance to bank members evaluated at the snapshot nearest `loss`.

    Each member is (train_losses[k], logits[k, n]). Members with no snapshot
    within the relative tolerance of `loss` are excluded.
    """

    distances = []
    for losses, member_logits in members:
        index = int((losses - loss).abs().argmin())
        if abs(float(losses[index]) - loss) <= relative_tolerance * abs(loss):
            distances.append(output_distance(logits, member_logits[index]))
    if not distances:
        return float("nan"), 0
    return float(sum(distances) / len(distances)), len(distances)


def top_hessian_eigenvalue(
    model: nn.Module,
    split: TensorSplit,
    iterations: int,
) -> float:
    """Estimate the largest algebraic Hessian eigenvalue by power iteration."""

    if iterations <= 0:
        return float("nan")
    model.train(False)
    parameters = [p for p in model.parameters() if p.requires_grad]
    vectors = [torch.randn_like(p) for p in parameters]
    norm = torch.sqrt(sum((v.square().sum() for v in vectors)))
    vectors = [v / norm.clamp_min(1e-12) for v in vectors]
    eigenvalue = torch.tensor(float("nan"), device=split.x.device)

    for _ in range(iterations):
        model.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(split.x), split.y)
        gradients = torch.autograd.grad(loss, parameters, create_graph=True)
        directional = sum((g * v).sum() for g, v in zip(gradients, vectors))
        products = torch.autograd.grad(directional, parameters)
        eigenvalue = sum(
            (v * p).sum() for v, p in zip(vectors, products)
        ).detach()
        product_norm = torch.sqrt(sum((p.square().sum() for p in products)))
        if float(product_norm) < 1e-12:
            return 0.0
        vectors = [(p / product_norm).detach() for p in products]
    return float(eigenvalue)


@torch.no_grad()
def balanced_copy(model: nn.Module, eps: float = 1e-12) -> nn.Module:
    """Function-preserving per-neuron rebalancing of a two-layer network.

    For hidden unit j, (W1[j], b1[j]) -> c_j (W1[j], b1[j]) and w2[j] -> w2[j]/c_j
    with c_j = sqrt(|w2[j]| / ||(W1[j], b1[j])||). For ReLU (positively
    homogeneous) and linear activations this leaves every output unchanged,
    and afterwards each unit has equal incoming and outgoing norm. Hessian
    sharpness is otherwise not invariant to these rescalings.
    """

    import copy

    balanced = copy.deepcopy(model)
    incoming = torch.cat(
        (balanced.hidden.weight, balanced.hidden.bias[:, None]), dim=1
    ).norm(dim=1)
    outgoing = balanced.output.weight[0].abs()
    scale = torch.where(
        (incoming > eps) & (outgoing > eps),
        (outgoing / incoming.clamp_min(eps)).sqrt(),
        torch.ones_like(incoming),
    )
    balanced.hidden.weight.mul_(scale[:, None])
    balanced.hidden.bias.mul_(scale)
    balanced.output.weight.div_(scale[None, :])
    return balanced


def matched_bank_metrics(
    logits: torch.Tensor,
    loss: float,
    members: Iterable[tuple[torch.Tensor, torch.Tensor]],
    relative_tolerance: float,
) -> dict[str, float]:
    """Mean output distance and prediction disagreement to bank members,
    each at the member snapshot nearest `loss` (within tolerance)."""

    distances, disagreements = [], []
    for losses, member_logits in members:
        index = int((losses - loss).abs().argmin())
        if abs(float(losses[index]) - loss) <= relative_tolerance * abs(loss):
            distances.append(output_distance(logits, member_logits[index]))
            disagreements.append(prediction_disagreement(logits, member_logits[index]))
    if not distances:
        return {"distance": float("nan"), "disagreement": float("nan"), "matched": 0}
    return {
        "distance": float(np.mean(distances)),
        "disagreement": float(np.mean(disagreements)),
        "matched": len(distances),
    }
