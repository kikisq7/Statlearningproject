from __future__ import annotations

from collections.abc import Callable, Iterable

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
    if split.roles is not None:
        return sequence_input_sensitivity(model, split, batch_size, groups, eps)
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


def _gradient_summaries(g: torch.Tensor, eps: float) -> tuple[float, float]:
    """Entropy effective rank and nonlinearity of an n x p gradient matrix."""

    singular = torch.linalg.svdvals(g)
    weights = singular / singular.sum().clamp_min(eps)
    weights = weights[weights > 0]
    effective_rank = float(torch.exp(-(weights * weights.log()).sum()))
    mean_energy = float(g.square().sum(dim=1).mean())
    nonlinearity = 1.0 - float(g.mean(dim=0).square().sum()) / max(mean_energy, eps)
    return effective_rank, nonlinearity


def sequence_input_sensitivity(
    model: nn.Module,
    split: TensorSplit,
    batch_size: int,
    groups: dict[str, list[int]],
    eps: float = 1e-8,
) -> dict[str, float]:
    """Input-gradient metrics for token inputs, taken w.r.t. the input
    embeddings (token + position) of every position.

    Sensitivities sum gradient energy over the positions holding each role
    (robust markers, spurious markers, the rest), normalized by E f^2 as in
    the vector case. Markers sit at random positions, so for effective rank
    and nonlinearity the gradients are aligned by role: one d-dim block per
    marker role, one for [CLS], and one pooled (summed) over filler
    positions. Nonlinearity is 0 for a function that is affine in the
    embeddings and treats positions alike (e.g. a readout of mean-pooled
    embeddings), and effective rank is then 1.
    """

    model.eval()
    n_roles = int(split.roles.max()) + 1
    energy = torch.zeros(n_roles, dtype=torch.float64)
    aligned = []
    denominator = 0.0
    count = 0
    for start in range(0, split.x.shape[0], batch_size):
        tokens = split.x[start : start + batch_size]
        roles = split.roles[start : start + batch_size].cpu()
        h = model.embed(tokens).detach().clone().requires_grad_(True)
        logits = model.forward_embeddings(h)
        # float64 on the CPU: MPS has no float64.
        g = torch.autograd.grad(logits.sum(), h)[0].detach().cpu().double()
        one_hot = torch.nn.functional.one_hot(roles, n_roles).double()
        per_role = torch.einsum("btr,btd->brd", one_hot, g)
        energy += torch.einsum("btr,bt->r", one_hot, g.square().sum(-1))
        aligned.append(per_role.reshape(g.shape[0], -1))
        denominator += float(logits.detach().square().sum())
        count += tokens.shape[0]
    denominator = max(denominator, eps)
    robust = float(energy[groups["robust"]].sum())
    spurious = float(energy[groups["spurious"]].sum())
    total = float(energy.sum())
    effective_rank, nonlinearity = _gradient_summaries(torch.cat(aligned), eps)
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

    def hessian_vector_product(vectors: list[torch.Tensor]) -> list[torch.Tensor]:
        model.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(model(split.x), split.y)
        gradients = torch.autograd.grad(loss, parameters, create_graph=True)
        directional = sum((g * v).sum() for g, v in zip(gradients, vectors))
        return list(torch.autograd.grad(directional, parameters))

    return largest_algebraic_eigenvalue(
        hessian_vector_product, [p.detach() for p in parameters], iterations
    )


def _power_iteration(
    operator: Callable[[list[torch.Tensor]], list[torch.Tensor]],
    like: list[torch.Tensor],
    iterations: int,
) -> float:
    """Rayleigh quotient after power iteration: the largest-|.| eigenvalue."""

    vectors = [torch.randn_like(p) for p in like]
    norm = torch.sqrt(sum((v.square().sum() for v in vectors)))
    vectors = [v / norm.clamp_min(1e-12) for v in vectors]
    eigenvalue = float("nan")
    for _ in range(iterations):
        products = operator(vectors)
        eigenvalue = float(
            sum((v * p).sum() for v, p in zip(vectors, products)).detach()
        )
        product_norm = torch.sqrt(sum((p.square().sum() for p in products)))
        if float(product_norm) < 1e-12:
            return 0.0
        vectors = [(p / product_norm).detach() for p in products]
    return eigenvalue


def largest_algebraic_eigenvalue(
    operator: Callable[[list[torch.Tensor]], list[torch.Tensor]],
    like: list[torch.Tensor],
    iterations: int,
) -> float:
    """Largest algebraic eigenvalue of a symmetric operator.

    Plain power iteration converges to the eigenvalue of largest magnitude,
    which is negative when the most negative eigenvalue dominates (common for
    non-convex losses away from a minimum). A positive dominant eigenvalue is
    already the largest algebraic one and is returned unchanged, so earlier
    positive estimates are reproduced exactly. Otherwise the largest
    algebraic eigenvalue is found with Lanczos (scipy ``eigsh``,
    ``which="LA"``). A shifted second power iteration is not used: when
    |lambda_min| >> lambda_max its convergence ratio is close to 1 and a few
    iterations return roughly the mean eigenvalue instead.
    """

    dominant = _power_iteration(operator, like, iterations)
    if not dominant < 0:  # positive, zero, or nan
        return dominant


    from scipy.sparse.linalg import LinearOperator, eigsh

    sizes = [p.numel() for p in like]

    def matvec(flat: np.ndarray) -> np.ndarray:
        chunks = torch.from_numpy(np.ascontiguousarray(flat).ravel()).split(sizes)
        vectors = [
            c.to(device=p.device, dtype=p.dtype).view_as(p)
            for c, p in zip(chunks, like)
        ]
        products = operator(vectors)
        return torch.cat(
            [q.detach().reshape(-1).to("cpu", torch.float64) for q in products]
        ).numpy()

    total = sum(sizes)
    start = torch.cat([torch.randn_like(p).reshape(-1).cpu() for p in like])
    values = eigsh(
        LinearOperator((total, total), matvec=matvec, dtype=np.float64),
        k=1,
        which="LA",
        v0=start.double().numpy(),
        tol=1e-4,
        maxiter=max(50, 10 * iterations),
        return_eigenvectors=False,
    )
    return float(values[0])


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
