from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import nn

from .config import TrainingConfig
from .models import TwoLayerClassifier


@torch.no_grad()
def zeroth_power_newton_schulz(
    matrix: torch.Tensor,
    steps: int = 5,
    eps: float = 1e-7,
) -> torch.Tensor:
    """Approximate the polar factor UV^T without an SVD.

    This is the quintic Newton--Schulz iteration used by the reference Muon
    implementation. Computation stays in float32 for CPU/MPS compatibility.
    """

    if matrix.ndim != 2:
        raise ValueError("Muon orthogonalization requires a matrix")
    x = matrix.float()
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / x.norm().clamp_min(eps)
    a, b, c = 3.4445, -4.7750, 2.0315
    for _ in range(steps):
        gram = x @ x.T
        correction = b * gram + c * (gram @ gram)
        x = a * x + correction @ x
    if transposed:
        x = x.T
    return x.to(dtype=matrix.dtype)


class Muon(torch.optim.Optimizer):
    """Muon for 2D parameters with momentum and Newton--Schulz updates."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
    ) -> None:
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "weight_decay": weight_decay,
            "ns_steps": ns_steps,
        }
        super().__init__(params, defaults)
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.ndim != 2:
                    raise ValueError("Muon accepts only 2D matrix parameters")

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                state = self.state[parameter]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(gradient)
                buffer = state["momentum_buffer"]
                buffer.mul_(group["momentum"]).add_(
                    gradient, alpha=1.0 - group["momentum"]
                )
                # Nesterov-style interpolation used by the reference algorithm.
                update = gradient.lerp(buffer, group["momentum"])
                update = zeroth_power_newton_schulz(
                    update,
                    steps=group["ns_steps"],
                )
                aspect_scale = max(
                    1.0,
                    parameter.shape[0] / parameter.shape[1],
                ) ** 0.5
                if group["weight_decay"]:
                    parameter.mul_(1.0 - group["lr"] * group["weight_decay"])
                parameter.add_(
                    update,
                    alpha=-group["lr"] * aspect_scale,
                )
        return loss


class CompositeOptimizer:
    """Optimizer-under-study for W1 plus common SGD for all auxiliaries."""

    def __init__(
        self,
        primary: torch.optim.Optimizer,
        auxiliary: torch.optim.Optimizer,
    ) -> None:
        self.primary = primary
        self.auxiliary = auxiliary

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.primary.zero_grad(set_to_none=set_to_none)
        self.auxiliary.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        self.primary.step()
        self.auxiliary.step()


def make_optimizer(
    name: str,
    model: TwoLayerClassifier,
    config: TrainingConfig,
) -> CompositeOptimizer:
    primary_parameters = model.primary_parameters()
    auxiliary_parameters = model.auxiliary_parameters()
    lr = config.learning_rates[name]

    if name == "sgd":
        primary = torch.optim.SGD(
            primary_parameters,
            lr=lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    elif name == "adam":
        primary = torch.optim.Adam(
            primary_parameters,
            lr=lr,
            weight_decay=config.weight_decay,
        )
    elif name == "muon":
        primary = Muon(
            primary_parameters,
            lr=lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
            ns_steps=config.muon_ns_steps,
        )
    else:
        raise ValueError(f"unsupported optimizer: {name}")

    if config.auxiliary_optimizer == "adam":
        auxiliary = torch.optim.Adam(
            auxiliary_parameters,
            lr=config.auxiliary_lr,
            weight_decay=config.weight_decay,
        )
    else:
        auxiliary = torch.optim.SGD(
            auxiliary_parameters,
            lr=config.auxiliary_lr,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
        )
    return CompositeOptimizer(primary, auxiliary)
