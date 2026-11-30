from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .config import DataConfig


@dataclass(frozen=True)
class TensorSplit:
    x: torch.Tensor
    y: torch.Tensor

    def to(self, device: torch.device) -> "TensorSplit":
        return TensorSplit(self.x.to(device), self.y.to(device))


@dataclass(frozen=True)
class DataBundle:
    train: TensorSplit
    validation: TensorSplit
    test: TensorSplit
    shifted: TensorSplit
    mean: torch.Tensor
    scale: torch.Tensor
    # Indices of each feature group in feature coordinates (before rotation).
    feature_groups: dict[str, list[int]] = field(
        default_factory=lambda: {"robust": [0], "spurious": [1]}
    )
    # Orthogonal Q with x_observed = x_feature @ Q, or None.
    rotation: torch.Tensor | None = None

    def split(self, name: str) -> TensorSplit:
        if name not in {"train", "validation", "test", "shifted"}:
            raise KeyError(f"unknown split: {name}")
        return getattr(self, name)


def feature_groups(config: DataConfig) -> dict[str, list[int]]:
    if config.task == "hard":
        spurious = list(range(2, 2 + config.n_spurious))
        return {"robust": [0, 1], "spurious": spurious}
    return {"robust": [0], "spurious": [1]}


def _make_hard_split(
    n: int,
    config: DataConfig,
    correlation: float,
    generator: torch.Generator,
) -> TensorSplit:
    """XOR robust signal plus independent linear spurious features.

    s1, s2 are uniform signs and y = s1 * s2. Robust coordinates are
    r_i = robust_strength * s_i + robust_noise * N(0, 1), so only their
    product predicts y (a linear model cannot use them). Each spurious
    coordinate carries y's sign with probability `correlation`, independently.
    """

    s1 = torch.randint(0, 2, (n,), generator=generator, dtype=torch.float32) * 2 - 1
    s2 = torch.randint(0, 2, (n,), generator=generator, dtype=torch.float32) * 2 - 1
    y_pm = s1 * s2
    robust = torch.stack(
        [
            config.robust_strength * s1 + config.robust_noise * torch.randn(n, generator=generator),
            config.robust_strength * s2 + config.robust_noise * torch.randn(n, generator=generator),
        ],
        dim=1,
    )
    agrees = torch.rand(n, config.n_spurious, generator=generator) < correlation
    signs = torch.where(agrees, y_pm[:, None], -y_pm[:, None])
    spurious = config.spurious_strength * signs + config.spurious_noise * torch.randn(
        n, config.n_spurious, generator=generator
    )
    nuisance = config.nuisance_noise * torch.randn(
        n, config.input_dim - 2 - config.n_spurious, generator=generator
    )
    x = torch.cat((robust, spurious, nuisance), dim=1)
    return TensorSplit(x=x, y=(y_pm + 1.0) / 2.0)


def _make_split(
    n: int,
    config: DataConfig,
    correlation: float,
    generator: torch.Generator,
) -> TensorSplit:
    if config.task == "hard":
        return _make_hard_split(n, config, correlation, generator)
    y_pm = (
        torch.randint(0, 2, (n,), generator=generator, dtype=torch.float32) * 2.0
        - 1.0
    )
    robust = (
        config.robust_strength * y_pm
        + config.robust_noise * torch.randn(n, generator=generator)
    )
    agrees = torch.rand(n, generator=generator) < correlation
    spurious_sign = torch.where(agrees, y_pm, -y_pm)
    spurious = (
        config.spurious_strength * spurious_sign
        + config.spurious_noise * torch.randn(n, generator=generator)
    )
    nuisance = config.nuisance_noise * torch.randn(
        n, config.input_dim - 2, generator=generator
    )
    x = torch.cat((robust[:, None], spurious[:, None], nuisance), dim=1)
    y = (y_pm + 1.0) / 2.0
    return TensorSplit(x=x, y=y)


def make_data(config: DataConfig) -> DataBundle:
    """Create fixed train, in-distribution, and shifted binary datasets.

    Feature 0 is robust. Feature 1 is spurious. Remaining features are nuisance.
    Standardization uses training statistics only.
    """

    generator = torch.Generator().manual_seed(config.seed)
    train = _make_split(
        config.n_train,
        config,
        config.train_spurious_correlation,
        generator,
    )
    validation = _make_split(
        config.n_validation,
        config,
        config.train_spurious_correlation,
        generator,
    )
    test = _make_split(
        config.n_test,
        config,
        config.train_spurious_correlation,
        generator,
    )
    shifted = _make_split(
        config.n_shifted,
        config,
        config.shifted_spurious_correlation,
        generator,
    )

    mean = train.x.mean(dim=0)
    scale = train.x.std(dim=0).clamp_min(1e-6)

    rotation = None
    if config.rotate_inputs:
        rotation_generator = torch.Generator().manual_seed(config.seed + 7919)
        rotation, _ = torch.linalg.qr(
            torch.randn(config.input_dim, config.input_dim, generator=rotation_generator)
        )

    def standardize(split: TensorSplit) -> TensorSplit:
        x = (split.x - mean) / scale
        if rotation is not None:
            x = x @ rotation
        return TensorSplit(x, split.y)

    return DataBundle(
        train=standardize(train),
        validation=standardize(validation),
        test=standardize(test),
        shifted=standardize(shifted),
        mean=mean,
        scale=scale,
        feature_groups=feature_groups(config),
        rotation=rotation,
    )


def make_batch_schedule(
    n_examples: int,
    batch_size: int,
    steps: int,
    seed: int,
) -> list[torch.Tensor]:
    """Generate a deterministic sequence of minibatch indices."""

    generator = torch.Generator().manual_seed(seed)
    batches: list[torch.Tensor] = []
    permutation = torch.empty(0, dtype=torch.long)
    cursor = 0
    for _ in range(steps):
        if cursor + batch_size > permutation.numel():
            permutation = torch.randperm(n_examples, generator=generator)
            cursor = 0
        batch = permutation[cursor : cursor + batch_size]
        if batch.numel() < batch_size:
            extra = torch.randperm(n_examples, generator=generator)[
                : batch_size - batch.numel()
            ]
            batch = torch.cat((batch, extra))
        batches.append(batch)
        cursor += batch_size
    return batches
