from __future__ import annotations

from dataclasses import dataclass, field

import torch

from .config import DataConfig


@dataclass(frozen=True)
class TensorSplit:
    x: torch.Tensor
    y: torch.Tensor
    # Sequence task only: (n, seq_len) role id of every token position
    # (see `sequence_roles`), used for feature-group sensitivities.
    roles: torch.Tensor | None = None

    def to(self, device: torch.device) -> "TensorSplit":
        roles = None if self.roles is None else self.roles.to(device)
        return TensorSplit(self.x.to(device), self.y.to(device), roles)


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
    if config.task == "sequence":
        # Role ids: 0 filler, 1 marker A, 2 marker B, 3..3+k-1 spurious, then [CLS].
        return {"robust": [1, 2], "spurious": list(range(3, 3 + config.n_spurious))}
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


def _make_sequence_split(
    n: int,
    config: DataConfig,
    correlation: float,
    generator: torch.Generator,
) -> TensorSplit:
    """Token sequences with an XOR robust signal and linear marker shortcuts.

    Token ids: fillers 0..F-1; A0, A1, B0, B1 = F..F+3; S_k+ = F+4+2k,
    S_k- = F+5+2k; [CLS] = F+4+2K, always the last token. y = s1 * s2 for
    uniform signs s1, s2; the A (B) token shows s1 (s2), each flipped with
    probability `robust_flip`, so only the XOR of the two markers predicts
    y. Each spurious marker shows y's sign with probability `correlation`.
    Markers sit at random positions among the first seq_len - 1, so the
    model must find them by content (attention), not by position.
    """

    f, k, length = config.n_filler, config.n_spurious, config.seq_len
    sign = lambda: torch.randint(0, 2, (n,), generator=generator) * 2 - 1
    s1, s2 = sign(), sign()
    y_pm = s1 * s2
    flip = lambda s: torch.where(
        torch.rand(n, generator=generator) < config.robust_flip, -s, s
    )
    shown1, shown2 = flip(s1), flip(s2)
    markers = [f + (shown1 > 0).long(), f + 2 + (shown2 > 0).long()]
    for index in range(k):
        agrees = torch.rand(n, generator=generator) < correlation
        positive = torch.where(agrees, y_pm, -y_pm) > 0
        markers.append(f + 4 + 2 * index + (~positive).long())
    tokens = torch.randint(0, f, (n, length), generator=generator)
    roles = torch.zeros(n, length, dtype=torch.long)
    positions = torch.rand(n, length - 1, generator=generator).argsort(dim=1)
    rows = torch.arange(n)
    for role, marker in enumerate(markers, start=1):
        tokens[rows, positions[:, role - 1]] = marker
        roles[rows, positions[:, role - 1]] = role
    tokens[:, -1] = f + 4 + 2 * k
    roles[:, -1] = 3 + k
    return TensorSplit(x=tokens, y=((y_pm + 1) / 2).float(), roles=roles)


def make_data(config: DataConfig) -> DataBundle:
    """Create fixed train, in-distribution, and shifted binary datasets.

    Feature 0 is robust. Feature 1 is spurious. Remaining features are nuisance.
    Standardization uses training statistics only.
    """

    generator = torch.Generator().manual_seed(config.seed)
    if config.task == "sequence":
        splits = [
            _make_sequence_split(n, config, correlation, generator)
            for n, correlation in (
                (config.n_train, config.train_spurious_correlation),
                (config.n_validation, config.train_spurious_correlation),
                (config.n_test, config.train_spurious_correlation),
                (config.n_shifted, config.shifted_spurious_correlation),
            )
        ]
        return DataBundle(
            *splits,
            mean=torch.zeros(1),
            scale=torch.ones(1),
            feature_groups=feature_groups(config),
        )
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
