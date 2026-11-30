from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "optimizer_bias"
    output_dir: str = "outputs/default"
    device: str = "auto"
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    deterministic: bool = True


@dataclass(frozen=True)
class DataConfig:
    seed: int = 520
    n_train: int = 4096
    n_validation: int = 2048
    n_test: int = 2048
    n_shifted: int = 2048
    input_dim: int = 20
    robust_strength: float = 1.0
    spurious_strength: float = 1.5
    robust_noise: float = 1.0
    spurious_noise: float = 0.5
    nuisance_noise: float = 1.0
    train_spurious_correlation: float = 0.95
    shifted_spurious_correlation: float = 0.0
    # "simple": one linear robust feature (0) and one spurious feature (1).
    # "hard": nonlinear (XOR) robust signal on features 0-1, `n_spurious`
    #   independent linear spurious features, and the rest nuisance.
    task: str = "simple"
    n_spurious: int = 1
    # Apply a fixed random orthogonal rotation (seeded by `seed`) to the
    # standardized inputs, so no feature is aligned with an input axis.
    rotate_inputs: bool = False
    # "sequence" task only (token inputs for the GPT-style model): sequences of
    # `seq_len` tokens ending in a [CLS] token. Robust signal: XOR of two
    # binary marker tokens (A0/A1, B0/B1) at random positions; each marker is
    # flipped with probability `robust_flip`. Shortcut: `n_spurious` marker
    # tokens (S_k+ / S_k-) at random positions agreeing with y with the
    # train/shifted correlation. Remaining positions: `n_filler` filler tokens.
    seq_len: int = 16
    n_filler: int = 48
    robust_flip: float = 0.03

    def __post_init__(self) -> None:
        if self.task not in {"simple", "hard", "sequence"}:
            raise ValueError("data.task must be 'simple', 'hard' or 'sequence'")
        for value in (
            self.train_spurious_correlation,
            self.shifted_spurious_correlation,
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError("spurious correlations must be in [0, 1]")
        if self.task == "sequence":
            if self.n_spurious < 1 or self.seq_len < 2 + self.n_spurious + 1:
                raise ValueError("seq_len too small for the requested markers")
            if self.n_filler < 1 or not 0.0 <= self.robust_flip < 0.5:
                raise ValueError("need n_filler >= 1 and 0 <= robust_flip < 0.5")
            return
        n_signal = (2 if self.task == "hard" else 1) + self.n_spurious
        if self.n_spurious < 1 or self.input_dim < n_signal:
            raise ValueError("input_dim too small for the requested features")
        if self.task == "simple" and self.n_spurious != 1:
            raise ValueError("task 'simple' has exactly one spurious feature")


@dataclass(frozen=True)
class ModelConfig:
    # "mlp": the depth-two classifier. "gpt": a small pre-LayerNorm causal
    # transformer (GPT-2 style) reading a scalar logit at the last position.
    architecture: str = "mlp"
    hidden_dim: int = 128
    activation: str = "relu"
    n_layer: int = 2
    n_head: int = 4
    d_model: int = 64

    def __post_init__(self) -> None:
        if self.architecture not in {"mlp", "gpt"}:
            raise ValueError("model.architecture must be 'mlp' or 'gpt'")
        if self.architecture == "mlp" and self.activation not in {"relu", "linear"}:
            raise ValueError("activation must be 'relu' or 'linear'")
        if self.architecture == "gpt":
            if self.n_layer < 1 or self.n_head < 1 or self.d_model % self.n_head:
                raise ValueError("need n_layer >= 1 and d_model divisible by n_head")


@dataclass(frozen=True)
class TrainingConfig:
    optimizers: list[str] = field(
        default_factory=lambda: ["sgd", "adam", "muon"]
    )
    steps: int = 1500
    batch_size: int = 256
    eval_every: int = 25
    target_losses: dict[str, float] = field(
        default_factory=lambda: {"early": 0.55, "middle": 0.35, "late": 0.20}
    )
    matched_loss_relative_tolerance: float = 0.05
    reference_spacing: float = 0.01
    auxiliary_lr: float = 0.01
    # Optimizer for the auxiliary parameters (shared by every condition):
    # "sgd" (momentum SGD, the original design) or "adam".
    auxiliary_optimizer: str = "sgd"
    weight_decay: float = 0.0
    learning_rates: dict[str, float] = field(
        default_factory=lambda: {"sgd": 0.05, "adam": 0.003, "muon": 0.02}
    )
    momentum: float = 0.9
    muon_ns_steps: int = 5

    def __post_init__(self) -> None:
        supported = {"sgd", "adam", "muon"}
        unknown = set(self.optimizers) - supported
        if unknown:
            raise ValueError(f"unsupported optimizers: {sorted(unknown)}")
        if self.auxiliary_optimizer not in {"sgd", "adam"}:
            raise ValueError("auxiliary_optimizer must be 'sgd' or 'adam'")
        missing = set(self.optimizers) - set(self.learning_rates)
        if missing:
            raise ValueError(f"missing learning rates for: {sorted(missing)}")
        if self.steps <= 0 or self.batch_size <= 0 or self.eval_every <= 0:
            raise ValueError("steps, batch_size, and eval_every must be positive")
        if not 0.0 < self.reference_spacing < self.matched_loss_relative_tolerance:
            raise ValueError(
                "reference_spacing must be positive and below "
                "matched_loss_relative_tolerance"
            )


@dataclass(frozen=True)
class SwapConfig:
    enabled: bool = True
    steps: int = 300
    eval_every: int = 10
    source_optimizers: list[str] = field(
        default_factory=lambda: ["sgd", "adam", "muon"]
    )
    target_optimizers: list[str] = field(
        default_factory=lambda: ["sgd", "adam", "muon"]
    )
    checkpoint_labels: list[str] = field(
        default_factory=lambda: ["early", "middle", "late"]
    )
    # "fixed_steps": score each branch along a 300-step trajectory (original).
    # "fixed_loss": train every branch (control and switched) until its train
    # loss first falls to fraction * checkpoint loss, and compare branches and
    # banks at that common loss. Every branch then performs the same relative
    # descent, so pairs and checkpoints are comparable. The first fraction is
    # the primary, pre-specified analysis.
    scoring: str = "fixed_steps"
    loss_fractions: list[float] = field(default_factory=lambda: [0.9])
    max_steps: int = 3000

    def __post_init__(self) -> None:
        if self.scoring not in {"fixed_steps", "fixed_loss"}:
            raise ValueError("swap.scoring must be 'fixed_steps' or 'fixed_loss'")
        if any(not 0.0 < f < 1.0 for f in self.loss_fractions):
            raise ValueError("swap.loss_fractions must lie in (0, 1)")


@dataclass(frozen=True)
class AnalysisConfig:
    evaluation_split: str = "test"
    bootstrap_samples: int = 2000
    confidence_level: float = 0.95
    hessian_power_iterations: int = 12
    hessian_samples: int = 512
    metric_batch_size: int = 512
    # Exclude bank members that share the source seed (same initialization
    # and batch order) from every bank, not only the source optimizer's bank.
    exclude_shared_seed: bool = True
    # Compute Hessian at every checkpoint instead of only "late".
    hessian_all_checkpoints: bool = True


@dataclass(frozen=True)
class Config:
    experiment: ExperimentConfig
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    swap: SwapConfig
    analysis: AnalysisConfig

    def __post_init__(self) -> None:
        sequence = self.data.task == "sequence"
        if sequence != (self.model.architecture == "gpt"):
            raise ValueError("data.task 'sequence' requires model.architecture 'gpt' and vice versa")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path) -> Config:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return Config(
        experiment=ExperimentConfig(**raw.get("experiment", {})),
        data=DataConfig(**raw.get("data", {})),
        model=ModelConfig(**raw.get("model", {})),
        training=TrainingConfig(**raw.get("training", {})),
        swap=SwapConfig(**raw.get("swap", {})),
        analysis=AnalysisConfig(**raw.get("analysis", {})),
    )
