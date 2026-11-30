from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch import nn

from optimizer_bias.config import DataConfig, ModelConfig, load_config
from optimizer_bias.data import TensorSplit, make_data
from optimizer_bias.experiment import run_experiment
from optimizer_bias.metrics import input_sensitivity, top_hessian_eigenvalue
from optimizer_bias.models import GPTClassifier, build_model, sequence_vocab_size
from optimizer_bias.optimizers import make_optimizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sequence_data(**overrides) -> DataConfig:
    values = dict(task="sequence", n_train=4000, n_validation=64, n_test=64, n_shifted=4000,
                  n_spurious=3, train_spurious_correlation=0.9, shifted_spurious_correlation=0.5)
    values.update(overrides)
    return DataConfig(**values)


def test_sequence_task_requires_gpt_and_vice_versa() -> None:
    config = load_config(PROJECT_ROOT / "configs/gpt_small.yaml")
    with pytest.raises(ValueError):
        replace(config, model=ModelConfig())
    with pytest.raises(ValueError):
        replace(config, data=DataConfig())


def test_sequence_data_layout_and_signals() -> None:
    config = _sequence_data(robust_flip=0.0)
    data = make_data(config)
    f, k = config.n_filler, config.n_spurious
    x, y, roles = data.train.x, data.train.y, data.train.roles
    assert x.shape == (4000, config.seq_len) and x.max() < sequence_vocab_size(f, k)
    assert (x[:, -1] == f + 4 + 2 * k).all()
    for role in range(1, 3 + k):  # each marker role appears exactly once
        assert ((roles == role).sum(dim=1) == 1).all()
    # Robust XOR rule is exact without flips.
    s1 = torch.where((x == f + 1).any(1), 1, -1)
    s2 = torch.where((x == f + 3).any(1), 1, -1)
    assert torch.equal(((s1 * s2) > 0).float(), y)
    # Markers are not at fixed positions.
    a_position = (roles == 1).float().argmax(dim=1)
    assert a_position.unique().numel() == config.seq_len - 1

    def spurious_agreement(split):
        positive = (split.x == f + 4).any(1)
        return float((positive.float() == split.y).float().mean())

    assert abs(spurious_agreement(data.train) - 0.9) < 0.03
    assert abs(spurious_agreement(data.shifted) - 0.5) < 0.03


def test_gpt_parameter_partition_and_optimizers() -> None:
    config = load_config(PROJECT_ROOT / "configs/gpt_small.yaml")
    model = build_model(config)
    primary = model.primary_parameters()
    auxiliary = model.auxiliary_parameters()
    assert all(p.ndim == 2 for p in primary)
    assert len(primary) == 6 * config.model.n_layer
    ids = [id(p) for p in primary + auxiliary]
    assert len(ids) == len(set(ids)) == len(list(model.parameters()))
    auxiliary_ids = {id(p) for p in auxiliary}
    assert id(model.token_embedding.weight) in auxiliary_ids and id(model.output.weight) in auxiliary_ids
    data = make_data(replace(config.data, n_train=64, n_validation=8, n_test=8, n_shifted=8))
    for name in ("sgd", "adam", "muon"):
        optimizer = make_optimizer(name, model, config.training)
        assert isinstance(optimizer.auxiliary, torch.optim.Adam)
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(model(data.train.x), data.train.y)
        loss.backward()
        optimizer.step()
        assert all(torch.isfinite(p).all() for p in model.parameters())


def test_gpt_is_causal_and_reads_last_token() -> None:
    torch.manual_seed(0)
    model = GPTClassifier(20, 6, ModelConfig(architecture="gpt", n_layer=2, n_head=2, d_model=16)).eval()
    tokens = torch.randint(0, 20, (3, 6))
    h = model.embed(tokens)
    out = h
    for block in model.blocks:
        out = block(out)
    changed = tokens.clone()
    changed[:, -1] = (changed[:, -1] + 1) % 20
    out2 = model.embed(changed)
    for block in model.blocks:
        out2 = block(out2)
    # Changing the last token leaves every earlier position unchanged.
    assert torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-6)
    assert not torch.allclose(model(tokens), model(changed))


class _MeanPoolLinear(nn.Module):
    """f = w . mean_t(E[token_t]): affine in the embeddings, position-symmetric."""

    def __init__(self, vocab: int, d: int) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab, d)
        self.w = nn.Parameter(torch.randn(d))

    def embed(self, tokens):
        return self.token_embedding(tokens)

    def forward_embeddings(self, h):
        return h.mean(dim=1) @ self.w

    def forward(self, tokens):
        return self.forward_embeddings(self.embed(tokens))


def test_sequence_complexity_metrics_are_trivial_for_pooled_linear_model() -> None:
    config = _sequence_data(n_train=64, n_test=300, n_shifted=8)
    data = make_data(config)
    torch.manual_seed(0)
    model = _MeanPoolLinear(sequence_vocab_size(config.n_filler, config.n_spurious), 8)
    metrics = input_sensitivity(model, data.test, 128, data.feature_groups)
    assert abs(metrics["gradient_nonlinearity"]) < 1e-9
    assert abs(metrics["jacobian_effective_rank"] - 1.0) < 1e-6
    # Every position has the same gradient, so energy splits by token count.
    total = metrics["input_sensitivity"]
    assert abs(metrics["robust_sensitivity"] / total - 2 / config.seq_len) < 1e-9
    assert abs(metrics["spurious_sensitivity"] / total - 3 / config.seq_len) < 1e-9


def test_gpt_hessian_power_iteration_runs() -> None:
    config = load_config(PROJECT_ROOT / "configs/gpt_small.yaml")
    torch.manual_seed(0)
    model = build_model(config)
    data = make_data(replace(config.data, n_train=64, n_validation=8, n_test=8, n_shifted=8))
    value = top_hessian_eigenvalue(model, TensorSplit(data.train.x, data.train.y), 3)
    assert torch.isfinite(torch.tensor(value))


def test_tiny_gpt_fixed_loss_run(tmp_path) -> None:
    config = load_config(PROJECT_ROOT / "configs/gpt_small.yaml")
    config = replace(
        config,
        experiment=replace(config.experiment, output_dir=str(tmp_path), seeds=[0, 1], device="cpu"),
        data=replace(config.data, n_train=256, n_validation=64, n_test=64, n_shifted=64),
        model=replace(config.model, n_layer=1, n_head=2, d_model=16),
        training=replace(config.training, steps=60, batch_size=64, eval_every=1,
                         matched_loss_relative_tolerance=0.5,
                         target_losses={"early": 0.68, "middle": 0.62},
                         learning_rates={"sgd": 0.5, "adam": 0.01, "muon": 0.05},
                         auxiliary_lr=0.01),
        swap=replace(config.swap, loss_fractions=[0.97], max_steps=100, checkpoint_labels=["early", "middle"]),
        analysis=replace(config.analysis, hessian_power_iterations=2, bootstrap_samples=50),
    )
    output = run_experiment(config)
    endpoints = pd.read_csv(output / "endpoints.csv")
    assert endpoints["hessian_top_eigenvalue"].notna().all()
    assert endpoints["hessian_top_eigenvalue_balanced"].isna().all()
    for col in ("jacobian_effective_rank", "gradient_nonlinearity", "spurious_sensitivity"):
        assert endpoints[col].notna().all()
    swaps = pd.read_csv(output / "swap_trajectories.csv")
    assert swaps["reached"].any()
    for name in ("followup_summary.csv", "followup_metric_correlations.csv", "figure2_swap_attraction.png"):
        assert (output / name).exists()
