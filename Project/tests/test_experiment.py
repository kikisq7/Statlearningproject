from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from optimizer_bias.config import DataConfig, load_config
from optimizer_bias.data import make_batch_schedule, make_data
from optimizer_bias.experiment import run_experiment
from optimizer_bias.metrics import distance_to_matched_bank, output_distance
from optimizer_bias.models import TwoLayerClassifier
from optimizer_bias.optimizers import Muon
from optimizer_bias.orcd import load_orcd_config, running_on_orcd

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_data_and_batches_are_reproducible() -> None:
    config = DataConfig(n_train=256, n_validation=64, n_test=64, n_shifted=64)
    first = make_data(config)
    second = make_data(config)
    assert torch.equal(first.train.x, second.train.x)
    schedule_a = make_batch_schedule(256, 32, 12, seed=7)
    schedule_b = make_batch_schedule(256, 32, 12, seed=7)
    assert all(torch.equal(a, b) for a, b in zip(schedule_a, schedule_b))


def test_shift_weakens_spurious_signal() -> None:
    config = DataConfig(
        n_train=5000,
        n_validation=100,
        n_test=100,
        n_shifted=5000,
        train_spurious_correlation=0.95,
        shifted_spurious_correlation=0.05,
    )
    data = make_data(config)
    train_alignment = np.corrcoef(data.train.x[:, 1], data.train.y)[0, 1]
    shift_alignment = np.corrcoef(data.shifted.x[:, 1], data.shifted.y)[0, 1]
    assert train_alignment > 0.7
    assert shift_alignment < -0.7


def test_zero_shift_correlation_fully_reverses_spurious_feature() -> None:
    config = DataConfig(
        n_train=200,
        n_validation=50,
        n_test=50,
        n_shifted=4000,
        train_spurious_correlation=0.95,
        shifted_spurious_correlation=0.0,
    )
    data = make_data(config)
    alignment = np.corrcoef(data.shifted.x[:, 1], data.shifted.y)[0, 1]
    assert alignment < -0.85


def test_output_distance_is_positive_scale_invariant() -> None:
    logits = torch.tensor([-2.0, -0.5, 1.0, 3.0])
    assert output_distance(logits, 7.0 * logits) < 1e-6


def test_matched_bank_uses_member_snapshot_at_same_loss() -> None:
    query = torch.tensor([1.0, -1.0, 2.0, -2.0])
    far = torch.tensor([-1.0, 1.0, -2.0, 2.0])
    member = (
        torch.tensor([0.50, 0.20, 0.10], dtype=torch.float64),
        torch.stack((far, query, far)),
    )
    distance, matched = distance_to_matched_bank(query, 0.205, [member], 0.05)
    assert matched == 1
    assert distance < 1e-6
    distance, matched = distance_to_matched_bank(query, 0.03, [member], 0.05)
    assert matched == 0
    assert np.isnan(distance)


def test_attraction_pairs_control_at_matched_loss_not_step() -> None:
    from optimizer_bias.analysis import compute_attraction_scores

    config = load_config(PROJECT_ROOT / "configs/smoke.yaml")
    config = replace(
        config,
        training=replace(config.training, matched_loss_relative_tolerance=0.05),
    )

    def row(continuation, step, loss, distance):
        return {
            "source_optimizer": "sgd",
            "continuation_optimizer": continuation,
            "source_seed": 0,
            "checkpoint": "late",
            "step": step,
            "train_loss": loss,
            "distance_to_adam_bank": distance,
            "shifted_accuracy": 0.5,
            "input_sensitivity": 1.0,
            "spurious_sensitivity": 0.5,
        }

    swaps = pd.DataFrame(
        [
            row("sgd", 0, 0.50, 0.40),
            row("sgd", 10, 0.45, 0.35),
            row("sgd", 30, 0.30, 0.30),
            row("adam", 0, 0.50, 0.40),
            row("adam", 10, 0.30, 0.20),
        ]
    )
    scores = compute_attraction_scores(swaps, config)
    late = scores[scores["step"] == 10].iloc[0]
    assert late["control_step"] == 30
    assert late["eligible"]
    assert abs(late["attraction_score"] - 0.10) < 1e-9


def test_shell_scripts_parse() -> None:
    import subprocess

    scripts = sorted((PROJECT_ROOT / "scripts").glob("*.sh")) + [
        PROJECT_ROOT / "scripts" / "orcd_job.sbatch"
    ]
    for script in scripts:
        completed = subprocess.run(
            ["bash", "-n", str(script)], capture_output=True, text=True
        )
        assert completed.returncode == 0, f"{script.name}: {completed.stderr}"


def test_muon_produces_finite_matrix_update() -> None:
    parameter = torch.nn.Parameter(torch.randn(8, 5))
    optimizer = Muon([parameter], lr=0.02)
    before = parameter.detach().clone()
    parameter.grad = torch.randn_like(parameter)
    optimizer.step()
    assert torch.isfinite(parameter).all()
    assert not torch.equal(before, parameter)


def test_model_parameter_partition_is_complete() -> None:
    config = load_config(PROJECT_ROOT / "configs/smoke.yaml")
    model = TwoLayerClassifier(config.data.input_dim, config.model)
    primary = {id(parameter) for parameter in model.primary_parameters()}
    auxiliary = {id(parameter) for parameter in model.auxiliary_parameters()}
    all_parameters = {id(parameter) for parameter in model.parameters()}
    assert primary.isdisjoint(auxiliary)
    assert primary | auxiliary == all_parameters


def test_tiny_end_to_end_run(tmp_path) -> None:
    config = load_config(PROJECT_ROOT / "configs/smoke.yaml")
    config = replace(
        config,
        experiment=replace(
            config.experiment,
            output_dir=str(tmp_path),
            seeds=[0],
            device="cpu",
        ),
        data=replace(
            config.data,
            n_train=64,
            n_validation=32,
            n_test=32,
            n_shifted=32,
        ),
        training=replace(
            config.training,
            steps=4,
            batch_size=16,
            eval_every=2,
            target_losses={"middle": 0.65},
            matched_loss_relative_tolerance=1.0,
        ),
        swap=replace(
            config.swap,
            steps=2,
            eval_every=1,
            checkpoint_labels=["middle"],
        ),
        analysis=replace(
            config.analysis,
            bootstrap_samples=10,
            hessian_power_iterations=1,
            hessian_samples=16,
            metric_batch_size=32,
        ),
    )
    output = run_experiment(config)
    assert (output / "figure1_endpoints.png").exists()
    assert (output / "figure2_swap_trajectories.png").exists()
    endpoints = pd.read_csv(output / "endpoints.csv")
    swaps = pd.read_csv(output / "swap_trajectories.csv")
    assert len(endpoints) == 3
    assert set(swaps["continuation_optimizer"]) == {"sgd", "adam", "muon"}
    pairs = pd.read_csv(output / "endpoint_pairwise_distances.csv")
    assert {"output_distance", "shifted_output_distance"} <= set(pairs)
    assert {
        "sgd_bank_members_matched",
        "distance_to_adam_bank",
        "distance_to_adam_bank_shifted",
    } <= set(swaps)
    assert (output / "attraction_summary_shifted.csv").exists()
    scores = pd.read_csv(output / "attraction_scores.csv")
    assert {"reference_matched", "eligible"} <= set(scores)
    assert not scores.loc[scores["step"] == 0, "eligible"].any()


def test_unreached_target_loss_stops_the_run(tmp_path) -> None:
    config = load_config(PROJECT_ROOT / "configs/smoke.yaml")
    config = replace(
        config,
        experiment=replace(
            config.experiment,
            output_dir=str(tmp_path),
            seeds=[0],
            device="cpu",
        ),
        training=replace(
            config.training,
            steps=4,
            eval_every=1,
            target_losses={"late": 1e-6},
            matched_loss_relative_tolerance=0.05,
        ),
    )
    try:
        run_experiment(config)
    except ValueError as error:
        assert "target losses" in str(error)
    else:
        raise AssertionError("an unreachable target loss should stop the run")


def test_orcd_rsync_is_a_cli_command() -> None:
    from optimizer_bias.cli import build_parser

    arguments = build_parser().parse_args(["orcd", "rsync"])
    assert arguments.command == "orcd"
    assert arguments.orcd_command == "rsync"


def test_running_on_orcd_is_false_on_this_laptop() -> None:
    assert running_on_orcd() is False


def test_orcd_rejects_macos_remote_path(tmp_path) -> None:
    path = tmp_path / "orcd.yaml"
    path.write_text(
        "\n".join(
            [
                "ssh_host: orcd-login.mit.edu",
                "ssh_user: sqcheng",
                "remote_project: /Users/shiqicheng/Kiki/9.520StatLearning/Project",
                "scratch_root: /orcd/scratch/orcd/007/sqcheng/9.520StatLearning",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    try:
        load_orcd_config(path)
    except ValueError as error:
        assert "Linux path" in str(error)
    else:
        raise AssertionError("macOS remote_project should be rejected")


def test_orcd_example_rejects_placeholder_user() -> None:
    try:
        load_orcd_config(PROJECT_ROOT / "config/orcd.example.yaml")
    except ValueError as error:
        assert "ssh_user" in str(error)
    else:
        raise AssertionError("example config should not be submittable")


def test_orcd_local_config_uses_linux_paths() -> None:
    path = PROJECT_ROOT / "config/orcd.yaml"
    if not path.exists():
        return
    config = load_orcd_config(path)
    assert config.ssh_host == "orcd-login.mit.edu"
    assert config.remote_project.startswith("/home/")
    assert config.venv_path.endswith("/.venv")
    assert config.scratch_root.startswith("/orcd/")
    assert config.account == ""


def test_holm_and_specificity_scores() -> None:
    from optimizer_bias.followup import _holm, fixed_loss_branches

    adjusted = _holm(np.array([0.01, 0.04, 0.03]))
    assert np.allclose(adjusted, [0.03, 0.06, 0.06])

    config = load_config(PROJECT_ROOT / "configs" / "smoke.yaml")
    rows = []
    # Control sgd->sgd and switched sgd->adam at the same loss; the switched
    # branch is 0.1 closer to the adam bank and 0.02 closer to the muon bank.
    for continuation, shift_adam, shift_muon in [("sgd", 0.0, 0.0), ("adam", 0.1, 0.02), ("muon", 0.0, 0.0)]:
        rows.append(
            {
                "source_optimizer": "sgd",
                "continuation_optimizer": continuation,
                "source_seed": 0,
                "checkpoint": "early",
                "loss_fraction": 0.9,
                "reached": True,
                "start_train_loss": 0.2,
                "target_train_loss": 0.18,
                "step": 5,
                "train_loss": 0.18,
                "shifted_accuracy": 0.5,
                "input_sensitivity": 1.0,
                "spurious_sensitivity": 0.5,
                "robust_sensitivity": 0.2,
                "distance_to_sgd_bank_shifted": 0.5,
                "distance_to_adam_bank_shifted": 0.5 - shift_adam,
                "distance_to_muon_bank_shifted": 0.5 - shift_muon,
            }
        )
    scores = fixed_loss_branches(pd.DataFrame(rows), config, "_shifted")
    adam = scores[scores.target_optimizer == "adam"].iloc[0]
    assert np.isclose(adam["attraction_target"], 0.1)
    assert np.isclose(adam["attraction_third"], 0.02)
    assert np.isclose(adam["specificity"], 0.08)
    assert bool(adam["eligible"])


def test_balanced_copy_preserves_function_and_balances() -> None:
    from optimizer_bias.config import ModelConfig
    from optimizer_bias.metrics import balanced_copy

    for activation in ("relu", "linear"):
        torch.manual_seed(0)
        model = TwoLayerClassifier(6, ModelConfig(hidden_dim=9, activation=activation))
        with torch.no_grad():
            model.hidden.weight.mul_(torch.linspace(0.1, 10, 9)[:, None])
            model.hidden.bias.normal_()
        x = torch.randn(50, 6)
        balanced = balanced_copy(model)
        assert torch.allclose(model(x), balanced(x), atol=1e-5)
        incoming = torch.cat((balanced.hidden.weight, balanced.hidden.bias[:, None]), 1).norm(dim=1)
        assert torch.allclose(incoming, balanced.output.weight[0].abs(), rtol=1e-4)


def test_shared_seed_excluded_from_every_bank() -> None:
    from optimizer_bias.experiment import _bank_members

    config = load_config(PROJECT_ROOT / "configs" / "smoke.yaml")
    loss = torch.tensor([0.5])
    logits = torch.zeros(1, 3)
    bank = {k: [(s, loss, logits, logits) for s in range(3)] for k in ("sgd", "adam", "muon")}
    members, _ = _bank_members(config, bank, "adam", "sgd", 1)
    assert len(members) == 2
    off = replace(config, analysis=replace(config.analysis, exclude_shared_seed=False))
    assert len(_bank_members(off, bank, "adam", "sgd", 1)[0]) == 3
    assert len(_bank_members(off, bank, "sgd", "sgd", 1)[0]) == 2


def test_block_permutation_cluster_test() -> None:
    from optimizer_bias.followup import cluster_permutation_test

    rng = np.random.default_rng(0)
    optimizers, seeds = ["sgd", "adam", "muon"], range(8)
    centers = {"sgd": np.array([0.0, 0.0]), "adam": np.array([3.0, 0.0]), "muon": np.array([0.0, 3.0])}

    def table(separation: float) -> pd.DataFrame:
        points = {(o, s): separation * centers[o] + rng.normal(size=2) for o in optimizers for s in seeds}
        keys = list(points)
        rows = []
        for i, a in enumerate(keys):
            for b in keys[i + 1 :]:
                rows.append(
                    {
                        "optimizer_a": a[0], "seed_a": a[1], "optimizer_b": b[0], "seed_b": b[1],
                        "checkpoint": "early", "same_optimizer": a[0] == b[0],
                        "output_distance": float(np.linalg.norm(points[a] - points[b])),
                    }
                )
        return pd.DataFrame(rows)

    clustered = cluster_permutation_test(table(1.0), "output_distance", permutations=500)
    null = cluster_permutation_test(table(0.0), "output_distance", permutations=500)
    assert clustered["p_permutation"].iloc[0] < 0.01
    assert null["p_permutation"].iloc[0] > 0.05


def test_continue_to_losses_stops_at_first_crossing() -> None:
    from optimizer_bias.train import continue_to_losses, train_base_model

    config = load_config(PROJECT_ROOT / "configs" / "smoke.yaml")
    config = replace(config, swap=replace(config.swap, scoring="fixed_loss", max_steps=200))
    data = make_data(config.data)
    base = train_base_model(config, data, "sgd", 0, torch.device("cpu"))
    state = base.checkpoints["early"]["state_dict"]
    start = float(base.checkpoints["early"]["record"]["train_loss"])
    records = continue_to_losses(config, data, state, "muon", 7, torch.device("cpu"), [0.95 * start, 0.9 * start])
    assert all(r is not None for r in records)
    assert records[0]["step"] <= records[1]["step"]
    for record, fraction in zip(records, (0.95, 0.9)):
        assert record["train_loss"] <= fraction * start + 1e-6


def test_tiny_fixed_loss_run(tmp_path) -> None:
    config = load_config(PROJECT_ROOT / "configs/smoke.yaml")
    config = replace(
        config,
        experiment=replace(config.experiment, output_dir=str(tmp_path), seeds=[0, 1], device="cpu"),
        training=replace(config.training, target_losses={"early": 0.68, "middle": 0.62}),
        swap=replace(config.swap, scoring="fixed_loss", loss_fractions=[0.95], max_steps=100, checkpoint_labels=["early", "middle"]),
    )
    output = run_experiment(config)
    swaps = pd.read_csv(output / "swap_trajectories.csv")
    assert {"loss_fraction", "reached", "drift_from_checkpoint"} <= set(swaps.columns)
    reached = swaps[swaps["reached"]]
    assert (reached["train_loss"] <= reached["target_train_loss"] + 1e-6).all()
    endpoints = pd.read_csv(output / "endpoints.csv")
    assert endpoints["hessian_top_eigenvalue_balanced"].notna().all()
    for name in ("followup_summary.csv", "figure2_swap_attraction.png", "figure3_onset_robustness.png"):
        assert (output / name).exists()


def test_hard_task_signal_is_xor_and_groups() -> None:
    config = DataConfig(task="hard", n_spurious=3, input_dim=12, n_train=4000, n_validation=64, n_test=64,
                        n_shifted=4000, robust_noise=0.3, train_spurious_correlation=0.9,
                        shifted_spurious_correlation=0.5)
    data = make_data(config)
    assert data.feature_groups == {"robust": [0, 1], "spurious": [2, 3, 4]}
    x, y = data.train.x, data.train.y * 2 - 1
    # Each robust coordinate alone is uncorrelated with y; their product is not.
    assert abs(float((x[:, 0] * y).mean())) < 0.05
    assert abs(float((x[:, 1] * y).mean())) < 0.05
    assert float((x[:, 0] * x[:, 1] * y).mean()) > 0.5
    for j in (2, 3, 4):
        assert float((x[:, j] * y).mean()) > 0.5
        assert abs(float((data.shifted.x[:, j] * (data.shifted.y * 2 - 1)).mean())) < 0.1


def test_sensitivity_is_in_feature_coordinates_under_rotation() -> None:
    from optimizer_bias.config import ModelConfig
    from optimizer_bias.metrics import input_sensitivity

    base_cfg = DataConfig(task="hard", n_spurious=2, input_dim=8, n_train=128, n_validation=16, n_test=256, n_shifted=16)
    plain = make_data(base_cfg)
    rotated = make_data(replace(base_cfg, rotate_inputs=True))
    q = rotated.rotation
    assert torch.allclose(rotated.test.x, plain.test.x @ q, atol=1e-5)
    torch.manual_seed(0)
    model = TwoLayerClassifier(8, ModelConfig(hidden_dim=16))
    rotated_model = TwoLayerClassifier(8, ModelConfig(hidden_dim=16))
    rotated_model.load_state_dict(model.state_dict())
    with torch.no_grad():  # g(x Q) = f(x) requires first-layer weight W Q
        rotated_model.hidden.weight.copy_(model.hidden.weight @ q)
    a = input_sensitivity(model, plain.test, 64, plain.feature_groups)
    b = input_sensitivity(rotated_model, rotated.test, 64, rotated.feature_groups, rotated.rotation)
    for key in ("robust_sensitivity", "spurious_sensitivity", "nuisance_sensitivity",
                "jacobian_effective_rank", "gradient_nonlinearity"):
        assert abs(a[key] - b[key]) < 1e-4 * max(1.0, abs(a[key])), key


def test_complexity_metrics_on_linear_model_and_disagreement() -> None:
    from optimizer_bias.config import ModelConfig
    from optimizer_bias.metrics import input_sensitivity, prediction_disagreement

    data = make_data(DataConfig(n_train=64, n_validation=16, n_test=128, n_shifted=16))
    torch.manual_seed(0)
    linear = TwoLayerClassifier(20, ModelConfig(hidden_dim=8, activation="linear"))
    metrics = input_sensitivity(linear, data.test, 32)
    assert abs(metrics["jacobian_effective_rank"] - 1.0) < 1e-6
    assert abs(metrics["gradient_nonlinearity"]) < 1e-9
    total = metrics["robust_sensitivity"] + metrics["spurious_sensitivity"] + metrics["nuisance_sensitivity"]
    assert abs(total - metrics["input_sensitivity"]) < 1e-9
    a = torch.tensor([1.0, -1.0, 2.0, -0.5])
    b = torch.tensor([0.5, 1.0, -2.0, -0.1])
    assert prediction_disagreement(a, b) == 0.5


def test_tiny_hard_rotated_fixed_loss_run(tmp_path) -> None:
    config = load_config(PROJECT_ROOT / "configs/smoke.yaml")
    config = replace(
        config,
        experiment=replace(config.experiment, output_dir=str(tmp_path), seeds=[0, 1], device="cpu"),
        data=replace(config.data, task="hard", n_spurious=2, input_dim=8, rotate_inputs=True),
        training=replace(config.training, target_losses={"early": 0.68, "middle": 0.62}, steps=60),
        swap=replace(config.swap, scoring="fixed_loss", loss_fractions=[0.97], max_steps=100, checkpoint_labels=["early", "middle"]),
    )
    output = run_experiment(config)
    swaps = pd.read_csv(output / "swap_trajectories.csv")
    for col in ("disagreement_to_adam_bank_shifted", "disagreement_with_control", "jacobian_effective_rank"):
        assert col in swaps.columns
    control = swaps[(swaps.continuation_optimizer == swaps.source_optimizer) & swaps.reached]
    assert (control["disagreement_with_control"] == 0).all()
    pairs = pd.read_csv(output / "endpoint_pairwise_distances.csv")
    assert {"disagreement", "shifted_disagreement"} <= set(pairs.columns)
    for name in ("followup_metric_correlations.csv", "followup_metric_eta2.csv"):
        assert (output / name).exists()


def test_constant_metrics_are_not_tested() -> None:
    from optimizer_bias.followup import endpoint_tests

    rows = []
    for opt, offset in (("sgd", 0.0), ("adam", 1e-12)):
        for seed in range(5):
            rows.append({"optimizer": opt, "seed": seed, "checkpoint": "early",
                         "jacobian_effective_rank": 1.0 + offset * seed, "shifted_accuracy": 0.5 + 0.01 * seed + (0.1 if opt == "adam" else 0)})
    table = endpoint_tests(pd.DataFrame(rows), 0.95)
    assert "jacobian_effective_rank" not in set(table["metric"])
    assert "shifted_accuracy" in set(table["metric"])
