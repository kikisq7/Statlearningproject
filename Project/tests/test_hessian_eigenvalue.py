from __future__ import annotations

import torch

from optimizer_bias.metrics import largest_algebraic_eigenvalue


def _operator(matrix: torch.Tensor):
    return lambda vectors: [matrix @ vectors[0]]


def _symmetric(eigenvalues: list[float], seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(len(eigenvalues), len(eigenvalues), generator=generator, dtype=torch.float64))
    return q @ torch.diag(torch.tensor(eigenvalues, dtype=torch.float64)) @ q.T


def test_negative_dominant_eigenvalue_is_not_returned() -> None:
    # Largest magnitude is -10; the largest algebraic eigenvalue is 3.
    matrix = _symmetric([-10.0, 3.0, 1.0, -2.0, 0.5])
    torch.manual_seed(0)
    value = largest_algebraic_eigenvalue(_operator(matrix), [torch.zeros(5, dtype=torch.float64)], 200)
    assert abs(value - 3.0) < 1e-6


def test_all_negative_spectrum() -> None:
    matrix = _symmetric([-10.0, -4.0, -1.0])
    torch.manual_seed(0)
    value = largest_algebraic_eigenvalue(_operator(matrix), [torch.zeros(3, dtype=torch.float64)], 200)
    assert abs(value - (-1.0)) < 1e-6


def test_positive_dominant_eigenvalue_unchanged_by_shift_logic() -> None:
    # Positive dominant case takes a single pass, identical to plain power
    # iteration (so previously published positive estimates are unaffected).
    matrix = _symmetric([10.0, -3.0, 1.0])
    torch.manual_seed(0)
    value = largest_algebraic_eigenvalue(_operator(matrix), [torch.zeros(3, dtype=torch.float64)], 200)
    assert abs(value - 10.0) < 1e-6
    torch.manual_seed(0)
    v = torch.randn(3, dtype=torch.float64)
    v = v / v.norm()
    for _ in range(200):
        p = matrix @ v
        plain = float(v @ p)
        v = p / p.norm()
    assert value == plain


def test_large_negative_dominant_with_few_iterations() -> None:
    # The GPT failure mode: |lambda_min| >> lambda_max and only 12 power
    # iterations. A shifted second power pass returned ~mean eigenvalue here.
    spectrum = [-3000.0, 500.0] + torch.linspace(-5, 5, 198).tolist()
    matrix = _symmetric(spectrum, seed=1)
    torch.manual_seed(0)
    value = largest_algebraic_eigenvalue(_operator(matrix), [torch.zeros(200, dtype=torch.float64)], 12)
    assert abs(value - 500.0) < 1e-2
