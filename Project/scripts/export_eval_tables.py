#!/usr/bin/env python3
"""Regenerate markdown tables for docs/EVALUATION.md from ORCD outputs."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))


def cross_within(pair: pd.DataFrame) -> tuple[dict[str, float], float]:
    cross = pair[~pair["same_optimizer"]]
    within = pair[pair["same_optimizer"]]
    by_ck = cross.groupby("checkpoint")["output_distance"].mean().round(3)
    return by_ck.to_dict(), float(within["output_distance"].mean().round(3))


def shifted_table(end: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ck in ["early", "middle", "late"]:
        sub = end[end.checkpoint == ck]
        for opt in ["sgd", "adam", "muon"]:
            s = sub[sub.optimizer == opt]
            rows.append(
                {
                    "checkpoint": ck,
                    "optimizer": opt,
                    "train_loss": s.train_loss.mean(),
                    "test_accuracy": s.test_accuracy.mean(),
                    "shifted_accuracy": s.shifted_accuracy.mean(),
                    "spurious_sensitivity": s.spurious_sensitivity.mean(),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    out_dir = PROJECT / "docs" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, sub in [
        ("relu", "orcd-full-a100"),
        ("linear", "orcd-linear-a100"),
    ]:
        root = PROJECT / "outputs" / sub
        end = pd.read_csv(root / "endpoints.csv")
        pair = pd.read_csv(root / "endpoint_pairwise_distances.csv")
        attr = pd.read_csv(root / "attraction_summary.csv")
        cross, within = cross_within(pair)
        pd.DataFrame(
            [{"cross_by_checkpoint": str(cross), "within_mean": within}]
        ).to_csv(out_dir / f"{name}_metric1_summary.csv", index=False)
        shifted_table(end).to_csv(out_dir / f"{name}_metric2_endpoints.csv", index=False)
        attr.to_csv(out_dir / f"{name}_attraction_summary_copy.csv", index=False)
        print(f"Wrote {name} tables under {out_dir}")


if __name__ == "__main__":
    main()
