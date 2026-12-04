"""Tests for the paired-seed comparison."""

import json

import numpy as np
import pytest

from evaluation.compare import iqm, last_metric, paired_stats


def test_iqm_drops_the_outer_quarters() -> None:
    assert iqm(np.array([100.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -100.0])) == pytest.approx(3.5)
    assert iqm(np.array([2.0])) == 2.0


def test_paired_stats() -> None:
    """B beats A by exactly 1 on every seed: the CI collapses on 1, P(B > A) is 1."""
    a = np.array([0.1, -0.3, 0.5, 0.0, 0.2])
    stats = paired_stats(a, a + 1.0)
    assert stats["mean_diff"] == pytest.approx(1.0)
    assert stats["diff_ci_low"] == pytest.approx(1.0)
    assert stats["diff_ci_high"] == pytest.approx(1.0)
    assert stats["prob_improvement"] == 1.0


def test_paired_stats_noisy_difference_straddles_zero() -> None:
    stats = paired_stats(np.zeros(6), np.array([1.0, -1.0, 0.5, -0.5, 0.2, -0.2]))
    assert stats["diff_ci_low"] < 0 < stats["diff_ci_high"]
    assert stats["prob_improvement"] == 0.5


def test_last_metric(tmp_path) -> None:
    files = tmp_path / "wandb" / "offline-run" / "files"
    files.mkdir(parents=True)
    records = [
        {"epoch": 0, "eval/x": 1.0},
        {"epoch": 1, "train/y": 2.0},
        {"epoch": 2, "eval/x": 3.0},
    ]
    (files / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in records))
    assert last_metric(str(tmp_path), "eval/x") == 3.0
    with pytest.raises(KeyError):
        last_metric(str(tmp_path), "eval/missing")
