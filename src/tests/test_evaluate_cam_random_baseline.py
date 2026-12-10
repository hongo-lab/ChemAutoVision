from pathlib import Path

import pandas as pd
import pytest

from evaluate_cam import _write_faithfulness_summary


def test_faithfulness_summary_uses_only_paired_evaluated_molecules(
    tmp_path: Path,
):
    results = pd.DataFrame(
        {
            "status": ["evaluated", "evaluated", "no_signal"],
            "deletion_auc": [0.2, 0.4, None],
            "insertion_auc": [0.8, 0.6, None],
            "random_deletion_auc_mean": [0.5, 0.5, 0.9],
            "random_insertion_auc_mean": [0.5, 0.5, 0.1],
            "deletion_gain": [0.3, 0.1, None],
            "insertion_gain": [0.3, 0.1, None],
        }
    )
    output = tmp_path / "summary.csv"

    _write_faithfulness_summary(
        results,
        output,
        bootstrap_repeats=100,
        bootstrap_seed=10,
    )

    summary = pd.read_csv(output).set_index("metric")
    assert summary.loc["deletion", "n_molecules"] == 2
    assert summary.loc["insertion", "n_molecules"] == 2
    assert summary.loc["deletion", "cam_mean"] == pytest.approx(0.3)
    assert summary.loc["deletion", "random_mean"] == pytest.approx(0.5)
    assert summary.loc["deletion", "gain_mean"] == pytest.approx(0.2)
    assert summary.loc["insertion", "gain_mean"] == pytest.approx(0.2)
    assert summary.loc["deletion", "fraction_gain_positive"] == 1.0
