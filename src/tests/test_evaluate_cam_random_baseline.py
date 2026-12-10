from pathlib import Path

import pandas as pd
import pytest

from evaluate_cam import (
    _dataset_signature,
    _path_content_sha256,
    _write_faithfulness_summary,
)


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


def test_dataset_signature_changes_when_image_content_changes(tmp_path: Path):
    image = tmp_path / "molecule.png"
    image.write_bytes(b"first image content")
    first = _dataset_signature([image], [1])

    image.write_bytes(b"replaced image content")
    second = _dataset_signature([image], [1])

    assert first != second


def test_path_content_hash_changes_for_file_inside_model_directory(tmp_path: Path):
    model = tmp_path / "saved_model"
    model.mkdir()
    weights = model / "weights.bin"
    weights.write_bytes(b"first weights")
    first = _path_content_sha256(model)

    weights.write_bytes(b"new weights")

    assert first != _path_content_sha256(model)
