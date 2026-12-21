from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import evaluate_cam
from evaluate_cam import (
    _binary_prediction_outcome,
    _dataset_signature,
    _path_content_sha256,
    _positive_probabilities_from_target_scores,
    _require_tensorflow_gpu,
    _write_faithfulness_summary,
)


@pytest.mark.parametrize(
    ("probability", "truth", "expected"),
    [(0.8, 1, "TP"), (0.8, 0, "FP"), (0.2, 1, "FN"), (0.2, 0, "TN")],
)
def test_binary_prediction_outcome(probability, truth, expected):
    assert _binary_prediction_outcome(probability, truth) == expected


def test_batched_positive_probability_is_recovered_for_both_target_classes():
    probabilities = _positive_probabilities_from_target_scores(
        np.asarray([0.8, 0.7]),
        np.asarray([1, 0]),
    )

    np.testing.assert_allclose(probabilities, [0.8, 0.3])


def test_faithfulness_gpu_check_rejects_cpu_fallback(monkeypatch):
    monkeypatch.setattr(
        evaluate_cam.tf.config, "list_physical_devices", lambda device_type: []
    )
    monkeypatch.setattr(evaluate_cam.tf.test, "is_built_with_cuda", lambda: True)

    with pytest.raises(RuntimeError, match="refusing to run.*on the CPU"):
        _require_tensorflow_gpu()


def test_faithfulness_gpu_check_accepts_visible_gpu(monkeypatch):
    gpu = object()
    monkeypatch.setattr(
        evaluate_cam.tf.config,
        "list_physical_devices",
        lambda device_type: [gpu] if device_type == "GPU" else [],
    )

    assert _require_tensorflow_gpu() == [gpu]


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
