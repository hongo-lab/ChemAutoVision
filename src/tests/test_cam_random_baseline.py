from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import model_explanation.cam_random_baseline as random_baseline_module
from model_explanation.cam_random_baseline import (
    RandomBaselineData,
    build_random_baseline,
    load_random_baseline,
    save_random_baseline,
)


def _baseline_data() -> RandomBaselineData:
    return RandomBaselineData(
        row_numbers=np.asarray([0, 1], dtype=np.int64),
        image_keys=np.asarray(["mol-a", "mol-b"]),
        ratios=np.asarray([0.0, 0.5, 1.0]),
        positive_probabilities=np.asarray([0.8, 0.3], dtype=np.float32),
        target_classes=np.asarray([1, 1], dtype=np.int8),
        original_target_scores=np.asarray([0.8, 0.3], dtype=np.float32),
        white_target_scores=np.asarray([0.5, 0.5], dtype=np.float32),
        repeat_seeds=np.asarray([[11, 12], [21, 22]], dtype=np.uint64),
        deletion_scores=np.asarray(
            [
                [[0.8, 0.6, 0.5], [0.8, 0.7, 0.5]],
                [[0.3, 0.4, 0.5], [0.3, 0.45, 0.5]],
            ],
            dtype=np.float32,
        ),
        insertion_scores=np.asarray(
            [
                [[0.5, 0.6, 0.8], [0.5, 0.7, 0.8]],
                [[0.5, 0.4, 0.3], [0.5, 0.45, 0.3]],
            ],
            dtype=np.float32,
        ),
        deletion_auc=np.asarray([[0.625, 0.675], [0.4, 0.425]], dtype=np.float32),
        insertion_auc=np.asarray([[0.625, 0.675], [0.4, 0.425]], dtype=np.float32),
        foreground_pixel_counts=np.asarray([4, 4], dtype=np.int64),
    )


def test_random_baseline_round_trip_and_trial_csv(tmp_path: Path):
    curves = tmp_path / "curves.npz"
    trials = tmp_path / "trials.csv.gz"
    metadata = tmp_path / "curves.meta.json"
    expected_metadata = {"dataset": "BBBP", "random_seed": 10}

    save_random_baseline(
        _baseline_data(),
        curves_path=curves,
        trials_path=trials,
        metadata_path=metadata,
        metadata=expected_metadata,
    )
    loaded = load_random_baseline(
        curves_path=curves,
        metadata_path=metadata,
        expected_metadata=expected_metadata,
    )

    assert np.array_equal(loaded.repeat_seeds, [[11, 12], [21, 22]])
    assert np.allclose(loaded.deletion_scores, _baseline_data().deletion_scores)
    assert np.array_equal(loaded.foreground_pixel_counts, [4, 4])
    trial_frame = pd.read_csv(trials)
    assert len(trial_frame) == 4
    assert set(trial_frame.columns) == {
        "row_number",
        "image_key",
        "repeat_index",
        "repeat_seed",
        "random_deletion_auc",
        "random_insertion_auc",
    }


def test_random_baseline_uses_batched_curve_endpoint_as_original_score(
    tmp_path: Path, monkeypatch
):
    class BatchSensitiveModel:
        def __call__(self, inputs, training=False):
            array = np.asarray(inputs)
            probabilities = array.mean(axis=(1, 2, 3))
            if len(array) > 1:
                probabilities = probabilities + 0.004
            return probabilities[:, None].astype(np.float32)

    image = np.full((2, 2, 3), 64, dtype=np.uint8)
    monkeypatch.setattr(random_baseline_module, "load_image_uint8", lambda path: image)

    data = build_random_baseline(
        BatchSensitiveModel(),
        [tmp_path / "molecule.png"],
        [1],
        target_mode="positive",
        steps=2,
        repeats=2,
        base_seed=42,
        seed_context="test",
        batch_size=32,
    )

    assert data.positive_probabilities[0] != pytest.approx(
        data.original_target_scores[0]
    )
    assert np.allclose(data.deletion_scores[0, :, 0], data.original_target_scores[0])
    assert np.allclose(data.insertion_scores[0, :, -1], data.original_target_scores[0])


def test_random_baseline_warns_for_moderate_single_vs_batch_probability_delta(
    tmp_path: Path, monkeypatch, capsys
):
    class BatchSensitiveModel:
        def __call__(self, inputs, training=False):
            array = np.asarray(inputs)
            probabilities = array.mean(axis=(1, 2, 3))
            if len(array) > 1:
                probabilities = probabilities + 0.006
            return probabilities[:, None].astype(np.float32)

    image = np.full((2, 2, 3), 64, dtype=np.uint8)
    monkeypatch.setattr(random_baseline_module, "load_image_uint8", lambda path: image)

    build_random_baseline(
        BatchSensitiveModel(),
        [tmp_path / "molecule.png"],
        [1],
        target_mode="positive",
        steps=2,
        repeats=2,
        base_seed=42,
        seed_context="test",
        batch_size=32,
    )

    warning = capsys.readouterr().out
    assert "WARNING:" in warning
    assert "more than 0.005" in warning
    assert "absolute_delta=" in warning


def test_random_baseline_warns_and_continues_for_large_probability_delta(
    tmp_path: Path, monkeypatch, capsys
):
    class BatchSensitiveModel:
        def __call__(self, inputs, training=False):
            array = np.asarray(inputs)
            probabilities = array.mean(axis=(1, 2, 3))
            if len(array) > 1:
                probabilities = probabilities + 0.011
            return probabilities[:, None].astype(np.float32)

    image = np.full((2, 2, 3), 64, dtype=np.uint8)
    monkeypatch.setattr(random_baseline_module, "load_image_uint8", lambda path: image)

    build_random_baseline(
        BatchSensitiveModel(),
        [tmp_path / "molecule.png"],
        [1],
        target_mode="positive",
        steps=2,
        repeats=2,
        base_seed=42,
        seed_context="test",
        batch_size=32,
    )

    warning = capsys.readouterr().out
    assert "WARNING: large" in warning
    assert "more than 0.010" in warning
    assert "absolute_delta=" in warning


def test_random_baseline_rejects_probability_delta_of_five_points_or_more(
    tmp_path: Path, monkeypatch
):
    class BatchSensitiveModel:
        def __call__(self, inputs, training=False):
            array = np.asarray(inputs)
            probabilities = array.mean(axis=(1, 2, 3))
            if len(array) > 1:
                probabilities = probabilities + 0.051
            return probabilities[:, None].astype(np.float32)

    image = np.full((2, 2, 3), 64, dtype=np.uint8)
    monkeypatch.setattr(random_baseline_module, "load_image_uint8", lambda path: image)

    with pytest.raises(RuntimeError, match="differ by at least 0.050"):
        build_random_baseline(
            BatchSensitiveModel(),
            [tmp_path / "molecule.png"],
            [1],
            target_mode="positive",
            steps=2,
            repeats=2,
            base_seed=42,
            seed_context="test",
            batch_size=32,
        )


def test_random_baseline_rejects_predicted_class_flip_within_tolerance(
    tmp_path: Path, monkeypatch
):
    class ThresholdSensitiveModel:
        def __call__(self, inputs, training=False):
            probability = 0.4996 if len(inputs) == 1 else 0.5004
            return np.full((len(inputs), 1), probability, dtype=np.float32)

    image = np.full((2, 2, 3), 64, dtype=np.uint8)
    monkeypatch.setattr(random_baseline_module, "load_image_uint8", lambda path: image)

    with pytest.raises(RuntimeError, match="resolve different predicted classes"):
        build_random_baseline(
            ThresholdSensitiveModel(),
            [tmp_path / "molecule.png"],
            [1],
            target_mode="predicted",
            steps=2,
            repeats=2,
            base_seed=42,
            seed_context="test",
            batch_size=32,
        )


def test_random_baseline_rejects_stale_metadata(tmp_path: Path):
    curves = tmp_path / "curves.npz"
    trials = tmp_path / "trials.csv.gz"
    metadata = tmp_path / "curves.meta.json"
    save_random_baseline(
        _baseline_data(),
        curves_path=curves,
        trials_path=trials,
        metadata_path=metadata,
        metadata={"dataset": "BBBP"},
    )

    with pytest.raises(ValueError, match="metadata does not match"):
        load_random_baseline(
            curves_path=curves,
            metadata_path=metadata,
            expected_metadata={"dataset": "hERG"},
        )


def test_interrupted_save_does_not_publish_metadata_marker(tmp_path: Path, monkeypatch):
    curves = tmp_path / "curves.npz"
    trials = tmp_path / "trials.csv.gz"
    metadata = tmp_path / "curves.meta.json"
    real_replace = random_baseline_module.os.replace
    replace_calls = 0

    def fail_during_publish(source, destination):
        nonlocal replace_calls
        replace_calls += 1
        if replace_calls == 2:
            raise OSError("simulated interruption")
        real_replace(source, destination)

    monkeypatch.setattr(random_baseline_module.os, "replace", fail_during_publish)

    with pytest.raises(OSError, match="simulated interruption"):
        save_random_baseline(
            _baseline_data(),
            curves_path=curves,
            trials_path=trials,
            metadata_path=metadata,
            metadata={"dataset": "BBBP"},
        )

    assert curves.exists()
    assert not metadata.exists()
    assert not list(tmp_path.glob(".*.tmp"))
