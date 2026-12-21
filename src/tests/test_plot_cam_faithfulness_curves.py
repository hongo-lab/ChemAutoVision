import json

import numpy as np
import pytest

from plot_cam_faithfulness_curves import (
    discover_dataset_runs,
    group_runs_by_split_and_seed,
    summarize_method_curves,
    summarize_split_method_curves,
)


def _write_run(
    root, run_id, dataset, offset=0.0, *, split_type="random", training_seed=10
):
    run = root / run_id
    metadata_dir = run / "random" / "positive"
    metadata_dir.mkdir(parents=True)
    (metadata_dir / "test_random.meta.json").write_text(
        json.dumps(
            {
                "dataset": dataset,
                "source_run_id": run_id,
                "target_class": "positive",
                "split_type": split_type,
                "training_seed": training_seed,
                "perturbation_domain": "foreground",
            }
        ),
        encoding="utf-8",
    )
    ratios = np.array([0.0, 0.5, 1.0])
    deletion = np.array([[0.9, 0.6, 0.4], [0.8, 0.5, 0.3]]) + offset
    insertion = np.array([[0.2, 0.7, 0.9], [0.3, 0.8, 1.0]]) + offset
    repeat_offsets = np.array([-0.05, 0.05])[None, :, None]
    np.savez_compressed(
        metadata_dir / "test_random_curves.npz",
        ratios=ratios,
        row_numbers=np.array([0, 1]),
        deletion_scores=deletion[:, None, :] + repeat_offsets,
        insertion_scores=insertion[:, None, :] + repeat_offsets,
    )
    for method in ("gradcam", "layercam", "scorecam"):
        result = run / method / "positive"
        result.mkdir(parents=True)
        np.save(result / "test_ratios.npy", ratios)
        np.save(result / "test_deletion_scores.npy", deletion)
        np.save(result / "test_insertion_scores.npy", insertion)
        (result / "test_results.csv").write_text(
            "row_number,status,curve_index,prediction_outcome,"
            "positive_probability,ground_truth\n"
            "0,evaluated,0,TP,0.8,1\n"
            "1,evaluated,1,FP,0.8,0\n",
            encoding="utf-8",
        )
    return run


def test_discovers_runs_and_pools_curves_at_molecule_level(tmp_path):
    first = _write_run(tmp_path, "run-a", "BBBP")
    second = _write_run(
        tmp_path, "run-b", "BBBP", offset=0.1, training_seed=42
    )

    grouped = discover_dataset_runs(tmp_path, "positive")
    summary = summarize_method_curves(grouped["BBBP"], "gradcam", "positive")

    assert grouped == {"BBBP": [first, second]}
    assert summary.n_runs == 2
    assert summary.n_molecules == 4
    np.testing.assert_allclose(summary.deletion_mean, [0.9, 0.6, 0.4])
    np.testing.assert_allclose(summary.insertion_mean, [0.3, 0.8, 1.0])
    np.testing.assert_allclose(summary.random_deletion_mean, [0.9, 0.6, 0.4])
    np.testing.assert_allclose(summary.random_insertion_mean, [0.3, 0.8, 1.0])
    assert summary.deletion_auc_mean == pytest.approx(0.625)
    assert summary.insertion_auc_mean == pytest.approx(0.725)
    assert summary.random_deletion_auc_mean == pytest.approx(0.625)
    assert summary.random_insertion_auc_mean == pytest.approx(0.725)
    assert summary.n_random_trials == 8


def test_groups_runs_by_split_and_seed(tmp_path):
    random_10 = _write_run(tmp_path, "random-10", "BBBP", training_seed=10)
    random_42 = _write_run(tmp_path, "random-42", "BBBP", training_seed=42)
    scaffold_10 = _write_run(
        tmp_path,
        "scaffold-10",
        "BBBP",
        split_type="balanced_scaffold",
        training_seed=10,
    )

    grouped = group_runs_by_split_and_seed(
        [random_10, random_42, scaffold_10], "positive"
    )

    assert grouped == {
        "random": {10: random_10, 42: random_42},
        "balanced_scaffold": {10: scaffold_10},
    }


def test_split_summary_uses_equal_model_weight(tmp_path):
    first = _write_run(tmp_path, "run-a", "BBBP", training_seed=10)
    second = _write_run(
        tmp_path, "run-b", "BBBP", offset=0.1, training_seed=42
    )

    summary = summarize_split_method_curves(
        [first, second], "gradcam", "positive"
    )

    assert len(summary.model_summaries) == 2
    np.testing.assert_allclose(summary.deletion_mean, [0.9, 0.6, 0.4])
    np.testing.assert_allclose(summary.insertion_mean, [0.3, 0.8, 1.0])
    assert summary.deletion_auc_mean == pytest.approx(0.625)
    assert summary.insertion_auc_mean == pytest.approx(0.725)


def test_summary_can_select_tp_or_fp_curves(tmp_path):
    run = _write_run(tmp_path, "run-a", "BBBP")

    tp = summarize_method_curves(
        [run], "gradcam", "positive", outcome_group="tp"
    )
    fp = summarize_method_curves(
        [run], "gradcam", "positive", outcome_group="fp"
    )

    assert tp.n_molecules == 1
    assert fp.n_molecules == 1
    np.testing.assert_allclose(tp.deletion_mean, [0.9, 0.6, 0.4])
    np.testing.assert_allclose(fp.deletion_mean, [0.8, 0.5, 0.3])


def test_rejects_mismatched_ratio_grids(tmp_path):
    first = _write_run(tmp_path, "run-a", "BBBP")
    second = _write_run(tmp_path, "run-b", "BBBP", training_seed=42)
    np.save(
        second / "gradcam" / "positive" / "test_ratios.npy",
        np.array([0.0, 0.25, 1.0]),
    )

    with pytest.raises(ValueError, match="ratio grid differs"):
        summarize_method_curves([first, second], "gradcam", "positive")
