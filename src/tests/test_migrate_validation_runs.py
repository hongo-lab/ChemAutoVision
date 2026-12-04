from pathlib import Path
from types import SimpleNamespace

import pytest

from migrate_validation_runs import (
    build_manifest,
    main,
    repair_run_uuid_compatibility,
    selected_row_from_run,
    validation_row_from_run,
    validate_matrix,
)


def fake_run(
    run_id="evaluation-run", *, target="BBBP", split="random", seed=10, batch=8
):
    return SimpleNamespace(
        info=SimpleNamespace(run_id=run_id, status="FINISHED"),
        data=SimpleNamespace(
            tags={
                "target": target,
                "task_type": "classification",
                "model_type": "ChemAutoVision",
                "split_type": split,
                "training_seed": str(seed),
                "source_run_id": "training-run",
                "model_path": "models/model.h5",
                "selected_for_test": "true",
                "selection_group": f"chem_autovision|{target}|{split}|none|{seed}",
                "selection_metric": "val_roc_auc",
                "selection_metric_value": "0.9",
                "selection_rank": "1",
                "val_prediction_path": "predictions/key.csv",
            },
            params={"training_seed": str(seed), "batch_size": str(batch)},
            metrics={"val_roc_auc": 0.9, "test_roc_auc": 0.8},
        ),
    )


def test_validation_row_promotes_evaluation_run_and_preserves_source():
    row = validation_row_from_run(fake_run())

    assert row["run_id"] == "evaluation-run"
    assert row["evaluation_run_id"] == "evaluation-run"
    assert row["source_run_id"] == "training-run"
    assert row["split_type"] == "random"
    assert row["training_seed"] == "10"


def test_manifest_is_path_portable_and_includes_model_hash(tmp_path: Path):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    model = model_dir / "model.h5"
    model.write_bytes(b"same model")
    run = fake_run()
    validation = validation_row_from_run(run)
    selected = selected_row_from_run(run, validation)
    selected["model_path"] = str(model)

    manifest = build_manifest([selected], {"evaluation-run": run})

    assert manifest["entries"][0]["source_run_id"] == "training-run"
    assert len(manifest["entries"][0]["model_sha256"]) == 64
    assert len(manifest["manifest_sha256"]) == 64


def test_validation_matrix_rejects_missing_conditions():
    row = validation_row_from_run(fake_run())

    with pytest.raises(ValueError, match="invalid validation matrix"):
        validate_matrix([row], ["BBBP"])


def test_repair_run_uuid_compatibility(tmp_path: Path):
    run_id = "a" * 32
    meta_path = tmp_path / "123" / run_id / "meta.yaml"
    meta_path.parent.mkdir(parents=True)
    meta_path.write_text(f"run_id: {run_id}\nstatus: 3\n", encoding="utf-8")

    assert repair_run_uuid_compatibility(tmp_path, "123") == 1
    assert f"run_uuid: {run_id}" in meta_path.read_text(encoding="utf-8")
    assert repair_run_uuid_compatibility(tmp_path, "123") == 0


def test_repair_run_uuid_cli_only_repairs_metadata(tmp_path: Path):
    run_id = "b" * 32
    meta_path = tmp_path / "123" / run_id / "meta.yaml"
    meta_path.parent.mkdir(parents=True)
    meta_path.write_text(f"run_id: {run_id}\n", encoding="utf-8")
    results_dir = tmp_path / "results"

    assert (
        main(
            [
                "--tracking-uri",
                str(tmp_path),
                "--validation-experiment-id",
                "123",
                "--results-dir",
                str(results_dir),
                "--repair-run-uuid",
            ]
        )
        == 0
    )
    assert f"run_uuid: {run_id}" in meta_path.read_text(encoding="utf-8")
    assert not results_dir.exists()
