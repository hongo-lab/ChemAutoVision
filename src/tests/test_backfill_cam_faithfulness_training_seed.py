import json

import pandas as pd
import pytest

from backfill_cam_faithfulness_training_seed import (
    load_training_seed_map,
    metadata_updates,
)


def test_loads_unique_training_seeds_by_source_run_id(tmp_path):
    results = tmp_path / "test_metrics.csv"
    pd.DataFrame(
        {
            "source_run_id": ["run-a", "run-b", "run-a"],
            "training_seed": [10, 42, 10],
        }
    ).to_csv(results, index=False)

    assert load_training_seed_map(results) == {"run-a": 10, "run-b": 42}


def test_rejects_conflicting_seed_mapping(tmp_path):
    results = tmp_path / "test_metrics.csv"
    pd.DataFrame(
        {"source_run_id": ["run-a", "run-a"], "training_seed": [10, 99]}
    ).to_csv(results, index=False)

    with pytest.raises(ValueError, match="conflicting training seeds"):
        load_training_seed_map(results)


def test_prepares_both_target_metadata_updates(tmp_path):
    for target in ("positive", "predicted"):
        path = tmp_path / "run-a" / "random" / target / "cache.meta.json"
        path.parent.mkdir(parents=True)
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "source_run_id": "run-a",
                    "target_class": target,
                }
            ),
            encoding="utf-8",
        )

    updates = metadata_updates(tmp_path, {"run-a": 42})

    assert len(updates) == 2
    assert {metadata["training_seed"] for _, metadata in updates} == {42}
    assert all(
        list(metadata).index("training_seed")
        == list(metadata).index("source_run_id") + 1
        for _, metadata in updates
    )
