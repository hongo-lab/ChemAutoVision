from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from run_selected_cam_faithfulness import (
    build_faithfulness_jobs,
    command_for_job,
    jobs_for_model_shard,
    parse_args,
)


def _tested_models():
    rows = []
    for seed in (10, 42, 99):
        rows.append(
            {
                "evaluation_key": f"key-{seed}",
                "status": "FINISHED",
                "family": "chem_autovision",
                "task_type": "classification",
                "dataset": "BBBP",
                "target": "BBBP",
                "split_type": "balanced_scaffold",
                "split_seed": 42,
                "training_seed": seed,
                "batch_size": 8,
                "model_path": f"/models/{seed}.h5",
                "source_run_id": f"run-{seed}",
                "label_scheme": None,
                "test_roc_auc": 0.8,
                "test_rmse": None,
            }
        )
    regression = rows[0].copy()
    regression.update(
        {
            "evaluation_key": "regression",
            "task_type": "regression",
            "dataset": "FreeSolv",
            "target": "FreeSolv",
            "source_run_id": "regression-run",
            "test_roc_auc": float("nan"),
            "test_rmse": 0.5,
        }
    )
    rows.append(regression)
    return pd.DataFrame(rows)


def test_build_jobs_excludes_regression_and_includes_all_cam_targets():
    jobs = build_faithfulness_jobs(_tested_models())

    assert len(jobs) == 18
    assert {job.method for job in jobs} == {"gradcam", "layercam", "scorecam"}
    assert {job.target_class for job in jobs} == {"positive", "predicted"}
    assert {job.task_type for job in jobs} == {"classification"}


def test_model_jobs_remain_together_across_shards():
    jobs = build_faithfulness_jobs(_tested_models())
    shards = [jobs_for_model_shard(jobs, index, 2) for index in range(2)]

    assert sum(map(len, shards)) == len(jobs)
    assert {job for shard in shards for job in shard} == set(jobs)
    for source_run_id in {job.source_run_id for job in jobs}:
        containing_shards = [
            shard
            for shard in shards
            if any(job.source_run_id == source_run_id for job in shard)
        ]
        assert len(containing_shards) == 1


def test_command_enables_random_baseline_and_disables_mlflow():
    job = build_faithfulness_jobs(_tested_models())[0]
    args = SimpleNamespace(
        subset="test",
        steps=10,
        random_repeats=10,
        random_seed=42,
        bootstrap_repeats=2000,
        perturbation_batch_size=32,
        data_dir=Path("/data"),
        cam_dir=Path("/results/cam"),
        output_dir=Path("/results/cam"),
    )

    command = command_for_job(job, args)

    assert "--random_baseline" in command
    assert command[command.index("--random_repeats") + 1] == "10"
    assert command[command.index("--random_seed") + 1] == "42"
    assert command[command.index("--subset") + 1] == "test"
    assert command[command.index("--split_seed") + 1] == "42"
    assert command[command.index("--training_seed") + 1] == str(job.training_seed)
    assert "--no_mlflow" in command


def test_default_uses_batched_perturbation_inference():
    args = parse_args(["--shard-index", "0"])

    assert args.perturbation_batch_size == 32
    assert args.steps is None
    assert args.ratios[:7] == [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2]
