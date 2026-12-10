from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from run_selected_cam_heatmaps import build_jobs, command_for_job, jobs_for_shard


def tested_models():
    return pd.DataFrame(
        [
            {
                "evaluation_key": f"key-{seed}",
                "status": "FINISHED",
                "family": "chem_autovision",
                "task_type": "classification",
                "dataset": "BBBP",
                "target": "BBBP",
                "split_type": "random",
                "split_seed": None,
                "training_seed": seed,
                "batch_size": 8,
                "model_path": f"/models/{seed}.h5",
                "source_run_id": f"run-{seed}",
                "label_scheme": None,
                "test_roc_auc": 0.8,
                "test_rmse": None,
            }
            for seed in (10, 42, 99)
        ]
    )


def test_jobs_are_partitioned_without_overlap():
    jobs = build_jobs(tested_models(), ("gradcam", "scorecam", "layercam"))
    shards = [jobs_for_shard(jobs, index, 4) for index in range(4)]

    assert len(jobs) == 9
    assert sum(map(len, shards)) == len(jobs)
    assert {job for shard in shards for job in shard} == set(jobs)


def test_classification_jobs_expand_target_classes_before_sharding():
    jobs = build_jobs(tested_models(), ("gradcam",), ("positive", "predicted"))

    assert len(jobs) == 6
    assert {job.target_class for job in jobs} == {"positive", "predicted"}


def test_regression_jobs_are_not_duplicated_for_classification_targets():
    frame = tested_models().iloc[:1].copy()
    frame.loc[:, "task_type"] = "regression"
    frame.loc[:, "dataset"] = "FreeSolv"
    frame.loc[:, "target"] = "FreeSolv"
    frame.loc[:, "test_roc_auc"] = float("nan")
    frame.loc[:, "test_rmse"] = 0.5

    jobs = build_jobs(frame, ("gradcam",), ("positive", "predicted"))

    assert len(jobs) == 1
    assert jobs[0].target_class == "positive"


def test_command_uses_test_subset_and_visible_gpu():
    job = build_jobs(tested_models().iloc[:1], ("scorecam",))[0]
    args = SimpleNamespace(
        subset="test",
        gpu="0",
        scorecam_batch_size=16,
        scorecam_score_space="logit",
        cam_layer=None,
        cam_layer_resolution=16,
        output_dir=Path("/results/cam"),
        tracking_uri="../mlruns",
        overwrite=False,
        no_mlflow=False,
    )

    command = command_for_job(job, args)

    assert command[command.index("--subset") + 1] == "test"
    assert command[command.index("--gpu") + 1] == "0"
    assert command[command.index("--scorecam_batch_size") + 1] == "16"
    assert command[command.index("--scorecam_score_space") + 1] == "logit"
    assert command[command.index("--cam_layer_resolution") + 1] == "16"
    assert command[command.index("--output_dir") + 1] == str(Path("/results/cam"))
    assert command[command.index("--target_class") + 1] == "positive"


def test_command_uses_automatic_final_conv_layer_by_default():
    job = build_jobs(tested_models().iloc[:1], ("gradcam",))[0]
    args = SimpleNamespace(
        subset="test",
        gpu="0",
        scorecam_batch_size=16,
        scorecam_score_space="logit",
        cam_layer=None,
        cam_layer_resolution=None,
        output_dir=Path("/results/cam"),
        tracking_uri="../mlruns",
        overwrite=False,
        no_mlflow=False,
    )

    command = command_for_job(job, args)

    assert "--cam_layer" not in command
    assert "--cam_layer_resolution" not in command
