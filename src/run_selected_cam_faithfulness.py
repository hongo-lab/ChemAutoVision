"""Evaluate selected classification CAMs with sharded faithfulness jobs."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import pandas as pd

from run_selected_cam_heatmaps import CamJob, build_jobs


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_CSV = REPO_ROOT / "results" / "evaluation" / "test_metrics.csv"
CAM_METHODS = ("gradcam", "layercam", "scorecam")
TARGET_CLASSES = ("positive", "predicted")
DEFAULT_FOREGROUND_RATIOS = (
    0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40,
    0.50, 0.60, 0.70, 0.80, 0.90, 1.0,
)


def build_faithfulness_jobs(frame: pd.DataFrame) -> list[CamJob]:
    """Build classification-only jobs supported by the random baseline."""
    jobs = build_jobs(frame, CAM_METHODS, TARGET_CLASSES)
    return [job for job in jobs if job.task_type == "classification"]


def jobs_for_model_shard(
    jobs: Sequence[CamJob], shard_index: int, num_shards: int
) -> list[CamJob]:
    """Keep every method/target for a source model on the same shard."""
    if num_shards < 1:
        raise ValueError("num_shards must be at least 1")
    if not 0 <= shard_index < num_shards:
        raise ValueError("shard_index must satisfy 0 <= shard_index < num_shards")

    groups: dict[str, list[CamJob]] = {}
    for job in jobs:
        groups.setdefault(job.source_run_id, []).append(job)
    return [
        job
        for group_index, group in enumerate(groups.values())
        if group_index % num_shards == shard_index
        for job in group
    ]


def command_for_job(job: CamJob, args: argparse.Namespace) -> list[str]:
    """Return one deletion/insertion evaluation command."""
    command = [
        sys.executable,
        str(Path(__file__).with_name("evaluate_cam.py")),
        "--eval_type",
        "faithfulness",
        "--task_name",
        job.task_name,
        "--model_path",
        job.model_path,
        "--source_run_id",
        job.source_run_id,
        "--model_family",
        "autokeras",
        "--task_type",
        job.task_type,
        "--training_seed",
        str(job.training_seed),
        "--cam_method",
        job.method,
        "--target_class",
        job.target_class,
        "--subset",
        args.subset,
        "--split_type",
        job.split_type,
        "--random_baseline",
        "--random_repeats",
        str(args.random_repeats),
        "--random_seed",
        str(args.random_seed),
        "--bootstrap_repeats",
        str(args.bootstrap_repeats),
        "--perturbation_batch_size",
        str(args.perturbation_batch_size),
        "--data_dir",
        str(args.data_dir),
        "--cam_dir",
        str(args.cam_dir),
        "--output_dir",
        str(args.output_dir),
        "--no_mlflow",
    ]
    if args.steps is not None:
        command.extend(("--steps", str(args.steps)))
    else:
        command.append("--ratios")
        command.extend(str(value) for value in args.ratios)
    if job.split_seed is not None:
        command.extend(("--split_seed", str(job.split_seed)))
    if job.label_scheme:
        command.extend(("--label_scheme", job.label_scheme))
    return command


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-index", required=True, type=int)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument("--subset", choices=("train", "val", "test"), default="test")
    parser.add_argument(
        "--steps", type=int, default=None,
        help="Legacy uniform grid. Omit to use the foreground ratio grid.",
    )
    parser.add_argument(
        "--ratios", nargs="+", type=float,
        default=list(DEFAULT_FOREGROUND_RATIOS),
    )
    parser.add_argument("--random-repeats", type=int, default=10)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--bootstrap-repeats", type=int, default=2000)
    parser.add_argument("--perturbation-batch-size", type=int, default=32)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--cam-dir", type=Path, default=REPO_ROOT / "results" / "cam")
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "results" / "cam"
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    frame = pd.read_csv(args.results_csv)
    all_jobs = build_faithfulness_jobs(frame)
    shard_jobs = jobs_for_model_shard(all_jobs, args.shard_index, args.num_shards)
    model_count = len({job.source_run_id for job in shard_jobs})
    print(
        f"Faithfulness shard {args.shard_index + 1}/{args.num_shards}: "
        f"{model_count} models, {len(shard_jobs)} jobs",
        flush=True,
    )
    for index, job in enumerate(shard_jobs, start=1):
        print(
            f"[{index}/{len(shard_jobs)}] {job.task_name} / {job.split_type} / "
            f"seed={job.split_seed} / {job.method} / target={job.target_class} / "
            f"run={job.source_run_id}",
            flush=True,
        )
        command = command_for_job(job, args)
        if args.dry_run:
            print(" ".join(command), flush=True)
        else:
            subprocess.run(command, check=True, cwd=Path(__file__).parent)
    print(
        f"Faithfulness shard {args.shard_index + 1}/{args.num_shards} complete",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
