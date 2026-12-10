"""Generate CAMs for tested selected models using a deterministic job shard."""

from __future__ import annotations

import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_CSV = REPO_ROOT / "results" / "evaluation" / "test_metrics.csv"
CAM_METHODS = ("gradcam", "scorecam", "layercam")
TARGET_CLASSES = ("positive", "negative", "predicted", "ground_truth")


@dataclass(frozen=True)
class CamJob:
    task_name: str
    model_path: str
    source_run_id: str
    task_type: str
    split_type: str
    split_seed: int | None
    label_scheme: str | None
    training_seed: int
    batch_size: int
    method: str
    target_class: str


def _text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def select_tested_rows(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "status",
        "family",
        "task_type",
        "dataset",
        "target",
        "split_type",
        "split_seed",
        "training_seed",
        "batch_size",
        "model_path",
        "source_run_id",
        "test_roc_auc",
        "test_rmse",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"test metrics CSV is missing columns: {sorted(missing)}")
    classification_metric = pd.to_numeric(
        frame["test_roc_auc"], errors="coerce"
    ).notna()
    regression_metric = pd.to_numeric(frame["test_rmse"], errors="coerce").notna()
    tested = frame[
        frame["status"].eq("FINISHED")
        & frame["family"].eq("chem_autovision")
        & (
            (frame["task_type"].eq("classification") & classification_metric)
            | (frame["task_type"].eq("regression") & regression_metric)
        )
    ].copy()
    if tested.empty:
        raise ValueError("no finished ChemAutoVision models with test metrics found")
    return tested


def build_jobs(
    frame: pd.DataFrame,
    methods: Sequence[str],
    target_classes: Sequence[str] = ("positive",),
) -> list[CamJob]:
    jobs: list[CamJob] = []
    for _, row in select_tested_rows(frame).iterrows():
        task_name = _text(row["dataset"]) or _text(row["target"])
        source_run_id = _text(row["source_run_id"])
        if not source_run_id:
            raise ValueError(
                f"source_run_id is missing for {row.get('evaluation_key', '')}"
            )
        split_seed = (
            int(float(row["split_seed"])) if pd.notna(row["split_seed"]) else None
        )
        label_scheme = _text(row.get("label_scheme")) or None
        task_type = _text(row["task_type"])
        row_target_classes = (
            target_classes if task_type == "classification" else ("positive",)
        )
        for method in methods:
            for target_class in row_target_classes:
                jobs.append(
                    CamJob(
                        task_name=task_name,
                        model_path=_text(row["model_path"]),
                        source_run_id=source_run_id,
                        task_type=task_type,
                        split_type=_text(row["split_type"]),
                        split_seed=split_seed,
                        label_scheme=label_scheme,
                        training_seed=int(row["training_seed"]),
                        batch_size=int(row["batch_size"]),
                        method=method,
                        target_class=target_class,
                    )
                )
    return sorted(
        jobs,
        key=lambda job: (
            job.task_name,
            job.split_type,
            job.split_seed if job.split_seed is not None else -1,
            job.training_seed,
            job.batch_size,
            job.method,
            job.target_class,
            job.source_run_id,
        ),
    )


def jobs_for_shard(
    jobs: Sequence[CamJob], shard_index: int, num_shards: int
) -> list[CamJob]:
    if num_shards < 1:
        raise ValueError("num_shards must be at least 1")
    if not 0 <= shard_index < num_shards:
        raise ValueError("shard_index must satisfy 0 <= shard_index < num_shards")
    return [job for index, job in enumerate(jobs) if index % num_shards == shard_index]


def command_for_job(job: CamJob, args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        str(Path(__file__).with_name("generate_cam_heatmaps.py")),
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
        "--split_type",
        job.split_type,
        "--subset",
        args.subset,
        "--cam_method",
        job.method,
        "--target_class",
        job.target_class,
        "--gpu",
        args.gpu,
        "--scorecam_batch_size",
        str(args.scorecam_batch_size),
        "--scorecam_score_space",
        args.scorecam_score_space,
        "--output_dir",
        str(args.output_dir),
        "--tracking_uri",
        args.tracking_uri,
    ]
    if job.split_seed is not None:
        command.extend(("--split_seed", str(job.split_seed)))
    if job.label_scheme:
        command.extend(("--label_scheme", job.label_scheme))
    if args.cam_layer:
        command.extend(("--cam_layer", args.cam_layer))
    if args.cam_layer_resolution is not None:
        command.extend(("--cam_layer_resolution", str(args.cam_layer_resolution)))
    if args.overwrite:
        command.append("--overwrite")
    if args.no_mlflow:
        command.append("--no_mlflow")
    return command


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-index", required=True, type=int)
    parser.add_argument("--num-shards", type=int, default=4)
    parser.add_argument("--results-csv", type=Path, default=DEFAULT_RESULTS_CSV)
    parser.add_argument(
        "--cam-methods", nargs="+", choices=CAM_METHODS, default=CAM_METHODS
    )
    parser.add_argument(
        "--subset", choices=("all", "train", "val", "test"), default="test"
    )
    parser.add_argument(
        "--target-class",
        nargs="+",
        choices=TARGET_CLASSES,
        default=("positive",),
        dest="target_classes",
    )
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--scorecam-batch-size", type=int, default=32)
    parser.add_argument(
        "--scorecam-score-space",
        choices=("logit", "probability_legacy"),
        default="logit",
    )
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument("--cam-layer", default=None)
    target_group.add_argument("--cam-layer-resolution", type=int, default=None)
    parser.add_argument(
        "--output-dir", type=Path, default=REPO_ROOT / "results" / "cam"
    )
    parser.add_argument("--tracking-uri", default="../mlruns")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    frame = pd.read_csv(args.results_csv)
    target_classes = tuple(dict.fromkeys(args.target_classes))
    all_jobs = build_jobs(frame, args.cam_methods, target_classes)
    shard_jobs = jobs_for_shard(all_jobs, args.shard_index, args.num_shards)
    print(
        f"CAM shard {args.shard_index + 1}/{args.num_shards}: "
        f"{len(shard_jobs)} of {len(all_jobs)} jobs",
        flush=True,
    )
    for index, job in enumerate(shard_jobs, start=1):
        print(
            f"[{index}/{len(shard_jobs)}] {job.task_name} / {job.split_type} / "
            f"seed={job.training_seed} / batch={job.batch_size} / {job.method} / "
            f"target={job.target_class}",
            flush=True,
        )
        command = command_for_job(job, args)
        if args.dry_run:
            print(" ".join(command), flush=True)
        else:
            subprocess.run(command, check=True, cwd=Path(__file__).parent)
    print(f"CAM shard {args.shard_index + 1} complete", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
