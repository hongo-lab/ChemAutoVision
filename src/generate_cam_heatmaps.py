"""Generate GradCAM, ScoreCAM, or LayerCAM heatmaps for split datasets."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from data.dataset_registry import dataset_name_for_task, target_column_for_task
from model_explanation.cam_tracking import log_cam_run
from settings import IMG_SIZE
from utils.split import make_split_csv_paths


SCORECAM_CONFIG_FILENAME = "scorecam_generation_config.json"
SCORECAM_IMPLEMENTATION_VERSION = 2


def _write_manifest(path: Path, records: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    pd.DataFrame(records).to_csv(temporary, index=False)
    os.replace(temporary, path)


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _ensure_scorecam_generation_config(
    output_directory: Path, config: dict[str, object]
) -> Path:
    """Write an immutable ScoreCAM configuration or reject mixed artifacts."""
    config_path = output_directory / SCORECAM_CONFIG_FILENAME
    if config_path.is_file():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise RuntimeError(
                "ScoreCAM generation settings do not match the existing output "
                f"directory: {config_path}. Back up or remove the existing "
                "ScoreCAM directory before regenerating with different settings."
            )
        return config_path

    if output_directory.is_dir() and any(output_directory.iterdir()):
        raise RuntimeError(
            "existing ScoreCAM output has no generation configuration: "
            f"{output_directory}. Back up the legacy ScoreCAM directory before "
            "generating new artifacts."
        )
    _write_json(config_path, config)
    return config_path


def _require_tensorflow_gpu() -> list[object]:
    """Fail before CAM generation when TensorFlow cannot use a CUDA GPU."""
    import tensorflow as tf

    try:
        gpus = tf.config.list_physical_devices("GPU")
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow could not initialize a CUDA GPU; refusing to run CAM "
            "generation on the CPU. "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}"
        ) from exc
    if not gpus:
        raise RuntimeError(
            "No CUDA GPU is available to TensorFlow; refusing to run CAM "
            "generation on the CPU. "
            f"TensorFlow built with CUDA={tf.test.is_built_with_cuda()}; "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}"
        )
    return list(gpus)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task_name", required=True)
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--source_run_id", required=True)
    parser.add_argument("--model_family", choices=["autokeras", "keras"], required=True)
    parser.add_argument(
        "--task_type", choices=["classification", "regression"], required=True
    )
    parser.add_argument(
        "--cam_method",
        choices=["gradcam", "scorecam", "layercam"],
        required=True,
    )
    parser.add_argument(
        "--target_class",
        choices=["positive", "negative", "predicted", "ground_truth"],
        default="positive",
        help="classification score explained by CAM; ignored for regression",
    )
    parser.add_argument(
        "--subset", choices=["all", "train", "val", "test"], default="all"
    )
    parser.add_argument(
        "--split_type", choices=["random", "balanced_scaffold"], default="random"
    )
    parser.add_argument("--split_seed", type=int, default=None)
    parser.add_argument(
        "--label_scheme",
        choices=["tertile_extremes", "quartile_extremes"],
        default=None,
    )
    parser.add_argument("--data_dir", type=Path, default=Path("../data"))
    parser.add_argument("--output_dir", type=Path, default=Path("../results/cam"))
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--scorecam_batch_size", type=int, default=32)
    parser.add_argument(
        "--scorecam_score_space",
        choices=["logit", "probability_legacy"],
        default="logit",
    )
    target_group = parser.add_mutually_exclusive_group()
    target_group.add_argument("--cam_layer", default=None)
    target_group.add_argument("--cam_layer_resolution", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--tracking_uri", default=None)
    parser.add_argument("--no_mlflow", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.task_type == "regression" and args.target_class != "positive":
        raise ValueError("--target_class is only meaningful for classification")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # Import the TensorFlow-dependent CAM implementation only after selecting the
    # requested GPU.  Abort here instead of silently falling back to the CPU.
    gpus = _require_tensorflow_gpu()
    print(f"TensorFlow CUDA GPUs available: {gpus}", flush=True)
    from model_explanation.cam_generation import (
        NoAttributionSignalError,
        generate_cam_heatmap,
        load_image_model,
        prepare_cam_models,
        resolve_target_class,
        validate_cam_model_connection,
        validate_heatmap,
    )
    from model_explanation.cam_io import (
        atomic_save_json,
        atomic_save_npy,
        heatmap_directory,
        heatmap_path,
        no_signal_path,
        preprocess_image,
        resolve_image_path,
    )

    dataset_name = dataset_name_for_task(args.task_name)
    target_column = target_column_for_task(args.task_name)
    csv_paths = make_split_csv_paths(
        args.data_dir,
        dataset_name,
        args.split_type,
        args.split_seed,
        args.label_scheme,
    )
    subsets = ["train", "val", "test"] if args.subset == "all" else [args.subset]
    frames: dict[str, pd.DataFrame] = {}
    image_paths: dict[str, list[Path]] = {}
    for subset in subsets:
        csv_path = csv_paths[subset]
        if not csv_path.is_file():
            raise FileNotFoundError(f"split CSV not found: {csv_path}")
        frame = pd.read_csv(csv_path)
        required = {"smiles", "img_path", target_column}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")
        frames[subset] = frame
        image_paths[subset] = [
            resolve_image_path(value, csv_path) for value in frame["img_path"]
        ]

    model = load_image_model(args.model_path, args.model_family)
    models = prepare_cam_models(
        model,
        args.model_family,
        input_shape=tuple(IMG_SIZE),
        target_layer=args.cam_layer,
        target_resolution=args.cam_layer_resolution,
    )
    first_image_path = next((paths[0] for paths in image_paths.values() if paths), None)
    if first_image_path is None:
        raise ValueError("selected split contains no images")
    validate_cam_model_connection(models, preprocess_image(first_image_path))

    generated = skipped = no_signal = skipped_no_signal = 0
    heatmap_values: list[float] = []
    output_directories: set[str] = set()
    manifests: dict[Path, list[dict[str, object]]] = {}
    heatmap_target = "output" if args.task_type == "regression" else args.target_class
    output_directory = heatmap_directory(
        args.output_dir,
        dataset_name,
        args.split_type,
        args.split_seed,
        args.source_run_id,
        args.cam_method,
        heatmap_target,
    )
    if args.cam_method == "scorecam":
        scorecam_config: dict[str, object] = {
            "implementation_version": SCORECAM_IMPLEMENTATION_VERSION,
            "source_run_id": args.source_run_id,
            "model_path": str(Path(args.model_path).resolve()),
            "model_family": args.model_family,
            "dataset": dataset_name,
            "task_type": args.task_type,
            "split_type": args.split_type,
            "split_seed": args.split_seed,
            "label_scheme": args.label_scheme,
            "target_policy": heatmap_target,
            "score_space": args.scorecam_score_space,
            "scorecam_batch_size": args.scorecam_batch_size,
            "target_layer_name": models.actual_target_layer_name,
            "target_feature_shape": list(models.actual_target_feature_shape or ()),
            "mask_processing": "bilinear_upsample_then_minmax",
            "mask_baseline": "white",
            "constant_channel_policy": "exclude",
            "logit_source": (
                "pre_sigmoid"
                if args.task_type == "classification"
                and args.scorecam_score_space == "logit"
                else "not_applicable"
            ),
        }
        _ensure_scorecam_generation_config(output_directory, scorecam_config)
    for subset in subsets:
        frame = frames[subset]
        for row_number, ((_, row), image_path) in enumerate(
            zip(frame.iterrows(), image_paths[subset])
        ):
            output_path = heatmap_path(image_path, output_directory)
            signal_path = no_signal_path(output_path)
            manifest_path = output_path.parent / f"{subset}_generation_manifest.csv"
            manifest_records = manifests.setdefault(manifest_path, [])
            output_directories.add(str(output_path.parent))
            if output_path.is_file() and signal_path.is_file() and not args.overwrite:
                raise RuntimeError(
                    f"ambiguous CAM state: both heatmap and no-signal marker exist: "
                    f"{output_path}"
                )
            if output_path.is_file() and not args.overwrite:
                validate_heatmap(
                    np.load(output_path, allow_pickle=False),
                    expected_shape=(IMG_SIZE[0], IMG_SIZE[1]),
                )
                skipped += 1
                manifest_records.append(
                    {
                        "row_number": row_number,
                        "image_key": image_path.stem,
                        "image_path": str(image_path),
                        "status": "existing_valid",
                        "target_policy": heatmap_target,
                        "resolved_target_class": None,
                        "positive_probability": None,
                        "reason": None,
                    }
                )
                continue
            if signal_path.is_file() and not args.overwrite:
                skipped_no_signal += 1
                existing_payload = json.loads(signal_path.read_text(encoding="utf-8"))
                if existing_payload.get("status") != "no_signal":
                    raise ValueError(f"invalid no-signal marker: {signal_path}")
                existing_payload["status"] = "existing_no_signal"
                manifest_records.append(existing_payload)
                continue
            inputs = preprocess_image(image_path)
            target_class = None
            positive_probability = None
            if args.task_type == "classification":
                positive_probability = float(
                    np.asarray(models.prediction_model(inputs, training=False)).reshape(
                        -1
                    )[0]
                )
                target_class = resolve_target_class(
                    args.target_class,
                    positive_probability,
                    row[target_column],
                )
            try:
                heatmap = generate_cam_heatmap(
                    models,
                    inputs,
                    method=args.cam_method,
                    task_type=args.task_type,
                    target_class=target_class,
                    scorecam_batch_size=args.scorecam_batch_size,
                    scorecam_score_space=args.scorecam_score_space,
                )
            except NoAttributionSignalError as exc:
                no_signal += 1
                output_path.unlink(missing_ok=True)
                ground_truth = row[target_column]
                payload = {
                    "status": "no_signal",
                    "reason": str(exc),
                    "reason_code": exc.reason_code,
                    "subset": subset,
                    "row_number": row_number,
                    "image_key": image_path.stem,
                    "image_path": str(image_path),
                    "smiles": str(row["smiles"]),
                    "target_policy": heatmap_target,
                    "resolved_target_class": target_class,
                    "positive_probability": positive_probability,
                    "heatmap_minimum": exc.minimum,
                    "heatmap_maximum": exc.maximum,
                    "ground_truth": (
                        None if pd.isna(ground_truth) else float(ground_truth)
                    ),
                    "cam_method": args.cam_method,
                    "source_run_id": args.source_run_id,
                }
                atomic_save_json(signal_path, payload)
                manifest_records.append(payload)
                print(
                    f"WARNING: no attribution signal: subset={subset}, "
                    f"row={row_number}, image={image_path.name}, "
                    f"target={heatmap_target}, resolved_class={target_class}, "
                    f"positive_probability={positive_probability}: {exc}",
                    flush=True,
                )
                continue
            atomic_save_npy(output_path, heatmap)
            signal_path.unlink(missing_ok=True)
            generated += 1
            heatmap_values.append(float(heatmap.mean()))
            manifest_records.append(
                {
                    "row_number": row_number,
                    "image_key": image_path.stem,
                    "image_path": str(image_path),
                    "status": "generated",
                    "target_policy": heatmap_target,
                    "resolved_target_class": target_class,
                    "positive_probability": positive_probability,
                    "reason": None,
                }
            )
            if (row_number + 1) % 100 == 0:
                print(f"{subset}: processed {row_number + 1}/{len(frame)}")

    for manifest_path, records in manifests.items():
        _write_manifest(manifest_path, records)

    mean_heatmap = float(np.mean(heatmap_values)) if heatmap_values else None
    total = generated + skipped + no_signal + skipped_no_signal
    valid = generated + skipped
    valid_rate = valid / total if total else float("nan")
    print(
        f"CAM generation complete: generated={generated}, skipped={skipped}, "
        f"no_signal={no_signal}, skipped_no_signal={skipped_no_signal}, "
        f"valid_rate={valid_rate:.6f}, "
        f"mean_heatmap={mean_heatmap if mean_heatmap is not None else float('nan'):.6f}"
    )
    if not args.no_mlflow:
        run_id = log_cam_run(
            run_name=f"{args.cam_method}_{args.task_name}_{heatmap_target}",
            params={
                "source_run_id": args.source_run_id,
                "dataset": dataset_name,
                "target": target_column,
                "task_type": args.task_type,
                "split_type": args.split_type,
                "split_seed": args.split_seed,
                "label_scheme": args.label_scheme,
                "cam_method": args.cam_method,
                "target_class": heatmap_target,
                "subset": args.subset,
                "scorecam_batch_size": args.scorecam_batch_size,
                "scorecam_score_space": args.scorecam_score_space,
                "cam_layer": (
                    models.actual_target_layer_name
                    if args.cam_method == "scorecam"
                    else models.target_layer_name or "auto_final_conv"
                ),
                "cam_feature_shape": (
                    "x".join(map(str, models.actual_target_feature_shape))
                    if args.cam_method == "scorecam"
                    and models.actual_target_feature_shape is not None
                    else "x".join(map(str, models.target_feature_shape))
                    if models.target_feature_shape is not None
                    else "auto"
                ),
            },
            metrics={
                "n_generated": generated,
                "n_skipped": skipped,
                "n_no_signal": no_signal,
                "n_skipped_no_signal": skipped_no_signal,
                "valid_cam_rate": valid_rate,
                **(
                    {"mean_heatmap_value": mean_heatmap}
                    if mean_heatmap is not None
                    else {}
                ),
            },
            tags={
                "run_type": "cam_generation",
                "model_family": args.model_family,
                "heatmap_dirs": "|".join(sorted(output_directories)),
            },
            tracking_uri=args.tracking_uri,
        )
        print(f"CAM generation MLflow run: {run_id}")


if __name__ == "__main__":
    main()
