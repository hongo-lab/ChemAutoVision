"""Evaluate CAM heatmaps with deletion/insertion faithfulness or top-k IoU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import tensorflow as tf

from data.dataset_registry import dataset_name_for_task, target_column_for_task
from model_explanation.cam_faithfulness import (
    FOREGROUND_POLICY,
    PERTURBATION_DOMAIN,
    NoForegroundError,
    derive_repeat_seed,
    evaluate_faithfulness,
    resolve_ratio_grid,
)
from model_explanation.cam_generation import (
    load_image_model,
    prepare_cam_models,
    resolve_target_class,
    validate_heatmap,
)
from model_explanation.cam_io import (
    heatmap_directory,
    heatmap_path,
    load_image_uint8,
    no_signal_path,
    resolve_image_path,
)
from model_explanation.cam_random_baseline import (
    RandomBaselineData,
    build_random_baseline,
    load_random_baseline,
    save_random_baseline,
)
from model_explanation.cam_tracking import log_cam_run
from model_explanation.cam_iou import evaluate_iou
from settings import IMG_SIZE
from utils.split import make_split_csv_paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval_type", choices=["faithfulness", "iou"], required=True)
    parser.add_argument("--task_name", default=None)
    parser.add_argument("--source_run_id", default=None)
    parser.add_argument("--cam_method", choices=["gradcam", "scorecam", "layercam"])
    parser.add_argument("--model_path", default=None)
    parser.add_argument("--model_family", choices=["autokeras", "keras"])
    parser.add_argument("--task_type", choices=["classification", "regression"])
    parser.add_argument("--training_seed", type=int, default=None)
    parser.add_argument(
        "--target_class",
        choices=["positive", "negative", "predicted", "ground_truth"],
        default="positive",
    )
    parser.add_argument("--subset", choices=["train", "val", "test"], default="val")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--ratios", nargs="+", type=float, default=None)
    parser.add_argument("--random_baseline", action="store_true")
    parser.add_argument("--random_repeats", type=int, default=10)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--bootstrap_repeats", type=int, default=2000)
    parser.add_argument("--perturbation_batch_size", type=int, default=32)
    parser.add_argument("--heatmap_dirs", nargs="+", type=Path)
    parser.add_argument("--dir_labels", nargs="+")
    parser.add_argument("--k_values", nargs="+", type=float, default=[5.0, 10.0, 20.0])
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
    parser.add_argument("--cam_dir", type=Path, default=Path("../results/cam"))
    parser.add_argument("--output_dir", type=Path, default=Path("../results/cam"))
    parser.add_argument("--tracking_uri", default=None)
    parser.add_argument("--no_mlflow", action="store_true")
    return parser.parse_args()


def _require(args: argparse.Namespace, names: list[str]) -> None:
    missing = [name for name in names if getattr(args, name) in (None, [])]
    if missing:
        raise ValueError(
            f"--eval_type {args.eval_type} requires: "
            + ", ".join(f"--{name}" for name in missing)
        )


def _require_tensorflow_gpu() -> list[object]:
    """Fail instead of silently running faithfulness inference on the CPU."""
    try:
        gpus = tf.config.list_physical_devices("GPU")
    except Exception as exc:
        raise RuntimeError(
            "TensorFlow could not initialize a CUDA GPU; refusing to run CAM "
            "faithfulness evaluation on the CPU. "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}"
        ) from exc
    if not gpus:
        raise RuntimeError(
            "No CUDA GPU is available to TensorFlow; refusing to run CAM "
            "faithfulness evaluation on the CPU. "
            f"TensorFlow built with CUDA={tf.test.is_built_with_cuda()}; "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}"
        )
    return list(gpus)


def _dataset_signature(image_paths: list[Path], ground_truths: list[object]) -> str:
    digest = hashlib.sha256()
    for path, value in zip(image_paths, ground_truths):
        resolved = path.resolve()
        _update_digest_with_text(digest, str(resolved))
        _update_digest_with_text(digest, "<NA>" if pd.isna(value) else str(value))
        _update_digest_with_file(digest, resolved)
    return digest.hexdigest()


def _update_digest_with_text(digest, value: str) -> None:
    encoded = value.encode("utf-8")
    digest.update(len(encoded).to_bytes(8, "little"))
    digest.update(encoded)


def _update_digest_with_file(digest, path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"file to hash does not exist: {path}")
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)


def _path_content_sha256(path: Path) -> str:
    resolved = path.resolve()
    digest = hashlib.sha256()
    if resolved.is_file():
        _update_digest_with_text(digest, resolved.name)
        _update_digest_with_file(digest, resolved)
    elif resolved.is_dir():
        files = sorted(item for item in resolved.rglob("*") if item.is_file())
        if not files:
            raise ValueError(f"directory to hash contains no files: {resolved}")
        for item in files:
            _update_digest_with_text(digest, item.relative_to(resolved).as_posix())
            _update_digest_with_file(digest, item)
    else:
        raise FileNotFoundError(f"path to hash does not exist: {resolved}")
    return digest.hexdigest()


def _bootstrap_mean_ci(
    values: np.ndarray, *, repeats: int, seed: int
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if not len(values):
        return float("nan"), float("nan")
    if len(values) == 1:
        value = float(values[0])
        return value, value
    rng = np.random.default_rng(seed)
    means = np.empty(repeats, dtype=float)
    for index in range(repeats):
        means[index] = rng.choice(values, size=len(values), replace=True).mean()
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def _positive_probabilities_from_target_scores(
    target_scores: np.ndarray, target_classes: np.ndarray
) -> np.ndarray:
    """Recover batched positive probabilities from stored target-class scores."""
    scores = np.asarray(target_scores, dtype=float)
    classes = np.asarray(target_classes)
    if scores.shape != classes.shape:
        raise ValueError("target scores and classes must have matching shapes")
    if not np.isin(classes, (0, 1)).all():
        raise ValueError("target classes must contain only 0 or 1")
    return np.where(classes == 1, scores, 1.0 - scores)


def _binary_prediction_outcome(
    positive_probability: float, ground_truth: object
) -> str:
    """Return TP/FP/TN/FN for one binary-classification prediction."""
    if pd.isna(ground_truth):
        raise ValueError("binary prediction outcome requires a non-missing label")
    truth = int(ground_truth)
    if truth not in (0, 1):
        raise ValueError(f"binary ground truth must be 0 or 1, got {ground_truth!r}")
    predicted = int(positive_probability >= 0.5)
    return {
        (1, 1): "TP",
        (1, 0): "FP",
        (0, 1): "FN",
        (0, 0): "TN",
    }[(predicted, truth)]


def _write_faithfulness_summary(
    results: pd.DataFrame,
    output_path: Path,
    *,
    bootstrap_repeats: int,
    bootstrap_seed: int,
) -> None:
    evaluated = results[results["status"] == "evaluated"]
    records: list[dict[str, object]] = []
    for index, metric in enumerate(("deletion", "insertion")):
        cam = evaluated[f"{metric}_auc"].to_numpy(dtype=float)
        random = evaluated[f"random_{metric}_auc_mean"].to_numpy(dtype=float)
        gain = evaluated[f"{metric}_gain"].to_numpy(dtype=float)
        lower, upper = _bootstrap_mean_ci(
            gain,
            repeats=bootstrap_repeats,
            seed=bootstrap_seed + index,
        )
        records.append(
            {
                "metric": metric,
                "n_molecules": len(evaluated),
                "cam_mean": float(cam.mean()) if len(cam) else float("nan"),
                "cam_std": float(cam.std(ddof=1)) if len(cam) > 1 else 0.0,
                "random_mean": (float(random.mean()) if len(random) else float("nan")),
                "random_std": (float(random.std(ddof=1)) if len(random) > 1 else 0.0),
                "gain_mean": float(gain.mean()) if len(gain) else float("nan"),
                "gain_std": (float(gain.std(ddof=1)) if len(gain) > 1 else 0.0),
                "gain_ci_lower": lower,
                "gain_ci_upper": upper,
                "fraction_gain_positive": (
                    float((gain > 0).mean()) if len(gain) else float("nan")
                ),
            }
        )
    pd.DataFrame.from_records(records).to_csv(output_path, index=False)


def run_faithfulness(args: argparse.Namespace) -> None:
    _require(
        args,
        [
            "task_name",
            "source_run_id",
            "cam_method",
            "model_path",
            "model_family",
            "task_type",
        ],
    )
    gpus = _require_tensorflow_gpu()
    print(f"TensorFlow CUDA GPUs available: {gpus}", flush=True)
    ratios = resolve_ratio_grid(steps=args.steps, ratios=args.ratios)
    if args.perturbation_batch_size < 1:
        raise ValueError("--perturbation_batch_size must be at least 1")
    if args.random_baseline:
        if args.task_type != "classification":
            raise ValueError("--random_baseline supports classification only")
        if args.random_repeats < 1:
            raise ValueError("--random_repeats must be at least 1")
        if args.bootstrap_repeats < 1:
            raise ValueError("--bootstrap_repeats must be at least 1")
    dataset_name = dataset_name_for_task(args.task_name)
    target_column = target_column_for_task(args.task_name)
    csv_path = make_split_csv_paths(
        args.data_dir,
        dataset_name,
        args.split_type,
        args.split_seed,
        args.label_scheme,
    )[args.subset]
    if not csv_path.is_file():
        raise FileNotFoundError(f"split CSV not found: {csv_path}")
    frame = pd.read_csv(csv_path)
    required = {"img_path", target_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")
    image_paths = [resolve_image_path(value, csv_path) for value in frame["img_path"]]
    ground_truths = frame[target_column].tolist()
    heatmap_target = "output" if args.task_type == "regression" else args.target_class
    heatmap_dir = heatmap_directory(
        args.cam_dir,
        dataset_name,
        args.split_type,
        args.split_seed,
        args.source_run_id,
        args.cam_method,
        heatmap_target,
    )
    heatmap_paths = [heatmap_path(path, heatmap_dir) for path in image_paths]
    ambiguous = [
        str(path)
        for path in heatmap_paths
        if path.is_file() and no_signal_path(path).is_file()
    ]
    if ambiguous:
        raise RuntimeError(
            "both heatmap and no-signal marker exist: " + ", ".join(ambiguous[:20])
        )
    unclassified_missing = [
        str(path)
        for path in heatmap_paths
        if not path.is_file() and not no_signal_path(path).is_file()
    ]
    if unclassified_missing:
        raise FileNotFoundError(
            "faithfulness found CAMs that are neither generated nor marked no-signal: "
            + ", ".join(unclassified_missing[:20])
        )

    model = load_image_model(args.model_path, args.model_family)
    models = prepare_cam_models(model, args.model_family, tuple(IMG_SIZE))
    random_data: RandomBaselineData | None = None
    if args.random_baseline:
        random_output = (
            args.output_dir
            / "faithfulness_foreground"
            / args.source_run_id
            / "random"
            / heatmap_target
        )
        ratio_signature = hashlib.sha256(ratios.tobytes()).hexdigest()[:12]
        prefix = (f"{args.subset}_random_seed{args.random_seed}_"
                  f"r{args.random_repeats}_grid{ratio_signature}")
        random_curves_path = random_output / f"{prefix}_curves.npz"
        random_trials_path = random_output / f"{prefix}_trials.csv.gz"
        random_metadata_path = random_output / f"{prefix}.meta.json"
        seed_context = "|".join(
            [
                dataset_name,
                args.split_type,
                str(args.split_seed),
                args.subset,
            ]
        )
        random_metadata: dict[str, object] = {
            "source_run_id": args.source_run_id,
            "training_seed": args.training_seed,
            "model_path": str(Path(args.model_path).resolve()),
            "model_content_sha256": _path_content_sha256(Path(args.model_path)),
            "model_family": args.model_family,
            "task_type": args.task_type,
            "target_class": heatmap_target,
            "dataset": dataset_name,
            "target_column": target_column,
            "split_type": args.split_type,
            "split_seed": args.split_seed,
            "label_scheme": args.label_scheme,
            "subset": args.subset,
            "ratios": ratios.tolist(),
            "random_seed": args.random_seed,
            "random_repeats": args.random_repeats,
            "perturbation_batch_size": args.perturbation_batch_size,
            "perturbation_baseline": "white_255",
            "perturbation_domain": PERTURBATION_DOMAIN,
            "foreground_policy": FOREGROUND_POLICY,
            "random_order_shared_across_targets": True,
            "seed_context": seed_context,
            "dataset_signature": _dataset_signature(image_paths, ground_truths),
        }
        cache_paths = [
            random_curves_path,
            random_trials_path,
            random_metadata_path,
        ]
        existing_cache_paths = [path for path in cache_paths if path.exists()]
        if existing_cache_paths and len(existing_cache_paths) != len(cache_paths):
            print(
                "discarding incomplete random baseline cache: "
                + ", ".join(str(path) for path in existing_cache_paths)
            )
            for path in existing_cache_paths:
                path.unlink()
        elif len(existing_cache_paths) == len(cache_paths):
            try:
                random_data = load_random_baseline(
                    curves_path=random_curves_path,
                    metadata_path=random_metadata_path,
                    expected_metadata=random_metadata,
                )
            except (BadZipFile, EOFError, KeyError, OSError, ValueError) as error:
                print(f"discarding stale random baseline cache: {error}")
                for path in cache_paths:
                    path.unlink(missing_ok=True)
            else:
                print(f"loaded random baseline cache: {random_curves_path}")
        if random_data is None:
            random_data = build_random_baseline(
                models.prediction_model,
                image_paths,
                ground_truths,
                target_mode=args.target_class,
                ratios=ratios,
                repeats=args.random_repeats,
                base_seed=args.random_seed,
                seed_context=seed_context,
                batch_size=args.perturbation_batch_size,
            )
            save_random_baseline(
                random_data,
                curves_path=random_curves_path,
                trials_path=random_trials_path,
                metadata_path=random_metadata_path,
                metadata=random_metadata,
            )
            print(f"saved random baseline cache: {random_curves_path}")

    records: list[dict[str, object]] = []
    deletion_scores: list[np.ndarray] = []
    insertion_scores: list[np.ndarray] = []
    foreground_counts: list[int] = []
    for row_number, ((_, row), image_path, cam_path) in enumerate(
        zip(frame.iterrows(), image_paths, heatmap_paths)
    ):
        target_class = None
        probability = None
        prediction_outcome = None
        if args.task_type == "classification":
            if random_data is not None:
                probability = float(random_data.positive_probabilities[row_number])
                target_class = int(random_data.target_classes[row_number])
            else:
                image_for_prediction = load_image_uint8(image_path)
                probability = float(
                    np.asarray(
                        models.prediction_model(
                            image_for_prediction.astype(np.float32)[None] / 255.0,
                            training=False,
                        )
                    ).reshape(-1)[0]
                )
                target_class = resolve_target_class(
                    args.target_class, probability, row[target_column]
                )
            prediction_outcome = _binary_prediction_outcome(
                probability, row[target_column]
            )

        # A positive-target CAM explains evidence for an actual positive model
        # decision.  Predicted-negative molecules are retained in the audit CSV
        # but are not mixed into positive-target faithfulness curves.
        if (
            args.target_class == "positive"
            and probability is not None
            and probability < 0.5
        ):
            records.append(
                {
                    "row_number": row_number,
                    "image_key": image_path.stem,
                    "status": "excluded_predicted_negative",
                    "curve_index": None,
                    "target_class": target_class,
                    "positive_probability": probability,
                    "prediction_outcome": prediction_outcome,
                    "ground_truth": row[target_column],
                    "reason_code": "predicted_negative",
                    "reason": "positive-target faithfulness requires P(y=1) >= 0.5",
                    "heatmap_minimum": None,
                    "heatmap_maximum": None,
                    "deletion_auc": None,
                    "insertion_auc": None,
                }
            )
            continue

        signal_path = no_signal_path(cam_path)
        if signal_path.is_file():
            payload = json.loads(signal_path.read_text(encoding="utf-8"))
            records.append(
                {
                    "row_number": row_number,
                    "image_key": image_path.stem,
                    "status": "no_signal",
                    "curve_index": None,
                    "target_class": target_class,
                    "positive_probability": probability,
                    "prediction_outcome": prediction_outcome,
                    "ground_truth": row[target_column],
                    "reason_code": payload.get("reason_code"),
                    "reason": payload.get("reason"),
                    "heatmap_minimum": payload.get("heatmap_minimum"),
                    "heatmap_maximum": payload.get("heatmap_maximum"),
                    "deletion_auc": None,
                    "insertion_auc": None,
                }
            )
            continue
        image = load_image_uint8(image_path)
        heatmap = validate_heatmap(
            np.load(cam_path, allow_pickle=False), expected_shape=image.shape[:2]
        )
        tie_seed = derive_repeat_seed(0, image_path.stem, 0, context="cam_tie_break_v1")
        try:
            result = evaluate_faithfulness(
                models.prediction_model, image, heatmap, ratios=ratios,
                task_type=args.task_type, target_class=target_class,
                batch_size=args.perturbation_batch_size, tie_seed=tie_seed,
            )
        except NoForegroundError as error:
            records.append(
                {
                    "row_number": row_number, "image_key": image_path.stem,
                    "status": "no_foreground", "curve_index": None,
                    "target_class": target_class,
                    "positive_probability": probability,
                    "prediction_outcome": prediction_outcome,
                    "ground_truth": row[target_column],
                    "reason_code": "no_foreground", "reason": str(error),
                    "heatmap_minimum": float(heatmap.min()),
                    "heatmap_maximum": float(heatmap.max()),
                    "n_foreground": 0, "deletion_auc": None,
                    "insertion_auc": None,
                }
            )
            continue
        records.append(
            {
                "row_number": row_number,
                "image_key": image_path.stem,
                "status": "evaluated",
                "curve_index": len(deletion_scores),
                "target_class": target_class,
                "positive_probability": probability,
                "prediction_outcome": prediction_outcome,
                "ground_truth": row[target_column],
                "reason_code": None,
                "reason": None,
                "heatmap_minimum": float(heatmap.min()),
                "heatmap_maximum": float(heatmap.max()),
                "n_foreground": result["n_foreground"],
                "deletion_auc": result["deletion_auc"],
                "insertion_auc": result["insertion_auc"],
            }
        )
        deletion_scores.append(result["deletion_scores"])
        insertion_scores.append(result["insertion_scores"])
        foreground_counts.append(int(result["n_foreground"]))
        ratios = result["deletion_ks"]

    output = (
        args.output_dir
        / "faithfulness_foreground"
        / args.source_run_id
        / args.cam_method
        / heatmap_target
    )
    output.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(records)
    if random_data is not None:
        if not np.array_equal(
            random_data.row_numbers, results["row_number"].to_numpy(dtype=np.int64)
        ):
            raise RuntimeError("random baseline rows do not match CAM result rows")
        random_deletion_mean = random_data.deletion_auc.mean(axis=1)
        random_insertion_mean = random_data.insertion_auc.mean(axis=1)
        ddof = 1 if random_data.repeats > 1 else 0
        results["positive_probability"] = random_data.positive_probabilities
        results["target_class"] = random_data.target_classes
        results["original_target_score"] = random_data.original_target_scores
        results["white_target_score"] = random_data.white_target_scores
        results["random_foreground_pixel_count"] = (
            random_data.foreground_pixel_counts
        )
        evaluated_mask = results["status"] == "evaluated"
        if not np.array_equal(
            results.loc[evaluated_mask, "n_foreground"].to_numpy(dtype=np.int64),
            random_data.foreground_pixel_counts[evaluated_mask.to_numpy()],
        ):
            raise RuntimeError("CAM and random baseline foreground counts differ")
        batched_positive_probability = _positive_probabilities_from_target_scores(
            random_data.original_target_scores,
            random_data.target_classes,
        )
        results["batched_positive_probability"] = batched_positive_probability
        results["batch_probability_delta"] = np.abs(
            random_data.positive_probabilities - batched_positive_probability
        )
        results["random_deletion_auc_mean"] = random_deletion_mean
        results["random_deletion_auc_std"] = random_data.deletion_auc.std(
            axis=1, ddof=ddof
        )
        results["random_insertion_auc_mean"] = random_insertion_mean
        results["random_insertion_auc_std"] = random_data.insertion_auc.std(
            axis=1, ddof=ddof
        )
        results["deletion_gain"] = (
            results["random_deletion_auc_mean"] - results["deletion_auc"]
        )
        results["insertion_gain"] = (
            results["insertion_auc"] - results["random_insertion_auc_mean"]
        )
    results.to_csv(output / f"{args.subset}_results.csv", index=False)
    np.save(output / f"{args.subset}_ratios.npy", ratios, allow_pickle=False)
    np.save(
        output / f"{args.subset}_foreground_pixel_counts.npy",
        np.asarray(foreground_counts, dtype=np.int64), allow_pickle=False,
    )
    (output / f"{args.subset}_faithfulness.meta.json").write_text(
        json.dumps(
            {"schema_version": 2, "perturbation_domain": PERTURBATION_DOMAIN,
             "foreground_policy": FOREGROUND_POLICY,
             "perturbation_baseline": "white_255", "ratios": ratios.tolist(),
             "cam_tie_break": "seeded_permutation_v1"},
            ensure_ascii=False, indent=2,
        ), encoding="utf-8",
    )
    curve_shape = (0, len(ratios))
    np.save(
        output / f"{args.subset}_deletion_scores.npy",
        np.stack(deletion_scores)
        if deletion_scores
        else np.empty(curve_shape, dtype=np.float32),
        allow_pickle=False,
    )
    np.save(
        output / f"{args.subset}_insertion_scores.npy",
        np.stack(insertion_scores)
        if insertion_scores
        else np.empty(curve_shape, dtype=np.float32),
        allow_pickle=False,
    )
    if random_data is not None:
        _write_faithfulness_summary(
            results,
            output / f"{args.subset}_faithfulness_summary.csv",
            bootstrap_repeats=args.bootstrap_repeats,
            bootstrap_seed=args.random_seed,
        )
        if args.target_class == "positive":
            for outcome in ("TP", "FP"):
                _write_faithfulness_summary(
                    results[results["prediction_outcome"] == outcome],
                    output / f"{args.subset}_faithfulness_summary_{outcome.lower()}.csv",
                    bootstrap_repeats=args.bootstrap_repeats,
                    bootstrap_seed=args.random_seed,
                )
    evaluated = results[results["status"] == "evaluated"]
    n_no_signal = int((results["status"] == "no_signal").sum())
    n_excluded_predicted_negative = int(
        (results["status"] == "excluded_predicted_negative").sum()
    )
    valid_rate = len(evaluated) / len(results) if len(results) else float("nan")
    if not args.no_mlflow:
        metrics: dict[str, float | int] = {
            "n_molecules": len(results),
            "n_evaluated": len(evaluated),
            "n_no_signal": n_no_signal,
            "n_excluded_predicted_negative": n_excluded_predicted_negative,
            "valid_cam_rate": valid_rate,
        }
        if not evaluated.empty:
            metrics.update(
                {
                    "mean_deletion_auc": float(evaluated.deletion_auc.mean()),
                    "mean_insertion_auc": float(evaluated.insertion_auc.mean()),
                }
            )
        run_id = log_cam_run(
            run_name=f"faithfulness_{args.cam_method}_{args.task_name}_{args.subset}",
            params={
                "source_run_id": args.source_run_id,
                "dataset": dataset_name,
                "target": target_column,
                "task_type": args.task_type,
                "split_type": args.split_type,
                "split_seed": args.split_seed,
                "label_scheme": args.label_scheme,
                "subset": args.subset,
                "cam_method": args.cam_method,
                "target_class": heatmap_target,
                "ratios": ",".join(map(str, ratios)),
                "perturbation_domain": PERTURBATION_DOMAIN,
            },
            metrics=metrics,
            tags={"run_type": "cam_faithfulness"},
            artifacts=output.glob(f"{args.subset}_*"),
            tracking_uri=args.tracking_uri,
        )
        print(f"CAM evaluation MLflow run: {run_id}")
    if evaluated.empty:
        print(
            f"faithfulness complete: evaluated=0, no_signal={n_no_signal}, "
            f"excluded_predicted_negative={n_excluded_predicted_negative}, "
            "no AUC values available"
        )
    else:
        print(
            f"faithfulness complete: evaluated={len(evaluated)}, "
            f"no_signal={n_no_signal}, valid_rate={valid_rate:.6f}, "
            f"excluded_predicted_negative={n_excluded_predicted_negative}, "
            f"mean deletion AUC={evaluated.deletion_auc.mean():.6f}, "
            f"mean insertion AUC={evaluated.insertion_auc.mean():.6f}"
        )


def run_iou(args: argparse.Namespace) -> None:
    _require(args, ["heatmap_dirs"])
    directories = [path.resolve() for path in args.heatmap_dirs]
    for directory in directories:
        if not directory.is_dir():
            raise FileNotFoundError(f"heatmap directory not found: {directory}")
    labels = args.dir_labels or [directory.name for directory in directories]
    if len(labels) != len(directories):
        raise ValueError("--dir_labels must match --heatmap_dirs")
    key_sets = [
        {path.stem for path in directory.glob("*.npy")} for directory in directories
    ]
    if not key_sets:
        raise ValueError("no heatmap directories supplied")
    all_keys = set.union(*key_sets)
    common_keys = set.intersection(*key_sets)
    if common_keys != all_keys:
        missing_report = {
            labels[index]: sorted(all_keys - keys)
            for index, keys in enumerate(key_sets)
            if keys != all_keys
        }
        raise FileNotFoundError(
            "IoU requires identical heatmap sets; missing files: "
            + json.dumps(missing_report, ensure_ascii=False)
        )
    if not common_keys:
        raise ValueError("heatmap directories contain no .npy files")
    detail, summary = evaluate_iou(
        directories, labels, args.k_values, sorted(common_keys)
    )
    output = args.output_dir / "iou"
    output.mkdir(parents=True, exist_ok=True)
    detail.to_csv(output / "iou_detail.csv", index=False)
    summary.to_csv(output / "iou_summary.csv", index=False)
    if not args.no_mlflow:
        metrics = {"n_molecules": len(common_keys)}
        for _, row in summary.iterrows():
            pair = str(row["pair_label"]).replace(" ", "_")
            k = f"{float(row['k']):g}".replace(".", "p")
            metrics[f"mean_iou_{pair}_k{k}"] = float(row["mean_iou"])
        run_id = log_cam_run(
            run_name="iou_" + "_".join(labels),
            params={
                "heatmap_dirs": "|".join(str(path) for path in directories),
                "dir_labels": "|".join(labels),
                "k_values": ",".join(str(value) for value in args.k_values),
            },
            metrics=metrics,
            tags={"run_type": "cam_iou"},
            artifacts=[output / "iou_detail.csv", output / "iou_summary.csv"],
            tracking_uri=args.tracking_uri,
        )
        print(f"CAM evaluation MLflow run: {run_id}")
    print(summary.to_string(index=False))


def main() -> None:
    args = parse_args()
    if args.eval_type == "faithfulness":
        run_faithfulness(args)
    else:
        run_iou(args)


if __name__ == "__main__":
    main()
