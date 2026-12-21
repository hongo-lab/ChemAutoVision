"""Persistent random-order baselines for CAM faithfulness evaluation."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from uuid import uuid4

import numpy as np
import pandas as pd

from model_explanation.cam_faithfulness import (
    derive_repeat_seed,
    evaluate_random_baseline,
    resolve_ratio_grid,
)
from model_explanation.cam_generation import resolve_target_class
from model_explanation.cam_io import load_image_uint8


SCHEMA_VERSION = 2
WARN_BATCH_ENDPOINT_PROBABILITY_DELTA = 0.005
HIGH_BATCH_ENDPOINT_PROBABILITY_DELTA = 0.010
MAX_BATCH_ENDPOINT_PROBABILITY_DELTA = 0.050


@dataclass(frozen=True)
class RandomBaselineData:
    row_numbers: np.ndarray
    image_keys: np.ndarray
    ratios: np.ndarray
    positive_probabilities: np.ndarray
    target_classes: np.ndarray
    original_target_scores: np.ndarray
    white_target_scores: np.ndarray
    repeat_seeds: np.ndarray
    deletion_scores: np.ndarray
    insertion_scores: np.ndarray
    deletion_auc: np.ndarray
    insertion_auc: np.ndarray
    foreground_pixel_counts: np.ndarray

    @property
    def repeats(self) -> int:
        return int(self.repeat_seeds.shape[1])


def build_random_baseline(
    model,
    image_paths: Sequence[Path],
    ground_truths: Sequence[object],
    *,
    target_mode: str,
    repeats: int,
    base_seed: int,
    seed_context: str,
    batch_size: int,
    steps: int | None = None,
    ratios: Sequence[float] | np.ndarray | None = None,
) -> RandomBaselineData:
    if repeats < 1:
        raise ValueError("random repeats must be at least 1")
    if len(image_paths) != len(ground_truths):
        raise ValueError("image_paths and ground_truths must have the same length")

    image_keys: list[str] = []
    positive_probabilities: list[float] = []
    target_classes: list[int] = []
    original_target_scores: list[float] = []
    white_target_scores: list[float] = []
    repeat_seed_rows: list[np.ndarray] = []
    deletion_score_rows: list[np.ndarray] = []
    insertion_score_rows: list[np.ndarray] = []
    deletion_auc_rows: list[np.ndarray] = []
    insertion_auc_rows: list[np.ndarray] = []
    ratios = resolve_ratio_grid(steps=steps, ratios=ratios)
    foreground_pixel_counts: list[int] = []

    for image_path, ground_truth in zip(image_paths, ground_truths):
        image = load_image_uint8(image_path)
        probability = float(
            np.asarray(
                model(image.astype(np.float32)[None] / 255.0, training=False)
            ).reshape(-1)[0]
        )
        target_class = resolve_target_class(target_mode, probability, ground_truth)
        image_key = image_path.stem
        seeds = np.asarray(
            [
                derive_repeat_seed(
                    base_seed,
                    image_key,
                    repeat_index,
                    context=seed_context,
                )
                for repeat_index in range(repeats)
            ],
            dtype=np.uint64,
        )
        result = evaluate_random_baseline(
            model,
            image,
            repeat_seeds=seeds,
            ratios=ratios,
            target_class=target_class,
            batch_size=batch_size,
        )
        deletion = np.asarray(result["deletion_scores"], dtype=np.float32)
        insertion = np.asarray(result["insertion_scores"], dtype=np.float32)
        # The model may differ slightly between single-image inference above and
        # the batched inference used for each curve (for example, because cuDNN
        # selects a different numerical kernel).  Faithfulness comparisons must
        # use the endpoints actually present in the curves.  Validate that every
        # repeat and both curve directions share those endpoints instead of
        # comparing them with the separately computed selection probability.
        original_score = float(deletion[0, 0])
        white_score = float(insertion[0, 0])
        if not (
            np.allclose(deletion[:, 0], original_score)
            and np.allclose(insertion[:, -1], original_score)
            and np.allclose(deletion[:, -1], white_score)
            and np.allclose(insertion[:, 0], white_score)
        ):
            raise RuntimeError(
                f"random curve endpoints disagree across repeats or directions "
                f"for {image_path}"
            )
        batched_probability = (
            original_score if target_class == 1 else 1.0 - original_score
        )
        probability_delta = abs(probability - batched_probability)
        if (
            target_mode == "predicted"
            and int(batched_probability >= 0.5) != target_class
        ):
            raise RuntimeError(
                "single-image and batched inference resolve different predicted "
                f"classes for {image_path}: single_probability={probability:.9f}, "
                f"batched_probability={batched_probability:.9f}"
            )
        if probability_delta >= MAX_BATCH_ENDPOINT_PROBABILITY_DELTA:
            raise RuntimeError(
                "single-image and batched inference probabilities differ by at "
                f"least {MAX_BATCH_ENDPOINT_PROBABILITY_DELTA:.3f} for "
                f"{image_path}: single_probability={probability:.9f}, "
                f"batched_probability={batched_probability:.9f}, "
                f"absolute_delta={probability_delta:.9f}"
            )
        if probability_delta > HIGH_BATCH_ENDPOINT_PROBABILITY_DELTA:
            warning_threshold = HIGH_BATCH_ENDPOINT_PROBABILITY_DELTA
            warning_level = "large "
        elif probability_delta > WARN_BATCH_ENDPOINT_PROBABILITY_DELTA:
            warning_threshold = WARN_BATCH_ENDPOINT_PROBABILITY_DELTA
            warning_level = ""
        else:
            warning_threshold = None
            warning_level = ""
        if warning_threshold is not None:
            print(
                f"WARNING: {warning_level}single-image and batched inference "
                f"probabilities differ by more than {warning_threshold:.3f} for "
                f"{image_path}: single_probability={probability:.9f}, "
                f"batched_probability={batched_probability:.9f}, "
                f"absolute_delta={probability_delta:.9f}",
                flush=True,
            )

        image_keys.append(image_key)
        positive_probabilities.append(probability)
        target_classes.append(target_class)
        original_target_scores.append(original_score)
        white_target_scores.append(white_score)
        repeat_seed_rows.append(seeds)
        deletion_score_rows.append(deletion)
        insertion_score_rows.append(insertion)
        deletion_auc_rows.append(np.asarray(result["deletion_auc"], dtype=np.float32))
        insertion_auc_rows.append(np.asarray(result["insertion_auc"], dtype=np.float32))
        foreground_pixel_counts.append(int(result["n_foreground"]))

    curve_shape = (0, repeats, len(ratios))
    auc_shape = (0, repeats)
    return RandomBaselineData(
        row_numbers=np.arange(len(image_paths), dtype=np.int64),
        image_keys=np.asarray(image_keys, dtype=str),
        ratios=ratios,
        positive_probabilities=np.asarray(positive_probabilities, dtype=np.float32),
        target_classes=np.asarray(target_classes, dtype=np.int8),
        original_target_scores=np.asarray(original_target_scores, dtype=np.float32),
        white_target_scores=np.asarray(white_target_scores, dtype=np.float32),
        repeat_seeds=(
            np.stack(repeat_seed_rows)
            if repeat_seed_rows
            else np.empty(auc_shape, dtype=np.uint64)
        ),
        deletion_scores=(
            np.stack(deletion_score_rows)
            if deletion_score_rows
            else np.empty(curve_shape, dtype=np.float32)
        ),
        insertion_scores=(
            np.stack(insertion_score_rows)
            if insertion_score_rows
            else np.empty(curve_shape, dtype=np.float32)
        ),
        deletion_auc=(
            np.stack(deletion_auc_rows)
            if deletion_auc_rows
            else np.empty(auc_shape, dtype=np.float32)
        ),
        insertion_auc=(
            np.stack(insertion_auc_rows)
            if insertion_auc_rows
            else np.empty(auc_shape, dtype=np.float32)
        ),
        foreground_pixel_counts=np.asarray(foreground_pixel_counts, dtype=np.int64),
    )


def save_random_baseline(
    data: RandomBaselineData,
    *,
    curves_path: Path,
    trials_path: Path,
    metadata_path: Path,
    metadata: dict[str, object],
) -> None:
    curves_path.parent.mkdir(parents=True, exist_ok=True)
    final_paths = (curves_path, trials_path, metadata_path)
    for path in final_paths:
        for stale in path.parent.glob(f".{path.name}.*.tmp"):
            stale.unlink(missing_ok=True)
    temporary_paths = tuple(
        path.with_name(f".{path.name}.{uuid4().hex}.tmp") for path in final_paths
    )
    curves_temporary, trials_temporary, metadata_temporary = temporary_paths
    records: list[dict[str, object]] = []
    for row_index, row_number in enumerate(data.row_numbers):
        for repeat_index in range(data.repeats):
            records.append(
                {
                    "row_number": int(row_number),
                    "image_key": str(data.image_keys[row_index]),
                    "repeat_index": repeat_index,
                    "repeat_seed": int(data.repeat_seeds[row_index, repeat_index]),
                    "random_deletion_auc": float(
                        data.deletion_auc[row_index, repeat_index]
                    ),
                    "random_insertion_auc": float(
                        data.insertion_auc[row_index, repeat_index]
                    ),
                }
            )
    payload = {"schema_version": SCHEMA_VERSION, **metadata}
    try:
        with curves_temporary.open("wb") as handle:
            np.savez_compressed(
                handle,
                row_numbers=data.row_numbers,
                image_keys=data.image_keys,
                ratios=data.ratios,
                positive_probabilities=data.positive_probabilities,
                target_classes=data.target_classes,
                original_target_scores=data.original_target_scores,
                white_target_scores=data.white_target_scores,
                repeat_seeds=data.repeat_seeds,
                deletion_scores=data.deletion_scores,
                insertion_scores=data.insertion_scores,
                deletion_auc=data.deletion_auc,
                insertion_auc=data.insertion_auc,
                foreground_pixel_counts=data.foreground_pixel_counts,
            )
        pd.DataFrame.from_records(records).to_csv(
            trials_temporary, index=False, compression="gzip"
        )
        metadata_temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # Metadata is the commit marker. Remove an old marker before replacing
        # data files, then publish the new marker only after both are complete.
        metadata_path.unlink(missing_ok=True)
        os.replace(curves_temporary, curves_path)
        os.replace(trials_temporary, trials_path)
        os.replace(metadata_temporary, metadata_path)
    finally:
        for path in temporary_paths:
            path.unlink(missing_ok=True)


def load_random_baseline(
    *,
    curves_path: Path,
    metadata_path: Path,
    expected_metadata: dict[str, object],
) -> RandomBaselineData:
    actual = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected = {"schema_version": SCHEMA_VERSION, **expected_metadata}
    if actual != expected:
        raise ValueError(
            f"random baseline metadata does not match {metadata_path}; "
            "use a different seed/repeat/step configuration or remove the stale cache"
        )
    with np.load(curves_path, allow_pickle=False) as values:
        return RandomBaselineData(
            row_numbers=values["row_numbers"],
            image_keys=values["image_keys"],
            ratios=values["ratios"],
            positive_probabilities=values["positive_probabilities"],
            target_classes=values["target_classes"],
            original_target_scores=values["original_target_scores"],
            white_target_scores=values["white_target_scores"],
            repeat_seeds=values["repeat_seeds"],
            deletion_scores=values["deletion_scores"],
            insertion_scores=values["insertion_scores"],
            deletion_auc=values["deletion_auc"],
            insertion_auc=values["insertion_auc"],
            foreground_pixel_counts=values["foreground_pixel_counts"],
        )
