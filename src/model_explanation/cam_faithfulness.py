"""Foreground-only deletion and insertion faithfulness metrics."""

from __future__ import annotations

import hashlib
import numpy as np

from model_explanation.cam_generation import validate_heatmap


DEFAULT_FOREGROUND_RATIOS = np.asarray(
    [0, .01, .02, .05, .10, .15, .20, .30, .40, .50, .60, .70, .80, .90, 1],
    dtype=np.float64,
)
PERTURBATION_DOMAIN = "foreground"
FOREGROUND_POLICY = "rgb_differs_from_white_255"


class NoForegroundError(ValueError):
    """The image contains no pixel that differs from white."""


def resolve_ratio_grid(*, steps=None, ratios=None) -> np.ndarray:
    if steps is not None and ratios is not None:
        raise ValueError("specify either steps or ratios, not both")
    if ratios is None:
        if steps is None:
            return DEFAULT_FOREGROUND_RATIOS.copy()
        if steps < 1:
            raise ValueError("steps must be at least 1")
        return np.linspace(0.0, 1.0, steps + 1)
    values = np.asarray(ratios, dtype=np.float64)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("ratios must be one-dimensional with at least 2 values")
    if not np.isfinite(values).all():
        raise ValueError("ratios must contain only finite values")
    if values[0] != 0 or values[-1] != 1:
        raise ValueError("ratios must start at 0 and end at 1")
    if np.any(np.diff(values) <= 0) or np.any((values < 0) | (values > 1)):
        raise ValueError("ratios must be strictly increasing within [0, 1]")
    return values.copy()


def foreground_pixel_indices(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] < 1:
        raise ValueError(f"image must have shape (height, width, channels), got {image.shape}")
    return np.flatnonzero(np.any(image != 255, axis=2)).astype(np.intp, copy=False)


def _validate_indices(indices, image_shape) -> np.ndarray:
    values = np.asarray(indices)
    size = int(np.prod(image_shape))
    if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
        raise ValueError("pixel indices must be a one-dimensional integer array")
    values = values.astype(np.intp, copy=False)
    if len(values) and (values.min() < 0 or values.max() >= size):
        raise ValueError("pixel indices contain an out-of-range value")
    if len(np.unique(values)) != len(values):
        raise ValueError("pixel indices must be unique")
    return values


def _validate_pixel_order(order, image_shape, eligible_indices=None) -> np.ndarray:
    order = _validate_indices(order, image_shape)
    expected = (np.arange(int(np.prod(image_shape)), dtype=np.intp)
                if eligible_indices is None else _validate_indices(eligible_indices, image_shape))
    if len(order) != len(expected) or not np.array_equal(np.sort(order), np.sort(expected)):
        raise ValueError("order must be a permutation of the eligible pixel indices")
    return order


def pixel_order_from_heatmap(heatmap, *, eligible_indices=None, tie_seed=0) -> np.ndarray:
    heatmap = validate_heatmap(heatmap, reject_constant=False)
    eligible = (np.arange(heatmap.size, dtype=np.intp) if eligible_indices is None
                else _validate_indices(eligible_indices, heatmap.shape))
    if not len(eligible):
        return eligible
    scores = heatmap.reshape(-1)[eligible]
    tie_keys = np.random.default_rng(tie_seed).permutation(len(eligible))
    return eligible[np.lexsort((tie_keys, -scores))]


def derive_repeat_seed(base_seed, image_key, repeat_index, *, context="") -> int:
    if repeat_index < 0:
        raise ValueError("repeat_index must be non-negative")
    payload = f"{base_seed}:{context}:{image_key}:{repeat_index}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def random_pixel_order(image_shape, *, seed, eligible_indices=None) -> np.ndarray:
    if len(image_shape) != 2 or any(size < 1 for size in image_shape):
        raise ValueError(f"image_shape must contain two positive sizes: {image_shape}")
    eligible = (np.arange(int(np.prod(image_shape)), dtype=np.intp)
                if eligible_indices is None else _validate_indices(eligible_indices, image_shape))
    return np.random.default_rng(seed).permutation(eligible)


def _mask_from_validated_order(order, image_shape, ratio) -> np.ndarray:
    if not 0 <= ratio <= 1:
        raise ValueError(f"ratio must be in [0, 1], got {ratio}")
    mask = np.zeros(int(np.prod(image_shape)), dtype=bool)
    count = int(round(len(order) * ratio))
    if count:
        mask[order[:count]] = True
    return mask.reshape(image_shape)


def _mask_from_order(order, image_shape, ratio) -> np.ndarray:
    return _mask_from_validated_order(
        _validate_pixel_order(order, image_shape), image_shape, ratio
    )


def _top_n_mask(heatmap, ratio) -> np.ndarray:
    heatmap = validate_heatmap(heatmap, reject_constant=False)
    return _mask_from_order(pixel_order_from_heatmap(heatmap), heatmap.shape, ratio)


def mask_top_ratio_from_order(image, order, ratio) -> np.ndarray:
    masked = image.copy()
    order = _validate_indices(order, image.shape[:2])
    masked[_mask_from_validated_order(order, image.shape[:2], ratio)] = 255
    return masked


def reveal_top_ratio_from_order(image, order, ratio) -> np.ndarray:
    revealed = np.full_like(image, 255)
    order = _validate_indices(order, image.shape[:2])
    mask = _mask_from_validated_order(order, image.shape[:2], ratio)
    revealed[mask] = image[mask]
    return revealed


def mask_top_ratio(image, heatmap, ratio) -> np.ndarray:
    heatmap = validate_heatmap(heatmap, image.shape[:2])
    eligible = foreground_pixel_indices(image)
    return mask_top_ratio_from_order(
        image, pixel_order_from_heatmap(heatmap, eligible_indices=eligible), ratio
    )


def reveal_top_ratio(image, heatmap, ratio) -> np.ndarray:
    heatmap = validate_heatmap(heatmap, image.shape[:2])
    eligible = foreground_pixel_indices(image)
    return reveal_top_ratio_from_order(
        image, pixel_order_from_heatmap(heatmap, eligible_indices=eligible), ratio
    )


def _predict_batch(model, images, task_type, target_class, batch_size) -> np.ndarray:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    values = []
    for start in range(0, len(images), batch_size):
        inputs = np.stack(images[start:start + batch_size]).astype(np.float32) / 255
        predictions = np.asarray(model(inputs, training=False)).reshape(-1)
        if task_type == "regression":
            scores = predictions
        else:
            if target_class is None:
                raise ValueError("classification faithfulness requires target_class")
            scores = predictions if target_class == 1 else 1 - predictions
        values.append(np.asarray(scores, dtype=np.float32))
    return np.concatenate(values)


def _compute_curve_from_order(
    model, image, order, *, mode, ratios, task_type, target_class, batch_size,
    eligible_indices=None, validate_order=True,
):
    if mode not in {"deletion", "insertion"}:
        raise ValueError(f"unsupported curve mode: {mode}")
    ratios = resolve_ratio_grid(ratios=ratios)
    if validate_order:
        order = _validate_pixel_order(order, image.shape[:2], eligible_indices)
    images = []
    for ratio in ratios:
        mask = _mask_from_validated_order(order, image.shape[:2], float(ratio))
        perturbed = image.copy() if mode == "deletion" else np.full_like(image, 255)
        if mode == "deletion":
            perturbed[mask] = 255
        else:
            perturbed[mask] = image[mask]
        images.append(perturbed)
    start = image if mode == "deletion" else np.full_like(image, 255)
    end = np.full_like(image, 255) if mode == "deletion" else image
    if not np.array_equal(images[0], start) or not np.array_equal(images[-1], end):
        raise RuntimeError(f"{mode} curve endpoint invariant failed")
    return ratios, _predict_batch(model, images, task_type, target_class, batch_size)


def _cam_order(image, heatmap, tie_seed):
    eligible = foreground_pixel_indices(image)
    if not len(eligible):
        raise NoForegroundError("image contains no pixels differing from white_255")
    return eligible, pixel_order_from_heatmap(
        heatmap, eligible_indices=eligible, tie_seed=tie_seed
    )


def _compute_cam_curve(model, image, heatmap, *, mode, steps, ratios, task_type,
                       target_class, batch_size, tie_seed):
    heatmap = validate_heatmap(heatmap, image.shape[:2])
    grid = resolve_ratio_grid(steps=steps, ratios=ratios)
    eligible, order = _cam_order(image, heatmap, tie_seed)
    return _compute_curve_from_order(
        model, image, order, mode=mode, ratios=grid, task_type=task_type,
        target_class=target_class, batch_size=batch_size, eligible_indices=eligible,
    )


def compute_deletion_curve(model, image, heatmap, *, steps=None, ratios=None,
                           task_type="classification", target_class=None,
                           batch_size=1, tie_seed=0):
    return _compute_cam_curve(
        model, image, heatmap, mode="deletion", steps=steps, ratios=ratios,
        task_type=task_type, target_class=target_class, batch_size=batch_size,
        tie_seed=tie_seed,
    )


def compute_insertion_curve(model, image, heatmap, *, steps=None, ratios=None,
                            task_type="classification", target_class=None,
                            batch_size=1, tie_seed=0):
    return _compute_cam_curve(
        model, image, heatmap, mode="insertion", steps=steps, ratios=ratios,
        task_type=task_type, target_class=target_class, batch_size=batch_size,
        tie_seed=tie_seed,
    )


def auc_from_curve(ratios, scores) -> float:
    return float(np.trapz(scores, ratios))


def evaluate_faithfulness(model, image, heatmap, *, steps=None, ratios=None,
                          task_type="classification", target_class=None,
                          batch_size=1, tie_seed=0):
    eligible = foreground_pixel_indices(image)
    if not len(eligible):
        raise NoForegroundError("image contains no pixels differing from white_255")
    heatmap = validate_heatmap(heatmap, image.shape[:2])
    grid = resolve_ratio_grid(steps=steps, ratios=ratios)
    order = pixel_order_from_heatmap(
        heatmap, eligible_indices=eligible, tie_seed=tie_seed
    )
    kwargs = dict(ratios=grid, task_type=task_type, target_class=target_class,
                  batch_size=batch_size, eligible_indices=eligible)
    deletion_x, deletion_y = _compute_curve_from_order(
        model, image, order, mode="deletion", **kwargs
    )
    insertion_x, insertion_y = _compute_curve_from_order(
        model, image, order, mode="insertion", **kwargs
    )
    return {
        "deletion_auc": auc_from_curve(deletion_x, deletion_y),
        "insertion_auc": auc_from_curve(insertion_x, insertion_y),
        "target_class": target_class,
        "deletion_ks": deletion_x, "deletion_scores": deletion_y,
        "insertion_ks": insertion_x, "insertion_scores": insertion_y,
        "n_foreground": len(eligible),
        "perturbed_pixel_counts": np.rint(grid * len(eligible)).astype(np.int64),
    }


def evaluate_random_baseline(model, image, *, repeat_seeds, steps=None, ratios=None,
                             target_class, batch_size=32):
    seeds = np.asarray(repeat_seeds, dtype=np.uint64)
    if seeds.ndim != 1 or not len(seeds):
        raise ValueError("repeat_seeds must be a non-empty one-dimensional sequence")
    grid = resolve_ratio_grid(steps=steps, ratios=ratios)
    eligible = foreground_pixel_indices(image)
    deletion_scores, insertion_scores = [], []
    for seed in seeds:
        order = random_pixel_order(
            image.shape[:2], seed=int(seed), eligible_indices=eligible
        )
        order = _validate_pixel_order(order, image.shape[:2], eligible)
        common = dict(ratios=grid, task_type="classification",
                      target_class=target_class, batch_size=batch_size,
                      validate_order=False)
        deletion_scores.append(_compute_curve_from_order(
            model, image, order, mode="deletion", **common
        )[1])
        insertion_scores.append(_compute_curve_from_order(
            model, image, order, mode="insertion", **common
        )[1])
    deletion, insertion = np.stack(deletion_scores), np.stack(insertion_scores)
    return {
        "ratios": grid, "repeat_seeds": seeds,
        "deletion_scores": deletion, "insertion_scores": insertion,
        "deletion_auc": np.trapz(deletion, grid, axis=1),
        "insertion_auc": np.trapz(insertion, grid, axis=1),
        "n_foreground": np.asarray(len(eligible), dtype=np.int64),
        "perturbed_pixel_counts": np.rint(grid * len(eligible)).astype(np.int64),
    }
