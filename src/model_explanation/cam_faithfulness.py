"""Deletion and insertion faithfulness metrics for CAM heatmaps."""

from __future__ import annotations

import hashlib

import numpy as np

from model_explanation.cam_generation import binary_target_score, validate_heatmap


def pixel_order_from_heatmap(heatmap: np.ndarray) -> np.ndarray:
    heatmap = validate_heatmap(heatmap, reject_constant=False)
    return np.argsort(-heatmap.reshape(-1), kind="stable")


def derive_repeat_seed(
    base_seed: int,
    image_key: str,
    repeat_index: int,
    *,
    context: str = "",
) -> int:
    if repeat_index < 0:
        raise ValueError("repeat_index must be non-negative")
    payload = f"{base_seed}:{context}:{image_key}:{repeat_index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")


def random_pixel_order(image_shape: tuple[int, int], *, seed: int) -> np.ndarray:
    if len(image_shape) != 2 or any(size < 1 for size in image_shape):
        raise ValueError(f"image_shape must contain two positive sizes: {image_shape}")
    return np.random.default_rng(seed).permutation(int(np.prod(image_shape)))


def _mask_from_order(
    order: np.ndarray, image_shape: tuple[int, int], ratio: float
) -> np.ndarray:
    if not 0.0 <= ratio <= 1.0:
        raise ValueError(f"ratio must be in [0, 1], got {ratio}")
    order = _validate_pixel_order(order, image_shape)
    return _mask_from_validated_order(order, image_shape, ratio)


def _validate_pixel_order(
    order: np.ndarray, image_shape: tuple[int, int]
) -> np.ndarray:
    order = np.asarray(order)
    size = int(np.prod(image_shape))
    if order.shape != (size,):
        raise ValueError(f"order must have shape ({size},), got {order.shape}")
    if not np.issubdtype(order.dtype, np.integer):
        raise ValueError("order must contain integer pixel indices")
    if size and (int(order.min()) < 0 or int(order.max()) >= size):
        raise ValueError("order contains an out-of-range pixel index")
    counts = np.bincount(order.astype(np.intp, copy=False), minlength=size)
    if not np.all(counts == 1):
        raise ValueError("order must be a permutation of all pixel indices")
    return order


def _mask_from_validated_order(
    order: np.ndarray, image_shape: tuple[int, int], ratio: float
) -> np.ndarray:
    size = int(np.prod(image_shape))
    count = int(round(size * ratio))
    mask = np.zeros(size, dtype=bool)
    if count:
        mask[order[:count]] = True
    return mask.reshape(image_shape)


def _top_n_mask(heatmap: np.ndarray, ratio: float) -> np.ndarray:
    heatmap = validate_heatmap(heatmap, reject_constant=False)
    return _mask_from_order(pixel_order_from_heatmap(heatmap), heatmap.shape, ratio)


def mask_top_ratio_from_order(
    image: np.ndarray, order: np.ndarray, ratio: float
) -> np.ndarray:
    masked = image.copy()
    masked[_mask_from_order(order, image.shape[:2], ratio)] = 255
    return masked


def reveal_top_ratio_from_order(
    image: np.ndarray, order: np.ndarray, ratio: float
) -> np.ndarray:
    revealed = np.full_like(image, 255)
    mask = _mask_from_order(order, image.shape[:2], ratio)
    revealed[mask] = image[mask]
    return revealed


def mask_top_ratio(image: np.ndarray, heatmap: np.ndarray, ratio: float) -> np.ndarray:
    heatmap = validate_heatmap(heatmap, image.shape[:2])
    return mask_top_ratio_from_order(image, pixel_order_from_heatmap(heatmap), ratio)


def reveal_top_ratio(
    image: np.ndarray, heatmap: np.ndarray, ratio: float
) -> np.ndarray:
    heatmap = validate_heatmap(heatmap, image.shape[:2])
    return reveal_top_ratio_from_order(image, pixel_order_from_heatmap(heatmap), ratio)


def _predict(
    model, image: np.ndarray, task_type: str, target_class: int | None
) -> float:
    inputs = image.astype(np.float32)[None] / 255.0
    predictions = model(inputs, training=False)
    if task_type == "regression":
        return float(np.asarray(predictions).reshape(-1)[0])
    if target_class is None:
        raise ValueError("classification faithfulness requires target_class")
    return binary_target_score(predictions, target_class)


def _predict_batch(
    model,
    images: list[np.ndarray],
    task_type: str,
    target_class: int | None,
    batch_size: int,
) -> np.ndarray:
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    values: list[np.ndarray] = []
    for start in range(0, len(images), batch_size):
        inputs = np.stack(images[start : start + batch_size]).astype(np.float32) / 255.0
        predictions = np.asarray(model(inputs, training=False)).reshape(-1)
        if task_type == "regression":
            scores = predictions
        else:
            if target_class is None:
                raise ValueError("classification faithfulness requires target_class")
            scores = predictions if target_class == 1 else 1.0 - predictions
        values.append(np.asarray(scores, dtype=np.float32))
    return np.concatenate(values) if values else np.empty(0, dtype=np.float32)


def _compute_curve_from_order(
    model,
    image: np.ndarray,
    order: np.ndarray,
    *,
    mode: str,
    steps: int,
    task_type: str,
    target_class: int | None,
    batch_size: int,
    validate_order: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    if steps < 1:
        raise ValueError("steps must be at least 1")
    if mode not in {"deletion", "insertion"}:
        raise ValueError(f"unsupported curve mode: {mode}")
    ratios = np.linspace(0.0, 1.0, steps + 1)
    if validate_order:
        order = _validate_pixel_order(order, image.shape[:2])
    images: list[np.ndarray] = []
    for ratio in ratios:
        mask = _mask_from_validated_order(order, image.shape[:2], float(ratio))
        if mode == "deletion":
            perturbed = image.copy()
            perturbed[mask] = 255
        else:
            perturbed = np.full_like(image, 255)
            perturbed[mask] = image[mask]
        images.append(perturbed)
    scores = _predict_batch(model, images, task_type, target_class, batch_size)
    return ratios, scores


def compute_deletion_curve(
    model,
    image: np.ndarray,
    heatmap: np.ndarray,
    *,
    steps: int = 10,
    task_type: str = "classification",
    target_class: int | None = None,
    batch_size: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    heatmap = validate_heatmap(heatmap, image.shape[:2])
    return _compute_curve_from_order(
        model,
        image,
        pixel_order_from_heatmap(heatmap),
        mode="deletion",
        steps=steps,
        task_type=task_type,
        target_class=target_class,
        batch_size=batch_size,
    )


def compute_insertion_curve(
    model,
    image: np.ndarray,
    heatmap: np.ndarray,
    *,
    steps: int = 10,
    task_type: str = "classification",
    target_class: int | None = None,
    batch_size: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    heatmap = validate_heatmap(heatmap, image.shape[:2])
    return _compute_curve_from_order(
        model,
        image,
        pixel_order_from_heatmap(heatmap),
        mode="insertion",
        steps=steps,
        task_type=task_type,
        target_class=target_class,
        batch_size=batch_size,
    )


def auc_from_curve(ratios: np.ndarray, scores: np.ndarray) -> float:
    return float(np.trapz(scores, ratios))


def evaluate_faithfulness(
    model,
    image: np.ndarray,
    heatmap: np.ndarray,
    *,
    steps: int = 10,
    task_type: str = "classification",
    target_class: int | None = None,
    batch_size: int = 1,
) -> dict[str, object]:
    deletion_x, deletion_y = compute_deletion_curve(
        model,
        image,
        heatmap,
        steps=steps,
        task_type=task_type,
        target_class=target_class,
        batch_size=batch_size,
    )
    insertion_x, insertion_y = compute_insertion_curve(
        model,
        image,
        heatmap,
        steps=steps,
        task_type=task_type,
        target_class=target_class,
        batch_size=batch_size,
    )
    return {
        "deletion_auc": auc_from_curve(deletion_x, deletion_y),
        "insertion_auc": auc_from_curve(insertion_x, insertion_y),
        "target_class": target_class,
        "deletion_ks": deletion_x,
        "deletion_scores": deletion_y,
        "insertion_ks": insertion_x,
        "insertion_scores": insertion_y,
    }


def evaluate_random_baseline(
    model,
    image: np.ndarray,
    *,
    repeat_seeds: list[int] | np.ndarray,
    steps: int = 10,
    target_class: int,
    batch_size: int = 32,
) -> dict[str, np.ndarray]:
    seeds = np.asarray(repeat_seeds, dtype=np.uint64)
    if seeds.ndim != 1 or not len(seeds):
        raise ValueError("repeat_seeds must be a non-empty one-dimensional sequence")
    deletion_scores: list[np.ndarray] = []
    insertion_scores: list[np.ndarray] = []
    ratios = np.linspace(0.0, 1.0, steps + 1)
    for seed in seeds:
        order = random_pixel_order(image.shape[:2], seed=int(seed))
        order = _validate_pixel_order(order, image.shape[:2])
        deletion_x, deletion_y = _compute_curve_from_order(
            model,
            image,
            order,
            mode="deletion",
            steps=steps,
            task_type="classification",
            target_class=target_class,
            batch_size=batch_size,
            validate_order=False,
        )
        insertion_x, insertion_y = _compute_curve_from_order(
            model,
            image,
            order,
            mode="insertion",
            steps=steps,
            task_type="classification",
            target_class=target_class,
            batch_size=batch_size,
            validate_order=False,
        )
        if not np.array_equal(deletion_x, ratios) or not np.array_equal(
            insertion_x, ratios
        ):
            raise RuntimeError("random faithfulness ratios are inconsistent")
        deletion_scores.append(deletion_y)
        insertion_scores.append(insertion_y)
    deletion = np.stack(deletion_scores)
    insertion = np.stack(insertion_scores)
    return {
        "ratios": ratios,
        "repeat_seeds": seeds,
        "deletion_scores": deletion,
        "insertion_scores": insertion,
        "deletion_auc": np.trapz(deletion, ratios, axis=1),
        "insertion_auc": np.trapz(insertion, ratios, axis=1),
    }
