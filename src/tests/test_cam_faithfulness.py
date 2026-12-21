import numpy as np
import pytest

import model_explanation.cam_faithfulness as faithfulness_module
from model_explanation.cam_faithfulness import (
    DEFAULT_FOREGROUND_RATIOS,
    NoForegroundError,
    _top_n_mask,
    derive_repeat_seed,
    evaluate_faithfulness,
    evaluate_random_baseline,
    foreground_pixel_indices,
    mask_top_ratio,
    random_pixel_order,
    reveal_top_ratio,
)


class ConstantModel:
    def __init__(self, probability: float):
        self.probability = probability

    def __call__(self, inputs, training=False):
        return np.full((len(inputs), 1), self.probability, dtype=np.float32)


class MeanModel:
    def __call__(self, inputs, training=False):
        return np.asarray(inputs).mean(axis=(1, 2, 3), keepdims=True)


def test_top_n_mask_selects_exact_count_even_with_ties():
    heatmap = np.ones((10, 10), dtype=np.float32)
    assert _top_n_mask(heatmap, 0.1).sum() == 10


def test_faithfulness_uses_selected_negative_class_score():
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    heatmap = np.arange(16, dtype=np.float32).reshape(4, 4) / 15.0
    result = evaluate_faithfulness(
        ConstantModel(0.2), image, heatmap, steps=2, target_class=0
    )
    assert np.allclose(result["deletion_scores"], 0.8)
    assert np.allclose(result["insertion_scores"], 0.8)


def test_faithfulness_rejects_zero_steps():
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    heatmap = np.arange(16, dtype=np.float32).reshape(4, 4) / 15.0
    with pytest.raises(ValueError, match="steps"):
        evaluate_faithfulness(
            ConstantModel(0.2), image, heatmap, steps=0, target_class=1
        )


def test_repeat_seeds_are_reproducible_and_repeat_specific():
    first = derive_repeat_seed(10, "molecule", 0, context="BBBP|test")
    assert first == derive_repeat_seed(10, "molecule", 0, context="BBBP|test")
    assert first != derive_repeat_seed(10, "molecule", 1, context="BBBP|test")
    assert first != derive_repeat_seed(11, "molecule", 0, context="BBBP|test")


def test_random_pixel_order_is_a_seeded_permutation():
    first = random_pixel_order((4, 5), seed=123)
    second = random_pixel_order((4, 5), seed=123)
    assert np.array_equal(first, second)
    assert np.array_equal(np.sort(first), np.arange(20))


def test_random_baseline_persists_each_repeat_curve_and_shared_endpoints():
    image = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    result = evaluate_random_baseline(
        MeanModel(),
        image,
        repeat_seeds=[101, 202],
        steps=4,
        target_class=1,
        batch_size=3,
    )

    assert result["deletion_scores"].shape == (2, 5)
    assert result["insertion_scores"].shape == (2, 5)
    assert result["deletion_auc"].shape == (2,)
    assert result["insertion_auc"].shape == (2,)
    assert np.allclose(
        result["deletion_scores"][:, 0], result["insertion_scores"][:, -1]
    )
    assert np.allclose(
        result["deletion_scores"][:, -1], result["insertion_scores"][:, 0]
    )
    assert not np.array_equal(
        result["deletion_scores"][0], result["deletion_scores"][1]
    )


def test_random_order_is_validated_once_per_repeat(monkeypatch):
    image = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    real_validate = faithfulness_module._validate_pixel_order
    validation_calls = 0

    def count_validation(order, image_shape, eligible_indices=None):
        nonlocal validation_calls
        validation_calls += 1
        return real_validate(order, image_shape, eligible_indices)

    monkeypatch.setattr(faithfulness_module, "_validate_pixel_order", count_validation)

    evaluate_random_baseline(
        MeanModel(),
        image,
        repeat_seeds=[101, 202],
        steps=2,
        target_class=1,
        batch_size=3,
    )

    assert validation_calls == 2


def test_foreground_is_exactly_every_pixel_differing_from_white():
    image = np.full((3, 4, 3), 255, dtype=np.uint8)
    image[0, 1] = [254, 255, 255]
    image[2, 3] = [0, 0, 0]
    assert np.array_equal(foreground_pixel_indices(image), [1, 11])


def test_foreground_denominator_and_endpoints_are_exact():
    image = np.full((3, 4, 3), 255, dtype=np.uint8)
    image[0, 0] = 0
    image[1, 1] = 32
    image[2, 2] = 64
    heatmap = np.arange(12, dtype=np.float32).reshape(3, 4) / 11
    result = evaluate_faithfulness(
        MeanModel(), image, heatmap, ratios=[0, 1 / 3, 2 / 3, 1],
        target_class=1,
    )
    assert result["n_foreground"] == 3
    assert np.array_equal(result["perturbed_pixel_counts"], [0, 1, 2, 3])
    assert np.array_equal(mask_top_ratio(image, heatmap, 1), np.full_like(image, 255))
    assert np.array_equal(reveal_top_ratio(image, heatmap, 1), image)


def test_background_pixels_are_never_selected_at_partial_ratio():
    image = np.full((2, 3, 3), 255, dtype=np.uint8)
    image[0, 0] = 0
    image[1, 2] = 64
    heatmap = np.asarray([[1, .99, .98], [.97, .96, .01]], dtype=np.float32)
    masked = mask_top_ratio(image, heatmap, 0.5)
    assert np.array_equal(masked[0, 1], [255, 255, 255])
    assert np.array_equal(masked[0, 0], [255, 255, 255])
    assert np.array_equal(masked[1, 2], [64, 64, 64])


def test_default_grid_is_denser_in_first_twenty_percent():
    result = evaluate_faithfulness(
        ConstantModel(0.5), np.zeros((2, 2, 3), dtype=np.uint8),
        np.asarray([[0, .3], [.6, 1]], dtype=np.float32), target_class=1,
    )
    assert np.array_equal(result["deletion_ks"], DEFAULT_FOREGROUND_RATIOS)


def test_all_white_image_has_explicit_no_foreground_error():
    with pytest.raises(NoForegroundError, match="no pixels"):
        evaluate_faithfulness(
            ConstantModel(0.5), np.full((2, 2, 3), 255, dtype=np.uint8),
            np.asarray([[0, .3], [.6, 1]], dtype=np.float32), target_class=1,
        )


def test_random_uses_same_foreground_and_is_seed_deterministic():
    image = np.full((3, 3, 3), 255, dtype=np.uint8)
    image[0, 0] = 0
    image[2, 2] = 64
    first = evaluate_random_baseline(
        MeanModel(), image, repeat_seeds=[123], ratios=[0, .5, 1], target_class=1
    )
    second = evaluate_random_baseline(
        MeanModel(), image, repeat_seeds=[123], ratios=[0, .5, 1], target_class=1
    )
    assert int(first["n_foreground"]) == 2
    assert np.array_equal(first["deletion_scores"], second["deletion_scores"])
