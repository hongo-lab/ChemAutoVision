import numpy as np
import pytest
import tensorflow as tf

from model_explanation.cam_generation import (
    CamModelConfigurationError,
    NoAttributionSignalError,
    binary_target_score,
    resolve_target_class,
    validate_cam_model_connection,
    validate_heatmap,
    generate_cam_heatmap,
    prepare_cam_models,
    scorecam,
)


def test_binary_target_score_supports_both_classes():
    prediction = np.array([[0.2]], dtype=np.float32)
    assert binary_target_score(prediction, 1) == pytest.approx(0.2)
    assert binary_target_score(prediction, 0) == pytest.approx(0.8)


def test_resolve_target_class_does_not_use_label_for_fixed_target():
    assert resolve_target_class("positive", 0.1, 0) == 1
    assert resolve_target_class("negative", 0.9, 1) == 0
    assert resolve_target_class("predicted", 0.49, 1) == 0
    assert resolve_target_class("ground_truth", 0.9, 0) == 0


def test_validate_heatmap_rejects_constant_nan_and_wrong_shape():
    with pytest.raises(NoAttributionSignalError, match="constant"):
        validate_heatmap(np.zeros((4, 4), dtype=np.float32))
    invalid = np.arange(16, dtype=np.float32).reshape(4, 4)
    invalid[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        validate_heatmap(invalid)
    with pytest.raises(ValueError, match="does not match"):
        validate_heatmap(
            np.arange(16, dtype=np.float32).reshape(4, 4) / 15.0,
            expected_shape=(8, 8),
        )


def test_prepare_cam_models_rejects_model_without_spatial_features():
    inputs = tf.keras.Input(shape=(4,))
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(inputs)
    model = tf.keras.Model(inputs, outputs)

    with pytest.raises(CamModelConfigurationError, match="spatial feature"):
        prepare_cam_models(model, "keras", input_shape=(4,))


def test_prepare_cam_models_accepts_flat_autokeras_export():
    inputs = tf.keras.Input(shape=(8, 8, 3))
    features = tf.keras.layers.Conv2D(2, 3, activation="relu")(inputs)
    pooled = tf.keras.layers.GlobalAveragePooling2D()(features)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(pooled)
    model = tf.keras.Model(inputs, outputs)

    models = prepare_cam_models(model, "autokeras", input_shape=(8, 8, 3))

    assert models.prediction_model is model
    assert models.cam_model is model
    assert models.backbone is not None
    assert models.backbone.output_shape == (None, 6, 6, 2)
    assert models.target_layer_name is None
    assert models.target_feature_shape is None
    assert models.actual_target_layer_name == model.layers[1].name
    assert models.actual_target_feature_shape == (6, 6, 2)
    assert models.scorecam_logit_model is not None


def test_prepare_cam_models_detects_small_nested_autokeras_backbone():
    backbone_inputs = tf.keras.Input(shape=(8, 8, 3))
    features = tf.keras.layers.Conv2D(2, 3, activation="relu")(backbone_inputs)
    # This backbone intentionally has fewer than six layers.  Detection must
    # be based on its spatial contract rather than an arbitrary layer count.
    backbone = tf.keras.Model(backbone_inputs, features, name="small_backbone")

    inputs = tf.keras.Input(shape=(8, 8, 3))
    nested_features = backbone(inputs)
    pooled = tf.keras.layers.GlobalAveragePooling2D()(nested_features)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(pooled)
    model = tf.keras.Model(inputs, outputs)

    models = prepare_cam_models(model, "autokeras", input_shape=(8, 8, 3))

    assert models.backbone is not None
    assert models.backbone.name == "small_backbone"
    assert models.cam_model.output_shape == (None, 1)
    assert models.target_layer_name is None
    assert models.target_feature_shape is None
    assert models.actual_target_layer_name == models.backbone.layers[-1].name
    assert models.actual_target_feature_shape == (6, 6, 2)
    assert models.scorecam_logit_model is not None


def test_autokeras_logit_model_uses_rebuilt_output_layer_node():
    backbone_inputs = tf.keras.Input(shape=(8, 8, 3))
    features = tf.keras.layers.Conv2D(2, 3, activation="relu")(backbone_inputs)
    backbone = tf.keras.Model(backbone_inputs, features, name="shared_backbone")

    inputs = tf.keras.Input(shape=(8, 8, 3))
    nested_features = backbone(inputs)
    pooled = tf.keras.layers.GlobalAveragePooling2D()(nested_features)
    linear_output = tf.keras.layers.Dense(1)(pooled)
    outputs = tf.keras.layers.Activation("sigmoid")(linear_output)
    model = tf.keras.Model(inputs, outputs)

    models = prepare_cam_models(model, "autokeras", input_shape=(8, 8, 3))
    assert models.scorecam_logit_model is not None

    image = np.random.default_rng(2).random((1, 8, 8, 3), dtype=np.float32)
    probability = np.asarray(models.cam_model(image, training=False))
    logit = np.asarray(models.scorecam_logit_model(image, training=False))
    np.testing.assert_allclose(tf.math.sigmoid(logit).numpy(), probability, atol=1e-7)


def test_prepare_cam_models_resolves_stage_end_at_requested_resolution():
    inputs = tf.keras.Input(shape=(16, 16, 3))
    branch = tf.keras.layers.Conv2D(3, 1)(inputs)
    stage16 = tf.keras.layers.Add(name="stage16_add")([inputs, branch])
    downsampled = tf.keras.layers.MaxPooling2D(2)(stage16)
    branch8 = tf.keras.layers.Conv2D(3, 1)(downsampled)
    stage8 = tf.keras.layers.Add(name="stage8_add")([downsampled, branch8])
    pooled = tf.keras.layers.GlobalAveragePooling2D()(stage8)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(pooled)
    model = tf.keras.Model(inputs, outputs)

    models = prepare_cam_models(
        model,
        "keras",
        input_shape=(16, 16, 3),
        target_resolution=16,
    )

    assert models.target_layer_name == "stage16_add"
    assert models.target_feature_shape == (16, 16, 3)
    assert models.actual_target_layer_name == "stage16_add"
    assert models.actual_target_feature_shape == (16, 16, 3)
    assert models.backbone is not None
    assert models.backbone.output_shape == (None, 16, 16, 3)


@pytest.mark.parametrize("method", ["gradcam", "layercam"])
def test_gradient_cam_methods_run_for_an_ordinary_keras_cnn(method):
    inputs = tf.keras.Input(shape=(8, 8, 3))
    features = tf.keras.layers.Conv2D(
        2,
        3,
        activation="relu",
        use_bias=False,
        kernel_initializer="ones",
    )(inputs)
    pooled = tf.keras.layers.GlobalAveragePooling2D()(features)
    outputs = tf.keras.layers.Dense(
        1, activation="sigmoid", use_bias=False, kernel_initializer="ones"
    )(pooled)
    model = tf.keras.Model(inputs, outputs)
    models = prepare_cam_models(model, "keras", input_shape=(8, 8, 3))
    assert models.backbone is not None
    image = np.random.default_rng(1).random((1, 8, 8, 3), dtype=np.float32)
    validate_cam_model_connection(models, image)
    heatmap = generate_cam_heatmap(
        models,
        image,
        method=method,
        task_type="classification",
        target_class=1,
    )
    assert heatmap.shape == (8, 8)
    assert 0.0 <= heatmap.min() < heatmap.max() <= 1.0


def test_scorecam_upsamples_before_normalizing_like_paper_algorithm():
    class MeanModel:
        def __call__(self, inputs, training=False):
            values = np.asarray(inputs).mean(axis=(1, 2, 3))
            return values[:, None].astype(np.float32)

    class FixedBackbone:
        def __call__(self, inputs, training=False):
            activation = np.array(
                [
                    [[1.0, 0.0], [0.0, 2.0]],
                    [[1.0, 0.0], [0.0, 2.0]],
                ],
                dtype=np.float32,
            )
            return np.repeat(activation[None], len(inputs), axis=0)

    image = np.ones((1, 3, 3, 3), dtype=np.float32)
    image[:, 1:, 1:, :] = 0.5
    heatmap = scorecam(
        MeanModel(),
        FixedBackbone(),
        image,
        target_class=1,
        task_type="classification",
        batch_size=1,
        score_space="logit",
        logit_model=MeanModel(),
    )

    activations = FixedBackbone()(image)[0]
    masks = []
    for channel in range(activations.shape[-1]):
        resized = tf.image.resize(
            activations[None, :, :, channel : channel + 1], (3, 3)
        ).numpy()[0, :, :, 0]
        masks.append((resized - resized.min()) / (resized.max() - resized.min()))
    baseline_score = 1.0
    masked_scores = np.array(
        [(1.0 + mask[:, :, None] * (image[0] - 1.0)).mean() for mask in masks]
    )
    score_differences = masked_scores - baseline_score
    weights = np.exp(score_differences - score_differences.max())
    weights /= weights.sum()
    expected = np.maximum(np.einsum("k,hwk->hw", weights, activations), 0.0)
    expected = tf.image.resize(expected[None, :, :, None], (3, 3)).numpy()[
        0, :, :, 0
    ]
    expected = (expected - expected.min()) / (expected.max() - expected.min() + 1e-8)

    np.testing.assert_allclose(heatmap, expected, rtol=1e-6, atol=1e-6)


def test_scorecam_logit_scoring_differs_from_legacy_probability_scoring():
    class ProbabilityModel:
        def __call__(self, inputs, training=False):
            means = np.asarray(inputs).mean(axis=(1, 2, 3))
            return (0.15 + 0.7 * means[:, None]).astype(np.float32)

    class LogitModel:
        def __call__(self, inputs, training=False):
            means = np.asarray(inputs).mean(axis=(1, 2, 3))
            return (5.0 * means[:, None] - 2.0).astype(np.float32)

    class FixedBackbone:
        def __call__(self, inputs, training=False):
            activation = np.array(
                [
                    [[1.0, 0.0], [0.0, 2.0]],
                    [[1.0, 0.0], [0.0, 2.0]],
                ],
                dtype=np.float32,
            )
            return np.repeat(activation[None], len(inputs), axis=0)

    image = np.ones((1, 2, 2, 3), dtype=np.float32)
    image[:, :, 1, :] = 0.5
    legacy = scorecam(
        ProbabilityModel(),
        FixedBackbone(),
        image,
        target_class=1,
        task_type="classification",
        batch_size=1,
        score_space="probability_legacy",
    )
    logit = scorecam(
        ProbabilityModel(),
        FixedBackbone(),
        image,
        target_class=1,
        task_type="classification",
        batch_size=1,
        score_space="logit",
        logit_model=LogitModel(),
    )

    assert not np.allclose(logit, legacy)
    assert 0.0 <= logit.min() < logit.max() <= 1.0


def test_prepare_cam_models_exposes_true_pre_sigmoid_logits():
    inputs = tf.keras.Input(shape=(4, 4, 1))
    features = tf.keras.layers.Conv2D(1, 1, activation="relu")(inputs)
    pooled = tf.keras.layers.GlobalAveragePooling2D()(features)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(pooled)
    model = tf.keras.Model(inputs, outputs)
    models = prepare_cam_models(model, "keras", input_shape=(4, 4, 1))
    assert models.scorecam_logit_model is not None

    image = np.arange(16, dtype=np.float32).reshape(1, 4, 4, 1) / 15.0
    probability = np.asarray(models.cam_model(image, training=False))
    logit = np.asarray(models.scorecam_logit_model(image, training=False))
    np.testing.assert_allclose(tf.math.sigmoid(logit).numpy(), probability, atol=1e-7)


def test_scorecam_excludes_constant_activation_channels_from_scoring():
    class RecordingModel:
        def __init__(self):
            self.batch_sizes = []

        def __call__(self, inputs, training=False):
            self.batch_sizes.append(len(inputs))
            values = np.asarray(inputs).mean(axis=(1, 2, 3))
            return values[:, None].astype(np.float32)

    class Backbone:
        def __call__(self, inputs, training=False):
            activation = np.array(
                [[[4.0, 0.0], [4.0, 1.0]], [[4.0, 2.0], [4.0, 3.0]]],
                dtype=np.float32,
            )
            return np.repeat(activation[None], len(inputs), axis=0)

    model = RecordingModel()
    image = np.full((1, 2, 2, 1), 0.5, dtype=np.float32)
    scorecam(
        model,
        Backbone(),
        image,
        target_class=1,
        task_type="classification",
        batch_size=32,
        score_space="probability_legacy",
    )

    assert model.batch_sizes == [1, 1]
