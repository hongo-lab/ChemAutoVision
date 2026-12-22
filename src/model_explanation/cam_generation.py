"""CAM model adapters and heatmap generation primitives.

The public functions in this module are intentionally independent from the
command-line entry points.  This keeps model/heatmap behaviour testable and
ensures faithfulness evaluation uses exactly the same target score as CAM
generation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import tensorflow as tf


CamMethod = Literal["gradcam", "scorecam", "layercam"]
TargetClass = Literal["positive", "negative", "predicted", "ground_truth"]
ScorecamScoreSpace = Literal["logit", "probability_legacy"]


class NoAttributionSignalError(ValueError):
    """The CAM is valid numerically but has no spatial ranking signal."""

    def __init__(
        self,
        message: str,
        *,
        reason_code: str = "constant_heatmap",
        minimum: float | None = None,
        maximum: float | None = None,
    ) -> None:
        super().__init__(message)
        self.reason_code = reason_code
        self.minimum = minimum
        self.maximum = maximum


class CamModelConfigurationError(RuntimeError):
    """The selected model/layer cannot support a connected CAM computation."""


@dataclass(frozen=True)
class CamModels:
    """Models needed by the three supported CAM implementations."""

    prediction_model: tf.keras.Model
    cam_model: tf.keras.Model
    backbone: tf.keras.Model | None
    layercam_model: tf.keras.Model
    target_layer_name: str | None = None
    target_feature_shape: tuple[int, int, int] | None = None
    scorecam_logit_model: tf.keras.Model | None = None
    actual_target_layer_name: str | None = None
    actual_target_feature_shape: tuple[int, int, int] | None = None


def load_image_model(model_path: str | Path, model_family: str) -> tf.keras.Model:
    """Load an AutoKeras or ordinary Keras image model without compiling it."""
    if model_family == "autokeras":
        import autokeras as ak

        return tf.keras.models.load_model(
            str(model_path), custom_objects=ak.CUSTOM_OBJECTS, compile=False
        )
    if model_family == "keras":
        return tf.keras.models.load_model(str(model_path), compile=False)
    raise ValueError(f"unsupported model_family: {model_family!r}")


def build_cam_model_autokeras(
    model: tf.keras.Model,
    input_shape: tuple[int, int, int] = (256, 256, 3),
) -> tuple[tf.keras.Model, tf.keras.Model | None, tf.keras.Model]:
    """Rebuild an exported AutoKeras model around its nested CNN backbone.

    AutoKeras exports preprocessing and a nested Functional backbone.  Feeding
    the outer graph directly to tf-keras-vis can make its convolution-layer
    search select a disconnected layer.  Rebuilding from a cloned backbone
    gives CAM a flat, fixed-size input while preserving learned weights.
    """
    backbone = None
    layers_after_backbone: list[str] = []
    found_backbone = False
    for layer in model.layers:
        if not found_backbone and _is_spatial_backbone(layer):
            backbone = layer
            found_backbone = True
        elif found_backbone:
            layers_after_backbone.append(layer.name)

    if backbone is None:
        return model, None, model

    inputs = tf.keras.Input(shape=input_shape)
    cloned_backbone = tf.keras.models.clone_model(backbone, input_tensors=inputs)
    cloned_backbone.set_weights(backbone.get_weights())
    output = cloned_backbone.output
    for layer_name in layers_after_backbone:
        output = model.get_layer(layer_name)(output)
    cam_model = tf.keras.Model(inputs=inputs, outputs=output)
    return cam_model, cloned_backbone, cam_model


def prepare_cam_models(
    model: tf.keras.Model,
    model_family: str,
    input_shape: tuple[int, int, int] = (256, 256, 3),
    *,
    target_layer: str | None = None,
    target_resolution: int | None = None,
) -> CamModels:
    """Return prediction and CAM views for a loaded model."""
    if model_family == "autokeras":
        cam_model, backbone, layercam_model = build_cam_model_autokeras(
            model, input_shape=input_shape
        )
        if backbone is None:
            # AutoKeras does not guarantee that exported networks retain an
            # outer-model/nested-backbone layout.  In particular, some search
            # results are exported as an ordinary flat Functional model.  Such
            # a model is already suitable for CAM and should use the same
            # spatial-layer adapter as a regular Keras model.
            backbone = _build_activation_model(model)
            if backbone is None:
                raise CamModelConfigurationError(
                    "AutoKeras CAM adapter could not identify a spatial "
                    "feature layer (nested or flat)"
                )
            cam_model = layercam_model = prediction_model = model
        else:
            prediction_model = cam_model
    elif model_family == "keras":
        cam_model, layercam_model = model, model
        backbone = _build_activation_model(model)
        if backbone is None:
            raise CamModelConfigurationError(
                "Keras CAM adapter could not identify a spatial feature layer"
            )
        prediction_model = model
    else:
        raise ValueError(f"unsupported model_family: {model_family!r}")
    if target_layer is not None and target_resolution is not None:
        raise ValueError("target_layer and target_resolution are mutually exclusive")
    resolved_name = None
    resolved_shape = None
    if target_layer is not None or target_resolution is not None:
        resolved = resolve_cam_target_layer(
            cam_model,
            default_backbone=backbone,
            layer_name=target_layer,
            resolution=target_resolution,
        )
        backbone = tf.keras.Model(cam_model.inputs, resolved.output)
        resolved_name = resolved.name
        resolved_shape = tuple(int(value) for value in resolved.output_shape[1:])
    actual_name = resolved_name or backbone.layers[-1].name
    actual_shape = resolved_shape or tuple(
        int(value) for value in backbone.output_shape[1:]
    )
    scorecam_logit_model = _build_binary_logit_model(cam_model)
    return CamModels(
        prediction_model,
        cam_model,
        backbone,
        layercam_model,
        resolved_name,
        resolved_shape,
        scorecam_logit_model,
        actual_name,
        actual_shape,
    )


def _build_binary_logit_model(model: tf.keras.Model) -> tf.keras.Model | None:
    """Return a model exposing the value immediately before a sigmoid output.

    Score-CAM's logit formulation must not reconstruct logits from rounded or
    saturated sigmoid probabilities.  A separate linear copy of the output
    layer preserves the trained weights while exposing its pre-sigmoid value.
    """
    outputs = tf.nest.flatten(model.outputs)
    if len(outputs) != 1 or not model.layers:
        return None
    history = outputs[0]._keras_history
    output_layer = getattr(history, "layer", None) or getattr(
        history, "operation", None
    )
    node_index = getattr(history, "node_index", None)
    if output_layer is None or node_index is None:
        return None
    try:
        layer_input = output_layer.get_input_at(node_index)
    except (AttributeError, RuntimeError, ValueError):
        return None
    layer_inputs = tf.nest.flatten(layer_input)
    if len(layer_inputs) != 1:
        return None
    layer_input = layer_inputs[0]
    activation = getattr(output_layer, "activation", None)
    if activation is None or tf.keras.activations.serialize(activation) != "sigmoid":
        return None

    if isinstance(output_layer, tf.keras.layers.Activation):
        return tf.keras.Model(model.inputs, layer_input, name="scorecam_logits")

    config = output_layer.get_config()
    if "activation" not in config:
        return None
    config["activation"] = "linear"
    config["name"] = f"{output_layer.name}_scorecam_linear"
    try:
        linear_layer = output_layer.__class__.from_config(config)
        logits = linear_layer(layer_input)
        logit_model = tf.keras.Model(model.inputs, logits, name="scorecam_logits")
        linear_layer.set_weights(output_layer.get_weights())
    except (TypeError, ValueError):
        return None
    return logit_model


def resolve_cam_target_layer(
    model: tf.keras.Model,
    *,
    default_backbone: tf.keras.Model | None,
    layer_name: str | None = None,
    resolution: int | None = None,
) -> tf.keras.layers.Layer:
    """Resolve an explicit connected spatial feature layer for CAM.

    At an intermediate resolution, a stage-ending residual merge is preferred
    over a convolution inside the following downsampling block. At the final
    backbone resolution, the backbone output itself remains preferred.
    """
    if layer_name is not None and resolution is not None:
        raise ValueError("layer_name and resolution are mutually exclusive")
    if layer_name is not None:
        try:
            layer = model.get_layer(layer_name)
        except ValueError as exc:
            raise CamModelConfigurationError(
                f"CAM target layer not found: {layer_name!r}"
            ) from exc
        if _shape_rank(getattr(layer, "output_shape", None)) != 4:
            raise CamModelConfigurationError(
                f"CAM target layer {layer_name!r} is not spatial: "
                f"{getattr(layer, 'output_shape', None)}"
            )
        return layer
    if resolution is None or resolution < 1:
        raise ValueError("target CAM resolution must be a positive integer")

    if default_backbone is not None:
        shape = getattr(default_backbone, "output_shape", None)
        if (
            _shape_rank(shape) == 4
            and int(shape[1]) == resolution
            and int(shape[2]) == resolution
        ):
            return model.get_layer(default_backbone.layers[-1].name)

    candidates = []
    for layer in model.layers:
        shape = getattr(layer, "output_shape", None)
        if _shape_rank(shape) != 4:
            continue
        if int(shape[1]) == resolution and int(shape[2]) == resolution:
            candidates.append(layer)
    if not candidates:
        raise CamModelConfigurationError(
            f"model has no {resolution}x{resolution} spatial CAM layer"
        )
    residual_merges = [
        layer for layer in candidates if isinstance(layer, tf.keras.layers.Add)
    ]
    if residual_merges:
        return residual_merges[-1]
    activations = [
        layer for layer in candidates if isinstance(layer, tf.keras.layers.Activation)
    ]
    return (activations or candidates)[-1]


def _shape_rank(shape: object) -> int | None:
    """Return a TensorShape-like object's rank across supported Keras versions."""
    rank = getattr(shape, "rank", None)
    if rank is not None:
        return int(rank)
    try:
        return len(tuple(shape))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _is_spatial_backbone(layer: tf.keras.layers.Layer) -> bool:
    """Whether a nested model consumes and produces image-like feature maps."""
    if not isinstance(layer, tf.keras.Model):
        return False
    inputs = tf.nest.flatten(layer.inputs)
    outputs = tf.nest.flatten(layer.outputs)
    if len(inputs) != 1 or len(outputs) != 1:
        return False
    if _shape_rank(inputs[0].shape) != 4 or _shape_rank(outputs[0].shape) != 4:
        return False
    return _contains_convolution(layer)


def _contains_convolution(model: tf.keras.Model) -> bool:
    """Return whether a model contains a convolution, including nested models."""
    convolution_types = (
        tf.keras.layers.Conv1D,
        tf.keras.layers.Conv2D,
        tf.keras.layers.Conv3D,
        tf.keras.layers.DepthwiseConv2D,
        tf.keras.layers.SeparableConv1D,
        tf.keras.layers.SeparableConv2D,
    )
    for child in model.layers:
        if isinstance(child, convolution_types):
            return True
        if isinstance(child, tf.keras.Model) and _contains_convolution(child):
            return True
    return False


def validate_cam_model_connection(
    models: CamModels, inputs: np.ndarray | tf.Tensor
) -> None:
    """Fail when the selected spatial features are disconnected from the output.

    A connected but numerically zero gradient is allowed: it can be caused by
    saturation or inactive features and is handled later as a possible no-signal
    CAM. A ``None`` gradient is structural and must never be silently skipped.
    """
    if models.backbone is None:  # Defensive; prepare_cam_models rejects this.
        raise CamModelConfigurationError("CAM model has no spatial feature backbone")
    batch = tf.convert_to_tensor(inputs, dtype=tf.float32)
    try:
        probe = tf.keras.Model(
            models.cam_model.inputs,
            [models.backbone.output, models.cam_model.output],
        )
    except (TypeError, ValueError) as exc:
        raise CamModelConfigurationError(
            "CAM spatial features are not connected to the model output graph"
        ) from exc

    with tf.GradientTape() as tape:
        activations, output = probe(batch, training=False)
        tape.watch(activations)
        output = tf.convert_to_tensor(output)
        if output.shape.rank != 2 or output.shape[-1] != 1:
            raise CamModelConfigurationError(
                f"CAM requires one scalar output per image, got {output.shape}"
            )
        score = tf.reduce_sum(output[:, 0])
    gradient = tape.gradient(score, activations)
    if gradient is None:
        raise CamModelConfigurationError(
            "CAM spatial features have no gradient path to the model output"
        )
    for name, tensor in (
        ("spatial activations", activations),
        ("model output", output),
        ("feature-to-output gradient", gradient),
    ):
        if not bool(tf.reduce_all(tf.math.is_finite(tensor)).numpy()):
            raise CamModelConfigurationError(f"{name} contains NaN or infinity")


def _build_activation_model(model: tf.keras.Model) -> tf.keras.Model | None:
    """Return a model ending at the deepest spatial feature layer."""
    for layer in reversed(model.layers):
        output_shape = getattr(layer, "output_shape", None)
        if output_shape is None:
            output = getattr(layer, "output", None)
            output_shape = getattr(output, "shape", None)
        if _shape_rank(output_shape) != 4:
            continue
        try:
            return tf.keras.Model(model.inputs, layer.output)
        except ValueError:
            continue
    return None


def binary_target_score(
    predictions: np.ndarray | tf.Tensor, target_class: int
) -> float:
    """Return P(y=target_class) from a one-output sigmoid model."""
    value = float(np.asarray(predictions).reshape(-1)[0])
    if target_class == 1:
        return value
    if target_class == 0:
        return 1.0 - value
    raise ValueError(f"target_class must be 0 or 1, got {target_class}")


class BinaryTargetScore:
    """tf-keras-vis score callable for a binary sigmoid output."""

    def __init__(self, target_class: int):
        if target_class not in (0, 1):
            raise ValueError(f"target_class must be 0 or 1, got {target_class}")
        self.target_class = target_class

    def __call__(self, output: tf.Tensor) -> tf.Tensor:
        positive = output[:, 0]
        return positive if self.target_class == 1 else 1.0 - positive


class RegressionTargetScore:
    """tf-keras-vis score callable for a scalar regression output."""

    def __call__(self, output: tf.Tensor) -> tf.Tensor:
        return output[:, 0]


def resolve_target_class(
    target_policy: TargetClass,
    positive_probability: float,
    ground_truth: object | None = None,
) -> int:
    """Resolve a binary target class without silently using labels."""
    if target_policy == "positive":
        return 1
    if target_policy == "negative":
        return 0
    if target_policy == "predicted":
        return int(positive_probability >= 0.5)
    if target_policy == "ground_truth":
        if ground_truth is None or bool(np.isnan(ground_truth)):
            raise ValueError("ground_truth target requires a non-missing label")
        target = int(ground_truth)
        if target not in (0, 1):
            raise ValueError(f"ground-truth label must be 0 or 1, got {ground_truth!r}")
        return target
    raise ValueError(f"unsupported target_policy: {target_policy!r}")


def validate_heatmap(
    heatmap: np.ndarray,
    expected_shape: tuple[int, int] | None = None,
    *,
    reject_constant: bool = True,
) -> np.ndarray:
    """Validate and return a float32 CAM heatmap.

    Constant maps are rejected by default because they carry no ranking signal
    for faithfulness, IoU, or per-atom aggregation and commonly indicate a CAM
    generation failure.
    """
    array = np.asarray(heatmap, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"heatmap must be 2-D, got shape {array.shape}")
    if expected_shape is not None and array.shape != expected_shape:
        raise ValueError(
            f"heatmap shape {array.shape} does not match expected {expected_shape}"
        )
    if not np.isfinite(array).all():
        raise ValueError("heatmap contains NaN or infinity")
    minimum = float(array.min())
    maximum = float(array.max())
    if minimum < -1e-6 or maximum > 1.0 + 1e-6:
        raise ValueError(
            f"heatmap values must be in [0, 1], got min={minimum}, max={maximum}"
        )
    if reject_constant and maximum - minimum <= 1e-8:
        raise NoAttributionSignalError(
            "heatmap is constant and contains no attribution signal",
            minimum=minimum,
            maximum=maximum,
        )
    return array


def scorecam(
    cam_model: tf.keras.Model,
    backbone: tf.keras.Model,
    inputs: np.ndarray,
    *,
    target_class: int | None,
    task_type: str,
    batch_size: int = 32,
    score_space: ScorecamScoreSpace = "logit",
    logit_model: tf.keras.Model | None = None,
) -> np.ndarray:
    """Compute Score-CAM as defined in Wang et al. (CVPRW 2020).

    The activation maps are upsampled and then normalized for use only as masks
    for the model inputs.  Because the molecular images have a white background,
    masked regions are replaced with a white baseline instead of the paper's
    zero baseline.  Channel weights are a softmax over all masked-input target scores,
    and the final CAM is the weighted sum of the original activation maps
    followed by ReLU and upsampling.  Regression retains the analogous raw-output
    extension used by this project.
    """
    if backbone is None:
        raise ValueError(
            "ScoreCAM requires an explicit convolutional backbone; "
            "the selected model adapter did not expose one"
        )
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if inputs.ndim != 4 or inputs.shape[0] != 1:
        raise ValueError(
            f"ScoreCAM requires exactly one input image, got shape {inputs.shape}"
        )

    height, width = inputs.shape[1:3]
    image = inputs[0]
    activations = np.asarray(backbone(inputs, training=False))[0]
    if activations.ndim != 3:
        raise ValueError(
            f"backbone must return (H, W, C) activations, got {activations.shape}"
        )

    def scores(batch: np.ndarray) -> np.ndarray:
        if task_type == "classification" and score_space == "logit":
            if target_class not in (0, 1):
                raise ValueError("classification ScoreCAM requires target_class 0 or 1")
            if logit_model is None:
                raise CamModelConfigurationError(
                    "logit ScoreCAM requires a one-output sigmoid layer whose "
                    "pre-sigmoid output can be exposed"
                )
            positive_logits = np.asarray(logit_model(batch, training=False))
            if positive_logits.shape != (len(batch), 1):
                raise ValueError(
                    "ScoreCAM logit model requires one scalar output per image, "
                    f"got shape {positive_logits.shape}"
                )
            positive_logits = positive_logits[:, 0]
            target_logits = positive_logits if target_class == 1 else -positive_logits
            return target_logits.astype(np.float32)

        predictions = np.asarray(cam_model(batch, training=False))
        if predictions.shape != (len(batch), 1):
            raise ValueError(
                "ScoreCAM requires one scalar model output per image, "
                f"got shape {predictions.shape}"
            )
        predictions = predictions[:, 0]
        if task_type == "regression":
            return predictions.astype(np.float32)
        if task_type == "classification":
            if target_class not in (0, 1):
                raise ValueError("classification ScoreCAM requires target_class 0 or 1")
            if score_space == "probability_legacy":
                target_scores = predictions if target_class == 1 else 1.0 - predictions
                return target_scores.astype(np.float32)
            raise ValueError(f"unsupported ScoreCAM score space: {score_space!r}")
        raise ValueError(f"unsupported task_type: {task_type!r}")

    baseline = np.ones_like(inputs, dtype=np.float32)
    baseline_score = float(scores(baseline)[0])

    valid_channels: list[int] = []
    masks: list[np.ndarray] = []
    for channel in range(activations.shape[-1]):
        activation = activations[:, :, channel]
        resized = tf.image.resize(
            activation[None, :, :, None],
            [height, width],
            method="bilinear",
        ).numpy()[0, :, :, 0]
        low = float(resized.min())
        high = float(resized.max())
        if high - low <= 1e-8:
            continue
        valid_channels.append(channel)
        masks.append((resized - low) / (high - low))

    if not valid_channels:
        raise NoAttributionSignalError(
            "ScoreCAM found no non-constant activation channels",
            reason_code="constant_activation_channels",
        )

    score_differences = np.empty(len(valid_channels), dtype=np.float32)
    for start in range(0, len(valid_channels), batch_size):
        end = min(start + batch_size, len(valid_channels))
        masked = np.empty(
            (end - start, height, width, image.shape[-1]), dtype=np.float32
        )
        for offset, mask_2d in enumerate(masks[start:end]):
            mask = mask_2d[:, :, None]
            masked[offset] = baseline[0] + mask * (image - baseline[0])

        score_differences[start:end] = scores(masked) - baseline_score

    # Algorithm 1 normalizes channel contributions jointly.  Subtracting the
    # maximum is the standard numerically stable form of softmax.
    shifted_scores = score_differences - float(score_differences.max())
    exponentials = np.exp(shifted_scores)
    weights = exponentials / exponentials.sum()

    selected_activations = activations[:, :, valid_channels]
    cam = np.maximum(np.einsum("k,hwk->hw", weights, selected_activations), 0.0)
    cam = tf.image.resize(
        cam[None, :, :, None], [height, width], method="bilinear"
    ).numpy()[0, :, :, 0]
    maximum = float(cam.max())
    if maximum <= 1e-8:
        raise NoAttributionSignalError(
            "ScoreCAM produced a constant-zero heatmap",
            reason_code="constant_zero_heatmap",
            minimum=float(cam.min()),
            maximum=maximum,
        )
    cam = (cam - float(cam.min())) / (maximum - float(cam.min()) + 1e-8)
    return validate_heatmap(cam, (height, width))


def generate_cam_heatmap(
    models: CamModels,
    inputs: np.ndarray | tf.Tensor,
    *,
    method: CamMethod,
    task_type: str,
    target_class: int | None = None,
    scorecam_batch_size: int = 32,
    scorecam_score_space: ScorecamScoreSpace = "logit",
) -> np.ndarray:
    """Generate one normalized CAM heatmap."""
    batch = tf.convert_to_tensor(inputs, dtype=tf.float32)
    if tuple(batch.shape[:1]) != (1,):
        raise ValueError(f"CAM generation expects a single image, got {batch.shape}")
    if task_type == "classification":
        if target_class not in (0, 1):
            raise ValueError("classification CAM requires target_class 0 or 1")
        score = BinaryTargetScore(int(target_class))
    elif task_type == "regression":
        score = RegressionTargetScore()
    else:
        raise ValueError(f"unsupported task_type: {task_type!r}")

    if method == "scorecam":
        return scorecam(
            models.cam_model,
            models.backbone,
            batch.numpy(),
            target_class=target_class,
            task_type=task_type,
            batch_size=scorecam_batch_size,
            score_space=scorecam_score_space,
            logit_model=models.scorecam_logit_model,
        )

    from tf_keras_vis.gradcam import Gradcam
    from tf_keras_vis.layercam import Layercam
    from tf_keras_vis.utils.model_modifiers import ReplaceToLinear

    if method == "gradcam":
        cam = Gradcam(models.cam_model, model_modifier=ReplaceToLinear(), clone=True)
    elif method == "layercam":
        cam = Layercam(
            models.layercam_model, model_modifier=ReplaceToLinear(), clone=True
        )
    else:
        raise ValueError(f"unsupported CAM method: {method!r}")
    result = cam(
        score,
        batch,
        penultimate_layer=(
            models.target_layer_name if models.target_layer_name is not None else -1
        ),
        seek_penultimate_conv_layer=models.target_layer_name is None,
        training=False,
        expand_cam=True,
        normalize_cam=True,
    )
    return validate_heatmap(
        np.asarray(result[0], dtype=np.float32), tuple(batch.shape[1:3])
    )
