"""
Model factory for diabetic retinopathy classification.

Supported variants:
    - sparse            – transfer-learn with sparse categorical cross-entropy
    - sparse_da         – same, but with data-augmentation layers baked in
    - sparse_regularized– dropout-regularized version
    - mse_da            – MSE regression (single output neuron)
    - kappa_loss        – Weighted Kappa Loss (requires one-hot labels)
"""

from __future__ import annotations

from typing import Optional

import tensorflow as tf
from tensorflow import keras


# ---------------------------------------------------------------------------
# Backbone loader
# ---------------------------------------------------------------------------

def _get_backbone(name: str, weights: str = "imagenet"):
    """Return a Keras Application model *without* the classification head."""
    backbones = {
        "inception": keras.applications.InceptionV3,
        "xception": keras.applications.Xception,
        "resnet": keras.applications.ResNet50,
    }
    if name not in backbones:
        raise ValueError(f"Unknown backbone '{name}'. Choose from {list(backbones)}")
    return backbones[name](weights=weights, include_top=False)


def _freeze_backbone(base_model, trainable: bool, num_trainable_layers: int):
    """Freeze / partially-unfreeze backbone layers."""
    if trainable:
        n = len(base_model.layers)
        for layer in base_model.layers[: n - num_trainable_layers]:
            layer.trainable = False
        for layer in base_model.layers[n - num_trainable_layers :]:
            layer.trainable = True
    else:
        for layer in base_model.layers:
            layer.trainable = False


# ---------------------------------------------------------------------------
# Data-augmentation presets
# ---------------------------------------------------------------------------

def _build_augmentation(preset: int = 1, factor: float = 0.2):
    """Return a ``keras.Sequential`` of augmentation layers."""
    if preset == 1:
        return keras.Sequential([
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomRotation(factor),
            keras.layers.RandomZoom(factor),
        ])
    elif preset == 2:
        return keras.Sequential([
            keras.layers.RandomZoom(factor),
            keras.layers.RandomContrast(factor, seed=42),
            keras.layers.RandomBrightness(factor, value_range=(0, 255), seed=42),
        ])
    else:
        raise ValueError(f"Unknown DA preset {preset}")


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------

def create_sparse_model(
    backbone: str = "inception",
    trainable: bool = True,
    num_trainable_layers: int = 5,
    lr: float = 0.001,
    fc_layers: bool = True,
    kappa_metric=None,
) -> keras.Model:
    """
    Sparse-categorical cross-entropy model **without** data augmentation.
    """
    tf.random.set_seed(42)
    base_model = _get_backbone(backbone)

    x = keras.layers.GlobalAveragePooling2D()(base_model.output)
    if fc_layers:
        x = keras.layers.Dense(1024, activation="relu")(x)
        x = keras.layers.Dense(512, activation="relu")(x)
    output = keras.layers.Dense(5, activation="softmax")(x)

    model = keras.Model(inputs=base_model.input, outputs=output)
    _freeze_backbone(base_model, trainable, num_trainable_layers)

    metrics = ["accuracy"]
    if kappa_metric is not None:
        metrics.append(kappa_metric)

    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=metrics,
    )
    return model


def create_sparse_da_model(
    backbone: str = "inception",
    trainable: bool = True,
    num_trainable_layers: int = 5,
    lr: float = 0.001,
    aug_factor: float = 0.2,
    da_preset: int = 1,
    kappa_metric=None,
) -> keras.Model:
    """
    Sparse-categorical cross-entropy model **with** data-augmentation layers.
    """
    tf.random.set_seed(42)
    base_model = _get_backbone(backbone)
    augmentation = _build_augmentation(da_preset, aug_factor)

    inputs = keras.Input(shape=(None, None, 3))
    x = augmentation(inputs)
    x = base_model(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(1024, activation="relu")(x)
    x = keras.layers.Dense(512, activation="relu")(x)
    output = keras.layers.Dense(5, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=output)
    _freeze_backbone(base_model, trainable, num_trainable_layers)

    metrics = ["accuracy"]
    if kappa_metric is not None:
        metrics.append(kappa_metric)

    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=metrics,
    )
    return model


def create_sparse_regularized_model(
    backbone: str = "inception",
    trainable: bool = True,
    num_trainable_layers: int = 5,
    lr: float = 0.001,
    fc_layers: bool = True,
    kappa_metric=None,
) -> keras.Model:
    """
    Sparse-categorical cross-entropy model with **dropout regularization**.
    """
    tf.random.set_seed(42)
    base_model = _get_backbone(backbone)

    x = keras.layers.GlobalAveragePooling2D()(base_model.output)
    x = keras.layers.Dropout(0.25)(x)
    if fc_layers:
        x = keras.layers.Dense(1024, activation="relu")(x)
        x = keras.layers.Dropout(0.25)(x)
        x = keras.layers.Dense(512, activation="relu")(x)
    output = keras.layers.Dense(5, activation="softmax")(x)

    model = keras.Model(inputs=base_model.input, outputs=output)
    _freeze_backbone(base_model, trainable, num_trainable_layers)

    metrics = ["accuracy"]
    if kappa_metric is not None:
        metrics.append(kappa_metric)

    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=metrics,
    )
    return model


def create_mse_da_model(
    backbone: str = "inception",
    trainable: bool = True,
    num_trainable_layers: int = 5,
    lr: float = 0.001,
    aug_factor: float = 0.2,
    da_preset: int = 1,
) -> keras.Model:
    """
    MSE regression model (single linear output) with data-augmentation layers.
    """
    tf.random.set_seed(42)
    base_model = _get_backbone(backbone)
    augmentation = _build_augmentation(da_preset, aug_factor)

    inputs = keras.Input(shape=(None, None, 3))
    x = augmentation(inputs)
    x = base_model(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(1024, activation="relu")(x)
    x = keras.layers.Dense(512, activation="relu")(x)
    output = keras.layers.Dense(1, activation="linear")(x)

    model = keras.Model(inputs=inputs, outputs=output)
    _freeze_backbone(base_model, trainable, num_trainable_layers)

    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=lr),
        loss="mse",
    )
    return model


def create_mse_model(
    backbone: str = "resnet",
    trainable: bool = True,
    num_trainable_layers: int = 5,
    lr: float = 0.0001,
) -> keras.Model:
    """Simple MSE model without data augmentation (e.g. for ResNet)."""
    tf.random.set_seed(42)
    base_model = _get_backbone(backbone)

    x = keras.layers.GlobalAveragePooling2D()(base_model.output)
    x = keras.layers.Dense(5, activation="relu")(x)
    output = keras.layers.Dense(1, activation="linear")(x)

    model = keras.Model(inputs=base_model.input, outputs=output)
    _freeze_backbone(base_model, trainable, num_trainable_layers)

    optimizer_cls = keras.optimizers.Adam if not trainable else keras.optimizers.Adam
    model.compile(
        optimizer=optimizer_cls(learning_rate=lr),
        loss="mse",
    )
    return model


def create_kappa_loss_da_model(
    backbone: str = "inception",
    trainable: bool = True,
    num_trainable_layers: int = 5,
    lr: float = 0.001,
    aug_factor: float = 0.2,
    da_preset: int = 1,
    kappa_loss=None,
    kappa_metric=None,
) -> keras.Model:
    """
    Weighted Kappa Loss model with data-augmentation layers.

    Requires **one-hot** encoded labels.
    """
    if kappa_loss is None:
        import tensorflow_addons as tfa
        kappa_loss = tfa.losses.WeightedKappaLoss(
            num_classes=5, weightage="quadratic", epsilon=1e-1,
        )
    if kappa_metric is None:
        import tensorflow_addons as tfa
        kappa_metric = tfa.metrics.CohenKappa(
            num_classes=5, sparse_labels=False, weightage="quadratic",
        )

    tf.random.set_seed(42)
    base_model = _get_backbone(backbone)
    augmentation = _build_augmentation(da_preset, aug_factor)

    inputs = keras.Input(shape=(None, None, 3))
    x = augmentation(inputs)
    x = base_model(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(1024, activation="relu")(x)
    x = keras.layers.Dense(512, activation="relu")(x)
    output = keras.layers.Dense(5, activation="softmax")(x)

    model = keras.Model(inputs=inputs, outputs=output)
    _freeze_backbone(base_model, trainable, num_trainable_layers)

    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=lr),
        loss=kappa_loss,
        metrics=[kappa_metric],
    )
    return model


def retrain_from_pretrained(
    pretrained_model: keras.Model,
    weights_path: str,
    backbone: str = "inception",
    num_trainable_layers: int = 6,
    lr: float = 0.01,
    kappa_loss=None,
    kappa_metric=None,
) -> keras.Model:
    """
    Load weights from a pretrained sparse model and create a new model
    with Kappa Loss for further fine-tuning.
    """
    if kappa_loss is None:
        import tensorflow_addons as tfa
        kappa_loss = tfa.losses.WeightedKappaLoss(
            num_classes=5, weightage="quadratic", epsilon=1e-1,
        )
    if kappa_metric is None:
        import tensorflow_addons as tfa
        kappa_metric = tfa.metrics.CohenKappa(
            num_classes=5, sparse_labels=False, weightage="quadratic",
        )

    pretrained_model.load_weights(weights_path)

    # Build a fresh backbone with no pretrained weights
    backbone_map = {
        "inception": ("inception_v3", keras.applications.InceptionV3),
        "xception": ("xception", keras.applications.Xception),
    }
    layer_name, backbone_cls = backbone_map[backbone]
    fresh_backbone = backbone_cls(weights=None, include_top=False)

    # Transfer weights from the pretrained sub-model
    pretrained_sub = pretrained_model.get_layer(layer_name)
    for src_layer, dst_layer in zip(pretrained_sub.layers, fresh_backbone.layers):
        dst_layer.set_weights(src_layer.get_weights())

    # Build new head
    x = fresh_backbone.output
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.25)(x)
    x = keras.layers.Dense(1024, activation="relu")(x)
    x = keras.layers.Dense(512, activation="relu")(x)
    x = keras.layers.Dropout(0.5)(x)
    output = keras.layers.Dense(5, activation="softmax")(x)

    new_model = keras.Model(fresh_backbone.input, output)

    # Freeze all but last N layers
    for layer in new_model.layers[:-num_trainable_layers]:
        layer.trainable = False
    for layer in new_model.layers[-num_trainable_layers:]:
        layer.trainable = True

    new_model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=lr),
        loss=kappa_loss,
        metrics=[kappa_metric],
    )
    return new_model


# ---------------------------------------------------------------------------
# Unified factory
# ---------------------------------------------------------------------------

def build_model(cfg: dict) -> keras.Model:
    """
    Build a model from a configuration dictionary (``cfg["model"]`` section).

    Parameters
    ----------
    cfg : dict
        Must contain keys: ``backbone``, ``variant``, ``trainable``,
        ``num_trainable_layers``, ``fc_layers``, ``da_preset``, ``aug_factor``.
        The parent config's ``training.learning_rate`` is also read.
    """
    try:
        import tensorflow_addons as tfa
        kappa_sparse = tfa.metrics.CohenKappa(
            num_classes=5, sparse_labels=True, weightage="quadratic",
        )
    except ImportError:
        kappa_sparse = None  # tfa not installed — kappa metric won't be tracked

    m = cfg["model"]
    lr = cfg["training"]["learning_rate"]
    backbone = m["backbone"]
    variant = m["variant"]
    trainable = m["trainable"]
    n_layers = m["num_trainable_layers"]

    if variant == "sparse":
        return create_sparse_model(
            backbone=backbone, trainable=trainable,
            num_trainable_layers=n_layers, lr=lr,
            fc_layers=m.get("fc_layers", True),
            kappa_metric=kappa_sparse,
        )
    elif variant == "sparse_da":
        return create_sparse_da_model(
            backbone=backbone, trainable=trainable,
            num_trainable_layers=n_layers, lr=lr,
            aug_factor=m.get("aug_factor", 0.2),
            da_preset=m.get("da_preset", 1),
            kappa_metric=kappa_sparse,
        )
    elif variant == "sparse_regularized":
        return create_sparse_regularized_model(
            backbone=backbone, trainable=trainable,
            num_trainable_layers=n_layers, lr=lr,
            fc_layers=m.get("fc_layers", True),
            kappa_metric=kappa_sparse,
        )
    elif variant == "mse_da":
        return create_mse_da_model(
            backbone=backbone, trainable=trainable,
            num_trainable_layers=n_layers, lr=lr,
            aug_factor=m.get("aug_factor", 0.2),
            da_preset=m.get("da_preset", 1),
        )
    elif variant == "mse":
        return create_mse_model(
            backbone=backbone, trainable=trainable,
            num_trainable_layers=n_layers, lr=lr,
        )
    elif variant == "kappa_loss":
        return create_kappa_loss_da_model(
            backbone=backbone, trainable=trainable,
            num_trainable_layers=n_layers, lr=lr,
            aug_factor=m.get("aug_factor", 0.2),
            da_preset=m.get("da_preset", 1),
        )
    else:
        raise ValueError(f"Unknown model variant '{variant}'")
