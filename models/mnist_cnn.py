"""
Model factories for MNIST digit classification.

Provides three architectures:
  - cnn_v1 : lightweight baseline CNN
  - cnn_v2 : deeper CNN with double‑conv blocks + BatchNorm (recommended)
  - mlp_v1 : simple MLP baseline for ablation
"""

import tensorflow as tf
from tensorflow.keras import layers, models


# ---------------------------------------------------------------------------
# Optional on‑the‑fly data‑augmentation block (active only during training)
# ---------------------------------------------------------------------------

def _augmentation_block(x, use_augmentation: bool = True):
    """
    Applies subtle, MNIST‑appropriate augmentations.
    These mirror the hidden‑set variability (slight tilts, small shifts)
    and are wrapped in a branch that is only active during training.
    """
    if not use_augmentation:
        return x

    x = layers.RandomRotation(factor=0.08, fill_mode="constant", fill_value=0.0)(x)  # ±14°
    x = layers.RandomTranslation(
        height_factor=0.1, width_factor=0.1,
        fill_mode="constant", fill_value=0.0,
    )(x)
    x = layers.RandomZoom(height_factor=0.15, fill_mode="constant", fill_value=0.0)(x)
    # RandomContrast keeps digits visible while adding variation
    x = layers.RandomContrast(factor=0.1)(x)
    # Gaussian noise simulates scanning artifacts and pen texture
    x = layers.GaussianNoise(stddev=0.05)(x)
    return x


# ---------------------------------------------------------------------------
# CNN v1 — Baseline
# ---------------------------------------------------------------------------

def build_cnn_v1(
    input_shape=(28, 28, 1),
    num_classes: int = 10,
    dropout_rate: float = 0.3,
    use_augmentation: bool = True,
) -> models.Model:
    """
    Conv(32,5×5) → MaxPool(2) → Conv(64,3×3) → BatchNorm → MaxPool(2) →
    Flatten → Dense(128) → Dropout → Dense(10, softmax)
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    x = _augmentation_block(inputs, use_augmentation)

    x = layers.Conv2D(32, (5, 5), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return models.Model(inputs, outputs, name="cnn_v1")


# ---------------------------------------------------------------------------
# CNN v2 — Recommended (default)
# ---------------------------------------------------------------------------

def build_cnn_v2(
    input_shape=(28, 28, 1),
    num_classes: int = 10,
    dropout_conv: float = 0.25,
    dropout_dense: float = 0.5,
    dense_units: int = 256,
    use_augmentation: bool = True,
) -> models.Model:
    """
    Conv(32,3) → Conv(32,3) → MaxPool(2) → Dropout(0.25) →
    Conv(64,3) → Conv(64,3) → BatchNorm → MaxPool(2) → Dropout(0.25) →
    Flatten → Dense(256) → BatchNorm → Dropout(0.5) → Dense(10, softmax)
    """
    inputs = layers.Input(shape=input_shape, name="input_image")

    x = _augmentation_block(inputs, use_augmentation)

    # Block 1
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(dropout_conv)(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(dropout_conv)(x)

    # Classifier head
    x = layers.Flatten()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout_dense)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return models.Model(inputs, outputs, name="cnn_v2")


# ---------------------------------------------------------------------------
# MLP v1 — Ablation baseline
# ---------------------------------------------------------------------------

def build_mlp_v1(
    input_shape=(784,),
    num_classes: int = 10,
    dropout_rate: float = 0.3,
) -> models.Model:
    """
    Dense(800, relu) → Dropout → Dense(400, relu) → Dropout →
    Dense(10, softmax)
    Input: flattened 784‑dim vector.
    """
    inputs = layers.Input(shape=input_shape, name="input_flat")

    x = layers.Dense(800, activation="relu")(inputs)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(400, activation="relu")(x)
    x = layers.Dropout(dropout_rate)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return models.Model(inputs, outputs, name="mlp_v1")


# ---------------------------------------------------------------------------
# Convenience dispatcher
# ---------------------------------------------------------------------------

MODEL_REGISTRY = {
    "cnn_v1": build_cnn_v1,
    "cnn_v2": build_cnn_v2,
    "mlp_v1": build_mlp_v1,
}


def get_model(name: str = "cnn_v2", **kwargs) -> models.Model:
    """Return a compiled‑ready model by name."""
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)
