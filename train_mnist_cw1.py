#!/usr/bin/env python3
"""
train_mnist_cw1.py
==================
Train a CNN on MNIST and export  golding_cw1_tf218.h5

Usage
-----
    python train_mnist_cw1.py                       # defaults (cnn_v2, 60 epochs)
    python train_mnist_cw1.py --model cnn_v1        # lighter baseline
    python train_mnist_cw1.py --config train_config.yaml   # load from YAML

The saved .h5 is compatible with the instructor's test harness:
    - input_shape (None, 28, 28, 1)  →  identified as CNN
    - accepts float32 images in [0, 1]
    - loads via  tf.keras.models.load_model(...)  without custom objects

Determinism: seeds are set for Python, NumPy, and TF.  Minor non‑determinism
may remain on CPU due to thread scheduling; results vary by ±0.05 %.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42

def set_seeds(seed: int = SEED) -> None:
    """Fix seeds for Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

set_seeds()

# Local model factories
from models.mnist_cnn import get_model  # noqa: E402


# ---------------------------------------------------------------------------
# Defaults (overridable via CLI or YAML)
# ---------------------------------------------------------------------------
DEFAULTS = dict(
    model_name="cnn_v2",
    epochs=60,
    batch_size=128,
    learning_rate=1e-3,
    label_smoothing=0.05,
    use_augmentation=True,
    val_split=0.1,           # fraction of training data used for validation
    use_mnist_test_as_val=False,  # if True, use official test split as val
    output_path="golding_cw1_tf218.h5",
    checkpoint_path="best_model_tmp.h5",
    patience_es=7,           # EarlyStopping patience
    patience_lr=3,           # ReduceLROnPlateau patience
    lr_factor=0.5,
    min_lr=1e-5,
)


# ---------------------------------------------------------------------------
# Data pipeline
# ---------------------------------------------------------------------------

def load_mnist(val_split: float = 0.1, use_mnist_test_as_val: bool = False, is_cnn: bool = True):
    """
    Load and preprocess MNIST.

    Returns
    -------
    (x_train, y_train), (x_val, y_val)
    """
    (x_train_full, y_train_full), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    # Float32, scale to [0, 1]
    x_train_full = x_train_full.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    if is_cnn:
        # Reshape to (N, 28, 28, 1)
        x_train_full = x_train_full[..., np.newaxis]
        x_test = x_test[..., np.newaxis]
    else:
        # Flatten for MLP
        x_train_full = x_train_full.reshape(-1, 784)
        x_test = x_test.reshape(-1, 784)

    if use_mnist_test_as_val:
        print("[INFO] Using official MNIST test split (10 000) as validation.")
        return (x_train_full, y_train_full), (x_test, y_test)

    # Hold out val_split of training data
    n_val = int(len(x_train_full) * val_split)
    indices = np.random.permutation(len(x_train_full))
    val_idx, train_idx = indices[:n_val], indices[n_val:]

    x_train, y_train = x_train_full[train_idx], y_train_full[train_idx]
    x_val, y_val = x_train_full[val_idx], y_train_full[val_idx]

    print(f"[INFO] Train: {len(x_train)}, Val: {len(x_val)} ({val_split*100:.0f}% hold‑out)")
    return (x_train, y_train), (x_val, y_val)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def build_callbacks(cfg: dict) -> list:
    """Return a list of Keras callbacks."""
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=cfg["checkpoint_path"],
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=cfg["patience_es"],
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_accuracy",
            factor=cfg["lr_factor"],
            patience=cfg["patience_lr"],
            min_lr=cfg["min_lr"],
            verbose=1,
        ),
    ]
    return callbacks


def train(cfg: dict) -> tf.keras.Model:
    """Full training loop. Returns the best model."""
    is_cnn = not cfg["model_name"].startswith("mlp")

    # ---- data ----------------------------------------------------------
    (x_train, y_train), (x_val, y_val) = load_mnist(
        val_split=cfg["val_split"],
        use_mnist_test_as_val=cfg["use_mnist_test_as_val"],
        is_cnn=is_cnn,
    )

    # ---- model ---------------------------------------------------------
    model_kwargs = dict(use_augmentation=cfg["use_augmentation"]) if is_cnn else {}
    model = get_model(cfg["model_name"], **model_kwargs)

    # ---- compile -------------------------------------------------------
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=False,
    )
    # Optional label smoothing: convert to categorical + CategoricalCE
    if cfg.get("label_smoothing", 0) > 0:
        y_train_oh = tf.keras.utils.to_categorical(y_train, 10)
        y_val_oh = tf.keras.utils.to_categorical(y_val, 10)
        loss_fn = tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=cfg["label_smoothing"],
        )
        use_onehot = True
    else:
        y_train_oh, y_val_oh = y_train, y_val
        use_onehot = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg["learning_rate"]),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    model.summary()

    # ---- train ---------------------------------------------------------
    history = model.fit(
        x_train, y_train_oh,
        validation_data=(x_val, y_val_oh),
        epochs=cfg["epochs"],
        batch_size=cfg["batch_size"],
        callbacks=build_callbacks(cfg),
        verbose=2,
    )

    # ---- save best model -----------------------------------------------
    # EarlyStopping already restored best weights; save final .h5
    output = cfg["output_path"]
    model.save(output)
    print(f"\n✅  Model saved to  {output}")
    print(f"    File size: {Path(output).stat().st_size / 1e6:.2f} MB")
    print(f"    Parameters: {model.count_params():,}")

    # Clean up temp checkpoint
    tmp = cfg["checkpoint_path"]
    if os.path.exists(tmp) and tmp != output:
        os.remove(tmp)

    # Quick sanity check on val set
    val_loss, val_acc = model.evaluate(x_val, y_val_oh, verbose=0)
    print(f"    Val accuracy (best epoch): {val_acc * 100:.2f}%")

    return model


# ---------------------------------------------------------------------------
# CLI / YAML config
# ---------------------------------------------------------------------------

def load_yaml_config(path: str) -> dict:
    """Load config from YAML, falling back to DEFAULTS."""
    try:
        import yaml
    except ImportError:
        print("[WARN] PyYAML not installed — ignoring config file.")
        return {}
    with open(path) as f:
        return yaml.safe_load(f) or {}


def parse_args() -> dict:
    """Merge DEFAULTS ← YAML ← CLI."""
    parser = argparse.ArgumentParser(description="Train MNIST CNN → .h5")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config")
    parser.add_argument("--model", type=str, default=None, help="Model name: cnn_v1, cnn_v2, mlp_v1")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None, dest="learning_rate")
    parser.add_argument("--label_smoothing", type=float, default=None)
    parser.add_argument("--no_augmentation", action="store_true")
    parser.add_argument("--use_test_as_val", action="store_true")
    parser.add_argument("--output", type=str, default=None, dest="output_path")
    args = parser.parse_args()

    cfg = dict(DEFAULTS)

    # Layer 1: YAML overrides
    if args.config:
        yaml_cfg = load_yaml_config(args.config)
        cfg.update({k: v for k, v in yaml_cfg.items() if v is not None})

    # Layer 2: CLI overrides
    cli_map = {
        "model": "model_name",
        "learning_rate": "learning_rate",
        "epochs": "epochs",
        "batch_size": "batch_size",
        "label_smoothing": "label_smoothing",
        "output_path": "output_path",
    }
    for cli_key, cfg_key in cli_map.items():
        val = getattr(args, cli_key, None) if cli_key != "model" else args.model
        if val is not None:
            cfg[cfg_key] = val

    if args.no_augmentation:
        cfg["use_augmentation"] = False
    if args.use_test_as_val:
        cfg["use_mnist_test_as_val"] = True

    return cfg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    cfg = parse_args()

    print("=" * 60)
    print("  MNIST CW1 Training")
    print("=" * 60)
    for k, v in sorted(cfg.items()):
        print(f"  {k:25s} = {v}")
    print("=" * 60)

    train(cfg)


if __name__ == "__main__":
    main()
