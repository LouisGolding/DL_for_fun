#!/usr/bin/env python3
"""
evaluate_emnist.py
==================
Evaluate a saved .h5 MNIST model on the EMNIST-Digits dataset to measure
out-of-distribution generalisation.

EMNIST Digits contains 280 000 handwritten digit images from ~4 000 writers
(vs MNIST's ~600 writers). This is a good proxy for the CW1 hidden test set,
which uses digits "written by different people".

Usage
-----
    python evaluate_emnist.py                            # auto-pick last .h5
    python evaluate_emnist.py --model golding_cw1_tf218.h5
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import tensorflow as tf


# ---------------------------------------------------------------------------
# Load EMNIST digits via tensorflow_datasets
# ---------------------------------------------------------------------------

def load_emnist_digits():
    """
    Load EMNIST-Digits test split.

    Returns x_test (float32, [0,1], shape (N,28,28)), y_test (int labels 0-9).
    """
    try:
        import tensorflow_datasets as tfds
    except ImportError:
        sys.exit(
            "❌  tensorflow_datasets not installed.\n"
            "   Install with:  pip install tensorflow-datasets"
        )

    # Load the EMNIST digits split
    ds_test = tfds.load("emnist/digits", split="test", as_supervised=True, batch_size=-1)
    x_test, y_test = tfds.as_numpy(ds_test)

    # x_test comes as uint8 (28, 28, 1) — squeeze & normalise
    x_test = x_test.astype("float32") / 255.0
    y_test = y_test.astype("int64")

    # EMNIST images are transposed compared to MNIST (rotated 90° + flipped).
    # We need to transpose each image so digits appear upright.
    if x_test.ndim == 4:
        x_test = x_test.squeeze(-1)  # (N, 28, 28)
    x_test = np.transpose(x_test, (0, 2, 1))  # fix orientation

    print(f"[INFO] EMNIST Digits test set: {x_test.shape[0]} samples")
    return x_test, y_test


# ---------------------------------------------------------------------------
# Evaluate
# ---------------------------------------------------------------------------

def evaluate_model(model, x_test, y_test, dataset_name="EMNIST Digits"):
    """Run predictions and print accuracy."""
    input_shape = model.input_shape
    is_cnn = len(input_shape) > 2

    if is_cnn:
        x = x_test.reshape(-1, 28, 28, 1)
    else:
        x = x_test.reshape(-1, 784)

    y_pred_probs = model.predict(x, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    accuracy = np.mean(y_pred == y_test)
    n_wrong = np.sum(y_pred != y_test)

    print(f"\n{'=' * 55}")
    print(f"  {dataset_name} accuracy: {accuracy * 100:.2f}%")
    print(f"  Misclassified: {n_wrong} / {len(y_test)}")
    print(f"{'=' * 55}")
    return accuracy


def evaluate_mnist(model):
    """Also evaluate on standard MNIST test set for comparison."""
    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = x_test.astype("float32") / 255.0

    input_shape = model.input_shape
    is_cnn = len(input_shape) > 2

    if is_cnn:
        x = x_test.reshape(-1, 28, 28, 1)
    else:
        x = x_test.reshape(-1, 784)

    y_pred_probs = model.predict(x, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    accuracy = np.mean(y_pred == y_test)

    print(f"\n{'=' * 55}")
    print(f"  MNIST test accuracy:          {accuracy * 100:.2f}%")
    print(f"{'=' * 55}")
    return accuracy


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args()

    # Find model
    if args.model:
        model_path = args.model
    else:
        h5_files = sorted(glob.glob("*.h5"))
        if not h5_files:
            sys.exit("❌  No .h5 model found.")
        model_path = h5_files[-1]
        print(f"[INFO] Auto-selected: {model_path}")

    model = tf.keras.models.load_model(model_path)
    print(f"[INFO] Loaded {model_path}  ({model.count_params():,} params)")

    # Evaluate on both datasets
    acc_mnist = evaluate_mnist(model)
    acc_emnist = evaluate_model(model, *load_emnist_digits())

    # Generalisation gap
    gap = (acc_mnist - acc_emnist) * 100
    print(f"\n  📊  Generalisation gap (MNIST − EMNIST): {gap:+.2f} pp")
    if gap > 2.0:
        print("  ⚠️  Gap > 2 pp — model may be overfitting to MNIST-specific patterns.")
    elif gap > 1.0:
        print("  ⚡  Moderate gap — some overfitting possible.")
    else:
        print("  ✅  Gap < 1 pp — model generalises well.")


if __name__ == "__main__":
    main()
