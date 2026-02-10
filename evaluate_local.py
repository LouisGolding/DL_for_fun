#!/usr/bin/env python3
"""
evaluate_local.py
=================
Reproduce the instructor's evaluation pipeline locally.

1. Loads the exported .h5 model (default: golding_cw1_tf218.h5).
2. Loads MNIST test set, scales to [0,1], reshapes per CNN/MLP.
3. Prints accuracy.
4. (Optional) Saves misclassified.pdf with up to 8 misclassified samples
   and their predicted probability bars.

Usage
-----
    python evaluate_local.py
    python evaluate_local.py --model some_other.h5
    python evaluate_local.py --no_plot
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import tensorflow as tf


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_model_path(explicit: str | None = None) -> str:
    """Return explicit path or the last .h5 file in CWD (matching harness behavior)."""
    if explicit:
        return explicit
    h5_files = sorted(glob.glob("*.h5"))
    if not h5_files:
        sys.exit("❌  No .h5 file found in the current directory.")
    chosen = h5_files[-1]
    print(f"[INFO] Auto‑selected model: {chosen}")
    return chosen


def load_and_prepare_mnist(model: tf.keras.Model):
    """
    Load MNIST test set and reshape according to the model's input shape
    (exactly mirroring the instructor's test harness logic).
    """
    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = x_test.astype("float32") / 255.0

    input_shape = model.input_shape  # e.g. (None, 28, 28, 1) or (None, 784)
    is_cnn = len(input_shape) > 2
    if is_cnn:
        x_test = x_test.reshape(-1, 28, 28, 1)
        print("[INFO] Model detected as CNN — reshaping to (N, 28, 28, 1).")
    else:
        x_test = x_test.reshape(-1, 784)
        print("[INFO] Model detected as MLP — reshaping to (N, 784).")

    return x_test, y_test


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def save_misclassified_pdf(
    x_test: np.ndarray,
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    output_path: str = "misclassified.pdf",
    max_samples: int = 8,
):
    """
    Save a PDF showing up to `max_samples` misclassified digits with
    their predicted probability bar charts.
    """
    import matplotlib

    matplotlib.use("Agg")  # non‑interactive backend
    import matplotlib.pyplot as plt

    y_pred = np.argmax(y_pred_probs, axis=1)
    wrong_mask = y_pred != y_true
    wrong_indices = np.where(wrong_mask)[0]

    if len(wrong_indices) == 0:
        print("[INFO] No misclassified samples — skipping PDF.")
        return

    n_show = min(max_samples, len(wrong_indices))
    chosen = wrong_indices[:n_show]

    fig, axes = plt.subplots(n_show, 2, figsize=(8, 2.5 * n_show))
    if n_show == 1:
        axes = axes[np.newaxis, :]  # ensure 2‑D indexing

    for i, idx in enumerate(chosen):
        img = x_test[idx].squeeze()  # (28, 28)
        probs = y_pred_probs[idx]

        # Image
        axes[i, 0].imshow(img, cmap="gray")
        axes[i, 0].set_title(f"True: {y_true[idx]}  |  Pred: {y_pred[idx]}")
        axes[i, 0].axis("off")

        # Probability bar chart
        colors = ["#e74c3c" if j == y_pred[idx] else "#3498db" for j in range(10)]
        axes[i, 1].barh(range(10), probs, color=colors)
        axes[i, 1].set_yticks(range(10))
        axes[i, 1].set_xlim(0, 1)
        axes[i, 1].set_xlabel("Probability")

    fig.suptitle(
        f"Misclassified samples ({wrong_mask.sum()} total wrong out of {len(y_true)})",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(output_path, format="pdf")
    plt.close(fig)
    print(f"[INFO] Misclassified plot saved to {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate exported .h5 on MNIST test set")
    parser.add_argument("--model", type=str, default=None, help="Path to .h5 model")
    parser.add_argument("--no_plot", action="store_true", help="Skip misclassified PDF")
    args = parser.parse_args()

    # Load model
    model_path = find_model_path(args.model)
    print(f"[INFO] Loading model from {model_path} ...")
    model = tf.keras.models.load_model(model_path)
    print(f"[INFO] input_shape = {model.input_shape}")

    # Prepare data
    x_test, y_test = load_and_prepare_mnist(model)

    # Predict
    y_pred_probs = model.predict(x_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Accuracy
    accuracy = np.mean(y_pred == y_test)
    print(f"\n{'=' * 50}")
    print(f"  MNIST test accuracy: {accuracy * 100:.2f}%")
    print(f"{'=' * 50}")

    # Sanity checks
    print(f"\n  Predictions shape : {y_pred_probs.shape}")
    print(f"  Model file size   : {os.path.getsize(model_path) / 1e6:.2f} MB")
    print(f"  Total params      : {model.count_params():,}")

    # Misclassified plot
    if not args.no_plot:
        save_misclassified_pdf(x_test, y_test, y_pred_probs)


if __name__ == "__main__":
    main()
