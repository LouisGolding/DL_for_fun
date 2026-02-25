#!/usr/bin/env python3
"""
evaluate_external.py
====================
Evaluate a saved .h5 MNIST model on genuinely different digit datasets:

  1. USPS  — handwritten digits from US Postal Service (different writers,
             scanner, and preprocessing; 16×16 resized to 28×28)
  2. SVHN  — Street View House Numbers (real‑world photos of door numbers,
             32×32 colour → greyscale 28×28; extreme domain shift)

Usage
-----
    python evaluate_external.py
    python evaluate_external.py --model golding_cw1_tf218.h5
"""

from __future__ import annotations

import argparse
import glob
import sys

import numpy as np
import tensorflow as tf


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def load_usps():
    """
    Load USPS test set via scikit‑learn / OpenML.

    USPS: 9 298 greyscale 16×16 images of handwritten digits scanned from
    US Postal Service envelopes.  We use the canonical test split (2 007
    samples) and resize to 28×28 to match the model.
    """
    try:
        from sklearn.datasets import fetch_openml
    except ImportError:
        sys.exit("❌  scikit‑learn not installed.  pip install scikit-learn")

    print("[INFO] Fetching USPS from OpenML …")
    usps = fetch_openml("usps", version=2, as_frame=False, parser="auto")
    x_all, y_all = usps.data, (usps.target.astype(int) - 1) % 10  # 1‑indexed → 0‑indexed

    # OpenML's USPS pixel values are in [−1, 1] — rescale to [0, 1]
    x_all = (x_all + 1.0) / 2.0

    # Use only the canonical test split (last 2 007 samples)
    x_test = x_all[7291:].astype("float32")
    y_test = y_all[7291:]

    # Reshape 256 → 16×16, then batch‑resize to 28×28
    x_test = x_test.reshape(-1, 16, 16, 1)
    x_28 = tf.image.resize(x_test, (28, 28), method="bilinear").numpy().squeeze()

    print(f"[INFO] USPS test set: {len(x_28)} samples, resized 16×16 → 28×28")
    return x_28, y_test


def load_svhn():
    """
    Load SVHN (cropped) test set via tensorflow_datasets.

    SVHN: 26 032 test images of real‑world house‑number digits photographed
    from Google Street View.  32×32 colour → greyscale 28×28.
    """
    try:
        import tensorflow_datasets as tfds
    except ImportError:
        sys.exit("❌  tensorflow_datasets not installed.  pip install tensorflow-datasets")

    print("[INFO] Loading SVHN cropped test split …")
    ds = tfds.load("svhn_cropped", split="test", as_supervised=True, batch_size=-1)
    x_test, y_test = tfds.as_numpy(ds)

    # Convert colour → greyscale using luminance weights
    x_grey = np.dot(x_test[..., :3].astype("float32"),
                    [0.2989, 0.5870, 0.1140])

    # Scale to [0, 1]
    x_grey /= 255.0

    # Resize 32×32 → 28×28
    x_28 = tf.image.resize(x_grey[..., np.newaxis], (28, 28),
                           method="bilinear").numpy().squeeze()

    print(f"[INFO] SVHN test set: {len(x_28)} samples, colour 32×32 → grey 28×28")
    return x_28, y_test.astype(int)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(model, x_raw, y_true, dataset_name):
    """Reshape, predict, print accuracy."""
    is_cnn = len(model.input_shape) > 2
    x = x_raw.reshape(-1, 28, 28, 1) if is_cnn else x_raw.reshape(-1, 784)

    y_probs = model.predict(x, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)
    acc = np.mean(y_pred == y_true)
    n_wrong = np.sum(y_pred != y_true)

    print(f"\n{'=' * 58}")
    print(f"  {dataset_name:30s} accuracy: {acc * 100:.2f}%")
    print(f"  Misclassified: {n_wrong} / {len(y_true)}")
    print(f"{'=' * 58}")
    return acc


def evaluate_mnist(model):
    """Baseline MNIST test accuracy for comparison."""
    (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_test = x_test.astype("float32") / 255.0
    return evaluate(model, x_test, y_test, "MNIST (baseline)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--skip_svhn", action="store_true",
                        help="Skip SVHN (needs ~100 MB download)")
    args = parser.parse_args()

    # Find model
    if args.model:
        model_path = args.model
    else:
        h5_files = sorted(glob.glob("*.h5"))
        if not h5_files:
            sys.exit("❌  No .h5 model found.")
        model_path = h5_files[-1]
        print(f"[INFO] Auto‑selected: {model_path}")

    model = tf.keras.models.load_model(model_path)
    print(f"[INFO] Loaded {model_path}  ({model.count_params():,} params)\n")

    # ---- Evaluate on each dataset ----------------------------------------
    results = {}

    acc = evaluate_mnist(model)
    results["MNIST"] = acc

    try:
        x_usps, y_usps = load_usps()
        acc = evaluate(model, x_usps, y_usps, "USPS (postal handwriting)")
        results["USPS"] = acc
    except Exception as e:
        print(f"[WARN] USPS failed: {e}")

    if not args.skip_svhn:
        try:
            x_svhn, y_svhn = load_svhn()
            acc = evaluate(model, x_svhn, y_svhn, "SVHN (street photos)")
            results["SVHN"] = acc
        except Exception as e:
            print(f"[WARN] SVHN failed: {e}")

    # ---- Summary ---------------------------------------------------------
    print(f"\n{'─' * 58}")
    print("  SUMMARY")
    print(f"{'─' * 58}")
    for name, acc in results.items():
        gap = (results["MNIST"] - acc) * 100
        marker = "  (baseline)" if name == "MNIST" else f"  gap: {gap:+.2f} pp"
        print(f"  {name:30s}  {acc*100:6.2f}%{marker}")
    print(f"{'─' * 58}")

    if "USPS" in results:
        usps_gap = (results["MNIST"] - results["USPS"]) * 100
        if usps_gap > 5:
            print("\n  ⚠️  USPS gap > 5 pp — model may struggle with different")
            print("     handwriting sources. Consider more augmentation or")
            print("     reducing model capacity.")
        elif usps_gap > 2:
            print("\n  ⚡  Moderate USPS gap — acceptable for cross‑source transfer.")
        else:
            print("\n  ✅  Small USPS gap — model generalises well to different")
            print("     handwriting sources.")

    if "SVHN" in results:
        print(f"\n  ℹ️   SVHN (photos) is an extreme domain‑shift test.")
        print(f"     Low accuracy is expected — MNIST models aren't trained")
        print(f"     on real‑world photos.")


if __name__ == "__main__":
    main()
