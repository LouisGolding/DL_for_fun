# MNIST Digit Classifier — CW1

Production CNN classifier for MNIST achieving **≥ 99 % test accuracy** on the standard MNIST test split, designed to generalise to the instructor's hidden MNIST‑like set (target ≥ 97 %).

## Quick start

```bash
# 1. Install dependencies (Python 3.10+, CPU‑only)
pip install -r requirements.txt

# 2. Train (default: cnn_v2, 60 epochs, augmentation ON)
python train_mnist_cw1.py

# 3. Evaluate locally & generate misclassified.pdf
python evaluate_local.py
```

## Project structure

```
.
├── train_mnist_cw1.py        # Training pipeline → golding_cw1_tf218.h5
├── evaluate_local.py         # Local evaluation & misclassified plot
├── models/
│   ├── __init__.py
│   └── mnist_cnn.py          # Model factories: cnn_v1, cnn_v2, mlp_v1
├── train_config.yaml         # (Optional) centralised hyperparameters
├── requirements.txt
└── README.md
```

## Model architectures

| Name     | Type | Params | Expected MNIST acc |
|----------|------|--------|--------------------|
| `cnn_v2` | CNN  | ~600 K | ~99.3 %            |
| `cnn_v1` | CNN  | ~200 K | ~99.1 %            |
| `mlp_v1` | MLP  | ~950 K | ~98.0 %            |

**Default is `cnn_v2`** — double‑conv blocks with BatchNorm + Dropout.

## Design choices

- **Data augmentation**: subtle `RandomRotation(±9°)`, `RandomTranslation(±5 %)`, `RandomZoom(10 %)`, `RandomContrast(10 %)` — mirrors the hidden set's "slight tilts" without destroying digit structure. No flips.
- **Label smoothing (0.05)**: reduces overconfidence and improves calibration on unseen handwriting styles.
- **BatchNorm + Dropout**: complementary regularisers that prevent overfitting while keeping the model lightweight.
- **Callbacks**: `EarlyStopping` (patience 7) + `ReduceLROnPlateau` (patience 3) ensure we stop at peak generalisation without manual epoch tuning.

## CLI flags

```bash
python train_mnist_cw1.py \
    --model cnn_v2 \
    --epochs 60 \
    --batch_size 128 \
    --lr 0.001 \
    --label_smoothing 0.05 \
    --no_augmentation \         # disable augmentation
    --use_test_as_val \         # use MNIST test split as validation
    --output golding_cw1_tf218.h5 \
    --config train_config.yaml  # load from YAML (CLI still overrides)
```

## Instructor test‑harness compatibility

| Requirement                              | ✅ Met |
|------------------------------------------|--------|
| `input_shape = (None, 28, 28, 1)` (CNN)  | ✅     |
| Accepts `float32` images in `[0, 1]`     | ✅     |
| `model.predict(x)` → `(N, 10)` softmax  | ✅     |
| Loads via `load_model(...)`, no custom objects | ✅ |
| `.h5` file < 500 MB                      | ✅ (~2 MB) |

## Reproducibility

Seeds are set for `random`, `numpy`, and `tensorflow` (`SEED = 42`). Minor non‑determinism may remain on CPU due to floating‑point thread scheduling; results typically vary by ±0.05 %.

## Environment

- **Python** 3.10+
- **TensorFlow** 2.18.0 (CPU)
- Tested on macOS (Apple Silicon) and Linux
