# Hyperview

Hyperview is a deep-learning training pipeline for hyperspectral soil analysis (https://platform.ai4eo.eu/seeing-beyond-the-visible-permanent).

The repository is built to train and evaluate regression models that predict four soil properties from hyperspectral image patches:
- P
- K
- Mg
- pH

It supports multiple modern vision backbones (ConvNeXt, EfficientNet, CoAtNet, RegNet, ResNeXt), configurable training with Hydra, and experiment tracking with Weights & Biases.

## Purpose

This project is intended for experimentation in a challenge-style workflow:
- Load hyperspectral patches and soil labels
- Train a regression model end-to-end
- Compare model performance against a simple baseline
- Compute a normalized challenge score

The normalized score is computed as the mean ratio of model MSE to baseline MSE across targets (lower is better).

## How It Works

The training flow in [train.py](train.py) is:
1. Load `.npz` training patches and CSV labels
2. Split data into train/validation/test
3. Apply one of two spectral strategies:
   - `pca`: offline StandardScaler + PCA before training
   - `conv`: learn spectral reduction inside the model (1x1 conv stack)
4. Build datasets and dataloaders with masking-aware preprocessing and augmentation
5. Train with warmup, gradient clipping, LR scheduler, and early stopping
6. Evaluate on test split and compare to a baseline regressor

## Repository Structure

- [train.py](train.py): main Hydra entrypoint for training and evaluation
- [src/dataset.py](src/dataset.py): loading, PCA utilities, dataset class, augmentations
- [src/model.py](src/model.py): `HyperspectralRegressor` and optional spectral reducer
- [src/train.py](src/train.py): training loop with early stopping
- [src/evaluate.py](src/evaluate.py): evaluation utilities and baseline comparison
- [configs/config.yaml](configs/config.yaml): top-level Hydra config
- [configs/data/default.yaml](configs/data/default.yaml): data and split settings
- [configs/training/default.yaml](configs/training/default.yaml): optimizer/loss/scheduler settings
- [configs/model/](configs/model): model/backbone presets
- notebooks (`*.ipynb`): experiment and Colab workflows

## Requirements

Install Python dependencies (example):

```bash
pip install torch torchvision timm hydra-core omegaconf scikit-learn pandas matplotlib tqdm wandb joblib numpy
```

## Data Format

Expected training input:
- Directory with patch files: `*.npz`
- Each `.npz` contains:
  - `data`: hyperspectral tensor `(C, H, W)`
  - `mask`: invalid-pixel mask
- Ground-truth CSV with columns: `P, K, Mg, pH`

Default paths in configs target Colab (`/content/...`). If you run locally, override paths from CLI.

## Quick Start

Run with defaults:

```bash
python train.py
```

Useful overrides:

```bash
# PCA mode with 10 components
python train.py data.spectral_mode=pca data.pca_components=10

# Conv spectral reducer mode
python train.py model=convnext_small_conv data.spectral_mode=conv

# Change loss
python train.py training.loss=smooth_l1

# Disable W&B
python train.py wandb.enabled=false
```

Example local path override:

```bash
python train.py \
  paths.train_data="./train_data/train" \
  paths.gt_path="./train_gt.csv" \
  paths.output_dir="./outputs"
```

## Outputs

Typical artifacts saved to `paths.output_dir`:
- `best_model.pth`
- label scaler (`scaler_labels.pkl`)
- PCA/scaler files (PCA mode)
- global normalization stats (`global_stats.pt`)

## Notes

- Pretrained timm weights are used only when backbone input channels are 3.
- In conv mode, raw hyperspectral channels are reduced with a learnable spectral reducer before the backbone.
- The baseline model predicts the train/val mean label vector and is used for normalized score comparison.
