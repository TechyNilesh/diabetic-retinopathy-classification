# Attention-Enhanced Ensemble for Diabetic Retinopathy

5-class diabetic retinopathy severity classification using:

- Transfer learning (EfficientNet-B0, ResNet50, DenseNet121)
- CBAM attention module (base vs CBAM comparison for each backbone)
- Two-phase training: frozen backbone then gradual unfreezing
- Weighted soft-voting ensemble optimized on validation set
- Grad-CAM visualization for interpretability

## Project Structure

```
run_all.sh                              # Run all steps sequentially
run_all_parallel.sh                     # Run all models in parallel (multi-core)
src/
├── kaggle.json                     # Kaggle API credentials
├── download_dataset.py             # Download IDRiD from Kaggle
├── utils.py                        # Data loading, metrics, plotting, config
├── core.py                         # Models, CBAM, training loop, Grad-CAM
├── train_efficientnet_b0_base.py   # EfficientNet-B0 (no attention)
├── train_efficientnet_b0_cbam.py   # EfficientNet-B0 + CBAM
├── train_resnet50_base.py          # ResNet50 (no attention)
├── train_resnet50_cbam.py          # ResNet50 + CBAM
├── train_densenet121_base.py       # DenseNet121 (no attention)
├── train_densenet121_cbam.py       # DenseNet121 + CBAM
├── ensemble_comparison.py          # Ensemble + comparison of all 6 models
├── IDRiD/                          # Dataset (auto-downloaded)
└── outputs/                        # Training outputs, checkpoints, plots
```

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first, then sync dependencies:

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install all dependencies
uv sync
```

## Step 1: Kaggle API Setup & Download Dataset

This project uses the [IDRiD dataset](https://www.kaggle.com/datasets/mariaherrerot/idrid-dataset) from Kaggle. You need a Kaggle API token to download it.

### Setting up Kaggle API credentials

1. **Create a Kaggle account** at [kaggle.com](https://www.kaggle.com/) (if you don't have one)
2. Go to your **Account Settings**: click your profile icon (top-right) → **Settings**
3. Scroll to the **API** section and click **"Create New Token"**
4. This downloads a `kaggle.json` file containing your credentials:
   ```json
   {"username": "your_username", "key": "your_api_key"}
   ```
5. Place the file in **one** of these locations:
   - `src/kaggle.json` (project-level, recommended)
   - `~/.kaggle/kaggle.json` (global)
6. Set correct permissions (Linux/macOS):
   ```bash
   chmod 600 src/kaggle.json
   ```

### Download the dataset

```bash
uv run src/download_dataset.py
```

This downloads and extracts the IDRiD dataset into `src/IDRiD/`.

## Step 2: Train All Models

### Option A: Run everything with one command

```bash
# Sequential (any machine)
./run_all.sh

# Parallel (multi-core server, e.g. EPYC 128 CPUs)
./run_all_parallel.sh
```

`run_all.sh` downloads data, trains all 6 models sequentially, then runs the ensemble comparison.

`run_all_parallel.sh` trains all 6 models simultaneously, auto-detects CPU count and assigns threads per model. Logs go to `src/outputs/logs/`.

### Option B: Train models individually

```bash
# Base models (no attention)
uv run src/train_efficientnet_b0_base.py
uv run src/train_resnet50_base.py
uv run src/train_densenet121_base.py

# CBAM models (with attention)
uv run src/train_efficientnet_b0_cbam.py
uv run src/train_resnet50_cbam.py
uv run src/train_densenet121_cbam.py
```

Each script:
- Trains with frozen backbone, then unfreezes top 30% for fine-tuning
- Evaluates on test set (accuracy, F1 weighted, F1 macro)
- Generates confusion matrix and Grad-CAM visualizations
- Saves checkpoint, metrics, and predictions to `src/outputs/<model_tag>/`

## Step 3: Ensemble and Compare

After training all 6 models, run the comparison:

```bash
uv run src/ensemble_comparison.py
```

This will:
- Evaluate all 6 models on the test set
- Optimize ensemble weights on the validation set
- Print a comparison table (base vs CBAM for each backbone + ensemble)
- Save comparison chart, table CSV, and ensemble results to `src/outputs/`

## Configuration

Edit the `TrainConfig` in any training script to adjust:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `image_size` | 224 | Input image resolution |
| `batch_size` | 16 | Batch size |
| `epochs_frozen` | 5 | Epochs with frozen backbone |
| `epochs_unfrozen` | 10 | Epochs with top layers unfrozen |
| `lr_head` | 1e-3 | Learning rate for classifier head |
| `lr_ft` | 1e-4 | Learning rate for fine-tuning |
| `loss` | `"ce"` | Loss function (`"ce"` or `"focal"`) |
| `use_class_weights` | True | Weight classes by inverse frequency |
| `merge_train_test` | True | Merge IDRiD train+test before re-splitting |
| `unfreeze_ratio` | 0.30 | Fraction of backbone layers to unfreeze |
| `gradcam_images` | 20 | Number of Grad-CAM images to generate |

## Cross-Platform

Runs on any system with Python 3.8+:

- **Linux/Windows**: Uses CUDA GPU automatically if available
- **macOS (Apple Silicon)**: Uses MPS acceleration
- **CPU fallback**: Works without GPU (slower)
