"""
Utilities for Diabetic Retinopathy experiments.
Contains: config, seed, device, data loading, transforms, dataset,
metrics, JSON helpers, plotting.
Cross-platform: works on Linux (CUDA), macOS (MPS), Windows (CUDA), or CPU fallback.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm.auto import tqdm

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CLASS_NAMES = ["No_DR", "Mild", "Moderate", "Severe", "Proliferative_DR"]
NUM_CLASSES = len(CLASS_NAMES)
ModelName = Literal["efficientnet_b0", "resnet50", "densenet121"]

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    model_name: ModelName = "efficientnet_b0"
    use_cbam: bool = True
    data_root: str = "./data"
    output_dir: str = "./outputs"
    image_size: int = 224
    batch_size: int = 16
    num_workers: int = 2
    train_size: float = 0.70
    val_size: float = 0.15
    test_size: float = 0.15
    merge_train_test: bool = True
    epochs_frozen: int = 5
    epochs_unfrozen: int = 10
    lr_head: float = 1e-3
    lr_ft: float = 1e-4
    weight_decay: float = 1e-4
    unfreeze_ratio: float = 0.30
    loss: str = "ce"
    use_class_weights: bool = True
    dropout: float = 0.3
    early_stop_patience: int = 7
    seed: int = 42
    gradcam_images: int = 20


# ---------------------------------------------------------------------------
# Seed & Device
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        torch.mps.manual_seed(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_pred) -> Dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
    }


# ---------------------------------------------------------------------------
# JSON / IO
# ---------------------------------------------------------------------------

def save_json(data, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


# ---------------------------------------------------------------------------
# Dataset & DataLoaders
# ---------------------------------------------------------------------------

class SplitImageDataset(Dataset):
    def __init__(self, samples: Sequence[Tuple[str, int]], transform=None):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(label), path


def _build_transforms(image_size: int):
    train_tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tfms = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return train_tfms, eval_tfms


def _stratified_split(
    samples: Sequence[Tuple[str, int]],
    train_size: float,
    val_size: float,
    test_size: float,
    seed: int,
) -> Tuple[List, List, List]:
    assert abs(train_size + val_size + test_size - 1.0) < 1e-6
    paths = np.array([s[0] for s in samples])
    labels = np.array([s[1] for s in samples])

    tr_p, tmp_p, tr_y, tmp_y = train_test_split(
        paths, labels, test_size=(1.0 - train_size), stratify=labels, random_state=seed,
    )
    rel_val = val_size / (val_size + test_size)
    va_p, te_p, va_y, te_y = train_test_split(
        tmp_p, tmp_y, test_size=(1.0 - rel_val), stratify=tmp_y, random_state=seed,
    )
    return (
        list(zip(tr_p.tolist(), tr_y.tolist())),
        list(zip(va_p.tolist(), va_y.tolist())),
        list(zip(te_p.tolist(), te_y.tolist())),
    )


def build_dataloaders(cfg: TrainConfig):
    """Returns: train_loader, val_loader, test_loader, class_weights_tensor"""
    import platform

    import os

    # macOS + MPS: multiprocessing workers cause shared-memory permission errors
    if platform.system() == "Darwin" and not torch.cuda.is_available():
        num_workers = 0
    elif cfg.num_workers > 0:
        num_workers = cfg.num_workers
    else:
        # auto: use up to 8 workers (or CPU count / 2, whichever is smaller)
        num_workers = min(8, os.cpu_count() // 2) if os.cpu_count() else 2

    data_root = Path(cfg.data_root)
    train_csv = pd.read_csv(data_root / "Train" / "annotations.csv")
    test_csv = pd.read_csv(data_root / "Test" / "annotations.csv")
    train_dir = data_root / "Train" / "images"
    test_dir = data_root / "Test" / "images"

    def _collect(df, img_dir):
        samples = []
        for _, r in df.iterrows():
            p = img_dir / r["Image name"]
            if p.exists():
                samples.append((str(p), int(r["Retinopathy grade"])))
        return samples

    train_samples = _collect(train_csv, train_dir)
    test_samples_orig = _collect(test_csv, test_dir)

    if len(train_samples) == 0:
        raise RuntimeError(f"No images found in {train_dir}. Check filenames in annotations.csv.")

    all_samples = train_samples + test_samples_orig if cfg.merge_train_test else train_samples

    tr, va, te = _stratified_split(all_samples, cfg.train_size, cfg.val_size, cfg.test_size, cfg.seed)

    train_tfms, eval_tfms = _build_transforms(cfg.image_size)
    train_ds = SplitImageDataset(tr, train_tfms)
    val_ds = SplitImageDataset(va, eval_tfms)
    test_ds = SplitImageDataset(te, eval_tfms)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)

    # Class weights
    train_counts = np.bincount([y for _, y in tr], minlength=NUM_CLASSES)
    cw = 1.0 / np.maximum(train_counts, 1)
    cw = cw / cw.sum() * NUM_CLASSES
    class_weights = torch.tensor(cw, dtype=torch.float32)

    print(f"Split sizes: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    print(f"Train class counts: {dict(zip(CLASS_NAMES, train_counts.tolist()))}")

    return train_loader, val_loader, test_loader, class_weights


# ---------------------------------------------------------------------------
# Prediction helper (used by both core.py and ensemble_comparison.py)
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_logits(model, loader, device):
    model.eval()
    all_logits, all_true, all_paths = [], [], []
    for x, y, paths in tqdm(loader, leave=False, desc="predict"):
        logits = model(x.to(device, non_blocking=True)).detach().cpu().numpy()
        all_logits.append(logits)
        all_true.extend(y.numpy().tolist())
        all_paths.extend(paths)
    return np.concatenate(all_logits), np.array(all_true), all_paths


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def save_confusion_matrix(cm, class_names, path, title="Confusion Matrix"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks); ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticks(ticks); ax.set_yticklabels(class_names)
    ax.set_ylabel("True"); ax.set_xlabel("Predicted")
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def plot_comparison(results: List[dict], save_path):
    """Bar chart comparing all models on accuracy, f1_weighted, f1_macro."""
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    tags = [r["tag"] for r in results]
    acc = [r["metrics"]["accuracy"] for r in results]
    f1w = [r["metrics"]["f1_weighted"] for r in results]
    f1m = [r["metrics"]["f1_macro"] for r in results]

    x = np.arange(len(tags))
    w = 0.25

    fig, ax = plt.subplots(figsize=(max(10, len(tags) * 1.5), 6))
    ax.bar(x - w, acc, w, label="Accuracy")
    ax.bar(x, f1w, w, label="F1 Weighted")
    ax.bar(x + w, f1m, w, label="F1 Macro")
    ax.set_xticks(x); ax.set_xticklabels(tags, rotation=30, ha="right")
    ax.set_ylim(0, 1); ax.set_ylabel("Score")
    ax.set_title("Model Comparison on Test Set")
    ax.legend()
    fig.tight_layout(); fig.savefig(save_path, dpi=180); plt.close(fig)
    print(f"Comparison chart saved to {save_path}")
