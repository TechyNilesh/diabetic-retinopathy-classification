"""
Core model code for Diabetic Retinopathy experiments.
Contains: CBAM, DRClassifier, build_model, freeze/unfreeze, FocalLoss,
training loop, evaluation, Grad-CAM.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Literal, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import classification_report, confusion_matrix
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision.models import (
    DenseNet121_Weights,
    EfficientNet_B0_Weights,
    ResNet50_Weights,
    densenet121,
    efficientnet_b0,
    resnet50,
)
from tqdm.auto import tqdm

from utils import (
    CLASS_NAMES,
    NUM_CLASSES,
    TrainConfig,
    build_dataloaders,
    compute_metrics,
    plot_comparison,
    predict_logits,
    save_confusion_matrix,
    save_json,
)

ModelName = Literal["efficientnet_b0", "resnet50", "densenet121"]


# ---------------------------------------------------------------------------
# CBAM Attention
# ---------------------------------------------------------------------------

class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_pool = torch.mean(x, dim=(2, 3), keepdim=True)
        max_pool = torch.amax(x, dim=(2, 3), keepdim=True)
        return self.sigmoid(self.mlp(avg_pool) + self.mlp(max_pool))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_proj = torch.mean(x, dim=1, keepdim=True)
        max_proj = torch.amax(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg_proj, max_proj], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.ca(x)
        x = x * self.sa(x)
        return x


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class DRClassifier(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        feature_dim: int,
        num_classes: int = 5,
        use_cbam: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.backbone = backbone
        self.use_cbam = use_cbam
        self.cbam = CBAM(feature_dim) if use_cbam else nn.Identity()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes),
        )
        self._cached_features: Optional[torch.Tensor] = None

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # EfficientNet / DenseNet path
        if hasattr(self.backbone, "features"):
            feats = self.backbone.features(x)
            if self.backbone.__class__.__name__.startswith("DenseNet"):
                feats = F.relu(feats)
            return feats
        # ResNet path
        if hasattr(self.backbone, "layer4"):
            x = self.backbone.conv1(x)
            x = self.backbone.bn1(x)
            x = self.backbone.relu(x)
            x = self.backbone.maxpool(x)
            x = self.backbone.layer1(x)
            x = self.backbone.layer2(x)
            x = self.backbone.layer3(x)
            x = self.backbone.layer4(x)
            return x
        raise ValueError("Unsupported backbone architecture")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        feats = self.cbam(feats)
        if feats.requires_grad:
            feats.retain_grad()
        self._cached_features = feats
        pooled = self.pool(feats).flatten(1)
        return self.classifier(pooled)

    def get_cam_features(self) -> Optional[torch.Tensor]:
        return self._cached_features


def build_model(
    model_name: ModelName,
    num_classes: int = 5,
    use_cbam: bool = True,
    dropout: float = 0.3,
    pretrained: bool = True,
) -> DRClassifier:
    if model_name == "efficientnet_b0":
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = efficientnet_b0(weights=weights)
        fd = backbone.classifier[1].in_features
        backbone.classifier = nn.Identity()
    elif model_name == "resnet50":
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        fd = backbone.fc.in_features
        backbone.fc = nn.Identity()
    elif model_name == "densenet121":
        weights = DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = densenet121(weights=weights)
        fd = backbone.classifier.in_features
        backbone.classifier = nn.Identity()
    else:
        raise ValueError(f"Unknown model: {model_name}")

    return DRClassifier(backbone, fd, num_classes=num_classes, use_cbam=use_cbam, dropout=dropout)


def freeze_backbone(model: DRClassifier) -> None:
    for p in model.backbone.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    if model.use_cbam:
        for p in model.cbam.parameters():
            p.requires_grad = True


def unfreeze_backbone_top(model: DRClassifier, ratio: float = 0.3) -> None:
    params = list(model.backbone.parameters())
    start = int(len(params) * (1.0 - ratio))
    for i, p in enumerate(params):
        p.requires_grad = i >= start


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(logits, targets, reduction="none", weight=self.alpha)
        pt = torch.exp(-ce)
        return (((1 - pt) ** self.gamma) * ce).mean()


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def run_epoch(model, loader, criterion, optimizer, device, train: bool = True):
    model.train(train)
    losses, y_true, y_pred = [], [], []

    for x, y, _ in tqdm(loader, leave=False, desc="train" if train else "val"):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train):
            logits = model(x)
            loss = criterion(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        losses.append(loss.item())
        y_true.extend(y.detach().cpu().tolist())
        y_pred.extend(torch.argmax(logits, dim=1).detach().cpu().tolist())

    m = compute_metrics(y_true, y_pred)
    m["loss"] = float(np.mean(losses))
    return m


def train_and_evaluate(cfg: TrainConfig, device: torch.device):
    """
    Full training pipeline for a single model configuration.
    Returns: dict with checkpoint path, test metrics, output directory.
    """
    tag = f"{cfg.model_name}_{'cbam' if cfg.use_cbam else 'base'}"
    out_dir = Path(cfg.output_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Training: {tag}")
    print(f"{'='*60}")

    # Data
    train_loader, val_loader, test_loader, class_weights = build_dataloaders(cfg)

    # Model
    model = build_model(cfg.model_name, NUM_CLASSES, use_cbam=cfg.use_cbam, dropout=cfg.dropout).to(device)

    # Loss
    cw = class_weights.to(device) if cfg.use_class_weights else None
    if cfg.loss == "focal":
        criterion = FocalLoss(alpha=cw, gamma=2.0)
    else:
        criterion = nn.CrossEntropyLoss(weight=cw)

    best_val_f1 = -1.0
    best_path = out_dir / "best.pt"
    history = {"frozen": [], "unfrozen": []}
    early_stop_patience = cfg.early_stop_patience

    # Phase 1: Frozen backbone
    freeze_backbone(model)
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.lr_head, weight_decay=cfg.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    for ep in range(1, cfg.epochs_frozen + 1):
        tr = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        va = run_epoch(model, val_loader, criterion, None, device, train=False)
        history["frozen"].append({"epoch": ep, "train": tr, "val": va})
        scheduler.step(va["loss"])
        print(f"  [{tag}|frozen] {ep}/{cfg.epochs_frozen}  val_acc={va['accuracy']:.4f}  val_f1w={va['f1_weighted']:.4f}")
        if va["f1_weighted"] > best_val_f1:
            best_val_f1 = va["f1_weighted"]
            torch.save({"model_state": model.state_dict(), "model_name": cfg.model_name, "use_cbam": cfg.use_cbam}, best_path)

    # Phase 2: Unfreeze top layers
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    unfreeze_backbone_top(model, ratio=cfg.unfreeze_ratio)
    optimizer = AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.lr_ft, weight_decay=cfg.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    no_improve = 0
    for ep in range(1, cfg.epochs_unfrozen + 1):
        tr = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        va = run_epoch(model, val_loader, criterion, None, device, train=False)
        history["unfrozen"].append({"epoch": ep, "train": tr, "val": va})
        scheduler.step(va["loss"])
        print(f"  [{tag}|unfrozen] {ep}/{cfg.epochs_unfrozen}  val_acc={va['accuracy']:.4f}  val_f1w={va['f1_weighted']:.4f}")
        if va["f1_weighted"] > best_val_f1:
            best_val_f1 = va["f1_weighted"]
            torch.save({"model_state": model.state_dict(), "model_name": cfg.model_name, "use_cbam": cfg.use_cbam}, best_path)
            no_improve = 0
        else:
            no_improve += 1
            if early_stop_patience > 0 and no_improve >= early_stop_patience:
                print(f"  [{tag}] Early stopping at epoch {ep} (no improvement for {early_stop_patience} epochs)")
                break

    # Test evaluation
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    logits, y_true, paths = predict_logits(model, test_loader, device)
    y_pred = logits.argmax(axis=1)
    metrics = compute_metrics(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=CLASS_NAMES, output_dict=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    # Save results
    save_confusion_matrix(cm, CLASS_NAMES, out_dir / "confusion_matrix.png", f"{tag} - Test Confusion")
    save_json(history, out_dir / "history.json")
    save_json({"metrics": metrics, "report": report}, out_dir / "test_metrics.json")
    save_json({
        "model_name": cfg.model_name, "use_cbam": cfg.use_cbam,
        "epochs_frozen": cfg.epochs_frozen, "epochs_unfrozen": cfg.epochs_unfrozen,
        "lr_head": cfg.lr_head, "lr_ft": cfg.lr_ft, "loss": cfg.loss,
        "image_size": cfg.image_size, "batch_size": cfg.batch_size,
        "seed": cfg.seed, "data_root": cfg.data_root,
    }, out_dir / "run_config.json")

    pd.DataFrame({
        "image_path": paths,
        "true_label": [CLASS_NAMES[i] for i in y_true],
        "pred_label": [CLASS_NAMES[i] for i in y_pred],
        "correct": (y_true == y_pred).astype(int).tolist(),
    }).to_csv(out_dir / "test_predictions.csv", index=False)

    print(f"  [{tag}] Test: {metrics}")

    # Grad-CAM
    generate_gradcam(model, test_loader, device, out_dir / "gradcam", cfg.gradcam_images)

    return {
        "tag": tag,
        "model_name": cfg.model_name,
        "use_cbam": cfg.use_cbam,
        "checkpoint": str(best_path),
        "metrics": metrics,
        "output_dir": str(out_dir),
    }


# ---------------------------------------------------------------------------
# Grad-CAM
# ---------------------------------------------------------------------------

def denormalize(img: torch.Tensor) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=img.device).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=img.device).view(3, 1, 1)
    out = (img * std + mean).clamp(0, 1).detach().cpu().permute(1, 2, 0).numpy()
    return out


def make_cam(model, img: torch.Tensor, target_class: int) -> np.ndarray:
    model.zero_grad(set_to_none=True)
    img_input = img.unsqueeze(0).requires_grad_(True)
    logits = model(img_input)
    logits[0, target_class].backward()

    feats = model.get_cam_features()
    grads = feats.grad
    if grads is None:
        raise RuntimeError("No gradients on features. Ensure model is not in no_grad context.")

    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * feats).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=img.shape[1:], mode="bilinear", align_corners=False)
    cam = cam.squeeze().detach().cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam


def overlay_cam(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    heat = plt.get_cmap("jet")(cam)[..., :3]
    return np.clip((1 - alpha) * rgb + alpha * heat, 0, 1)


def generate_gradcam(model, loader, device, out_dir: Path, num_images: int = 20):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.eval()

    saved, meta = 0, []
    for x, y, paths in tqdm(loader, leave=False, desc="gradcam"):
        x, y = x.to(device), y.to(device)
        logits = model(x)
        preds = torch.argmax(logits, dim=1)

        for i in range(x.shape[0]):
            if saved >= num_images:
                break
            img = x[i]
            pred = int(preds[i].item())
            true = int(y[i].item())

            cam = make_cam(model, img, target_class=pred)
            rgb = denormalize(img)
            ov = overlay_cam(rgb, cam)

            save_path = out_dir / f"cam_{saved:04d}.png"
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 4))
            ax1.imshow(rgb); ax1.set_title(f"Original\nTrue={CLASS_NAMES[true]}"); ax1.axis("off")
            ax2.imshow(ov); ax2.set_title(f"Grad-CAM\nPred={CLASS_NAMES[pred]}"); ax2.axis("off")
            fig.tight_layout(); fig.savefig(save_path, dpi=180); plt.close(fig)

            meta.append({"image_path": paths[i], "cam_path": str(save_path),
                          "true_class": CLASS_NAMES[true], "pred_class": CLASS_NAMES[pred]})
            saved += 1
        if saved >= num_images:
            break

    save_json({"count": saved, "items": meta}, out_dir / "gradcam_manifest.json")
    print(f"  Saved {saved} Grad-CAM images to {out_dir}")
