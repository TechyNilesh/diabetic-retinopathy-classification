"""
Generate publication-quality plots for the paper from training results.
Reads history.json and test_metrics.json from src/outputs/ and saves
figures to paper/images/.

Usage: uv run src/generate_paper_plots.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "serif",
})

SRC = Path(__file__).resolve().parent
OUTPUT_DIR = SRC / "outputs"
PAPER_IMG = SRC.parent / "paper" / "images"
PAPER_IMG.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("efficientnet_b0_base", "EfficientNet-B0"),
    ("efficientnet_b0_cbam", "EfficientNet-B0 + CBAM"),
    ("resnet50_base", "ResNet50"),
    ("resnet50_cbam", "ResNet50 + CBAM"),
    ("densenet121_base", "DenseNet121"),
    ("densenet121_cbam", "DenseNet121 + CBAM"),
]

BASE_COLORS = {"efficientnet_b0": "#2196F3", "resnet50": "#4CAF50", "densenet121": "#FF9800"}
CBAM_COLORS = {"efficientnet_b0": "#1565C0", "resnet50": "#2E7D32", "densenet121": "#E65100"}

CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]


def load_history(tag):
    path = OUTPUT_DIR / tag / "history.json"
    with open(path) as f:
        return json.load(f)


def load_test_metrics(tag):
    path = OUTPUT_DIR / tag / "test_metrics.json"
    with open(path) as f:
        return json.load(f)


def get_epochs_and_values(hist, phase, split, metric):
    """Extract continuous epoch numbers and metric values across frozen+unfrozen."""
    values = []
    epochs = []
    offset = 0
    if phase in ("all", "frozen"):
        for entry in hist["frozen"]:
            offset += 1
            epochs.append(offset)
            values.append(entry[split][metric])
    if phase in ("all", "unfrozen"):
        for entry in hist["unfrozen"]:
            offset += 1
            epochs.append(offset)
            values.append(entry[split][metric])
    return epochs, values


# ---- Plot 1: Training & Validation Loss Curves (all 6 models) ----
def plot_loss_curves():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    backbones = ["efficientnet_b0", "resnet50", "densenet121"]
    titles = ["EfficientNet-B0", "ResNet50", "DenseNet121"]

    for ax, bb, title in zip(axes, backbones, titles):
        for suffix, label_suffix, ls in [("_base", "Base", "--"), ("_cbam", "CBAM", "-")]:
            tag = bb + suffix
            hist = load_history(tag)
            ep_t, loss_t = get_epochs_and_values(hist, "all", "train", "loss")
            ep_v, loss_v = get_epochs_and_values(hist, "all", "val", "loss")
            color = CBAM_COLORS[bb] if "cbam" in suffix else BASE_COLORS[bb]
            ax.plot(ep_t, loss_t, ls=ls, color=color, alpha=0.5, label=f"{label_suffix} Train")
            ax.plot(ep_v, loss_v, ls=ls, color=color, linewidth=2, label=f"{label_suffix} Val")

        ax.axvline(x=5.5, color="gray", ls=":", alpha=0.5, label="Unfreeze")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Loss")
    fig.suptitle("Training & Validation Loss", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(PAPER_IMG / "loss_curves.png")
    plt.close(fig)
    print(f"  Saved: loss_curves.png")


# ---- Plot 2: Validation Accuracy Curves (all 6 models) ----
def plot_accuracy_curves():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    backbones = ["efficientnet_b0", "resnet50", "densenet121"]
    titles = ["EfficientNet-B0", "ResNet50", "DenseNet121"]

    for ax, bb, title in zip(axes, backbones, titles):
        for suffix, label_suffix, ls in [("_base", "Base", "--"), ("_cbam", "CBAM", "-")]:
            tag = bb + suffix
            hist = load_history(tag)
            ep_t, acc_t = get_epochs_and_values(hist, "all", "train", "accuracy")
            ep_v, acc_v = get_epochs_and_values(hist, "all", "val", "accuracy")
            color = CBAM_COLORS[bb] if "cbam" in suffix else BASE_COLORS[bb]
            ax.plot(ep_t, acc_t, ls=ls, color=color, alpha=0.5, label=f"{label_suffix} Train")
            ax.plot(ep_v, acc_v, ls=ls, color=color, linewidth=2, label=f"{label_suffix} Val")

        ax.axvline(x=5.5, color="gray", ls=":", alpha=0.5, label="Unfreeze")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Accuracy")
    fig.suptitle("Training & Validation Accuracy", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(PAPER_IMG / "accuracy_curves.png")
    plt.close(fig)
    print(f"  Saved: accuracy_curves.png")


# ---- Plot 3: Validation F1 Curves (all 6 models) ----
def plot_f1_curves():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    backbones = ["efficientnet_b0", "resnet50", "densenet121"]
    titles = ["EfficientNet-B0", "ResNet50", "DenseNet121"]

    for ax, bb, title in zip(axes, backbones, titles):
        for suffix, label_suffix, ls in [("_base", "Base", "--"), ("_cbam", "CBAM", "-")]:
            tag = bb + suffix
            hist = load_history(tag)
            ep, f1 = get_epochs_and_values(hist, "all", "val", "f1_weighted")
            color = CBAM_COLORS[bb] if "cbam" in suffix else BASE_COLORS[bb]
            ax.plot(ep, f1, ls=ls, color=color, linewidth=2, label=label_suffix)

        ax.axvline(x=5.5, color="gray", ls=":", alpha=0.5, label="Unfreeze")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
        ax.legend(fontsize=8)

    axes[0].set_ylabel("F1 Weighted")
    fig.suptitle("Validation F1 Score (Weighted)", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(PAPER_IMG / "f1_curves.png")
    plt.close(fig)
    print(f"  Saved: f1_curves.png")


# ---- Plot 4: Base vs CBAM Test Accuracy Bar Chart ----
def plot_base_vs_cbam_bars():
    backbones = ["EfficientNet-B0", "ResNet50", "DenseNet121"]
    tags_base = ["efficientnet_b0_base", "resnet50_base", "densenet121_base"]
    tags_cbam = ["efficientnet_b0_cbam", "resnet50_cbam", "densenet121_cbam"]

    acc_base = [load_test_metrics(t)["metrics"]["accuracy"] for t in tags_base]
    acc_cbam = [load_test_metrics(t)["metrics"]["accuracy"] for t in tags_cbam]
    f1_base = [load_test_metrics(t)["metrics"]["f1_weighted"] for t in tags_base]
    f1_cbam = [load_test_metrics(t)["metrics"]["f1_weighted"] for t in tags_cbam]

    x = np.arange(len(backbones))
    width = 0.18

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - 1.5 * width, acc_base, width, label="Base Accuracy", color="#90CAF9", edgecolor="black", linewidth=0.5)
    bars2 = ax.bar(x - 0.5 * width, acc_cbam, width, label="CBAM Accuracy", color="#1565C0", edgecolor="black", linewidth=0.5)
    bars3 = ax.bar(x + 0.5 * width, f1_base, width, label="Base F1-W", color="#A5D6A7", edgecolor="black", linewidth=0.5)
    bars4 = ax.bar(x + 1.5 * width, f1_cbam, width, label="CBAM F1-W", color="#2E7D32", edgecolor="black", linewidth=0.5)

    for bars in [bars1, bars2, bars3, bars4]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.1%}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(backbones)
    ax.set_ylabel("Score")
    ax.set_ylim(0.6, 1.0)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_title("Base vs CBAM: Test Accuracy & F1 Weighted")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(PAPER_IMG / "base_vs_cbam_bars.png")
    plt.close(fig)
    print(f"  Saved: base_vs_cbam_bars.png")


# ---- Plot 5: Per-Class F1 Heatmap (all models + ensemble) ----
def plot_per_class_f1_heatmap():
    ensemble_path = OUTPUT_DIR / "ensemble" / "ensemble_results.json"
    with open(ensemble_path) as f:
        ens_data = json.load(f)

    tags_and_labels = [
        ("efficientnet_b0_base", "EffNet-B0"),
        ("efficientnet_b0_cbam", "EffNet-B0+CBAM"),
        ("resnet50_base", "ResNet50"),
        ("resnet50_cbam", "ResNet50+CBAM"),
        ("densenet121_base", "DenseNet121"),
        ("densenet121_cbam", "DenseNet121+CBAM"),
    ]

    rows = []
    for tag, label in tags_and_labels:
        report = load_test_metrics(tag)["report"]
        row = [report[c]["f1-score"] for c in ["No_DR", "Mild", "Moderate", "Severe", "Proliferative_DR"]]
        rows.append(row)

    # Add stacking ensemble
    stacking_report = ens_data["stacking"]["test_report"]
    row_ens = [stacking_report[c]["f1-score"] for c in ["No_DR", "Mild", "Moderate", "Severe", "Proliferative_DR"]]
    rows.append(row_ens)

    labels = [l for _, l in tags_and_labels] + ["Ensemble (Stacking)"]

    data = np.array(rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    im = ax.imshow(data, cmap="YlOrRd", aspect="auto", vmin=0.5, vmax=1.0)

    ax.set_xticks(range(len(CLASS_NAMES)))
    ax.set_xticklabels(CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)

    for i in range(len(labels)):
        for j in range(len(CLASS_NAMES)):
            val = data[i, j]
            color = "white" if val > 0.85 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=9, color=color)

    fig.colorbar(im, ax=ax, label="F1 Score", shrink=0.8)
    ax.set_title("Per-Class F1 Score Across Models")
    fig.tight_layout()
    fig.savefig(PAPER_IMG / "per_class_f1_heatmap.png")
    plt.close(fig)
    print(f"  Saved: per_class_f1_heatmap.png")


# ---- Plot 6: Ensemble Comparison Bar Chart ----
def plot_ensemble_comparison():
    ensemble_path = OUTPUT_DIR / "ensemble" / "ensemble_results.json"
    with open(ensemble_path) as f:
        ens_data = json.load(f)

    # Best individual model
    best_tag = "resnet50_cbam"
    best_metrics = load_test_metrics(best_tag)["metrics"]

    methods = ["ResNet50+CBAM\n(Best Single)", "Weighted\nVoting", "Majority\nVoting", "Stacking"]
    acc = [
        best_metrics["accuracy"],
        ens_data["weighted_voting"]["test_metrics"]["accuracy"],
        ens_data["majority_voting"]["test_metrics"]["accuracy"],
        ens_data["stacking"]["test_metrics"]["accuracy"],
    ]
    f1w = [
        best_metrics["f1_weighted"],
        ens_data["weighted_voting"]["test_metrics"]["f1_weighted"],
        ens_data["majority_voting"]["test_metrics"]["f1_weighted"],
        ens_data["stacking"]["test_metrics"]["f1_weighted"],
    ]
    f1m = [
        best_metrics["f1_macro"],
        ens_data["weighted_voting"]["test_metrics"]["f1_macro"],
        ens_data["majority_voting"]["test_metrics"]["f1_macro"],
        ens_data["stacking"]["test_metrics"]["f1_macro"],
    ]

    x = np.arange(len(methods))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))
    bars1 = ax.bar(x - width, acc, width, label="Accuracy", color="#42A5F5", edgecolor="black", linewidth=0.5)
    bars2 = ax.bar(x, f1w, width, label="F1 Weighted", color="#66BB6A", edgecolor="black", linewidth=0.5)
    bars3 = ax.bar(x + width, f1m, width, label="F1 Macro", color="#FFA726", edgecolor="black", linewidth=0.5)

    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.003, f"{h:.1%}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylabel("Score")
    ax.set_ylim(0.75, 0.95)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.set_title("Ensemble Methods vs Best Single Model")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PAPER_IMG / "ensemble_comparison.png")
    plt.close(fig)
    print(f"  Saved: ensemble_comparison.png")


# ---- Plot 7: CBAM Improvement Delta Chart ----
def plot_cbam_delta():
    backbones = ["EfficientNet-B0", "ResNet50", "DenseNet121"]
    tags_base = ["efficientnet_b0_base", "resnet50_base", "densenet121_base"]
    tags_cbam = ["efficientnet_b0_cbam", "resnet50_cbam", "densenet121_cbam"]

    delta_acc = []
    delta_f1w = []
    delta_f1m = []
    for tb, tc in zip(tags_base, tags_cbam):
        mb = load_test_metrics(tb)["metrics"]
        mc = load_test_metrics(tc)["metrics"]
        delta_acc.append(mc["accuracy"] - mb["accuracy"])
        delta_f1w.append(mc["f1_weighted"] - mb["f1_weighted"])
        delta_f1m.append(mc["f1_macro"] - mb["f1_macro"])

    x = np.arange(len(backbones))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - width, [d * 100 for d in delta_acc], width, label="Accuracy", color="#42A5F5", edgecolor="black", linewidth=0.5)
    ax.bar(x, [d * 100 for d in delta_f1w], width, label="F1 Weighted", color="#66BB6A", edgecolor="black", linewidth=0.5)
    ax.bar(x + width, [d * 100 for d in delta_f1m], width, label="F1 Macro", color="#FFA726", edgecolor="black", linewidth=0.5)

    ax.axhline(y=0, color="black", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(backbones)
    ax.set_ylabel("Change (percentage points)")
    ax.set_title("CBAM Improvement Over Base Models")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PAPER_IMG / "cbam_delta.png")
    plt.close(fig)
    print(f"  Saved: cbam_delta.png")


# ---- Plot 8: Learning Rate Schedule Visualization ----
def plot_lr_schedule():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
    backbones = ["efficientnet_b0", "resnet50", "densenet121"]
    titles = ["EfficientNet-B0", "ResNet50", "DenseNet121"]

    for ax, bb, title in zip(axes, backbones, titles):
        for suffix, label_suffix, ls in [("_base", "Base", "--"), ("_cbam", "CBAM", "-")]:
            tag = bb + suffix
            hist = load_history(tag)

            # Reconstruct approximate LR from loss changes
            # Show val loss to illustrate scheduler effect
            ep_v, loss_v = get_epochs_and_values(hist, "all", "val", "loss")
            color = CBAM_COLORS[bb] if "cbam" in suffix else BASE_COLORS[bb]
            ax.plot(ep_v, loss_v, ls=ls, color=color, linewidth=2, label=label_suffix)

        ax.axvline(x=5.5, color="gray", ls=":", alpha=0.5)
        ax.annotate("Frozen", xy=(3, ax.get_ylim()[0]), fontsize=8, ha="center", color="gray")
        ax.annotate("Unfrozen", xy=(10, ax.get_ylim()[0]), fontsize=8, ha="center", color="gray")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend(fontsize=8)

    axes[0].set_ylabel("Validation Loss")
    fig.suptitle("Validation Loss: Frozen vs Unfrozen Phases", fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(PAPER_IMG / "val_loss_phases.png")
    plt.close(fig)
    print(f"  Saved: val_loss_phases.png")


# ---- Plot 9: Final Summary Table as Image ----
def plot_summary_table():
    ensemble_path = OUTPUT_DIR / "ensemble" / "ensemble_results.json"
    with open(ensemble_path) as f:
        ens_data = json.load(f)

    rows = []
    for tag, label in MODELS:
        m = load_test_metrics(tag)["metrics"]
        rows.append([label, f"{m['accuracy']:.1%}", f"{m['f1_weighted']:.1%}", f"{m['f1_macro']:.1%}"])

    # Ensemble rows
    for method, key in [("Weighted Voting", "weighted_voting"), ("Majority Voting", "majority_voting"), ("Stacking", "stacking")]:
        m = ens_data[key]["test_metrics"]
        rows.append([f"Ensemble ({method})", f"{m['accuracy']:.1%}", f"{m['f1_weighted']:.1%}", f"{m['f1_macro']:.1%}"])

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off")

    col_labels = ["Model", "Accuracy", "F1 Weighted", "F1 Macro"]
    table = ax.table(cellText=rows, colLabels=col_labels, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.6)

    # Style header
    for j in range(len(col_labels)):
        table[0, j].set_facecolor("#333333")
        table[0, j].set_text_props(color="white", fontweight="bold")

    # Highlight best ensemble row
    best_row = len(rows)  # last row (stacking)
    for j in range(len(col_labels)):
        table[best_row, j].set_facecolor("#E8F5E9")

    fig.tight_layout()
    fig.savefig(PAPER_IMG / "summary_table.png")
    plt.close(fig)
    print(f"  Saved: summary_table.png")


if __name__ == "__main__":
    print("Generating paper plots...\n")
    plot_loss_curves()
    plot_accuracy_curves()
    plot_f1_curves()
    plot_base_vs_cbam_bars()
    plot_per_class_f1_heatmap()
    plot_ensemble_comparison()
    plot_cbam_delta()
    plot_lr_schedule()
    plot_summary_table()
    print(f"\nAll plots saved to: {PAPER_IMG}")
