"""
Ensemble & Comparison script.
Loads all 6 trained models (3 base + 3 CBAM), builds weighted ensemble,
and generates a full comparison table + chart.

Run this AFTER training all 6 individual models.
"""

import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import (
    TrainConfig,
    build_dataloaders,
    compute_metrics,
    get_device,
    plot_comparison,
    predict_logits,
    save_confusion_matrix,
    save_json,
    set_seed,
    CLASS_NAMES,
    NUM_CLASSES,
)
from core import build_model
from sklearn.metrics import classification_report, confusion_matrix
from tqdm.auto import tqdm

# ---- Configuration ----
_DIR = Path(__file__).resolve().parent
DATA_ROOT = str(_DIR / "IDRiD")
OUTPUT_DIR = str(_DIR / "outputs")
SEED = 42
SEARCH_ITERS = 10000

# All models for individual comparison
MODEL_TAGS = [
    "efficientnet_b0_base",
    "efficientnet_b0_cbam",
    "resnet50_base",
    "resnet50_cbam",
    "densenet121_base",
    "densenet121_cbam",
]

# Only CBAM models participate in ensemble
ENSEMBLE_TAGS = [
    "efficientnet_b0_cbam",
    "resnet50_cbam",
    "densenet121_cbam",
]


def load_trained_model(tag: str, output_dir: str, device):
    """Load a trained model from its checkpoint and run_config."""
    model_dir = Path(output_dir) / tag
    config_path = model_dir / "run_config.json"
    ckpt_path = model_dir / "best.pt"

    if not config_path.exists():
        raise FileNotFoundError(f"Missing run_config.json in {model_dir}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing best.pt in {model_dir}")

    with open(config_path) as f:
        run_cfg = json.load(f)

    model = build_model(
        model_name=run_cfg["model_name"],
        num_classes=NUM_CLASSES,
        use_cbam=run_cfg["use_cbam"],
        pretrained=False,
    ).to(device)

    import torch
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, run_cfg


def main():
    set_seed(SEED)
    device = get_device()
    print(f"Device: {device}")

    # Build data loaders (same split as training)
    cfg = TrainConfig(
        data_root=DATA_ROOT,
        output_dir=OUTPUT_DIR,
        merge_train_test=True,
        seed=SEED,
    )
    train_loader, val_loader, test_loader, _ = build_dataloaders(cfg)

    # Load all 6 models
    print("\nLoading trained models...")
    models = []
    model_configs = []
    for tag in MODEL_TAGS:
        try:
            model, run_cfg = load_trained_model(tag, OUTPUT_DIR, device)
            models.append(model)
            model_configs.append(run_cfg)
            print(f"  Loaded: {tag}")
        except FileNotFoundError as e:
            print(f"  SKIPPED: {tag} ({e})")

    if len(models) == 0:
        print("No models found. Train individual models first.")
        return

    # ---- Individual model results ----
    print("\nEvaluating individual models on test set...")
    all_results = []
    test_logits_per_model = []

    for i, (model, tag) in enumerate(zip(models, MODEL_TAGS[:len(models)])):
        logits, y_true, paths = predict_logits(model, test_loader, device)
        test_logits_per_model.append(logits)
        y_pred = logits.argmax(axis=1)
        metrics = compute_metrics(y_true, y_pred)
        all_results.append({"tag": tag, "metrics": metrics})
        print(f"  {tag}: acc={metrics['accuracy']:.4f}  f1w={metrics['f1_weighted']:.4f}  f1m={metrics['f1_macro']:.4f}")

    # ---- Ensemble (CBAM models only) ----
    from sklearn.metrics import f1_score
    from sklearn.linear_model import LogisticRegression
    from scipy.special import softmax

    ens_indices = [i for i, tag in enumerate(MODEL_TAGS[:len(models)]) if tag in ENSEMBLE_TAGS]
    ens_tags = [MODEL_TAGS[i] for i in ens_indices]
    ens_test_logits = [test_logits_per_model[i] for i in ens_indices]

    if len(ens_indices) >= 2:
        print(f"\nEnsemble using CBAM models only: {ens_tags}")

        # Get val logits for CBAM models
        ens_val_logits = []
        for i in ens_indices:
            lg, val_labels, _ = predict_logits(models[i], val_loader, device)
            ens_val_logits.append(lg)

        ens_dir = Path(OUTPUT_DIR) / "ensemble"
        ens_dir.mkdir(parents=True, exist_ok=True)

        # --- Method 1: Weighted Soft-Voting (Dirichlet search) ---
        print("\n[Ensemble 1] Weighted Soft-Voting (Dirichlet search)...")
        rng = np.random.default_rng(SEED)
        best_w = np.ones(len(ens_indices)) / len(ens_indices)
        best_f1 = -1.0

        for _ in tqdm(range(SEARCH_ITERS), desc="weight search"):
            w = rng.dirichlet(np.ones(len(ens_indices)))
            ens = sum(w[i] * ens_val_logits[i] for i in range(len(ens_indices)))
            pred = ens.argmax(axis=1)
            f1w = f1_score(val_labels, pred, average="weighted")
            if f1w > best_f1:
                best_f1 = float(f1w)
                best_w = w

        ens_test_weighted = sum(best_w[i] * ens_test_logits[i] for i in range(len(ens_indices)))
        y_pred_weighted = ens_test_weighted.argmax(axis=1)
        metrics_weighted = compute_metrics(y_true, y_pred_weighted)

        print(f"  Weights: {dict(zip(ens_tags, [f'{w:.3f}' for w in best_w]))}")
        print(f"  Test: acc={metrics_weighted['accuracy']:.4f}  f1w={metrics_weighted['f1_weighted']:.4f}  f1m={metrics_weighted['f1_macro']:.4f}")

        all_results.append({"tag": "ensemble_weighted", "metrics": metrics_weighted})

        cm_w = confusion_matrix(y_true, y_pred_weighted, labels=list(range(NUM_CLASSES)))
        save_confusion_matrix(cm_w, CLASS_NAMES, ens_dir / "confusion_matrix_weighted.png", "Weighted Voting - Test Confusion")

        # --- Method 2: Majority Voting (hard voting) ---
        print("\n[Ensemble 2] Majority Voting (hard voting)...")
        preds_per_model = np.array([lg.argmax(axis=1) for lg in ens_test_logits])  # (n_models, n_samples)
        from scipy.stats import mode
        y_pred_majority = mode(preds_per_model, axis=0, keepdims=False).mode
        metrics_majority = compute_metrics(y_true, y_pred_majority)

        print(f"  Test: acc={metrics_majority['accuracy']:.4f}  f1w={metrics_majority['f1_weighted']:.4f}  f1m={metrics_majority['f1_macro']:.4f}")

        all_results.append({"tag": "ensemble_majority", "metrics": metrics_majority})

        cm_m = confusion_matrix(y_true, y_pred_majority, labels=list(range(NUM_CLASSES)))
        save_confusion_matrix(cm_m, CLASS_NAMES, ens_dir / "confusion_matrix_majority.png", "Majority Voting - Test Confusion")

        # --- Method 3: Stacking (Logistic Regression meta-learner) ---
        print("\n[Ensemble 3] Stacking (Logistic Regression meta-learner)...")
        val_stack = np.concatenate([softmax(lg, axis=1) for lg in ens_val_logits], axis=1)
        test_stack = np.concatenate([softmax(lg, axis=1) for lg in ens_test_logits], axis=1)

        meta = LogisticRegression(max_iter=1000, C=1.0, random_state=SEED)
        meta.fit(val_stack, val_labels)
        y_pred_stack = meta.predict(test_stack)
        metrics_stack = compute_metrics(y_true, y_pred_stack)

        print(f"  Test: acc={metrics_stack['accuracy']:.4f}  f1w={metrics_stack['f1_weighted']:.4f}  f1m={metrics_stack['f1_macro']:.4f}")

        all_results.append({"tag": "ensemble_stacking", "metrics": metrics_stack})

        cm_s = confusion_matrix(y_true, y_pred_stack, labels=list(range(NUM_CLASSES)))
        save_confusion_matrix(cm_s, CLASS_NAMES, ens_dir / "confusion_matrix_stacking.png", "Stacking - Test Confusion")

        # Save all ensemble results
        ens_report_w = classification_report(y_true, y_pred_weighted, target_names=CLASS_NAMES, output_dict=True)
        ens_report_m = classification_report(y_true, y_pred_majority, target_names=CLASS_NAMES, output_dict=True)
        ens_report_s = classification_report(y_true, y_pred_stack, target_names=CLASS_NAMES, output_dict=True)

        save_json({
            "ensemble_models": ens_tags,
            "weighted_voting": {
                "weights": dict(zip(ens_tags, best_w.tolist())),
                "val_best_f1_weighted": best_f1,
                "test_metrics": metrics_weighted,
                "test_report": ens_report_w,
            },
            "majority_voting": {
                "test_metrics": metrics_majority,
                "test_report": ens_report_m,
            },
            "stacking": {
                "test_metrics": metrics_stack,
                "test_report": ens_report_s,
            },
        }, ens_dir / "ensemble_results.json")

        # Save predictions for best ensemble
        best_ens = max(
            [("weighted", y_pred_weighted, metrics_weighted),
             ("majority", y_pred_majority, metrics_majority),
             ("stacking", y_pred_stack, metrics_stack)],
            key=lambda x: x[2]["f1_weighted"],
        )
        print(f"\nBest ensemble method: {best_ens[0]}")

        pd.DataFrame({
            "image_path": paths,
            "true_label": [CLASS_NAMES[i] for i in y_true],
            "pred_label": [CLASS_NAMES[i] for i in best_ens[1]],
            "correct": (y_true == best_ens[1]).astype(int).tolist(),
        }).to_csv(ens_dir / "test_predictions.csv", index=False)

    # ---- Comparison Table ----
    print("\n" + "=" * 70)
    print("COMPARISON TABLE")
    print("=" * 70)

    rows = []
    for r in all_results:
        rows.append({
            "Model": r["tag"],
            "Accuracy": f"{r['metrics']['accuracy']:.4f}",
            "F1 Weighted": f"{r['metrics']['f1_weighted']:.4f}",
            "F1 Macro": f"{r['metrics']['f1_macro']:.4f}",
        })

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))

    # Save comparison
    comp_dir = Path(OUTPUT_DIR)
    df.to_csv(comp_dir / "comparison_table.csv", index=False)
    save_json(all_results, comp_dir / "comparison_results.json")

    # Plot
    plot_comparison(all_results, comp_dir / "comparison_chart.png")

    print(f"\nAll results saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
