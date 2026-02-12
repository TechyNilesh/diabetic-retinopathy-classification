"""Train EfficientNet-B0 (Base - no CBAM) on IDRiD dataset."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import TrainConfig, get_device, set_seed
from core import train_and_evaluate

_DIR = Path(__file__).resolve().parent

cfg = TrainConfig(
    model_name="efficientnet_b0",
    use_cbam=False,
    data_root=str(_DIR / "IDRiD"),
    output_dir=str(_DIR / "outputs"),
    image_size=224,
    batch_size=16,
    num_workers=0,  # 0 = auto-detect based on CPU count
    epochs_frozen=5,
    epochs_unfrozen=25,
    lr_head=1e-3,
    lr_ft=1e-4,
    loss="ce",
    use_class_weights=True,
    merge_train_test=True,
    seed=42,
    gradcam_images=20,
)

if __name__ == "__main__":
    set_seed(cfg.seed)
    device = get_device()
    print(f"Device: {device}")
    result = train_and_evaluate(cfg, device)
    print(f"\nDone! Results saved to: {result['output_dir']}")
    print(f"Test metrics: {result['metrics']}")
