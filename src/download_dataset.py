"""
Download IDRiD dataset from Kaggle.

Prerequisites:
  1. Install kaggle CLI:  pip install kaggle
  2. Credentials: auto-detected from src/kaggle.json, ~/.kaggle/kaggle.json,
     or KAGGLE_USERNAME + KAGGLE_KEY environment variables.

Usage:
  python download_dataset.py
"""

import os
import subprocess
import sys
from pathlib import Path

# Dataset info
KAGGLE_DATASET = "mohamedabdalkader/indian-diabetic-retinopathy-image-dataset-idrid"
DOWNLOAD_DIR = Path(__file__).resolve().parent  # saves directly into src/


def check_kaggle_cli():
    """Verify kaggle CLI is installed."""
    try:
        subprocess.run(["kaggle", "--version"], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def setup_kaggle_auth():
    """Find and configure Kaggle credentials. Returns True if ready."""
    # Already set via env vars
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True

    # Already in ~/.kaggle/
    home_kaggle = Path.home() / ".kaggle" / "kaggle.json"
    if home_kaggle.exists():
        return True

    # Use kaggle.json from src/ (same dir as this script)
    local_kaggle = DOWNLOAD_DIR / "kaggle.json"
    if local_kaggle.exists():
        home_kaggle.parent.mkdir(parents=True, exist_ok=True)
        import shutil
        shutil.copy2(local_kaggle, home_kaggle)
        os.chmod(home_kaggle, 0o600)
        print(f"Copied {local_kaggle} -> {home_kaggle}")
        return True

    return False


def download():
    # Check prerequisites
    if not check_kaggle_cli():
        print("ERROR: kaggle CLI not found. Install it with: pip install kaggle")
        sys.exit(1)

    if not setup_kaggle_auth():
        print("ERROR: Kaggle credentials not found.")
        print("Place kaggle.json in src/ or ~/.kaggle/ or set env vars.")
        sys.exit(1)

    # Check if already downloaded
    idrid_dir = DOWNLOAD_DIR / "IDRiD"
    train_csv = idrid_dir / "Train" / "annotations.csv"
    if train_csv.exists():
        print(f"Dataset already exists at {idrid_dir}")
        print("Delete it first if you want to re-download.")
        return

    print(f"Downloading {KAGGLE_DATASET}...")
    print(f"Save location: {DOWNLOAD_DIR}")

    subprocess.run(
        [
            "kaggle", "datasets", "download",
            "-d", KAGGLE_DATASET,
            "-p", str(DOWNLOAD_DIR),
            "--unzip",
        ],
        check=True,
    )

    # Verify download - find the IDRiD root (annotations.csv location)
    candidates = list(DOWNLOAD_DIR.rglob("Train/annotations.csv"))
    if not candidates:
        print("ERROR: Download succeeded but cannot find Train/annotations.csv")
        print("Check the contents of:", DOWNLOAD_DIR)
        sys.exit(1)

    data_root = candidates[0].parents[1]
    print(f"\nDataset ready at: {data_root}")
    print(f"  Train CSV: {data_root / 'Train' / 'annotations.csv'}")
    print(f"  Test CSV:  {data_root / 'Test' / 'annotations.csv'}")

    # Count images
    train_images = list((data_root / "Train" / "images").glob("*"))
    test_images = list((data_root / "Test" / "images").glob("*"))
    print(f"  Train images: {len(train_images)}")
    print(f"  Test images:  {len(test_images)}")


if __name__ == "__main__":
    download()
