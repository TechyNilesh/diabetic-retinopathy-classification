#!/usr/bin/env bash
set -e

echo "=============================="
echo "Step 1: Download Dataset"
echo "=============================="
uv run src/download_dataset.py

echo ""
echo "=============================="
echo "Step 2: Train Base Models"
echo "=============================="
uv run src/train_efficientnet_b0_base.py
uv run src/train_resnet50_base.py
uv run src/train_densenet121_base.py

echo ""
echo "=============================="
echo "Step 3: Train CBAM Models"
echo "=============================="
uv run src/train_efficientnet_b0_cbam.py
uv run src/train_resnet50_cbam.py
uv run src/train_densenet121_cbam.py

echo ""
echo "=============================="
echo "Step 4: Ensemble & Comparison"
echo "=============================="
uv run src/ensemble_comparison.py

echo ""
echo "=============================="
echo "All done! Results in src/outputs/"
echo "=============================="
