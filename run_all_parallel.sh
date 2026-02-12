#!/usr/bin/env bash
#
# Run all 6 models in PARALLEL on a multi-core CPU server (e.g. EPYC 128 cores).
# Each model gets ~20 PyTorch threads. All 6 run simultaneously.
#
# Usage: ./run_all_parallel.sh
#
set -e

# ---- Configuration ----
# Total CPUs available (auto-detect, or override manually)
TOTAL_CPUS=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 128)
NUM_MODELS=6
THREADS_PER_MODEL=$((TOTAL_CPUS / NUM_MODELS))

echo "============================================"
echo "Parallel Training - $TOTAL_CPUS CPUs detected"
echo "$THREADS_PER_MODEL threads per model"
echo "============================================"

# Step 1: Download dataset (must finish before training)
echo ""
echo "[Step 1] Downloading dataset..."
uv run src/download_dataset.py

# Step 2: Train all 6 models in parallel
echo ""
echo "[Step 2] Launching 6 models in parallel..."

PIDS=()
LOGS_DIR="src/outputs/logs"
mkdir -p "$LOGS_DIR"

launch() {
    local script=$1
    local name=$2
    local log="$LOGS_DIR/${name}.log"

    echo "  Starting $name -> $log"
    OMP_NUM_THREADS=$THREADS_PER_MODEL \
    MKL_NUM_THREADS=$THREADS_PER_MODEL \
    TORCH_NUM_THREADS=$THREADS_PER_MODEL \
    uv run "$script" > "$log" 2>&1 &
    PIDS+=($!)
}

launch src/train_efficientnet_b0_base.py  efficientnet_b0_base
launch src/train_efficientnet_b0_cbam.py  efficientnet_b0_cbam
launch src/train_resnet50_base.py         resnet50_base
launch src/train_resnet50_cbam.py         resnet50_cbam
launch src/train_densenet121_base.py      densenet121_base
launch src/train_densenet121_cbam.py      densenet121_cbam

echo ""
echo "All 6 models running. Waiting for completion..."
echo "(Logs: $LOGS_DIR/)"
echo ""

# Wait for all and track failures
FAILED=0
for i in "${!PIDS[@]}"; do
    pid=${PIDS[$i]}
    if wait "$pid"; then
        echo "  DONE (PID $pid)"
    else
        echo "  FAILED (PID $pid) - check log"
        FAILED=$((FAILED + 1))
    fi
done

if [ $FAILED -gt 0 ]; then
    echo ""
    echo "WARNING: $FAILED model(s) failed. Check logs in $LOGS_DIR/"
    exit 1
fi

# Step 3: Ensemble & comparison
echo ""
echo "[Step 3] Running ensemble & comparison..."
uv run src/ensemble_comparison.py

echo ""
echo "============================================"
echo "All done! Results in src/outputs/"
echo "============================================"
