#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────
#  GPU Onboarding Tool — Run the test
#
#  Usage:
#    ./run.sh                        test all GPUs, 60s stress
#    ./run.sh --stress 120           longer stress test
#    ./run.sh --no-stress            skip stress (quick ID only)
#    ./run.sh --no-memtest           skip VRAM fill test
#    ./run.sh --no-bench             skip bandwidth/TFLOPS benchmarks
#    ./run.sh --gpu 0                test only GPU 0
#    ./run.sh --report               also save gpu_report_<ts>.json/.txt
#
#  All extra args are forwarded to gpu_onboard.py
# ─────────────────────────────────────────────────────────────
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -d ".venv" ]]; then
    echo "[ERROR] Virtual environment not found. Run ./setup.sh first."
    exit 1
fi

# Activate the venv so torch finds its CUDA libs
source .venv/bin/activate

python gpu_onboard.py "$@"
