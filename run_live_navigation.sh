#!/usr/bin/env bash
# ==============================================================================
# One-Click Live CARLA 0.9.16 A* Autonomous Navigation & ADAS Launcher
# Usage:
#   ./run_live_navigation.sh
#   ./run_live_navigation.sh --preset downtown_double_left
#   ./run_live_navigation.sh --start-idx 72 --goal-idx 56
# ==============================================================================
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CARLA_ROOT="/home/ahmed/projects/carla_autonomous/CARLA_0.9.16"
PYTHON_BIN="/usr/bin/python3"

export DISPLAY="${DISPLAY:-:0}"

# Automatically select NVIDIA GPU if kernel module is loaded, else Intel Iris Xe Vulkan ICD
if lsmod | grep -q '^nvidia '; then
    export __NV_PRIME_RENDER_OFFLOAD=1
    export __GLX_VENDOR_LIBRARY_NAME=nvidia
    GPU_MODE="NVIDIA Discrete GPU"
else
    export VK_ICD_FILENAMES="/usr/share/vulkan/icd.d/intel_icd.x86_64.json"
    GPU_MODE="Intel Iris Xe Vulkan"
fi

echo "============================================================"
echo "  CARLA 0.9.16 | Full A* Autonomous Navigation & ADAS"
echo "  GPU Backend : $GPU_MODE"
echo "============================================================"

# 1. Start CARLA 0.9.16 Server if port 2000 is not already listening
if ! "$PYTHON_BIN" -c "import socket; s=socket.create_connection(('127.0.0.1', 2000), 1); s.close()" 2>/dev/null; then
    echo "[1/2] Starting CARLA 0.9.16 Simulator Window (1280x720)..."
    nohup "$CARLA_ROOT/CarlaUE4.sh" \
        -windowed -ResX=1280 -ResY=720 -nosound -quality-level=Low -carla-rpc-port=2000 \
        >/tmp/carla_0916_live.log 2>&1 &

    echo -n "      Waiting for CARLA RPC port 2000 "
    for i in $(seq 1 45); do
        if "$PYTHON_BIN" -c "import socket; s=socket.create_connection(('127.0.0.1', 2000), 1); s.close()" 2>/dev/null; then
            echo " READY!"
            sleep 2
            break
        fi
        echo -n "."
        sleep 1
        if [ "$i" -eq 45 ]; then
            echo " TIMEOUT! Check /tmp/carla_0916_live.log"
            exit 1
        fi
    done
else
    echo "[1/2] CARLA 0.9.16 Server is already running on 127.0.0.1:2000."
fi

# 2. Run Full A* Start-to-Goal Navigation with Live HUD Window & H.264 MP4 Recording
echo "[2/2] Launching Autonomous Tesla Model 3 Navigation (Press 'q' in HUD window to stop early)..."
cd "$PROJECT_DIR"
exec "$PYTHON_BIN" main.py --mode carla --display "$@"
