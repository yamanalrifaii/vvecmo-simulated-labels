#!/bin/bash
# =============================================================================
# Vast.ai Setup Script for Pulse Physiology Engine
# Run this once after renting a machine on vast.ai
# Ubuntu 20.04/22.04 recommended
# =============================================================================

set -e  # Exit on any error

echo "============================================"
echo " VV-ECMO Data Generation - Vast.ai Setup"
echo "============================================"

# ── 1. System dependencies ───────────────────────────────────────────────────
echo ""
echo "[1/6] Installing system dependencies..."
apt-get update -qq
apt-get install -y \
    build-essential \
    cmake \
    git \
    python3 \
    python3-pip \
    python3-dev \
    openjdk-11-jdk \
    wget \
    unzip \
    screen \
    htop

# ── 2. Python packages ────────────────────────────────────────────────────────
echo ""
echo "[2/6] Installing Python packages..."
pip3 install --quiet \
    numpy \
    pandas \
    scipy \
    tqdm

# ── 3. Clone Pulse ────────────────────────────────────────────────────────────
echo ""
# Pinned to the release the v2/ELSO generator was validated on (local tests 2026-10-10).
# Do NOT use the moving 'stable' branch: it pointed at REL_4_4_0 when this was pinned.
PULSE_TAG="REL_4_3_2"
PULSE_COMMIT="e8a36497b8ba78e788dc201a6baf74e1c297c56f"
echo "[3/6] Cloning Pulse Physiology Engine ($PULSE_TAG)..."
cd /root

if [ ! -d "pulse-source" ]; then
    git clone --branch "$PULSE_TAG" --depth 1 https://gitlab.kitware.com/physiology/engine.git pulse-source
    echo "Pulse cloned successfully."
else
    echo "Pulse source already exists, skipping clone."
fi
GOT=$(git -C /root/pulse-source rev-parse HEAD)
if [ "$GOT" != "$PULSE_COMMIT" ]; then
    echo "ERROR: /root/pulse-source is at $GOT, expected $PULSE_TAG ($PULSE_COMMIT)."
    echo "Delete /root/pulse-source and /root/pulse-build and re-run this script."
    exit 1
fi
echo "Pulse source verified at $PULSE_TAG ($PULSE_COMMIT)." 

# ── 4. Build Pulse ────────────────────────────────────────────────────────────
echo ""
echo "[4/6] Building Pulse (this takes ~30-45 minutes)..."
mkdir -p /root/pulse-build
cd /root/pulse-build

cmake \
    -DCMAKE_BUILD_TYPE=Release \
    -DPulse_PYTHON_API=ON \
    -DPulse_JAVA_API=OFF \
    -DJAVA_HOME=/usr \
    /root/pulse-source

# Use all available CPU cores for faster build
# In a container, nproc reports the HOST's cores (e.g. 256), not your allocation.
# Set MAKE_JOBS to about your allocated CPU count; each C++ job can use 1-2 GB of RAM.
CORES=${MAKE_JOBS:-$(nproc)}
echo "Building with $CORES parallel jobs (set MAKE_JOBS to change)..."
make -j$CORES

echo "Pulse built successfully."

# ── 5. Set PYTHONPATH ─────────────────────────────────────────────────────────
echo ""
echo "[5/6] Configuring Python paths..."

PULSE_PYTHON_SRC="/root/pulse-source/src/python"
PULSE_PYTHON_BIN="/root/pulse-build/Innerbuild/src/python"

# Add to current session
export PYTHONPATH="$PULSE_PYTHON_SRC:$PULSE_PYTHON_BIN:$PYTHONPATH"

# Add permanently to bashrc
echo "" >> ~/.bashrc
echo "# Pulse Physiology Engine" >> ~/.bashrc
echo "export PYTHONPATH=\"$PULSE_PYTHON_SRC:$PULSE_PYTHON_BIN:\$PYTHONPATH\"" >> ~/.bashrc
echo "export PULSE_BIN=/root/pulse-build/install/bin" >> ~/.bashrc

source ~/.bashrc

# ── 6. Upload generation script ───────────────────────────────────────────────
echo ""
echo "[6/6] Creating project directory..."
mkdir -p /root/ecmo-generation/data
mkdir -p /root/ecmo-generation/logs

echo ""
echo "============================================"
echo " Setup Complete!"
echo "============================================"
echo ""
echo "Next steps: follow vastai/INSTRUCTIONS_v2.md (v2.1), NOT the old generate_parallel.py."
echo "  1. Copy Pulse's data folders from your Mac (this Java-off build does not generate them):"
echo "     see INSTRUCTIONS_v2.md, section 3 'Pulse data files'"
echo "  2. Upload generate_labeled_dataset.py and generate_parallel_v2.py to /root/ecmo-generation/"
echo "  3. Set W to the ALLOCATED CPU count from the offer listing (nproc reports the whole host)."
echo ""
if [ ! -d /root/pulse-build/install/bin/patients ]; then
    echo "WARNING: /root/pulse-build/install/bin/patients is missing (expected with a Java-off build)."
    echo "         Every patient will fail until the data folders are copied (step 1)."
fi
echo ""
echo "PYTHONPATH is set. Test Pulse with:"
echo "  python3 -c \"from pulse.engine.PulseEngine import PulseEngine; print('Pulse OK')\""
