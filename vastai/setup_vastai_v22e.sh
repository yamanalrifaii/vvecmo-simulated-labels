#!/bin/bash
# =============================================================================
# Adds Pulse 4.3.2 (v2.2's engine) to a box already set up with setup_vastai_v3.sh, for run B of the reviewer round
# (Pulse 4.3.2 with the v3 protocol; PHASE0_REPORT.md "Reviewer round (2026-11-04)", B). Same release, commit and
# layout as the v2.2 box (setup_vastai.sh): source /root/pulse-source, build /root/pulse-build, Java off, data folders
# copied from the laptop's 4.3.2 install (a Java-off build does not generate them). Separate venv, so the 4.4.0 venv's
# protobuf is not touched.
# Run after setup_vastai_v3.sh:   MAKE_JOBS=32 bash setup_vastai_v22e.sh
# Expects in /root/upload: pulse432_data.tgz (made by vastai/make_v3_bundle.sh)
# =============================================================================
set -euo pipefail

PULSE_TAG="REL_4_3_2"
PULSE_COMMIT="e8a36497b8ba78e788dc201a6baf74e1c297c56f"
SRC=/root/pulse-source
BUILD=/root/pulse-build
VENV=/root/pulse432/venv
PROJECT=/root/ecmo-weaning-system

echo "[1/5] CMake from apt (4.3.2's CMakeLists predate CMake 4) and a separate venv"
export DEBIAN_FRONTEND=noninteractive
apt-get install -y -qq cmake > /dev/null
/usr/bin/cmake --version | head -1
python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install -q --upgrade pip
"$VENV/bin/python" -m pip install -q "numpy==2.5.4" "pandas==3.1.0"
# The build runs a pip step for protobuf with the Python that CMake finds; it must be this venv, never the system Python
# (Ubuntu 24.04's has no pip; first attempt 2026-11-06 failed there). As in setup_vastai_v3.sh: venv first on PATH.
export PATH="$VENV/bin:$PATH" VIRTUAL_ENV="$VENV"

echo "[2/5] Pulse $PULSE_TAG source, pinned"
if [ ! -d "$SRC" ]; then
    git clone --branch "$PULSE_TAG" --depth 1 https://gitlab.kitware.com/physiology/engine.git "$SRC"
fi
GOT=$(git -C "$SRC" rev-parse HEAD)
if [ "$GOT" != "$PULSE_COMMIT" ]; then
    echo "ERROR: $SRC is at $GOT, expected $PULSE_TAG ($PULSE_COMMIT)"; exit 1
fi

echo "[3/5] Configure and build (Release, Python API, Java off, as the v2.2 box)"
rm -rf "$BUILD"
/usr/bin/cmake -S "$SRC" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DPulse_PYTHON_API=ON -DPulse_JAVA_API=OFF \
    -DPython3_FIND_VIRTUALENV=ONLY -DPython_FIND_VIRTUALENV=ONLY \
    -DPython3_EXECUTABLE="$VENV/bin/python" -DPython_EXECUTABLE="$VENV/bin/python"
grep -q "$VENV/bin/python" "$BUILD/cmake/external/CMakeFiles/protobuf.dir/build.make" || \
    { echo "ERROR: protobuf pip step does not use $VENV/bin/python"; exit 1; }
CORES=${MAKE_JOBS:-$(nproc)}
echo "Building with $CORES jobs"
/usr/bin/cmake --build "$BUILD" -j"$CORES"

echo "[4/5] Data folders from the laptop's 4.3.2 install"
mkdir -p "$BUILD/install/bin"
tar -xzf /root/upload/pulse432_data.tgz -C "$BUILD/install/bin"
for d in patients states substances environments config ecg nutrition; do
    [ -d "$BUILD/install/bin/$d" ] || { echo "ERROR: $BUILD/install/bin/$d missing"; exit 1; }
done

echo "[5/5] Verify: v2.2's simulator imports Pulse 4.3.2"
cd "$PROJECT"
"$VENV/bin/python" - <<'EOF'
import sys
sys.path.insert(0, 'simulations')
import generate_v3 as G3
G = G3.load_v22()
assert G.PULSE_AVAILABLE, 'Pulse 4.3.2 bindings not importable'
import pulse.cdm.ecmo, pulse.cdm.engine as E
print('Pulse 4.3.2 OK:', E.__file__)
EOF
cat <<EOF
Done. Environment for run B (INSTRUCTIONS_v3.md section 8):
  PY432=$VENV/bin/python      (no PYTHONPATH needed: v2.2's module adds the /root/pulse-* paths itself)
  --pulse-root $BUILD/install
EOF
