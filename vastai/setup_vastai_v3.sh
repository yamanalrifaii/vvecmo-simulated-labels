#!/bin/bash
# =============================================================================
# vast.ai setup for the v3 generator (Pulse 4.4.0 ECMO device, two arms).
# Image: ubuntu:24.04 (Python 3.12 and GCC 13, matching the laptop's Python 3.12; Pulse 4.4.0 needs C++20 and
# CMake >= 3.31, so CMake comes from pip, pinned to the laptop's 4.2.3).
# Run once after renting:   MAKE_JOBS=32 bash setup_vastai_v3.sh   (compile jobs take ~1 GB each; keep below RAM in GB)
# Expects in /root/upload (from vastai/make_v3_bundle.sh): v3_bundle.tar.gz
# =============================================================================
set -euo pipefail

PULSE_TAG="REL_4_4_0"
PULSE_COMMIT="5e29e5b13710a08cec90874be7d36ecb192ebcda"    # tag date 2026-09-30; parent = REL_4_3_2 e8a36497
PULSE_SRC=/root/pulse440/engine-REL_4_4_0
PULSE_BUILD=/root/pulse440/build
PULSE_INSTALL=/root/pulse-install-4.4.0
VENV=/root/pulse440/venv
PROJECT=/root/ecmo-weaning-system

echo "[1/7] System packages"
export DEBIAN_FRONTEND=noninteractive    # tzdata and friends must not wait for a prompt inside tmux
apt-get update -qq
# full JDK, not -headless: Pulse's CMakeLists calls find_package(JNI REQUIRED), which needs the AWT library
# (the headless package fails configure with "Could NOT find JNI (missing: AWT)")
apt-get install -y -qq build-essential git python3 python3-venv python3-dev openjdk-21-jdk \
    wget unzip tmux htop patch > /dev/null

echo "[2/7] Python venv (isolated: the Pulse build force-installs protobuf into the Python it is given)"
python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install -q --upgrade pip
"$VENV/bin/python" -m pip install -q "cmake==4.2.3" "numpy==2.5.4" "pandas==3.1.0"
export PATH="$VENV/bin:$PATH" VIRTUAL_ENV="$VENV"
cmake --version | head -1
"$VENV/bin/python" --version

echo "[3/7] Unpack the project bundle"
mkdir -p "$PROJECT"
tar -xzf /root/upload/v3_bundle.tar.gz -C "$PROJECT"
( cd "$PROJECT" && sha256sum -c v3_bundle.sha256 )
mkdir -p /root/pulse440
cp "$PROJECT/vastai/local_macos_patch.diff" /root/pulse440/local_macos_patch.diff

echo "[4/7] Pulse $PULSE_TAG source, pinned"
if [ ! -d "$PULSE_SRC" ]; then
    git clone --branch "$PULSE_TAG" --depth 1 https://gitlab.kitware.com/physiology/engine.git "$PULSE_SRC"
fi
GOT=$(git -C "$PULSE_SRC" rev-parse HEAD)
if [ "$GOT" != "$PULSE_COMMIT" ]; then
    echo "ERROR: $PULSE_SRC is at $GOT, expected $PULSE_TAG ($PULSE_COMMIT)"; exit 1
fi
# Same one-file patch as the laptop build (an example program only; Apple libc++ lacks std::jthread). GCC 13 would not
# need it, but applying it keeps the two source trees identical.
if grep -q "std::vector<std::jthread> workers;" "$PULSE_SRC/src/cpp/howto/HowTo-ExpandedRespiratory.cpp"; then
    patch "$PULSE_SRC/src/cpp/howto/HowTo-ExpandedRespiratory.cpp" < /root/pulse440/local_macos_patch.diff
fi
grep -q "std::vector<std::thread> workers;" "$PULSE_SRC/src/cpp/howto/HowTo-ExpandedRespiratory.cpp"

echo "[5/7] Configure and build (Release, Java + Python APIs, data generation on)"
cmake -S "$PULSE_SRC" -B "$PULSE_BUILD" -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_INSTALL_PREFIX="$PULSE_INSTALL" -DPulse_JAVA_API=ON -DPulse_PYTHON_API=ON \
    -DPython3_FIND_VIRTUALENV=ONLY -DPython_FIND_VIRTUALENV=ONLY \
    -DPython3_EXECUTABLE="$VENV/bin/python" -DPython_EXECUTABLE="$VENV/bin/python" -DPulse_DOWNLOAD_BASELINES=OFF
# the protobuf pip step must target the venv, never the system Python
grep -q "$VENV/bin/python" "$PULSE_BUILD/cmake/external/CMakeFiles/protobuf.dir/build.make"
CORES=${MAKE_JOBS:-$(nproc)}
echo "Building with $CORES jobs (nproc in a container reports the host; set MAKE_JOBS to the allocated CPUs)"
cmake --build "$PULSE_BUILD" -j"$CORES"

echo "[6/7] Verify the install"
for d in patients states substances environments config ecg nutrition; do
    [ -d "$PULSE_INSTALL/bin/$d" ] || { echo "ERROR: $PULSE_INSTALL/bin/$d missing"; exit 1; }
done
cd "$PROJECT"
PYTHONPATH="$PULSE_INSTALL/bin:$PULSE_INSTALL/python" "$VENV/bin/python" - <<'EOF'
import sys
sys.path.insert(0, 'simulations')
import generate_v3 as G3
P = G3.Pulse440('/root/pulse-install-4.4.0')
print('PyPulse', P.PyPulse.__version__, P.PyPulse.__file__)
EOF

echo "[7/7] Done"
cat <<EOF
Next (vastai/INSTRUCTIONS_v3.md):
  1. Cross-platform replay first: run the replay command in INSTRUCTIONS_v3.md section 4 and compare with the laptop
     rows (simulations/compare_v3_replay.py). Do not start the full run before it passes.
  2. Full run: section 5. Set W to the ALLOCATED CPU count from the offer, not nproc.
Environment for every command:
  export PYTHONPATH=$PULSE_INSTALL/bin:$PULSE_INSTALL/python
  PY=$VENV/bin/python
EOF
