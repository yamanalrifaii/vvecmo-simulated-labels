#!/bin/bash
# v3 laptop pilot (2026-10-24). Two blocks, run in sequence:
#   main  patients 0-199 (v2.2 Pilot A seeds and severity grid 0.05-0.40, 25 per severity), both arms = 400 runs
#   ext   patients 200-249, spontaneous arm only, severities 0.45 / 0.50 (25 each) = 50 runs; separate file so the paired
#         comparison with v2.2 Pilot A is untouched
# Keeps the laptop awake while it runs (caffeinate: no idle or system sleep; keep it on AC power and the lid open).
# Re-running this script resumes either block with an identical configuration (run_v3.py --resume refuses otherwise).
# Usage (from anywhere):  bash ~/ecmo-weaning-system/experiments/v3/run_pilot_laptop.sh  > pilot.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$HOME/pulse-install-4.4.0/bin:$HOME/pulse-install-4.4.0/python"
PY="$HOME/pulse440/venv/bin/python"
W=${W:-8}
GRID=0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40
caffeinate -ims -w $$ &

run_block() {   # out, then run_v3 arguments
    local out=$1; shift
    local resume=""
    [ -f "$out" ] && resume="--resume"
    echo "=== $(date '+%F %T') block $out $resume"
    "$PY" simulations/run_v3.py "$@" --out "$out" --timeseries-dir "${out%.csv}_ts" --logs-dir "${out%.csv}_logs" \
        --workers "$W" $resume
    local rc=$?   # capture before $(date) below resets $? (the 2026-10-24 pilot log shows "exit 0" for a run with 2 errors)
    echo "=== $(date '+%F %T') block $out exit $rc"
}

run_block data/v3/pilot_grid_v3.csv --arm both --seed 20261010 --start 0 --n 200 --severity-grid "$GRID"
run_block data/v3/pilot_ext_v3.csv --arm spontaneous --seed 20261010 --start 200 --n 50 --severity-grid 0.45,0.50
echo "=== $(date '+%F %T') pilot finished"
