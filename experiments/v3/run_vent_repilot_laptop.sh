#!/bin/bash
# v3 ventilated-arm re-pilot (2026-10-25): the pilot's 200 patients (v2.2 Pilot A seeds, severities 0.05-0.40, 25 each),
# ventilated arm only, with the base-case ventilator circuit (10 mL Y-piece + 10 mL connection; derivation in
# experiments/v3/evidence/refs/src_2026-10-25/VERIFICATION.md). Design and pre-specified reading: PHASE0_REPORT.md,
# "Ventilated re-pilot". Keeps the laptop awake; re-running resumes with an identical configuration.
# Usage:  bash ~/ecmo-weaning-system/experiments/v3/run_vent_repilot_laptop.sh > data/v3/vent_repilot.log 2>&1 &
# Sensitivity setting (pre-specified, run only because the 10 + 10 mL re-pilot passed its reading, 2026-10-25):
#         CIRC=25 bash ~/ecmo-weaning-system/experiments/v3/run_vent_repilot_laptop.sh > data/v3/vent_repilot25.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$HOME/pulse-install-4.4.0/bin:$HOME/pulse-install-4.4.0/python"
PY="$HOME/pulse440/venv/bin/python"
W=${W:-8}
CIRC=${CIRC:-10}   # mL each for the Y-piece and the connection
OUT=data/v3/pilot_vent_circ${CIRC}_v3.csv
caffeinate -ims -w $$ &
resume=""
[ -f "$OUT" ] && resume="--resume"
echo "=== $(date '+%F %T') ventilated re-pilot $OUT $resume"
"$PY" simulations/run_v3.py --arm ventilated --seed 20261010 --start 0 --n 200 \
    --severity-grid 0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40 --set vent_ypiece_mL=$CIRC --set vent_connection_mL=$CIRC \
    --out "$OUT" --timeseries-dir "${OUT%.csv}_ts" --logs-dir "${OUT%.csv}_logs" --workers "$W" $resume
rc=$?
echo "=== $(date '+%F %T') ventilated re-pilot exit $rc"
