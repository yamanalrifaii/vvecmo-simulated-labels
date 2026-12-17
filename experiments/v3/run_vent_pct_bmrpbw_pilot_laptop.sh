#!/bin/bash
# v3 ventilated arm with pressure set per patient, metabolic rate from PBW, pilot (2026-11-03): the pilot's 200 patients (v2.2 Pilot A seeds,
# severities 0.05-0.40, 25 each), ventilated arm, pressure control with the pressure set per patient (6 mL/kg predicted body weight), circuit 10 + 10 mL,
# everything else as the 10 + 10 re-pilot. Design, gates P1-P3 and the full-run reading rules: PHASE0_REPORT.md,
# "Testing the metabolic explanation" (written before any run). Run only after the step-1 probe passed
# (experiments/v3/checks/vent_pct/summary.json). Keeps the laptop awake; re-running resumes.
# Usage:  bash ~/ecmo-weaning-system/experiments/v3/run_vent_pct_bmrpbw_pilot_laptop.sh > data/v3/vent_pct_bmrpbw_pilot.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$HOME/pulse-install-4.4.0/bin:$HOME/pulse-install-4.4.0/python"
PY="$HOME/pulse440/venv/bin/python"
W=${W:-8}
OUT=data/v3/pilot_vent_pct6_bmrpbw_v3.csv
caffeinate -ims -w $$ &
resume=""
[ -f "$OUT" ] && resume="--resume"
echo "=== $(date '+%F %T') ventilated PC-titrated pilot, BMR from PBW, $OUT $resume"
"$PY" simulations/run_v3.py --arm ventilated --seed 20261010 --start 0 --n 200 \
    --severity-grid 0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40 --set vent_ypiece_mL=10 --set vent_connection_mL=10 \
    --set vent_pc_vt_ml_per_kg_pbw=6 --set bmr_from_pbw=1 \
    --out "$OUT" --timeseries-dir "${OUT%.csv}_ts" --logs-dir "${OUT%.csv}_logs" --workers "$W" $resume
rc=$?
echo "=== $(date '+%F %T') ventilated PC-titrated pilot, BMR from PBW, exit $rc"
