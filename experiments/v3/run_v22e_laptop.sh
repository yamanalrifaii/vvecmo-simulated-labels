#!/bin/bash
# Run B of the reviewer round (2026-11-04): Pulse 4.3.2 with the v3 protocol, laptop part. Design, gates and reading:
# PHASE0_REPORT.md, "Reviewer round (2026-11-04)", B.
#   MODE=equiv  first 16 pilot patients with v2.2's schedule (gate B-G2, against data/pilot_grid_v22.csv)
#   MODE=pilot  the 200 pilot patients with the v3 protocol (gates B-G1, B-G3; the box replay reference)
# Re-running resumes with an identical configuration.
# Usage:  MODE=equiv W=3 bash experiments/v3/run_v22e_laptop.sh > data/v3/v22e_equiv.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="$HOME/pulse-install/bin:$HOME/pulse-install/python"
PY="$HOME/anaconda3/bin/python"
W=${W:-8}
MODE=${MODE:-pilot}
if [ "$MODE" = equiv ]; then
  OUT=data/v3/checks_v22e/equiv_v22sched.csv; N=16; EXTRA="--set v22_schedule=1"
else
  OUT=data/v3/pilot_v22e_v3.csv; N=200; EXTRA=""
fi
caffeinate -ims -w $$ &
resume=""
[ -f "$OUT" ] && resume="--resume"
echo "=== $(date '+%F %T') Pulse 4.3.2, v3 protocol, $MODE, $OUT $resume"
"$PY" simulations/run_v22_v3protocol.py --arm spontaneous --seed 20261010 --start 0 --n $N \
    --severity-grid 0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40 --pulse-root "$HOME/pulse-install" $EXTRA \
    --out "$OUT" --timeseries-dir "${OUT%.csv}_ts" --logs-dir "${OUT%.csv}_logs" --workers "$W" $resume
rc=$?
echo "=== $(date '+%F %T') Pulse 4.3.2, v3 protocol, $MODE, exit $rc"
