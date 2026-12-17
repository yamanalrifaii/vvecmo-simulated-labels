#!/bin/bash
# Launch the coded defect runs listed in experiments/defects/key/KEY.json without printing which defect each run holds.
# Each run: frozen v2.2 driver and generator, seed 20261010, 100 patients (25 at entry severity 0.10, 0.20, 0.30, 0.40),
# plus the run's driver flags and/or hook spec. Outputs data/defects/coded/RNN.csv (+ manifest); driver logs, which
# print the run configuration, go to experiments/defects/key/logs/ (private, like the key).
# Re-running resumes: finished runs are skipped, interrupted ones continue (--resume).
# Usage (repo root): W=8 nohup bash experiments/defects/run_coded.sh > experiments/defects/key/logs/run_coded.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
KEY=experiments/defects/key/KEY.json
[ -f "$KEY" ] || { echo "no $KEY"; exit 1; }
W=${W:-8}
PY="$HOME/anaconda3/bin/python3.12"
HOOK="$PWD/experiments/defects/hook"
BASE="$HOME/pulse-install/bin:$HOME/pulse-install/python"
mkdir -p data/defects/coded experiments/defects/key/logs
caffeinate -ims -w $$ &
codes=$("$PY" -c "import json; print(' '.join(sorted(json.load(open('$KEY'))['runs'])))")
for code in $codes; do
  out=data/defects/coded/$code.csv
  if [ -f "${out%.csv}.manifest.json" ] && "$PY" -c "
import json, sys; m = json.load(open('${out%.csv}.manifest.json'))
sys.exit(0 if m.get('finished') else 1)" 2>/dev/null; then
    echo "$(date '+%F %T') $code already complete"; continue
  fi
  args=$("$PY" -c "import json, shlex; r = json.load(open('$KEY'))['runs']['$code']; print(' '.join(map(shlex.quote, r['flags'] + ['--start', str(r['start'])])))")
  hook=$("$PY" -c "import json; r = json.load(open('$KEY'))['runs']['$code']; print(json.dumps(r['hook']) if r['hook'] else '')")
  resume=""; [ -f "$out" ] && resume="--resume"
  echo "$(date '+%F %T') $code start"
  ECMO_DEFECT="$hook" PYTHONPATH="$HOOK:$BASE" "$PY" vastai/generate_parallel_v2.v22_65fa008c.py \
      --seed 20261010 --n-samples 100 --severity-grid 0.10,0.20,0.30,0.40 --workers "$W" \
      --output "$out" $args $resume > "experiments/defects/key/logs/$code.log" 2>&1
  echo "$(date '+%F %T') $code exit $?"
done
echo "$(date '+%F %T') all coded runs done"
