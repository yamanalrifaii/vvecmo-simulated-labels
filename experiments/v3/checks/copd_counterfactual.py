#!/usr/bin/env python3
"""
COPD counterfactual (2026-10-25). The v3 pilot shows COPD patients weaning more often than non-COPD patients at the
same entry severity (0.40: 4/11 vs 0/14), the reverse of v2.2 (copd_direction.json). Between-patient comparisons mix
COPD with everything else in the profile, so this reruns all 25 spontaneous-arm pilot patients at 0.40 with their COPD
status flipped (COPD condition added to the 14 without it, removed from the 11 with it; bronchitis 0.2 / emphysema 0.3
as in V3_DEFAULTS), everything else identical (same generator file; the profile is replaced only inside this script).
Paired with the pilot rows, this gives the within-patient effect of Pulse 4.4.0's COPD condition on oxygenation and the
label.
Usage (repo root):
  PYTHONPATH=~/pulse-install-4.4.0/bin:~/pulse-install-4.4.0/python ~/pulse440/venv/bin/python experiments/v3/checks/copd_counterfactual.py
"""
import csv
import dataclasses
import multiprocessing as mp
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'simulations'))
OUT = os.path.join(HERE, 'copd_cf')
PULSE_ROOT = os.path.expanduser('~/pulse-install-4.4.0')
SEED = 20261010
# Optional argument: the severity (default 0.40, the original run). Added 2026-10-29 for the 0.20 extension of the
# Pulse 4.3.2 comparison (PHASE0_REPORT.md, "COPD direction on Pulse 4.3.2"); non-default runs get a _sev<s> suffix.
GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
SEV = float(sys.argv[1]) if len(sys.argv) > 1 else 0.40
SUFFIX = '' if SEV == 0.40 else f'_sev{SEV:.2f}'
PATIENTS = tuple(range(GRID.index(SEV), 200, 8))   # pilot grid positions with this entry severity (0.40: VV_0008, ...)
KEEP = ('patient_id', 'entry_severity', 'has_copd', 'has_pulmonary_fibrosis', 'label_elso_end', 'label_elso_sustained',
        'ff_elso_min', 'baseline_pao2', 'baseline_paco2', 'baseline_ve_lmin', 'baseline_rr', 'baseline_vt_ml',
        'baseline_co', 'off_5min_pao2', 'off_125min_pao2', 'off_125min_paco2', 'off_125min_ve_lmin', 'off_125min_rr',
        'off_125min_vt_ml', 'off_125min_co', 'wall_s')


def task(idx):
    import generate_v3 as G3
    # Keep the unpatched function on the module: with pool chunking a worker process runs several patients, and
    # wrapping the already-patched function flipped COPD twice (first 0.20 run, archived; PHASE0_REPORT.md 2026-10-29).
    orig = G3.__dict__.setdefault('_unpatched_patient_for', G3.patient_for)

    def flipped(G, i, seed0, severity_override=None, entry_retire=None):
        pid, prof, left, right = orig(G, i, seed0, severity_override, entry_retire)
        return pid, dataclasses.replace(prof, has_copd=not prof.has_copd), left, right

    G3.patient_for = flipped
    tag = f'VV_{idx + 1:04d}_copdflip{SUFFIX}'
    try:
        row = G3.simulate_patient(idx, SEED, 'spontaneous', PULSE_ROOT, severity_override=SEV,
                                  log_path=os.path.join(OUT, tag + '.log'), ts_path=os.path.join(OUT, tag + '.csv.gz'))
        return {k: row.get(k, '') for k in KEEP}
    except Exception as e:  # recorded, not raised
        out = {k: '' for k in KEEP}
        out.update(patient_id=f'VV_{idx + 1:04d}', wall_s=f'ERROR {e!r}')
        return out


def main():
    os.makedirs(OUT, exist_ok=True)
    ctx = mp.get_context('spawn')
    with ctx.Pool(int(os.environ.get('W', 8)), maxtasksperchild=1) as pool:
        rows = pool.map(task, PATIENTS, chunksize=1)
    import pandas as pd                               # every row must carry the flipped COPD status
    pilot = pd.read_csv(os.path.join(ROOT, 'data', 'v3', 'pilot_grid_v3.csv'), low_memory=False)
    pilot = pilot[pilot.arm == 'spontaneous'].set_index('patient_id')
    bad = [r['patient_id'] for r in rows if r['has_copd'] != '' and
           int(r['has_copd']) == int(pilot.loc[r['patient_id'], 'has_copd'])]
    if bad:
        sys.exit(f'COPD not flipped in {bad}')
    path = os.path.join(OUT, f'copd_counterfactual{SUFFIX}.csv')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=KEEP)
        w.writeheader()
        w.writerows(rows)
    print('wrote', path, len(rows), 'rows', flush=True)


if __name__ == '__main__':
    main()
