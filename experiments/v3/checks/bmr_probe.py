#!/usr/bin/env python3
"""
Probe for the metabolic test (PHASE0_REPORT.md, "Testing the metabolic explanation"; rules written before this ran).
  probe        per-patient pressure (6 mL/kg PBW, circuit 10 + 10 mL) with bmr_from_pbw on, for the heaviest and the leanest
               patient for height (weight / PBW) among the 25 pilot patients at severity 0.20. Pass: no engine error, usual
               read-backs, total metabolic rate at the end of the baseline within +/-5% of the set rate.
  equivalence  with bmr_from_pbw off, the changed generator must reproduce stored rows exactly: VV_0001 under per-patient
               pressure (data/v3/pilot_vent_pct6_v3.csv) and VV_0001 spontaneous (data/v3/pilot_grid_v3.csv).
Usage (repo root):
  PYTHONPATH=~/pulse-install-4.4.0/bin:~/pulse-install-4.4.0/python ~/pulse440/venv/bin/python experiments/v3/checks/bmr_probe.py
Outputs in experiments/v3/checks/bmr/: summary.json, one log and time series per run.
"""
import json
import multiprocessing as mp
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'simulations'))
OUT = os.path.join(HERE, 'bmr')
PULSE_ROOT = os.path.expanduser('~/pulse-install-4.4.0')
SEED = 20261010
GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
PCT = {'vent_ypiece_mL': 10.0, 'vent_connection_mL': 10.0, 'vent_pc_vt_ml_per_kg_pbw': 6.0}


def task(job):
    tag, idx, arm, params = job
    import generate_v3 as G3
    try:
        row = G3.simulate_patient(idx, SEED, arm, PULSE_ROOT, severity_override=GRID[idx % 8], params=params,
                                  log_path=os.path.join(OUT, tag + '.log'), ts_path=os.path.join(OUT, tag + '.csv.gz'))
        row['job'] = tag
        return row
    except Exception as e:  # recorded, not raised
        return {'job': tag, 'patient_index': idx, 'error': repr(e)}


def main():
    import pandas as pd
    import numpy as np
    os.makedirs(OUT, exist_ok=True)
    pct = pd.read_csv(os.path.join(ROOT, 'data', 'v3', 'pilot_vent_pct6_v3.csv'), low_memory=False)
    g = pct[pct.patient_index % 8 == 3].copy()
    g['wp'] = g.weight / (np.where(g.sex == 1, 50.0, 45.5) + 0.91 * (g.height - 152.4))
    probe = [int(g.loc[g.wp.idxmax(), 'patient_index']), int(g.loc[g.wp.idxmin(), 'patient_index'])]
    jobs = [(f'VV_{i + 1:04d}_bmrpbw', i, 'ventilated', dict(PCT, bmr_from_pbw=1.0)) for i in probe]
    jobs += [('VV_0001_equiv_pct', 0, 'ventilated', PCT), ('VV_0001_equiv_spont', 0, 'spontaneous', None)]
    with mp.get_context('spawn').Pool(len(jobs), maxtasksperchild=1) as pool:
        rows = {r['job']: r for r in pool.map(task, jobs, chunksize=1)}
    checks = []
    for tag, idx, _, _ in jobs[:2]:
        r = rows[tag]
        if 'error' in r:
            checks.append(dict(job=tag, error=r['error'], ok=False))
            continue
        c = {k: r[k] for k in ('job', 'bmr_set_kcal_day', 'bmr_actual_weight_kcal_day', 'baseline_total_metabolic_rate_kcal_day',
                               'bmr_readback_ratio', 'vent_vt_baseline_ratio', 'vent_pip_final_cmH2O', 'readback_fio2_ok',
                               'readback_circuit_ok', 'label_elso_sustained', 'ff_elso_sustained_min')}
        c['weight_over_pbw'] = float(g.set_index('patient_index').loc[idx, 'wp'])
        c['ok'] = bool(abs(r['bmr_readback_ratio'] - 1) <= 0.05 and r['readback_fio2_ok'] == 1 and r['readback_circuit_ok'] == 1)
        checks.append(c)
    refs = {'VV_0001_equiv_pct': pct, 'VV_0001_equiv_spont': pd.read_csv(os.path.join(ROOT, 'data', 'v3', 'pilot_grid_v3.csv'),
                                                                          low_memory=False).query("arm == 'spontaneous'")}
    eq = {}
    for tag, ref in refs.items():
        r = rows[tag]
        if 'error' in r:
            eq[tag] = dict(error=r['error'])
            continue
        b = ref.set_index('patient_index').loc[0]
        diffs = {}
        for c, v in r.items():
            if c in b.index and c != 'wall_s':
                try:
                    x, y = float(v), float(b[c])
                except (TypeError, ValueError):
                    if str(v) != str(b[c]) and not (str(v) == '' and pd.isna(b[c])):
                        diffs[c] = f'{v!r} vs {b[c]!r}'
                    continue
                if not (x == y or (x != x and y != y)):
                    diffs[c] = abs(x - y)
        eq[tag] = dict(n_compared=len([c for c in r if c in b.index]), n_different=len(diffs), differences=dict(list(diffs.items())[:10]))
    summary = dict(probe_patients=probe, probe=checks, probe_pass=all(c['ok'] for c in checks), equivalence=eq,
                   equivalence_exact=all(v.get('n_different', 1) == 0 for v in eq.values()))
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == '__main__':
    main()
