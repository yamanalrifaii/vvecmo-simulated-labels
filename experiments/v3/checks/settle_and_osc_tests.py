#!/usr/bin/env python3
"""Pre-pilot tests (2026-10-24):
  T1 sweep steps of 10 min (Collins 2023: 5-10-min intervals) on the 4 spontaneous smoke patients whose 5-min step readings
     failed the direction test (VV_0001, 0003, 0004, 0005): does PaCO2 settle and rise at every sweep step?
  T2 2-s logging replay of VV_0002 ventilated (5-min steps, as the smoke run): do RR spikes follow PaCO2?
Outputs: experiments/v3/checks/settle_osc/<id>_<test>.csv.gz and settle_and_osc_tests.json."""
import json, os, sys, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT = os.path.join(HERE, 'settle_osc')
JOBS = [('T1', 0, 'spontaneous', {'sweep_step_min': 10.0}), ('T1', 2, 'spontaneous', {'sweep_step_min': 10.0}),
        ('T1', 3, 'spontaneous', {'sweep_step_min': 10.0}), ('T1', 4, 'spontaneous', {'sweep_step_min': 10.0}),
        ('T2', 1, 'ventilated', {'log_s': 2})]
GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]


def run(job):
    test, idx, arm, params = job
    sys.path.insert(0, os.path.join(ROOT, 'simulations'))
    import generate_v3 as G3
    pid = f'VV_{idx + 1:04d}'
    row = G3.simulate_patient(idx, 20261010, arm, '~/pulse-install-4.4.0', severity_override=GRID[idx % 8], params=params,
                              log_path=os.path.join(OUT, f'{pid}_{test}.log'), ts_path=os.path.join(OUT, f'{pid}_{test}.csv.gz'))
    return f'{pid}_{test}', {k: v for k, v in row.items() if not k.startswith(('baseline_', 'fs_', 'fdo2_', 'off_20', 'off_35', 'off_65'))}


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    mp.set_start_method('spawn', force=True)
    with mp.Pool(5) as p:
        res = dict(p.map(run, JOBS))
    json.dump(res, open(os.path.join(HERE, 'settle_and_osc_tests.json'), 'w'), indent=1, default=str)
    print('done', list(res))
