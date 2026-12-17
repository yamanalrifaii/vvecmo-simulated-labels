#!/usr/bin/env python3
"""
Spontaneous-arm calibration from the v3 pilot (2026-10-25), stored data only.
Fits P(wean) = logistic(b0 + b1 * entry_severity + b2 * has_copd) on the spontaneous pilot rows (main grid 0.05-0.40 and
the 0.45/0.50 extension) for the ELSO end-of-trial label (v2.2 rule) and the sustained label, then projects the success
rate of the 5,000 full-run patients (seed 20261010, v2.2 profile rule) under entry-retire settings shifted from v2.2's
(0.37 / 0.12 / -0.18) by -d for every recovery class. Entry severity for the projection = mean of left and right, as in
the pilot's entry_severity column (equal there). Same method as v2.2's Pilot A2 calibration (DATASET_OF_RECORD.md).
Usage (repo root): ~/pulse440/venv/bin/python -I experiments/v3/checks/calibrate_spont.py
"""
import contextlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'simulations'))
import generate_v3 as G3  # noqa: E402

V22_RETIRE = (0.37, 0.12, -0.18)
SHIFTS = [round(x, 2) for x in np.arange(0.0, 0.61, 0.05)]


def fit_logistic(X, y, iters=50):
    X = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(X.shape[1])
    for _ in range(iters):  # Newton-Raphson (IRLS); tiny ridge keeps it finite if the data separate
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    return b


def main():
    rows = pd.concat([pd.read_csv(os.path.join(ROOT, 'data/v3/pilot_grid_v3.csv')),
                      pd.read_csv(os.path.join(ROOT, 'data/v3/pilot_ext_v3.csv'))])
    s = rows[rows.arm == 'spontaneous']
    X = s[['entry_severity', 'has_copd']].to_numpy(float)
    with contextlib.redirect_stdout(io.StringIO()):
        G = G3.load_v22()
    sev, copd = {}, None
    for d in SHIFTS:
        retire = dict(zip(('fast', 'medium', 'slow'), (r - d for r in V22_RETIRE)))
        vals, cs = [], []
        for idx in range(5000):
            _, prof, l, r = G3.patient_for(G, idx, 20261010, None, retire)
            vals.append((l + r) / 2)
            cs.append(int(prof.has_copd))
        sev[d] = np.array(vals)
        copd = np.array(cs)
    out = {'n_pilot_spontaneous': int(len(s)), 'labels': {}}
    for lab in ('label_elso_end', 'label_elso_sustained'):
        y = s[lab].to_numpy(float)
        b = fit_logistic(X, y)
        pred_in = 1 / (1 + np.exp(-(b[0] + X @ b[1:])))
        acc = float(((pred_in > 0.5) == (y > 0.5)).mean())
        proj = []
        for d in SHIFTS:
            p = 1 / (1 + np.exp(-(b[0] + b[1] * sev[d] + b[2] * copd)))
            proj.append({'shift': d, 'retire': [round(r - d, 2) for r in V22_RETIRE],
                         'severity_median': round(float(np.median(sev[d])), 3),
                         'severity_p90': round(float(np.quantile(sev[d], 0.9)), 3),
                         'predicted_success': round(float(p.mean()), 3)})
        out['labels'][lab] = {'coef_intercept_severity_copd': [round(float(v), 3) for v in b],
                              'severity_at_p50_no_copd': round(float(-b[0] / b[1]), 3),
                              'severity_at_p50_copd': round(float(-(b[0] + b[2]) / b[1]), 3),
                              'in_sample_accuracy': round(acc, 3), 'projection': proj}
    json.dump(out, open(os.path.join(HERE, 'calibrate_spont.json'), 'w'), indent=1)
    for lab, r in out['labels'].items():
        print(lab, 'coef', r['coef_intercept_severity_copd'], 'p50 severity no-COPD/COPD',
              r['severity_at_p50_no_copd'], r['severity_at_p50_copd'], 'acc', r['in_sample_accuracy'])
        for q in r['projection']:
            print('   shift %.2f retire %s  severity median %.3f p90 %.3f  predicted success %.3f'
                  % (q['shift'], q['retire'], q['severity_median'], q['severity_p90'], q['predicted_success']))


if __name__ == '__main__':
    main()
