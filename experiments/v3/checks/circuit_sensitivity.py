#!/usr/bin/env python3
"""
Descriptive circuit sensitivity (PHASE0_REPORT.md, "Circuit below 10 + 10 mL", written before the run): the 200 pilot
patients, ventilated arm with the fixed pressure, circuit 5 + 5, 10 + 10 and 25 + 25 mL (data/v3/pilot_vent_circ{5,10,25}_v3.csv).
No decision rests on it. Reports success overall and by severity, labels changed between settings on the patients present
in all three, failure types, and baseline PaCO2 and tidal volume per kg PBW (medians).
Usage (repo root): backend/.venv/bin/python -I experiments/v3/checks/circuit_sensitivity.py
Output: experiments/v3/checks/circuit_sensitivity.json (+ .stdout via tee)
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
SETTINGS = (5, 10, 25)


def main():
    d = {c: pd.read_csv(os.path.join(ROOT, f'data/v3/pilot_vent_circ{c}_v3.csv'), low_memory=False).set_index('patient_index')
         for c in SETTINGS}
    ids = sorted(set.intersection(*(set(v.index) for v in d.values())))
    out = {'patients_in_all': len(ids), 'settings_mL_each': list(SETTINGS)}
    for c, v in d.items():
        v = v.loc[ids]
        y = v.label_elso_sustained.astype(int)
        pbw = np.where(v.sex == 1, 50.0, 45.5) + 0.91 * (v.height - 152.4)
        out[f'circ{c}'] = dict(success=float(y.mean()), failures=int((y == 0).sum()),
                               readback_ok=int((v.readback_circuit_ok == 1).sum()),
                               ypiece_ml=float(v.vent_ypiece_ml_readback.median()),
                               success_by_severity={f'{s:.2f}': float(y[v.severity_override == s].mean())
                                                    for s in sorted(v.severity_override.unique())},
                               baseline_paco2_median=float(v.baseline_paco2.median()),
                               baseline_vt_ml_per_kg_pbw_median=float(np.median(v.baseline_vt_ml / pbw)))
    for a, b in ((5, 10), (10, 25), (5, 25)):
        ya, yb = d[a].loc[ids, 'label_elso_sustained'].values, d[b].loc[ids, 'label_elso_sustained'].values
        out[f'labels_{a}_vs_{b}'] = dict(changed=int((ya != yb).sum()), wean_at_smaller_fail_at_larger=int(((ya == 1) & (yb == 0)).sum()),
                                         fail_at_smaller_wean_at_larger=int(((ya == 0) & (yb == 1)).sum()))
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, 'circuit_sensitivity.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
