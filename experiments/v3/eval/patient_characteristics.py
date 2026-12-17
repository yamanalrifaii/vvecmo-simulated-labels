#!/usr/bin/env python3
"""Patient characteristics of the virtual cohort (2026-12-14, supervisor review): the 5,000 v2.2 profiles and the 4,973
that initialized on Pulse 4.4.0. Median (IQR) for continuous variables, n (%) for categorical ones.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/patient_characteristics.py | tee experiments/v3/eval/patient_characteristics.stdout
Output: experiments/v3/eval/patient_characteristics.json"""
import json
import os
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
a = pd.read_csv(os.path.join(ROOT, 'data', 'vv_ecmo_pulse_v22_5000.csv'), low_memory=False)
ids = set(pd.read_csv(os.path.join(ROOT, 'data', 'v3', 'vv_ecmo_v3_spont_5000.csv'), usecols=['patient_id']).patient_id)
a['bmi'] = a.weight / (a.height / 100) ** 2
sevcol = 'entry_ards_severity'
out = {}
for name, d in (('v2.2 (5,000)', a), ('initialized on Pulse 4.4.0 (4,973)', a[a.patient_id.isin(ids)])):
    q = lambda c: [round(float(x), 3) for x in d[c].astype(float).quantile([0.5, 0.25, 0.75])]
    o = {'n': len(d)}
    for c in ('age', 'weight', 'height', 'bmi', 'days_on_ecmo', sevcol):
        o[c] = {'median_iqr': q(c), 'min': round(float(d[c].min()), 3), 'max': round(float(d[c].max()), 3)}
    o['sex'] = d.sex.value_counts().to_dict()
    for c in ('ards_severity', 'etiology', 'recovery_rate'):
        o[c] = d[c].value_counts().to_dict()
    o['has_copd'] = int(d.has_copd.astype(int).sum())
    o['has_pulmonary_fibrosis'] = int(d.has_pulmonary_fibrosis.astype(int).sum())
    out[name] = o
print(json.dumps(out, indent=1, default=str))
json.dump(out, open(os.path.join(ROOT, 'experiments', 'v3', 'eval', 'patient_characteristics.json'), 'w'), indent=1, default=str)
