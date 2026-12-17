#!/usr/bin/env python3
"""
POST HOC (2026-12-14, supervisor review): run B's column for the configurations table (Table 3 of the merged paper), on
the 4,973 patients shared with the three v3 arms, with the same quantities and code path as configs_runc.py: success,
agreement with v2.2, first sustained criterion, minutes to failure, COPD coefficient (logistic fit of
v3_first_analysis.py), oriented univariate AUCs of entry severity, PBW and BMI.
Also: how closely heart rate tracks the hidden injury in each engine (Spearman correlation of heart rate with entry
severity on full support and at the first sweep step) in v2.2, run B and the v3 spontaneous arm.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/configs_runb.py | tee experiments/v3/eval/configs_runb.stdout
Output: experiments/v3/eval/configs_runb.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments', 'v3', 'analysis'), HERE]
import v3_first_analysis as fa  # noqa: E402
from ventpct_reading import CRIT, oriented, pbw  # noqa: E402

P = lambda rel: os.path.join(ROOT, rel)
RUNB = 'data/v3/vv_ecmo_v22e_5000.csv'
V3 = ('data/v3/vv_ecmo_v3_spont_5000.csv', 'data/v3/vv_ecmo_v3_vent_5000.csv', 'data/v3/vv_ecmo_v3_ventpct_5000.csv')
V22 = 'data/vv_ecmo_pulse_v22_5000.csv'

d = pd.read_csv(P(RUNB), low_memory=False).set_index('patient_id')
ids = sorted(set(d.index).intersection(*(set(pd.read_csv(P(f), usecols=['patient_id']).patient_id) for f in V3)))
d = d.loc[ids]
v22 = pd.read_csv(P(V22), low_memory=False).set_index('patient_id').loc[ids]
y = d.label_elso_sustained.astype(int).values
fc = {}
for _, r in d[d.label_elso_sustained == 0].iterrows():
    t = {k: r[f'ffs_{k}_min'] for k in CRIT if pd.notna(r[f'ffs_{k}_min'])}
    m = min(t.values())
    key = ' + '.join(CRIT[k] for k in CRIT if k in t and t[k] == m)
    fc[key] = fc.get(key, 0) + 1
mins = pd.to_numeric(d.loc[d.label_elso_sustained == 0, 'ff_elso_sustained_min'], errors='coerce').dropna()
coef, se = fa.logit(np.column_stack([d.entry_severity, d.has_copd, d.has_pulmonary_fibrosis]).astype(float), y.astype(float))
sev = d.entry_severity.astype(float).values
out = {'run_B': dict(patients=len(ids), success=float(y.mean()), failures=int((y == 0).sum()),
                     agreement_with_v22=float((v22.weaning_success.astype(int).values == y).mean()),
                     first_criteria=fc, minutes_to_failure_median=float(mins.median()),
                     copd_coef=dict(coef=float(coef[2]), ci95=[float(coef[2] - 1.96 * se[2]), float(coef[2] + 1.96 * se[2])]),
                     auc=dict(entry_severity=oriented(y, sev)[0], pbw=oriented(y, pbw(d.sex.values, d.height.values))[0],
                              bmi=oriented(y, (d.weight / (d.height / 100) ** 2).values)[0]))}
sp = pd.read_csv(P(V3[0]), low_memory=False).set_index('patient_id').loc[ids]
hr = {}
for name, df, cols in (('v2.2', v22, ('bf_4_0L_hr', 'sg_75pct_hr')), ('run B', d, ('fs_hr', 'sg_3_hr')),
                       ('v3 spontaneous', sp, ('fs_hr', 'sg_3_hr'))):
    sevcol = 'entry_ards_severity' if 'entry_ards_severity' in df else 'entry_severity'
    hr[name] = {c: round(float(spearmanr(df[c].astype(float), df[sevcol].astype(float)).correlation), 4) for c in cols}
out['hr_vs_entry_severity_spearman'] = hr
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(HERE, 'configs_runb.json'), 'w'), indent=1)
