"""F3 supplement: OLS specification sensitivity, COPD x fibrosis overlap, validity-domain counts.

Run: <scratchpad venv>/bin/python experiments/v2/evidence/f3_supplement.py  -> f3_supplement.json
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.abspath(os.path.join(HERE, '..', '..', '..', 'data'))
OUT = {}


def ols(df, y, cols):
    X = np.column_stack([np.ones(len(df))] + [df[c].astype(float).values for c in cols])
    yv = df[y].values.astype(float)
    b, *_ = np.linalg.lstsq(X, yv, rcond=None)
    r = yv - X @ b
    n, k = X.shape
    s2 = r @ r / (n - k)
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
    r2 = 1 - r @ r / ((yv - yv.mean()) @ (yv - yv.mean()))
    return dict(n=int(n), r2=round(float(r2), 4),
                coef={c: dict(beta=round(float(bb), 3), se=round(float(ss), 3),
                              p=float(2 * stats.t.sf(abs(bb / ss), n - k)) if ss > 0 else None)
                      for c, bb, ss in zip(['intercept'] + cols, b, se)})


pb = pd.read_csv(os.path.join(DATA, 'pilot_grid_v2.csv'))
pb['bmi'] = pb.weight / (pb.height / 100.0) ** 2
pb['sev'] = pb.entry_severity_override.round(2)
pb['copd_and_fib'] = pb.pulse_copd_condition * pb.pulse_fibrosis_condition
pb['fib_only'] = pb.pulse_fibrosis_condition * (1 - pb.pulse_copd_condition)
for s in sorted(pb.sev.unique()):
    pb[f'sev_{s:.2f}'] = (pb.sev == s).astype(float)
BASE = ['sex', 'age', 'bmi', 'pulse_copd_condition', 'pulse_fibrosis_condition']
specs = {}
for lab, sevs in [('sev_0.15_0.35', [0.15, 0.20, 0.25, 0.30, 0.35]), ('sev_all_0.05_0.40', sorted(pb.sev.unique())),
                  ('sev_0.20_0.30', [0.20, 0.25, 0.30])]:
    d = pb[pb.sev.isin(sevs)].copy()
    dummies = [f'sev_{s:.2f}' for s in sevs[1:]]
    specs[f'{lab}|linear_severity'] = ols(d, 'trial_120min_pao2', ['entry_severity_override'] + BASE)
    specs[f'{lab}|severity_fixed_effects'] = ols(d, 'trial_120min_pao2', dummies + BASE)
    specs[f'{lab}|linear_severity+copd_x_fibrosis'] = ols(d, 'trial_120min_pao2',
                                                          ['entry_severity_override'] + BASE + ['copd_and_fib'])
    specs[f'{lab}|severity_FE+copd_x_fibrosis'] = ols(d, 'trial_120min_pao2', dummies + BASE + ['copd_and_fib'])
    specs[f'{lab}|severity_FE+fibrosis_only_coding'] = ols(
        d, 'trial_120min_pao2', dummies + ['sex', 'age', 'bmi', 'pulse_copd_condition', 'fib_only'])
OUT['pilot_v2_ols_specs'] = specs
OUT['pilot_v2_condition_counts'] = dict(
    copd=int(pb.pulse_copd_condition.sum()), fibrosis=int(pb.pulse_fibrosis_condition.sum()),
    both=int(pb.copd_and_fib.sum()), fibrosis_only=int(pb.fib_only.sum()))

# v2 dataset: overlap of COPD and fibrosis conditions (fibrosis inert when COPD present, see probe)
v2 = pd.read_csv(os.path.join(DATA, 'vv_ecmo_pulse_v2_5000.csv'))
v2['bmi'] = v2.weight / (v2.height / 100.0) ** 2
OUT['v2_dataset'] = dict(
    n=len(v2), pulse_patient_model=v2.pulse_patient_model.value_counts().to_dict(),
    copd_condition=int(v2.pulse_copd_condition.sum()), fibrosis_condition=int(v2.pulse_fibrosis_condition.sum()),
    copd_and_fibrosis=int((v2.pulse_copd_condition & v2.pulse_fibrosis_condition).sum()),
    age_range=[int(v2.age.min()), int(v2.age.max())],
    bmi_range=[round(float(v2.bmi.min()), 2), round(float(v2.bmi.max()), 2)],
    height_range_cm=[float(v2.height.min()), float(v2.height.max())],
    n_outside_pulse_age_18_65=int(((v2.age < 18) | (v2.age > 65)).sum()),
    n_outside_pulse_bmi_16_30=int(((v2.bmi < 16) | (v2.bmi > 30)).sum()))

# v1 dataset: how many v1 profiles lie outside Pulse's patient validity domain (never hit, because
# the profile was never passed to the engine)
v1 = pd.read_csv(os.path.join(DATA, 'vv_ecmo_pulse_5000.csv'))
v1['bmi'] = v1.weight / (v1.height / 100.0) ** 2
age_bad = v1.age > 65
bmi_hi = v1.bmi > 30
bmi_lo = v1.bmi < 16
OUT['v1_dataset_validity'] = dict(
    n=len(v1), age_range=[int(v1.age.min()), int(v1.age.max())],
    bmi_range=[round(float(v1.bmi.min()), 2), round(float(v1.bmi.max()), 2)],
    n_age_gt_65=int(age_bad.sum()), n_bmi_gt_30=int(bmi_hi.sum()), n_bmi_lt_16=int(bmi_lo.sum()),
    n_any_outside=int((age_bad | bmi_hi | bmi_lo).sum()),
    frac_any_outside=round(float((age_bad | bmi_hi | bmi_lo).mean()), 4),
    n_copd=int(v1.has_copd.sum()), n_fibrosis=int(v1.has_pulmonary_fibrosis.sum()))

with open(os.path.join(HERE, 'f3_supplement.json'), 'w') as f:
    json.dump(OUT, f, indent=2)
for k, v in OUT['pilot_v2_ols_specs'].items():
    c = v['coef']
    print(f"{k:60s} n={v['n']} R2={v['r2']} copd={c['pulse_copd_condition']['beta']} "
          f"fib={c.get('pulse_fibrosis_condition', c.get('fib_only'))['beta']} "
          f"cxf={c.get('copd_and_fib', {}).get('beta')}")
print(json.dumps({k: v for k, v in OUT.items() if k != 'pilot_v2_ols_specs'}, indent=1))
