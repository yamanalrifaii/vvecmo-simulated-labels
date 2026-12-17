#!/usr/bin/env python3
"""
Run C's column of Table IV and its curve in Fig. 1 (added 2026-11-17), on the 4,950 patients initialised in run C and in
all three earlier v3 arms (the population of its pre-specified reading, bmr_full_reading.py). The same quantities as the
other columns: success, agreement with v2.2, first sustained criterion, minutes to failure, COPD coefficient (logistic
fit of v3_first_analysis.py), oriented univariate AUCs of entry severity, PBW and BMI, and success in Fig. 1's
entry-severity bins (check_full_v3.py's bins).
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/configs_runc.py
Output: experiments/v3/eval/configs_runc.json (+ .stdout via tee)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments', 'v3', 'analysis'), HERE]
import v3_first_analysis as fa  # noqa: E402
from ventpct_reading import CRIT, oriented, pbw  # noqa: E402

RUN = 'data/v3/vv_ecmo_v3_ventpctbmr_5000.csv'
EARLIER = ('data/v3/vv_ecmo_v3_spont_5000.csv', 'data/v3/vv_ecmo_v3_vent_5000.csv', 'data/v3/vv_ecmo_v3_ventpct_5000.csv')
V22 = 'data/vv_ecmo_pulse_v22_5000.csv'
FIG1_BINS = [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]      # check_full_v3.py outcome.by_entry_severity


def P(rel):
    return os.path.join(ROOT, rel)


def main():
    d = pd.read_csv(P(RUN), low_memory=False).set_index('patient_id')
    ids = sorted(set(d.index).intersection(*(set(pd.read_csv(P(f), usecols=['patient_id']).patient_id) for f in EARLIER)))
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
    coef, se = fa.logit(np.column_stack([d.entry_severity, d.has_copd, d.has_pulmonary_fibrosis]).astype(float),
                        y.astype(float))
    sev = d.entry_severity.astype(float).values
    by_bin = {}
    for lo, hi in zip(FIG1_BINS[:-1], FIG1_BINS[1:]):            # labels as check_full_v3.json writes them
        m = (sev >= lo) & (sev < hi)
        by_bin[f'[{float(lo)}, {float(hi)})'] = dict(n=int(m.sum()), success=float(y[m].mean()))
    out = dict(patients=len(ids), success=float(y.mean()), failures=int((y == 0).sum()),
               agreement_with_v22=float((v22.weaning_success.astype(int).values == y).mean()),
               first_criteria=fc, minutes_to_failure_median=float(mins.median()),
               copd_coef=dict(coef=float(coef[2]), ci95=[float(coef[2] - 1.96 * se[2]), float(coef[2] + 1.96 * se[2])]),
               auc=dict(entry_severity=oriented(y, sev)[0], pbw=oriented(y, pbw(d.sex.values, d.height.values))[0],
                        bmi=oriented(y, (d.weight / (d.height / 100) ** 2).values)[0]),
               by_entry_severity=by_bin)
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, 'configs_runc.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
