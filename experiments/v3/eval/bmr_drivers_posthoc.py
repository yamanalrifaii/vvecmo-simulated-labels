#!/usr/bin/env python3
"""
POST HOC (2026-11-08, after run C's pre-registered reading): what drives the label in run C (metabolic rate from PBW,
pressure set per patient)? Paper 1's core output listed age among the strongest single variables (oriented AUC 0.922),
above entry severity (0.735, the Q-B comparison of the pre-registered reading). This compares oriented univariate AUCs of
the patient characteristics in all four v3 configurations on the 4,950 patients present in all of them, gives success
by age band in run C, and the set metabolic rate's AUC. Pulse's Harris-Benedict basal metabolic rate has an age term
(SetupPatient.cpp 768-772: men -5.677 kcal/d per year, women -4.330); the breaths are sized from PBW, which has none.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/bmr_drivers_posthoc.py
Output: experiments/v3/eval/bmr_drivers_posthoc.json (+ .stdout via tee)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
from ventpct_reading import oriented, pbw  # noqa: E402

ARMS = {'spontaneous': 'data/v3/vv_ecmo_v3_spont_5000.csv', 'fixed pressure': 'data/v3/vv_ecmo_v3_vent_5000.csv',
        'pressure per patient': 'data/v3/vv_ecmo_v3_ventpct_5000.csv',
        'metabolic rate from PBW': 'data/v3/vv_ecmo_v3_ventpctbmr_5000.csv'}


def main():
    d = {k: pd.read_csv(os.path.join(ROOT, v), low_memory=False).set_index('patient_id') for k, v in ARMS.items()}
    ids = sorted(set.intersection(*(set(x.index) for x in d.values())))
    out = {'patients': len(ids), 'auc': {}}
    for k, x in d.items():
        x = x.loc[ids]
        y = x.label_elso_sustained.astype(int).values
        size = pbw(x.sex.values, x.height.values)
        feats = {'entry_severity': x.entry_severity, 'age': x.age, 'pbw': size, 'bmi': x.weight / (x.height / 100) ** 2,
                 'weight_over_pbw': x.weight / size, 'weight': x.weight, 'height': x.height, 'sex': x.sex,
                 'has_copd': x.has_copd, 'has_pulmonary_fibrosis': x.has_pulmonary_fibrosis}
        out['auc'][k] = {}
        for f, v in feats.items():
            a, s = oriented(y, np.asarray(v, float))
            out['auc'][k][f] = dict(auc=float(a), direction='higher weans' if s > 0 else 'higher fails')
    c = d['metabolic rate from PBW'].loc[ids]
    yc = c.label_elso_sustained.astype(int)
    bands = pd.cut(c.age, [17, 30, 40, 50, 60, 66], labels=['18-30', '31-40', '41-50', '51-60', '61-65'])
    out['run_c_success_by_age'] = {str(b): dict(n=int((bands == b).sum()), success=float(yc[bands == b].mean()))
                                   for b in bands.cat.categories}
    a, s = oriented(yc.values, c.bmr_set_kcal_day.astype(float).values)
    out['run_c_auc_set_metabolic_rate'] = dict(auc=float(a), direction='higher weans' if s > 0 else 'higher fails')
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, 'bmr_drivers_posthoc.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
