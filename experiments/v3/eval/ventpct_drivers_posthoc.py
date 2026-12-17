#!/usr/bin/env python3
"""
POST HOC (2026-11-03, after the pre-specified reading in ventpct_reading.json gave R1). In the per-patient-pressure arm,
PBW alone no longer predicts the label (AUC 0.511), but PBW with actual weight does (CV AUC 0.871) while entry severity
reaches 0.609. This asks whether weight for height (breaths scaled to height, CO2 production to body mass) now drives the
label. Same arm vs the fixed-pressure arm, same patients. Stored data only; no decision rests on it.
  1  univariate oriented AUC: entry severity, PBW, weight, BMI, weight / PBW, height, sex, age, COPD, fibrosis
  2  5-fold CV AUC (Paper 1's logistic pipeline): severity; PBW; weight; BMI; weight / PBW; severity + weight / PBW;
     8 demographics
  3  success by quintile of weight / PBW within entry-severity bins
  4  pre-ECMO PaCO2 and minute ventilation per kg weight by label
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/ventpct_drivers_posthoc.py
Output: experiments/v3/eval/ventpct_drivers_posthoc.json (+ .stdout via tee)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments'), HERE]
import v2_experiments as ve            # noqa: E402
import v3_experiments as v3            # noqa: E402

ARMS = {'per-patient pressure': 'data/v3/vv_ecmo_v3_ventpct_5000.csv', 'fixed pressure': 'data/v3/vv_ecmo_v3_vent_5000.csv'}
SEV_BINS = [0.0, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]


def oriented(y, x):
    a = roc_auc_score(y, np.asarray(x, float))
    return max(a, 1 - a)


def one(path):
    d = pd.read_csv(os.path.join(ROOT, path), low_memory=False).sort_values('patient_id').reset_index(drop=True)
    y = d.label_elso_sustained.astype(int).values
    pbw = np.where(d.sex == 1, 50.0, 45.5) + 0.91 * (d.height - 152.4)
    F = pd.DataFrame({'entry_severity': d.entry_severity, 'pbw': pbw, 'weight': d.weight,
                      'bmi': d.weight / (d.height / 100) ** 2, 'weight_over_pbw': d.weight / pbw, 'height': d.height,
                      'sex': d.sex, 'age': d.age, 'has_copd': d.has_copd,
                      'has_pulmonary_fibrosis': d.has_pulmonary_fibrosis}).astype(float)
    r = {'n': int(len(y)), 'success': float(y.mean())}
    r['uni_auc'] = {c: oriented(y, F[c]) for c in F}
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    def cvauc(Z):
        return float(roc_auc_score(y, cross_val_predict(ve.lr(), Z, y, cv=cv, method='predict_proba')[:, 1]))
    X = v3.load('ventilated', 'med')[1] if 'vent_5000' in path else None
    blocks = {'entry severity': ['entry_severity'], 'PBW': ['pbw'], 'weight': ['weight'], 'BMI': ['bmi'],
              'weight / PBW': ['weight_over_pbw'], 'entry severity + weight / PBW': ['entry_severity', 'weight_over_pbw'],
              'PBW + weight': ['pbw', 'weight']}
    r['cv_auc'] = {k: cvauc(F[c]) for k, c in blocks.items()}
    q = pd.qcut(F.weight_over_pbw, 5, labels=False)
    sev = pd.cut(d.entry_severity, SEV_BINS + [1.0], right=False).astype(str)
    tab = pd.DataFrame({'y': y, 'q': q, 'sev': sev}).groupby(['sev', 'q']).y.mean().unstack()
    r['success_by_severity_x_weight_over_pbw_quintile'] = {s: {int(k): float(v) for k, v in row.items()}
                                                           for s, row in tab.iterrows()}
    r['weight_over_pbw_quintile_edges'] = [float(v) for v in np.quantile(F.weight_over_pbw, [0, .2, .4, .6, .8, 1])]
    ve_kg = d.baseline_ve_lmin * 1000 / d.weight
    r['baseline_by_label'] = {f'label{k}': dict(paco2=float(np.median(d.baseline_paco2[y == k])),
                                                ve_ml_min_per_kg=float(np.median(ve_kg[y == k])),
                                                weight_over_pbw=float(np.median(F.weight_over_pbw[y == k])))
                              for k in (0, 1)}
    return r


def main():
    out = {'note': 'post hoc; not part of the pre-specified reading'}
    out.update({k: one(p) for k, p in ARMS.items()})
    print(json.dumps(v3.nat(out), indent=1))
    json.dump(v3.nat(out), open(os.path.join(HERE, 'ventpct_drivers_posthoc.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
