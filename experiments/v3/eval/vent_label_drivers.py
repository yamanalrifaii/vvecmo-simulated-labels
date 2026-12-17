#!/usr/bin/env python3
"""
POST HOC (2026-10-29, after the core evaluation; not in EVAL_PLAN.md). In the ventilated arm the 8 demographics reach CV
AUC 0.989 while the hidden entry severity reaches only 0.683, and full-support pH / PaCO2 decide the label (0.994). This
asks what the label tracks there: lung injury, or body size against fixed ventilator settings (one inspiratory pressure,
PEEP and circuit for every patient). Stored data only; the spontaneous arm is computed alongside for contrast.
  1  univariate oriented AUC of profile variables, including predicted body weight (PBW; ARDSNet formula) and BMI
  2  5-fold CV AUC (logistic regression, Paper 1's pipeline) of nested blocks: entry severity; + size (PBW, weight);
     + COPD and fibrosis; the 8 demographics
  3  what sets full-support PaCO2 (5-sample median): OLS R^2 of entry severity alone, size alone, both, both + COPD
  4  pre-ECMO tidal volume per kg PBW and minute ventilation per kg body weight, by label (medians)
  5  success by PBW quintile within entry-severity bins (fixed injury, varying size)
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/vent_label_drivers.py
Output: experiments/v3/eval/vent_label_drivers.json (+ .stdout via tee)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments'), HERE]
import v2_experiments as ve            # noqa: E402
import v3_experiments as v3            # noqa: E402

SEV_BINS = [0.0, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]


def oriented(y, x):
    a = roc_auc_score(y, np.asarray(x, float))
    return max(a, 1 - a)


def one(arm):
    d, X, y, _ = v3.load(arm, 'med')
    pbw = np.where(d.sex == 1, 50.0, 45.5) + 0.91 * (d.height - 152.4)
    F = pd.DataFrame({'entry_severity': d.entry_severity, 'pbw': pbw, 'weight': d.weight, 'height': d.height,
                      'bsa': d.bsa, 'bmi': d.weight / (d.height / 100) ** 2, 'sex': d.sex, 'age': d.age,
                      'has_copd': d.has_copd, 'has_pulmonary_fibrosis': d.has_pulmonary_fibrosis,
                      'ards_class': X.ards_severity}).astype(float)
    r = {'n': int(len(y)), 'success': float(y.mean())}
    r['uni_auc'] = {c: oriented(y, F[c]) for c in F}
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    def cvauc(Z):
        return float(roc_auc_score(y, cross_val_predict(ve.lr(), Z, y, cv=cv, method='predict_proba')[:, 1]))
    blocks = {'entry severity': ['entry_severity'], 'size (PBW, weight)': ['pbw', 'weight'],
              'entry severity + size': ['entry_severity', 'pbw', 'weight'],
              'entry severity + size + COPD + fibrosis': ['entry_severity', 'pbw', 'weight', 'has_copd',
                                                          'has_pulmonary_fibrosis']}
    r['cv_auc_blocks'] = {k: cvauc(F[c]) for k, c in blocks.items()}
    r['cv_auc_blocks']['8 demographics (Paper 1)'] = cvauc(X[ve.DEMO])
    fs = d.fs_paco2_med.values

    def r2(cols):
        m = LinearRegression().fit(F[cols], fs)
        return float(m.score(F[cols], fs))
    r['fs_paco2_r2'] = {'entry severity': r2(['entry_severity']), 'size (PBW, weight)': r2(['pbw', 'weight']),
                        'entry severity + size': r2(['entry_severity', 'pbw', 'weight']),
                        'entry severity + size + COPD + fibrosis': r2(['entry_severity', 'pbw', 'weight', 'has_copd',
                                                                       'has_pulmonary_fibrosis'])}
    r['fs_paco2_median_by_label'] = {int(k): float(np.median(fs[y == k])) for k in (0, 1)}
    vt_kg = d.baseline_vt_ml / pbw
    ve_kg = d.baseline_ve_lmin * 1000 / d.weight
    r['baseline'] = {f'label{k}': dict(vt_ml_per_kg_pbw=float(np.median(vt_kg[y == k])),
                                       ve_ml_min_per_kg=float(np.median(ve_kg[y == k])),
                                       paco2=float(np.median(d.baseline_paco2[y == k]))) for k in (0, 1)}
    r['uni_auc']['baseline_vt_per_kg_pbw'] = oriented(y, vt_kg)
    r['uni_auc']['baseline_ve_per_kg_weight'] = oriented(y, ve_kg)
    q = pd.qcut(pbw, 5, labels=False)
    sev = pd.cut(d.entry_severity, SEV_BINS + [1.0], right=False)
    tab = pd.DataFrame({'y': y, 'q': q, 'sev': sev.astype(str)}).groupby(['sev', 'q']).y.mean().unstack()
    r['success_by_severity_x_pbw_quintile'] = {s: {int(k): float(v) for k, v in row.items()} for s, row in tab.iterrows()}
    r['pbw_quintile_edges_kg'] = [float(v) for v in np.quantile(pbw, [0, .2, .4, .6, .8, 1])]
    return r


def main():
    out = {'note': 'post hoc; not in EVAL_PLAN.md', 'ventilated': one('ventilated'), 'spontaneous': one('spontaneous')}
    print(json.dumps(v3.nat(out), indent=1))
    json.dump(v3.nat(out), open(os.path.join(HERE, 'vent_label_drivers.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
