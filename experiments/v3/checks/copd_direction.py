#!/usr/bin/env python3
"""
COPD direction check (2026-10-25), stored data only. The v3 spontaneous-arm calibration fit gave COPD a positive
coefficient (+1.6: COPD patients wean more often at the same entry severity), while v2.2's dataset of record reports
success 0.551 with COPD vs 0.890 without (DATASET_OF_RECORD.md). Clinically COPD should make weaning harder.
Separates confounding from physiology:
  1. v2.2 full dataset: is COPD associated with higher entry severity? COPD effect with and without adjusting for severity.
  2. v2.2 Pilot A and the v3 pilot (same patients, severity fixed by the grid): COPD effect at fixed severity, with a
     95% CI (Wald, from the logistic Hessian) and counts in the transition zone.
  3. v3 mechanism: at severities 0.35 / 0.40, off-sweep gas exchange and ventilation for COPD vs non-COPD patients.
Usage (repo root): ~/pulse440/venv/bin/python -I experiments/v3/checks/copd_direction.py
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))


def logit_fit(X, y, names):
    X = np.column_stack([np.ones(len(X)), X])
    b = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ b))
        H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return {n: {'coef': round(float(c), 3), 'ci95': [round(float(c - 1.96 * s), 3), round(float(c + 1.96 * s), 3)]}
            for n, c, s in zip(['intercept'] + names, b, se)}


def by_cell(d, label):
    t = d.groupby(['entry_severity', 'has_copd'])[label].agg(['size', 'sum']).reset_index()
    return {f"{r.entry_severity:.2f}|copd={int(r.has_copd)}": f"{int(r['sum'])}/{int(r['size'])}" for _, r in t.iterrows()}


def main():
    out = {}
    full = pd.read_csv(os.path.join(ROOT, 'data/vv_ecmo_pulse_v22_5000.csv'))
    lab_full = 'label' if 'label' in full.columns else 'label_elso'
    for c in ('label_elso', 'weaning_success', 'success', 'label'):
        if c in full.columns:
            lab_full = c
            break
    s = full['entry_ards_severity']
    out['v22_full'] = {
        'label_column': lab_full,
        'success_copd': round(float(full.loc[full.has_copd == 1, lab_full].mean()), 3),
        'success_no_copd': round(float(full.loc[full.has_copd == 0, lab_full].mean()), 3),
        'entry_severity_median_copd': round(float(s[full.has_copd == 1].median()), 3),
        'entry_severity_median_no_copd': round(float(s[full.has_copd == 0].median()), 3),
        'unadjusted': logit_fit(full[['has_copd']].to_numpy(float), full[lab_full].to_numpy(float), ['copd']),
        'adjusted': logit_fit(full[['entry_ards_severity', 'has_copd', 'has_pulmonary_fibrosis']].to_numpy(float),
                              full[lab_full].to_numpy(float), ['severity', 'copd', 'fibrosis']),
    }
    v22 = pd.read_csv(os.path.join(ROOT, 'data/pilot_grid_v22.csv'))
    v22['entry_severity'] = v22['entry_ards_severity']
    lab22 = lab_full if lab_full in v22.columns else 'label'
    out['v22_pilotA'] = {'label_column': lab22,
                         'fit': logit_fit(v22[['entry_severity', 'has_copd', 'has_pulmonary_fibrosis']].to_numpy(float),
                                          v22[lab22].to_numpy(float), ['severity', 'copd', 'fibrosis']),
                         'cells_success_over_n': by_cell(v22[v22.entry_severity >= 0.25], lab22)}
    v3 = pd.concat([pd.read_csv(os.path.join(ROOT, 'data/v3/pilot_grid_v3.csv')),
                    pd.read_csv(os.path.join(ROOT, 'data/v3/pilot_ext_v3.csv'))])
    sp = v3[v3.arm == 'spontaneous']
    out['v3_spontaneous'] = {'fit': logit_fit(sp[['entry_severity', 'has_copd', 'has_pulmonary_fibrosis']].to_numpy(float),
                                              sp['label_elso_end'].to_numpy(float), ['severity', 'copd', 'fibrosis']),
                             'cells_success_over_n': by_cell(sp[(sp.entry_severity >= 0.3) & (sp.entry_severity <= 0.45)],
                                                             'label_elso_end')}
    mech = {}
    cols = ['baseline_pao2', 'baseline_paco2', 'baseline_ve_lmin', 'baseline_rr', 'baseline_vd_vt_clin',
            'off_5min_pao2', 'off_125min_pao2', 'off_125min_paco2', 'off_125min_ve_lmin', 'off_125min_rr',
            'off_125min_vt_ml', 'off_125min_co', 'off_125min_hr', 'off_125min_vd_vt_clin', 'off_125min_spo2']
    cols = [c for c in cols if c in sp.columns]
    for sev in (0.35, 0.40):
        g = sp[np.isclose(sp.entry_severity, sev)].groupby('has_copd')[cols].median().round(3)
        mech[f'{sev:.2f}'] = {f'copd={k}': v for k, v in g.to_dict(orient='index').items()}
    out['v3_mechanism_medians'] = mech
    json.dump(out, open(os.path.join(HERE, 'copd_direction.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
