#!/usr/bin/env python3
"""
Reading of the metabolic test (PHASE0_REPORT.md, "Testing the metabolic explanation"; rules written before any run).
Pilot: data/v3/pilot_vent_pct6_bmrpbw_v3.csv (per-patient pressure, metabolic rate from PBW); comparator:
data/v3/pilot_vent_pct6_v3.csv (per-patient pressure, metabolic rate from actual weight; same 199 patients).
  fewer than 30 failures: AUC not read; failures and BMI by label reported
  M1 BMI AUC <= 0.65: the weight-for-height effect comes from the metabolic rate computed from actual weight
  M2 BMI AUC >= 0.80: the metabolic explanation is not supported
  M3 otherwise: partial, no causal statement
(BMI AUC = oriented univariate AUC against label_elso_sustained.) Descriptive: actuation (metabolic and tidal-volume
read-backs), success, first criteria, AUC of the severity grid, PBW and weight / PBW, labels changed vs the comparator.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/checks/bmr_pilot_reading.py
Output: experiments/v3/checks/bmr/pilot_reading.json (+ .stdout via tee)
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
CRIT = {'pao2_lt_70': 'PaO2 < 70', 'ph_lt_7_25': 'pH < 7.25', 'rr_gt_28': 'RR > 28'}


def oriented(y, x):
    if y.min() == y.max():
        return None
    a = roc_auc_score(y, np.asarray(x, float))
    return float(max(a, 1 - a))


def summary(d):
    y = d.label_elso_sustained.astype(int).values
    pbw = np.where(d.sex == 1, 50.0, 45.5) + 0.91 * (d.height - 152.4)
    bmi = d.weight / (d.height / 100) ** 2
    fc = {}
    for _, r in d[d.label_elso_sustained == 0].iterrows():
        t = {k: r[f'ffs_{k}_min'] for k in CRIT if pd.notna(r[f'ffs_{k}_min'])}
        m = min(t.values())
        key = ' + '.join(CRIT[k] for k in CRIT if k in t and t[k] == m)
        fc[key] = fc.get(key, 0) + 1
    return dict(n=int(len(y)), success=float(y.mean()), failures=int((y == 0).sum()), first_criteria=fc,
                auc_bmi=oriented(y, bmi), auc_weight_over_pbw=oriented(y, d.weight / pbw),
                auc_severity_grid=oriented(y, d.severity_override.astype(float)), auc_pbw=oriented(y, pbw),
                bmi_median_by_label={int(k): float(np.median(bmi[y == k])) for k in (0, 1) if (y == k).any()})


def main():
    t_all = pd.read_csv(os.path.join(ROOT, 'data/v3/pilot_vent_pct6_bmrpbw_v3.csv'), low_memory=False).sort_values('patient_index')
    c_all = pd.read_csv(os.path.join(ROOT, 'data/v3/pilot_vent_pct6_v3.csv'), low_memory=False)
    # the rule compares the same patients: initialisation failed for a different patient in each pilot (VV_0083 here,
    # VV_0047 in the comparator), so both are read on the patients present in both
    both = sorted(set(t_all.patient_index) & set(c_all.patient_index))
    t = t_all[t_all.patient_index.isin(both)]
    c = c_all.set_index('patient_index').loc[t.patient_index]
    out = dict(patients=dict(shared=len(both), only_in_test=sorted(set(t_all.patient_index) - set(both)),
                             only_in_comparator=sorted(set(c_all.patient_index) - set(both))),
               test=summary(t), comparator=summary(c.reset_index()), test_all_rows=summary(t_all))
    out['actuation'] = dict(bmr_readback_ratio=dict(min=float(t.bmr_readback_ratio.min()), max=float(t.bmr_readback_ratio.max())),
                            vt_ratio=dict(min=float(t.vent_vt_baseline_ratio.min()), median=float(t.vent_vt_baseline_ratio.median()),
                                          max=float(t.vent_vt_baseline_ratio.max())),
                            bmr_set_over_actual=dict(min=float((t.bmr_set_kcal_day / t.bmr_actual_weight_kcal_day).min()),
                                                     max=float((t.bmr_set_kcal_day / t.bmr_actual_weight_kcal_day).max())))
    yt, yc = t.label_elso_sustained.values, c.label_elso_sustained.values
    out['labels_vs_comparator'] = dict(changed=int((yt != yc).sum()), fail_to_wean=int(((yc == 0) & (yt == 1)).sum()),
                                       wean_to_fail=int(((yc == 1) & (yt == 0)).sum()))
    # descriptive: who switched from fail (comparator) to wean (metabolic rate from PBW)
    wp = (t.weight / (np.where(t.sex == 1, 50.0, 45.5) + 0.91 * (t.height - 152.4))).values
    sw = (yc == 0) & (yt == 1)
    out['switched_fail_to_wean'] = dict(n=int(sw.sum()), weight_over_pbw_median=float(np.median(wp[sw])),
                                        others_weight_over_pbw_median=float(np.median(wp[~sw])),
                                        share_in_heaviest_two_quintiles=float(np.mean(wp[sw] >= np.quantile(wp, 0.6))))
    n_fail, a = out['test']['failures'], out['test']['auc_bmi']
    if n_fail < 30:
        out['reading'] = f'fewer than 30 failures ({n_fail}): AUC not read (rules M1-M3 not applied)'
    elif a <= 0.65:
        out['reading'] = f'M1: BMI AUC {a:.3f} <= 0.65: the weight-for-height effect comes from the metabolic rate computed from actual weight'
    elif a >= 0.80:
        out['reading'] = f'M2: BMI AUC {a:.3f} >= 0.80: the metabolic explanation is not supported'
    else:
        out['reading'] = f'M3: BMI AUC {a:.3f} between 0.65 and 0.80: partial; no causal statement'
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, 'bmr', 'pilot_reading.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
