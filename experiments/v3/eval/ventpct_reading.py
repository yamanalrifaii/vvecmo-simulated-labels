#!/usr/bin/env python3
"""
Pre-specified reading of the ventilated full run with the pressure set per patient (PHASE0_REPORT.md, "Ventilated arm with
breath size scaled to body size", step 3, rules R1-R3, and "Ventilated arm, pressure control with the pressure set per
patient"; both written before any run). Stored data only.
Primary (R1-R3): on label_elso_sustained, the univariate AUC of entry severity vs that of predicted body weight (PBW),
each oriented so that it is >= 0.5, compared with the paired DeLong test (Paper 1's implementation,
experiments/v2_experiments.delong_p).
  R1 entry severity higher, p < 0.05: the fixed ventilator setting caused the body-size effect of the first ventilated arm
  R2 PBW higher, p < 0.05: the body-size effect persists with size-scaled breaths
  R3 otherwise: mixed, no causal statement
Descriptive (no rule): actuation (tidal volume vs target, pressures), read-backs, success, failure criteria and timing,
success by PBW quintile within entry-severity bins, CV AUC of severity / size / both, COPD coefficient, and the same
quantities for the fixed-pressure arm on the same patients (label agreement, cross-table).
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/ventpct_reading.py | tee experiments/v3/eval/ventpct_reading.stdout
Output: experiments/v3/eval/ventpct_reading.json
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments'), os.path.join(ROOT, 'experiments', 'v3', 'analysis')]
import v2_experiments as ve            # noqa: E402  Paper 1's DeLong and pipeline
import v3_first_analysis as fa         # noqa: E402  the logistic fit used for the COPD coefficients

PCT = 'data/v3/vv_ecmo_v3_ventpct_5000'
FIXED = 'data/v3/vv_ecmo_v3_vent_5000'
SEV_BINS = [0.0, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
CRIT = {'pao2_lt_70': 'PaO2 < 70', 'ph_lt_7_25': 'pH < 7.25', 'rr_gt_28': 'RR > 28'}


def P(rel):
    return os.path.join(ROOT, rel)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def pbw(sex, height):
    return np.where(sex == 1, 50.0, 45.5) + 0.91 * (height - 152.4)


def oriented(y, x):
    a = roc_auc_score(y, x)
    return (a, 1.0) if a >= 0.5 else (1 - a, -1.0)


def first_criteria(d):
    out = {}
    for _, r in d[d.label_elso_sustained == 0].iterrows():
        t = {k: r[f'ffs_{k}_min'] for k in CRIT if pd.notna(r[f'ffs_{k}_min'])}
        m = min(t.values())
        key = ' + '.join(CRIT[k] for k in CRIT if k in t and t[k] == m)
        out[key] = out.get(key, 0) + 1
    return out


def describe(d, y):
    size = pbw(d.sex.values, d.height.values)
    cv = StratifiedKFold(5, shuffle=True, random_state=42)

    def cvauc(Z):
        return float(roc_auc_score(y, cross_val_predict(ve.lr(), Z, y, cv=cv, method='predict_proba')[:, 1]))
    F = pd.DataFrame({'sev': d.entry_severity.values, 'pbw': size, 'weight': d.weight.values})
    sev = pd.cut(d.entry_severity, SEV_BINS + [1.0], right=False).astype(str).values
    q = pd.qcut(size, 5, labels=False)
    tab = pd.DataFrame({'y': y, 'q': q, 'sev': sev}).groupby(['sev', 'q']).y.mean().unstack()
    b, se = fa.logit(np.column_stack([d.entry_severity, d.has_copd, d.has_pulmonary_fibrosis]).astype(float), y.astype(float))
    lo, hi = b - 1.96 * se, b + 1.96 * se                 # as in v3_first_analysis.py section C
    return dict(n=int(len(y)), success=float(y.mean()), failures=int((y == 0).sum()),
                cv_auc=dict(severity=cvauc(F[['sev']]), size=cvauc(F[['pbw', 'weight']]), both=cvauc(F)),
                success_by_severity_x_pbw_quintile={s: {int(k): float(v) for k, v in r.items()} for s, r in tab.iterrows()},
                pbw_quintile_edges_kg=[float(v) for v in np.quantile(size, [0, .2, .4, .6, .8, 1])],
                copd_coef=dict(coef=float(b[2]), ci95=[float(lo[2]), float(hi[2])],
                               success_copd=float(y[d.has_copd == 1].mean()), success_no_copd=float(y[d.has_copd == 0].mean())))


def main():
    man = json.load(open(P(PCT + '.manifest.json')))
    assert sha(P(PCT + '.csv')) == man['output_sha256'], 'CSV does not match its manifest'
    d = pd.read_csv(P(PCT + '.csv'), low_memory=False).sort_values('patient_id').reset_index(drop=True)
    f = pd.read_csv(P(FIXED + '.csv'), low_memory=False).set_index('patient_id').loc[d.patient_id].reset_index()
    y = d.label_elso_sustained.astype(int).values
    size = pbw(d.sex.values, d.height.values)
    assert np.allclose(size, d.vent_pbw_kg.astype(float), atol=1e-3), 'PBW differs from the generator column'

    # primary reading R1-R3
    a_sev, s_sev = oriented(y, d.entry_severity.values)
    a_pbw, s_pbw = oriented(y, size)
    _, _, p = ve.delong_p(s_sev * d.entry_severity.values.astype(float), s_pbw * size.astype(float), y)
    if a_sev > a_pbw and p < 0.05:
        rule = 'R1: entry severity predicts the label better than PBW (p < 0.05): the fixed ventilator setting caused the body-size effect'
    elif a_pbw > a_sev and p < 0.05:
        rule = 'R2: PBW predicts the label better than entry severity (p < 0.05): the body-size effect persists with size-scaled breaths'
    else:
        rule = 'R3: no significant difference: mixed, no causal statement'
    out = dict(dataset=PCT + '.csv', sha256=man['output_sha256'], generator=man['config']['generator_sha256'],
               overrides=man['config']['overrides'],
               primary=dict(auc_entry_severity=a_sev, direction_entry_severity='higher fails' if s_sev < 0 else 'higher weans',
                            auc_pbw=a_pbw, direction_pbw='higher fails' if s_pbw < 0 else 'higher weans',
                            delong_p=p, reading=rule))
    # actuation and checks
    ratio = d.vent_vt_baseline_ratio.astype(float)
    pip = d.vent_pip_final_cmH2O.astype(float)
    out['actuation'] = dict(vt_ratio=dict(min=float(ratio.min()), median=float(ratio.median()), max=float(ratio.max())),
                            share_within_10pct=float((np.abs(ratio - 1) <= 0.10).mean()),
                            pip_final=dict(min=float(pip.min()), median=float(pip.median()), max=float(pip.max()),
                                           n_above_30=int((pip > 30).sum()), n_at_bound=int(((pip - 10) >= 40 - 1e-9).sum())),
                            readbacks_ok=int((d.readback_sweep_ok & d.readback_flow_ok & d.readback_fio2_ok &
                                              (d.readback_circuit_ok == 1)).sum()),
                            spearman_pip_pbw=float(pd.Series(pip).corr(pd.Series(size), method='spearman')))
    errs = pd.read_csv(P(PCT + '.errors.csv'))
    ferr = pd.read_csv(P(FIXED + '.errors.csv'))
    out['init_failures'] = dict(n=int(errs.patient_id.nunique()),
                                same_as_fixed_pressure_arm=sorted(errs.patient_id.unique()) == sorted(ferr.patient_id.unique()))
    out['failures'] = dict(first_criteria=first_criteria(d),
                           minutes_median=float(d.loc[y == 0, 'ff_elso_sustained_min'].median()),
                           minutes_iqr=[float(d.loc[y == 0, 'ff_elso_sustained_min'].quantile(q)) for q in (.25, .75)])
    out['per_patient_pressure'] = describe(d, y)
    yf = f.label_elso_sustained.astype(int).values
    out['fixed_pressure_same_patients'] = describe(f, yf)
    out['fixed_pressure_same_patients'].update(
        auc_entry_severity=oriented(yf, f.entry_severity.values)[0], auc_pbw=oriented(yf, size)[0])
    out['comparison'] = dict(agreement=float((y == yf).mean()), both_wean=int(((y == 1) & (yf == 1)).sum()),
                             per_patient_only=int(((y == 1) & (yf == 0)).sum()), fixed_only=int(((y == 0) & (yf == 1)).sum()),
                             neither=int(((y == 0) & (yf == 0)).sum()))
    print(json.dumps(out, indent=1, default=str))
    json.dump(out, open(os.path.join(HERE, 'ventpct_reading.json'), 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
