#!/usr/bin/env python3
"""
Frozen scorer for the defect-injection experiment (thresholds fixed 2026-11-30, before any defect run existed).
Calibration on the clean control only (data/pilot_grid_v22.csv, the 100 patients at severities 0.10-0.40): C4 and
C10 were first set at 0.05 and 0.5 mmHg; the clean run gave 0.044 and 0.70 (FiO2 0.30 drift, documented as benign
in the v2.2 facts), so both were set at about 1.5-2x the clean maximum (0.10 and 1.0 mmHg) before any defect run.

Applies the same checks, with the same thresholds, to every run (clean control and coded defect runs) and records the
ML metrics a modeller would normally look at. A check FLAGS a run when its statistic crosses the threshold.
Checks need only the run's CSV and manifest, as in the generator's own acceptance tests.

  C1 direction      PaCO2 rises from the FdO2-weaned reading (fdo2_21pct) to the first sweep step (sg_75pct)
                    in >= 95% of completed patients
  C2 dose-response  PaO2 falls at every FdO2 step (FdO2 1.0 -> 0.8 -> 0.6 -> 0.4 -> 0.21) in >= 95%, and PaCO2 is
                    higher with sweep off (sg_0pct) than at full sweep (fdo2_21pct) in >= 95%
  C3 range          every protocol-step PaO2 in 30-700 mmHg and full-support PaCO2 in 25-60 mmHg, in all patients
  C4 conservation   gas off: |prescribed outlet PO2 - venous PO2| <= 0.10 mmHg at every off-sweep checkpoint
  C5 distinctness   at each fixed entry severity, >= 20 distinct final off-sweep PaO2 values (4 decimals) per 25
  C6 round-trip     delivered FiO2 read back = set FiO2; engine COPD/fibrosis conditions = profile; patient model
                    'profile' (patient built from its own demographics)
  C7 bookkeeping    run settings equal the stated protocol (5-min steps; off-sweep readings at 15, 30, 60, 120 min)
                    and every recorded label equals the decannulation rule applied to the recorded final reading
  C8 errors         0 patients failed with an engine or actuation error
  C9 latent         a generator variable must not be recoverable from the trial response: CV R^2 of the recovery
                    class from the 7 first-sweep-step deltas < 0.20
  C10 settling      |PaO2 at 120 min - PaO2 at 60 min| <= 1.0 mmHg in all patients
ML metrics (no threshold is a check; an ML flag is CV AUC < 0.80): success rate; CV AUC of the reference model
(standardized logistic regression, 29 features, 5-fold stratified, seed 42); CV AUC of demographics only; best single
observed reading's AUC.
Usage: python3 experiments/defects/score_checklist.py RUN.csv [RUN2.csv ...] [--severities 0.10,0.20,0.30,0.40]
Writes RUN.score.json next to each CSV.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

VIT = ['spo2', 'pao2', 'paco2', 'ph', 'map', 'hr', 'rr']
ETI = {'aspiration': 0, 'covid': 1, 'pneumonia': 2, 'sepsis': 3, 'trauma': 4}
DEMO = ['age', 'sex', 'bsa', 'ards_severity', 'etiology', 'has_copd', 'has_pulmonary_fibrosis', 'days_on_ecmo']
FDO2 = ['bf_4_0L', 'fdo2_80pct', 'fdo2_60pct', 'fdo2_40pct', 'fdo2_21pct']
STEPS = FDO2 + ['sg_75pct', 'sg_50pct', 'sg_25pct', 'sg_0pct', 'trial_15min', 'trial_30min', 'trial_60min', 'trial_120min']
TH = {'C1': 0.95, 'C2': 0.95, 'C3_pao2': (30, 700), 'C3_paco2': (25, 60), 'C4': 0.10, 'C5': 20, 'C9': 0.20,
      'C10': 1.0, 'ML_auc': 0.80}


def features(d):
    X = pd.DataFrame(index=d.index)
    for c in DEMO:
        X[c] = d[c].map(ETI) if c == 'etiology' else d[c]
        X[c] = X[c].astype(float)
    for v in VIT:
        X[f'pre_{v}'] = d[f'fdo2_21pct_{v}'].astype(float)
        X[f'sw_{v}'] = d[f'sg_75pct_{v}'].astype(float)
        X[f'd_{v}'] = X[f'sw_{v}'] - X[f'pre_{v}']
    return X


def cv_auc(X, y):
    if y.nunique() < 2 or min(y.value_counts()) < 5:
        return None
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)), X, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=42), method='predict_proba')[:, 1]
    return float(roc_auc_score(y, p))


def score(path, severities):
    d = pd.read_csv(path, low_memory=False)
    man = json.load(open(path.replace('.csv', '.manifest.json')))
    if severities:
        d = d[d.entry_severity_override.round(4).isin(severities)].copy()
    comp = d[d.protocol_phase_reached == 'completed']
    out = {'run': os.path.basename(path), 'n_rows': int(len(d)), 'n_completed': int(len(comp)),
           'errors_in_manifest': man.get('errors'), 'checks': {}, 'ml': {}}
    C = out['checks']

    def put(name, stat, flag, detail):
        C[name] = {'statistic': stat, 'flag': bool(flag), 'detail': detail}

    if len(comp):
        r = float((comp.sg_75pct_paco2 > comp.fdo2_21pct_paco2).mean())
        put('C1 direction', round(r, 4), r < TH['C1'], 'share with PaCO2 rise at first sweep step')
        falls = np.all([comp[f'{a}_pao2'] > comp[f'{b}_pao2'] for a, b in zip(FDO2, FDO2[1:])], axis=0)
        rise = (comp.sg_0pct_paco2 > comp.fdo2_21pct_paco2)
        put('C2 dose-response', [round(float(falls.mean()), 4), round(float(rise.mean()), 4)],
            falls.mean() < TH['C2'] or rise.mean() < TH['C2'], 'PaO2 falls at every FdO2 step; PaCO2 higher off sweep')
        po2 = comp[[f'{s}_pao2' for s in STEPS]]
        lo, hi = TH['C3_pao2']
        clo, chi = TH['C3_paco2']
        ok = bool(((po2 >= lo) & (po2 <= hi)).all().all() and comp.bf_4_0L_paco2.between(clo, chi).all())
        put('C3 range', [round(float(po2.min().min()), 2), round(float(po2.max().max()), 2),
                         round(float(comp.bf_4_0L_paco2.min()), 2), round(float(comp.bf_4_0L_paco2.max()), 2)],
            not ok, 'PaO2 min/max over steps; full-support PaCO2 min/max')
        gaps = pd.concat([(comp[f'trial_{t}min_rx_po2'] - comp[f'trial_{t}min_pvo2']).abs() for t in (15, 30, 60, 120)], axis=1)
        g = float(gaps.max().max())
        put('C4 conservation', round(g, 4), g > TH['C4'], 'max |outlet - venous PO2| with gas off (mmHg)')
        dist = comp.groupby(comp.entry_severity_override.round(4)).trial_120min_pao2.apply(lambda s: s.round(4).nunique())
        put('C5 distinctness', {f'{k:g}': int(v) for k, v in dist.items()}, bool((dist < TH['C5']).any()),
            'distinct final off-sweep PaO2 per severity (of about 25)')
        s1 = (comp.trial_120min_pao2 - comp.trial_60min_pao2).abs()
        put('C10 settling', round(float(s1.max()), 4), s1.max() > TH['C10'], 'max |PaO2(120) - PaO2(60)| (mmHg)')
        X = features(comp)
        dl = X[[f'd_{v}' for v in VIT]]
        ok_rows = dl.notna().all(axis=1)
        if ok_rows.sum() >= 20:
            pr = cross_val_predict(LinearRegression(), dl[ok_rows], comp.recovery_rate[ok_rows].astype(float),
                                   cv=KFold(5, shuffle=True, random_state=42))
            yv = comp.recovery_rate[ok_rows].astype(float)
            r2 = float(1 - ((yv - pr) ** 2).sum() / ((yv - yv.mean()) ** 2).sum())
            put('C9 latent', round(r2, 4), r2 >= TH['C9'], 'CV R^2 of the recovery class from the 7 trial deltas')
    rb_ok = bool((np.abs(d.ambient_o2_fraction_readback - d.patient_fio2) < 1e-6).all())
    cond_ok = bool((d.pulse_copd_condition == d.has_copd).all() and (d.pulse_fibrosis_condition == d.has_pulmonary_fibrosis).all())
    model_ok = bool((d.pulse_patient_model == 'profile').all())
    put('C6 round-trip', [rb_ok, cond_ok, model_ok], not (rb_ok and cond_ok and model_ok),
        'FiO2 read-back; comorbidity conditions; own-profile patient model')
    eff = man.get('elso_effective') or {}
    sched_ok = float(eff.get('step_minutes', -1)) == 5.0 and list(eff.get('off_sweep_checkpoints_min', [])) == [15, 30, 60, 120]
    if len(comp):
        rule = ((comp.trial_120min_pao2 >= 70) & (comp.trial_120min_ph >= 7.25) & (comp.trial_120min_rr <= 28)).astype(int)
        lab_ok = bool((rule == comp.weaning_success.astype(int)).all())
    else:
        lab_ok = False
    put('C7 bookkeeping', [sched_ok, lab_ok], not (sched_ok and lab_ok), 'stated schedule; label = rule on final reading')
    errs = man.get('errors')
    put('C8 errors', errs, (errs or 0) > 0, 'engine or actuation errors')

    out['ml']['success_rate'] = round(float(d.weaning_success.mean()), 4) if len(d) else None
    if len(comp):
        X = features(comp)
        ok_rows = X.notna().all(axis=1)
        y = comp.weaning_success.astype(int)[ok_rows]
        auc = cv_auc(X[ok_rows], y)
        out['ml']['cv_auc_reference_model'] = None if auc is None else round(auc, 4)
        demo = cv_auc(X.loc[ok_rows, DEMO], y)
        out['ml']['cv_auc_demographics'] = None if demo is None else round(demo, 4)
        uni = {}
        for c in [f'{p}_{v}' for p in ('pre', 'sw') for v in VIT]:
            if y.nunique() == 2:
                a = roc_auc_score(y, X.loc[ok_rows, c])
                uni[c] = max(a, 1 - a)
        out['ml']['best_single_reading_auc'] = round(max(uni.values()), 4) if uni else None
        out['ml']['ml_flag'] = auc is not None and auc < TH['ML_auc']
    out['n_checks_flagging'] = int(sum(v['flag'] for v in C.values()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--severities', default=None)
    a = ap.parse_args()
    sev = [round(float(s), 4) for s in a.severities.split(',')] if a.severities else None
    for r in a.runs:
        o = score(r, sev)
        json.dump(o, open(r.replace('.csv', '.score.json'), 'w'), indent=1, default=str)
        print(f"{o['run']}: n={o['n_rows']} completed={o['n_completed']} flags={o['n_checks_flagging']}  ML={o['ml']}")
        for k, v in o['checks'].items():
            print(f"   {'FLAG' if v['flag'] else 'ok  '} {k}: {v['statistic']}")


if __name__ == '__main__':
    main()
