#!/usr/bin/env python3
"""
Gates P1-P3 for the size-scaled ventilated pilot, as written before any run (PHASE0_REPORT.md, "Ventilated arm with breath
size scaled to body size"). Stored data only.
  P1 actuation   baseline tidal volume (median of the 5 baseline samples) within +/-10% of 6 mL/kg PBW in >= 95% of patients
  P2 sanity      success (label_elso_sustained) >= 0.90 at severities 0.05 and 0.10 combined
  P3 not O2-only fewer than 90% of failures start with PaO2 < 70 (first sustained criterion)
Descriptive (no decision): success by severity beside the 10 + 10 pressure-control re-pilot on the same patients; first
criteria; failure timing; univariate AUC of PBW and of the severity grid (the grid design is not the full run's).
Optional argument 'pc' (2026-11-01): the per-patient pressure pilot (data/v3/pilot_vent_pct6_v3.csv, outputs in vent_pct/),
with the failure-count gate set by the user before that run: G1 >= 30 failures -> cloud run, read with R1-R3; G2 < 30 ->
conclude that the fixed pressure caused the ventilated failures and the body-size effect, no cloud run.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/checks/vent_vc_pilot_gates.py [pc]
Output: experiments/v3/checks/vent_vc/pilot_gates.json or vent_pct/pilot_gates.json (+ .stdout via tee)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'vc'
VC = os.path.join(ROOT, 'data', 'v3', 'pilot_vent_vc6_v3.csv' if MODE == 'vc' else 'pilot_vent_pct6_v3.csv')
OUTDIR = os.path.join(HERE, 'vent_vc' if MODE == 'vc' else 'vent_pct')
PC = os.path.join(ROOT, 'data', 'v3', 'pilot_vent_circ10_v3.csv')
CRIT = {'pao2_lt_70': 'PaO2 < 70', 'ph_lt_7_25': 'pH < 7.25', 'rr_gt_28': 'RR > 28'}


def first_criteria(d):
    out = {}
    for _, r in d[d.label_elso_sustained == 0].iterrows():
        t = {k: r[f'ffs_{k}_min'] for k in CRIT if pd.notna(r[f'ffs_{k}_min'])}
        m = min(t.values())
        key = ' + '.join(CRIT[k] for k in CRIT if k in t and t[k] == m)
        out[key] = out.get(key, 0) + 1
    return out


def main():
    vc = pd.read_csv(VC, low_memory=False)
    pc = pd.read_csv(PC, low_memory=False).set_index('patient_index')
    y = vc.label_elso_sustained.astype(int)
    sev = vc.severity_override.astype(float)
    ratio = vc.vent_vt_baseline_ratio.astype(float)
    p1 = float((np.abs(ratio - 1) <= 0.10).mean())
    low = sev.isin([0.05, 0.10])
    p2 = float(y[low].mean())
    fc = first_criteria(vc)
    n_fail = int((y == 0).sum())
    p3_share = (fc.get('PaO2 < 70', 0) / n_fail) if n_fail else 0.0
    gates = dict(P1_vt_within_10pct_share=p1, P1_pass=p1 >= 0.95, P2_success_sev_005_010=p2, P2_pass=p2 >= 0.90,
                 P3_pao2_first_share=p3_share, P3_pass=p3_share < 0.90)
    gates['all_pass'] = gates['P1_pass'] and gates['P2_pass'] and gates['P3_pass']
    if MODE == 'pc':
        gates['G_failures'] = n_fail
        gates['G_outcome'] = ('G1: >= 30 failures, run the cloud full run (read with R1-R3)' if n_fail >= 30 else
                              'G2: < 30 failures, fixed pressure caused the ventilated failures and the body-size effect; '
                              'no cloud run')
    pbw = vc.vent_pbw_kg.astype(float)
    desc = dict(n=int(len(vc)), success=float(y.mean()), failures=n_fail, first_criteria=fc,
                vt_ratio=dict(min=float(ratio.min()), median=float(ratio.median()), max=float(ratio.max())),
                minutes_to_failure_median=float(vc.loc[y == 0, 'ff_elso_sustained_min'].median()) if n_fail else None,
                success_by_severity={f'{s:.2f}': dict(this_pilot=float(y[sev == s].mean()),
                                                      pc_10_10=float(pc.loc[vc.patient_index[sev == s], 'label_elso_sustained'].mean()))
                                     for s in sorted(sev.unique())},
                labels_changed_vs_pc=int((y.values != pc.loc[vc.patient_index, 'label_elso_sustained'].values).sum()),
                auc_pbw=float(max(roc_auc_score(y, pbw), 1 - roc_auc_score(y, pbw))) if 0 < y.mean() < 1 else None,
                auc_severity_grid=float(max(roc_auc_score(y, sev), 1 - roc_auc_score(y, sev))) if 0 < y.mean() < 1 else None,
                errors_file_rows=len(pd.read_csv(VC.replace('.csv', '.errors.csv'))) if os.path.exists(VC.replace('.csv', '.errors.csv')) else 0)
    if 'vent_pip_final_cmH2O' in vc:
        pip = vc.vent_pip_final_cmH2O.astype(float)
        desc['pip_final_cmH2O'] = dict(min=float(pip.min()), median=float(pip.median()), max=float(pip.max()),
                                       n_above_30=int((pip > 30).sum()))
    out = dict(gates=gates, descriptive=desc)
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(OUTDIR, 'pilot_gates.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
