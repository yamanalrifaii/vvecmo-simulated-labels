#!/usr/bin/env python3
"""
Reading of pilot A, ventilated arm at FiO2 0.30 (PHASE0_REPORT.md, "Reviewer round (2026-11-04)", A; rules written
before the run). Pilot data/v3/pilot_vent_fio30_v3.csv; comparator data/v3/pilot_vent_circ10_v3.csv (FiO2 0.60, otherwise
identical). Read on the patients present in both. "PaO2-first": PaO2 < 70 is the earliest sustained ELSO criterion of a
failure (alone or tied).
  F1  PaO2-first in >= 10 failures and >= 10% of failures -> oxygen starts failures at FiO2 0.30
  F2  PaO2-first in <= 2 failures -> the failure type is ventilatory at both FiO2 values
  F3  otherwise -> partial; counts only
Descriptive: success overall and by severity, first criteria, labels changed and their direction, readiness failures
(median rule), baseline and off-sweep PaO2 medians, FiO2 read-back.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/checks/vent_fio2_reading.py
Output: experiments/v3/checks/vent_fio2_reading.json (+ .stdout via tee)
"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
CRIT = {'pao2_lt_70': 'PaO2 < 70', 'ph_lt_7_25': 'pH < 7.25', 'rr_gt_28': 'RR > 28'}


def first_criteria(d):
    out = {}
    for _, r in d[d.label_elso_sustained == 0].iterrows():
        t = {k: r[f'ffs_{k}_min'] for k in CRIT if pd.notna(r[f'ffs_{k}_min'])}
        m = min(t.values())
        key = ' + '.join(CRIT[k] for k in CRIT if k in t and t[k] == m)
        out[key] = out.get(key, 0) + 1
    return out


def summary(d, fio2):
    y = d.label_elso_sustained.astype(int)
    return dict(n=int(len(d)), success=float(y.mean()), failures=int((y == 0).sum()), first_criteria=first_criteria(d),
                success_by_severity={f'{s:.2f}': float(y[d.severity_override == s].mean())
                                     for s in sorted(d.severity_override.unique())},
                readiness_failures_med=int(d.fail_readiness_med.sum()),
                baseline_pao2_median=float(d.baseline_pao2_med.median()),
                off_125min_pao2_median=float(d.off_125min_pao2_med.median()),
                fio2_readback_ok=int((abs(d.baseline_fio2_readback - fio2) < 1e-4).sum()))


def main():
    t = pd.read_csv(os.path.join(ROOT, 'data/v3/pilot_vent_fio30_v3.csv'), low_memory=False)
    c = pd.read_csv(os.path.join(ROOT, 'data/v3/pilot_vent_circ10_v3.csv'), low_memory=False)
    both = sorted(set(t.patient_index) & set(c.patient_index))
    t = t.set_index('patient_index').loc[both].reset_index()
    c = c.set_index('patient_index').loc[both].reset_index()
    out = dict(patients=len(both), fio2_030=summary(t, 0.30), fio2_060=summary(c, 0.60))
    yt, yc = t.label_elso_sustained.values, c.label_elso_sustained.values
    out['labels_vs_fio2_060'] = dict(changed=int((yt != yc).sum()), wean_at_060_fail_at_030=int(((yc == 1) & (yt == 0)).sum()),
                                     fail_at_060_wean_at_030=int(((yc == 0) & (yt == 1)).sum()))
    fc, nf = out['fio2_030']['first_criteria'], out['fio2_030']['failures']
    n_pao2 = sum(v for k, v in fc.items() if 'PaO2' in k)
    out['pao2_first'] = dict(n=n_pao2, share_of_failures=(n_pao2 / nf) if nf else None)
    if n_pao2 >= 10 and nf and n_pao2 / nf >= 0.10:
        out['reading'] = f'F1: PaO2 first in {n_pao2} of {nf} failures: oxygen starts failures at FiO2 0.30'
    elif n_pao2 <= 2:
        out['reading'] = f'F2: PaO2 first in {n_pao2} of {nf} failures: the failure type is ventilatory at both FiO2 values'
    else:
        out['reading'] = f'F3: PaO2 first in {n_pao2} of {nf} failures: partial; counts only'
    # descriptive, added after the reading (2026-11-04): the PaO2-first failures at FiO2 0.30 and their fate at 0.60
    rows = []
    for i, r in t[t.label_elso_sustained == 0].iterrows():
        tt = {k: r[f'ffs_{k}_min'] for k in CRIT if pd.notna(r[f'ffs_{k}_min'])}
        if 'pao2_lt_70' in tt and tt['pao2_lt_70'] == min(tt.values()):
            cr = c.loc[i]
            rows.append(dict(patient=r.patient_id, severity=float(r.severity_override), minutes=float(tt['pao2_lt_70']),
                             with_rr=bool('rr_gt_28' in tt and tt['rr_gt_28'] == tt['pao2_lt_70']),
                             at_060='wean' if cr.label_elso_sustained == 1 else f"fail, RR at {cr.ffs_rr_gt_28_min} min"))
    out['descriptive_pao2_first_patients'] = rows
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, 'vent_fio2_reading.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
