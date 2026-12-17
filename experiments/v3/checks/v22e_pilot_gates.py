#!/usr/bin/env python3
"""
Gates of run B's laptop pilot (Pulse 4.3.2 with the v3 protocol; PHASE0_REPORT.md, "Reviewer round (2026-11-04)", B;
written before the pilot ran).
  B-G1 actuation: FiO2 read-back 0.30 in every row; no engine error other than initialisation (errors file)
  B-G2 equivalence: with v2.2's schedule (v22_schedule=1), the first 16 pilot patients reproduce the labels of
       data/pilot_grid_v22.csv (label_v22_rule vs weaning_success); numeric differences of matching readings reported
  B-G3 sanity: success (label_elso_sustained) >= 0.90 at entry severities 0.05 and 0.10 combined
Descriptive (no decision; the decision is on the full run): success by severity under the v2.2 rule (B1) and the
sustained rule (B2), beside the v2.2 pilot (A) and the v3 spontaneous pilot (C) on the same patients, and paired
disagreement between them.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/checks/v22e_pilot_gates.py
Output: experiments/v3/checks/v22e/pilot_gates.json (+ .stdout via tee)
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT = os.path.join(HERE, 'v22e')
PILOT, EQUIV = 'data/v3/pilot_v22e_v3', 'data/v3/checks_v22e/equiv_v22sched'
# (v3-style reading, v2.2 column prefix): full support, end of FdO2 wean, sweep 3 and 1 L/min, 5 and 125 min off sweep
MAP = {'fs': 'bf_4_0L', 'fdo2_21': 'fdo2_21pct', 'sg_3': 'sg_75pct', 'sg_1': 'sg_25pct', 'off_5min': 'sg_0pct',
       'off_125min': 'trial_120min'}


def P(rel):
    return os.path.join(ROOT, rel)


def by_sev(d, col):
    return {f'{s:.2f}': float(d.loc[d.severity_override == s, col].mean()) for s in sorted(d.severity_override.unique())}


def main():
    os.makedirs(OUT, exist_ok=True)
    b = pd.read_csv(P(PILOT + '.csv'), low_memory=False).sort_values('patient_index')
    out = {'pilot_rows': int(len(b))}
    err = P(PILOT + '.errors.csv')
    errs = pd.read_csv(err) if os.path.exists(err) else pd.DataFrame(columns=['patient_id', 'error'])
    non_init = errs[~errs.error.astype(str).str.contains('initialize_engine failed')]
    out['B-G1'] = dict(fio2_readback_ok=int(b.readback_fio2_ok.sum()), rows=int(len(b)), errors=errs.patient_id.tolist(),
                       non_initialisation_errors=non_init.patient_id.tolist(),
                       passed=bool(b.readback_fio2_ok.sum() == len(b) and len(non_init) == 0))

    e = pd.read_csv(P(EQUIV + '.csv'), low_memory=False).set_index('patient_id').sort_index()
    v22 = pd.read_csv(P('data/pilot_grid_v22.csv'), low_memory=False).set_index('patient_id').loc[e.index]
    same = (e.label_v22_rule.astype(int) == v22.weaning_success.astype(int))
    diffs = {}
    for k3, k2 in MAP.items():
        for v in ('pao2', 'paco2', 'ph', 'rr'):
            a, c = e[f'{k3}_{v}'].astype(float), v22[f'{k2}_{v}'].astype(float)
            diffs[f'{k3}_{v}'] = float(np.nanmax(np.abs(a - c)))
    out['B-G2'] = dict(patients=e.index.tolist(), labels_identical=int(same.sum()), n=int(len(e)),
                       differing=e.index[~same].tolist(), max_abs_diff_by_reading=diffs,
                       baseline_pao2_max_abs_diff=float(np.max(np.abs(e.baseline_pao2.astype(float) -
                                                                      v22.baseline_pao2.astype(float)))),
                       passed=bool(same.all()))

    low = b[b.severity_override.isin([0.05, 0.10])]
    out['B-G3'] = dict(n=int(len(low)), success=float(low.label_elso_sustained.mean()),
                       passed=bool(low.label_elso_sustained.mean() >= 0.90))
    out['all_passed'] = out['B-G1']['passed'] and out['B-G2']['passed'] and out['B-G3']['passed']

    # descriptive: the decomposition on the pilot patients present in all three pilots
    a = pd.read_csv(P('data/pilot_grid_v22.csv'), low_memory=False).set_index('patient_id')   # v2.2 has no patient_index
    c = pd.read_csv(P('data/v3/pilot_grid_v3.csv'), low_memory=False)
    c = c[c.arm == 'spontaneous'].set_index('patient_id')
    ids = sorted(set(b.patient_id) & set(a.index) & set(c.index))
    bb = b.set_index('patient_id').loc[ids]
    lab = dict(A_v22=a.loc[ids, 'weaning_success'].astype(int).values, B1_v22_rule=bb.label_v22_rule.astype(int).values,
               B2_sustained=bb.label_elso_sustained.astype(int).values,
               C_v3_spontaneous=c.loc[ids, 'label_elso_sustained'].astype(int).values)
    sev = bb.severity_override.values
    out['descriptive'] = dict(
        patients=len(ids),
        success={k: float(v.mean()) for k, v in lab.items()},
        success_by_severity={k: {f'{s:.2f}': float(v[sev == s].mean()) for s in sorted(set(sev))} for k, v in lab.items()},
        disagreement={f'{x} vs {y}': float((lab[x] != lab[y]).mean()) for x, y in
                      (('A_v22', 'B1_v22_rule'), ('B1_v22_rule', 'B2_sustained'), ('B2_sustained', 'C_v3_spontaneous'),
                       ('A_v22', 'B2_sustained'), ('A_v22', 'C_v3_spontaneous'))})
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(OUT, 'pilot_gates.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
