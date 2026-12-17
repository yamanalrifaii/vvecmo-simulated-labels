#!/usr/bin/env python3
"""
Reading of run B, Pulse 4.3.2 with the v3 protocol (PHASE0_REPORT.md, "Reviewer round (2026-11-04)", B; rules written
before the run). Patients initialised in v2.2, v3 spontaneous and this run. Labels:
  A  v2.2 dataset (weaning_success)                         Pulse 4.3.2, v2.2 schedule and rule
  B1 this run, v2.2 rule (label_v22_rule)                   Pulse 4.3.2, v3 schedule
  B2 this run, sustained rule (label_elso_sustained)        Pulse 4.3.2, v3 schedule and rule
  C  v3 spontaneous (label_elso_sustained)                  Pulse 4.4.0 and its membrane device, v3 schedule and rule
A -> B1 schedule, B1 -> B2 label rule, B2 -> C engine plus device. Per step: success rates, paired disagreement and an
exact McNemar test.
  E1  disagreement(B2, C) > disagreement(A, B2) and |success(C) - success(B2)| > |success(B2) - success(A)|:
      engine plus device accounts for most of the v2.2 -> v3 change
  E2  both reversed: protocol plus label rule account for most
  E3  otherwise: mixed
Secondary (pre-specified): COPD coefficient at fixed entry severity in B2 (logistic fit of v3_first_analysis.py, as
Section V): negative with a 95% CI excluding 0 -> the protocol and label rule do not explain the COPD sign change.
Descriptive: failure types in B2; success by entry severity for A, B1, B2, C; final off-sweep PaO2 shift C - B2 (and
B2 - A) by entry-severity bin.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/v22e_full_reading.py
Output: experiments/v3/eval/v22e_full_reading.json (+ .stdout via tee)
"""
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments', 'v3', 'analysis')]
import v3_first_analysis as fa  # noqa: E402  the logistic fit used for the COPD coefficients

RUN = 'data/v3/vv_ecmo_v22e_5000'
V22 = 'data/vv_ecmo_pulse_v22_5000.csv'
SPONT = 'data/v3/vv_ecmo_v3_spont_5000.csv'
BINS = [0.0, 0.20, 0.25, 0.30, 0.35, 0.40]
CRIT = {'pao2_lt_70': 'PaO2 < 70', 'ph_lt_7_25': 'pH < 7.25', 'rr_gt_28': 'RR > 28'}


def P(rel):
    return os.path.join(ROOT, rel)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def step(x, y):
    """Paired comparison of two binary label vectors: success rates, disagreement, exact McNemar."""
    b = int(((x == 1) & (y == 0)).sum())          # wean -> fail
    c = int(((x == 0) & (y == 1)).sum())          # fail -> wean
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return dict(success_from=float(x.mean()), success_to=float(y.mean()), success_change=float(y.mean() - x.mean()),
                disagreement=float((x != y).mean()), changed=b + c, wean_to_fail=b, fail_to_wean=c, mcnemar_p=float(p))


def main():
    man = json.load(open(P(RUN + '.manifest.json')))
    assert sha(P(RUN + '.csv')) == man['output_sha256'], 'CSV does not match its manifest'
    b = pd.read_csv(P(RUN + '.csv'), low_memory=False).set_index('patient_id')
    a = pd.read_csv(P(V22), low_memory=False).set_index('patient_id')
    c = pd.read_csv(P(SPONT), low_memory=False).set_index('patient_id')
    ids = sorted(set(b.index) & set(a.index) & set(c.index))
    b, a, c = b.loc[ids], a.loc[ids], c.loc[ids]
    assert np.allclose(b.entry_severity.astype(float), c.entry_severity.astype(float)), 'entry severities differ'
    L = dict(A=a.weaning_success.astype(int).values, B1=b.label_v22_rule.astype(int).values,
             B2=b.label_elso_sustained.astype(int).values, C=c.label_elso_sustained.astype(int).values)
    out = dict(patients=len(ids), rows_this_run=int(len(b)), success={k: float(v.mean()) for k, v in L.items()},
               steps={'A->B1 schedule': step(L['A'], L['B1']), 'B1->B2 label rule': step(L['B1'], L['B2']),
                      'B2->C engine plus device': step(L['B2'], L['C']), 'A->B2 protocol plus rule': step(L['A'], L['B2']),
                      'A->C all': step(L['A'], L['C'])})
    d_ab2, d_b2c = out['steps']['A->B2 protocol plus rule'], out['steps']['B2->C engine plus device']
    dis_eng, dis_pro = d_b2c['disagreement'], d_ab2['disagreement']
    s_eng, s_pro = abs(d_b2c['success_change']), abs(d_ab2['success_change'])
    if dis_eng > dis_pro and s_eng > s_pro:
        out['reading'] = (f'E1: engine plus device {dis_eng:.4f} disagreement and {s_eng:.4f} success change vs protocol '
                          f'plus rule {dis_pro:.4f} and {s_pro:.4f}: engine plus device accounts for most of the change')
    elif dis_eng < dis_pro and s_eng < s_pro:
        out['reading'] = (f'E2: protocol plus rule {dis_pro:.4f} / {s_pro:.4f} vs engine plus device {dis_eng:.4f} / '
                          f'{s_eng:.4f}: protocol and label rule account for most')
    else:
        out['reading'] = f'E3: mixed (disagreement {dis_eng:.4f} vs {dis_pro:.4f}; success change {s_eng:.4f} vs {s_pro:.4f})'

    y = L['B2'].astype(float)
    coef, se = fa.logit(np.column_stack([b.entry_severity, b.has_copd, b.has_pulmonary_fibrosis]).astype(float), y)
    lo, hi = coef[2] - 1.96 * se[2], coef[2] + 1.96 * se[2]
    out['copd_B2'] = dict(coef=float(coef[2]), ci95=[float(lo), float(hi)],
                          reading=('negative, CI excludes 0: the protocol and label rule do not explain the COPD sign '
                                   'change' if hi < 0 else 'positive, CI excludes 0: they do' if lo > 0
                                   else 'CI includes 0: not determined'))

    fc = {}
    for _, r in b[b.label_elso_sustained == 0].iterrows():
        t = {k: r[f'ffs_{k}_min'] for k in CRIT if pd.notna(r[f'ffs_{k}_min'])}
        m = min(t.values())
        key = ' + '.join(CRIT[k] for k in CRIT if k in t and t[k] == m)
        fc[key] = fc.get(key, 0) + 1
    bins = pd.cut(b.entry_severity.astype(float), BINS, right=False).astype(str).values
    shift_eng = c.off_125min_pao2.astype(float).values - b.off_125min_pao2.astype(float).values
    shift_pro = b.off_125min_pao2.astype(float).values - a.trial_120min_pao2.astype(float).values
    out['descriptive'] = dict(
        failures_B2=int((L['B2'] == 0).sum()), first_criteria_B2=fc,
        success_by_entry_severity={k: {bn: float(v[bins == bn].mean()) for bn in sorted(set(bins))} for k, v in L.items()},
        final_offsweep_pao2_shift_C_minus_B2=dict(median=float(np.median(shift_eng)),
                                                  iqr=[float(np.quantile(shift_eng, .25)), float(np.quantile(shift_eng, .75))],
                                                  by_bin={bn: float(np.median(shift_eng[bins == bn])) for bn in sorted(set(bins))}),
        final_offsweep_pao2_shift_B2_minus_A=dict(median=float(np.median(shift_pro)),
                                                  iqr=[float(np.quantile(shift_pro, .25)), float(np.quantile(shift_pro, .75))]))
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, 'v22e_full_reading.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
