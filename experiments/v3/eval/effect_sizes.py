#!/usr/bin/env python3
"""
Effect sizes and multiple-comparison correction for Paper 2 (reviewer point 8, 2026-11-04). Nothing here changes a
reading; it adds the size of each AUC difference that the paper tests, and Holm's correction for the descriptive DeLong
tests of Section VI.
  1. AUC differences with DeLong 95% CIs (Paper 1's DeLong, experiments/v2_experiments.py), oriented univariate AUCs:
     the pre-specified R1 test (per-patient pressure: entry severity vs PBW) and the post hoc fixed-pressure contrast
     (PBW vs entry severity).
  2. Holm's correction over the six DeLong p-values that Section VI reports (eval_summary.json; stored to 3 decimals, so
     0.0 is read as < 0.0005 and adjusted as 0.0005).
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/effect_sizes.py
Output: experiments/v3/eval/effect_sizes.json (+ .stdout via tee)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments'), HERE]
import v2_experiments as ve  # noqa: E402  Paper 1's DeLong (midranks)
from ventpct_reading import oriented, pbw  # noqa: E402

DATA = {'fixed pressure': 'data/v3/vv_ecmo_v3_vent_5000.csv', 'per-patient pressure': 'data/v3/vv_ecmo_v3_ventpct_5000.csv'}


def delong_diff(pa, pb, y):
    """AUC(pa) - AUC(pb), its DeLong SE, 95% CI and two-sided p (same estimator as ve.delong_p)."""
    order = np.argsort(-y)
    y = y[order]
    P = np.vstack([pa, pb])[:, order]
    m = int(y.sum())
    n = len(y) - m
    tx = np.array([ve._midrank(P[r, :m]) for r in range(2)])
    ty = np.array([ve._midrank(P[r, m:]) for r in range(2)])
    tz = np.array([ve._midrank(P[r]) for r in range(2)])
    aucs = (tz[:, :m].sum(1) - m * (m + 1) / 2) / (m * n)
    S = np.cov((tz[:, :m] - tx) / n) / m + np.cov(1 - (tz[:, m:] - ty) / m) / n
    se = float(np.sqrt(S[0, 0] + S[1, 1] - 2 * S[0, 1]))
    d = float(aucs[0] - aucs[1])
    return dict(auc_a=float(aucs[0]), auc_b=float(aucs[1]), diff=d, se=se, ci95=[d - 1.96 * se, d + 1.96 * se],
                p=float(2 * stats.norm.sf(abs(d / se))))


def holm(ps):
    """Holm step-down adjusted p-values, in the input order."""
    order = np.argsort(ps)
    adj, running = np.empty(len(ps)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj.tolist()


def main():
    out = {}
    for name, path in DATA.items():
        d = pd.read_csv(os.path.join(ROOT, path), low_memory=False)
        y = d.label_elso_sustained.astype(int).values
        sev, size = d.entry_severity.values.astype(float), pbw(d.sex.values, d.height.values)
        _, s_sev = oriented(y, sev)
        _, s_pbw = oriented(y, size)
        out[name] = dict(n=int(len(y)), severity_minus_pbw=delong_diff(s_sev * sev, s_pbw * size, y))

    e = json.load(open(os.path.join(HERE, 'eval_summary.json')))
    full = 'full support only'
    tests = [('E5 seed 3010, random forest vs logistic regression (per-patient pressure)',
              e['v3 ventilated, per-patient pressure']['e5']['Random forest']['p']),
             ('E8 full support vs first sweep step, spontaneous (medians)', e['v3 spontaneous']['e8'][f'rho0 | {full}']['p']),
             ('E8 same, fixed pressure (medians)', e['v3 ventilated']['e8'][f'rho0 | {full}']['p']),
             ('E8 same, fixed pressure (single samples)', e['sensitivity']['ventilated_last']['e8_rho0'][full]['p']),
             ('E8 same, per-patient pressure (medians)', e['v3 ventilated, per-patient pressure']['e8'][f'rho0 | {full}']['p']),
             ('E8 same, per-patient pressure (single samples)', e['sensitivity']['ventilated_pct_last']['e8_rho0'][full]['p'])]
    raw = [max(float(p), 0.0005) for _, p in tests]
    out['holm_section_vi'] = [dict(test=t, p_stored=float(p), p_holm=round(a, 4), significant_after_holm=bool(a < 0.05))
                              for (t, p), a in zip(tests, holm(raw))]
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, 'effect_sizes.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
