#!/usr/bin/env python3
"""
First analysis of the v3 full runs (2026-10-28), stored data only.
Inputs: v2.2 dataset of record; v3 spontaneous and ventilated full runs (downloaded from the box, unpacked under x/).
Labels: v3 = label_elso_sustained (v3.1-sustained rule), v2.2 = weaning_success. Off-sweep final reading: v3 off_125min,
v2.2 trial_120min (taken 125 min after switch-off; FACTS.md section 6).
  A  engines, spontaneous arm vs v2.2 (same patients and entry severities): agreement, final PaO2 shift, success by severity
  B  arms, spontaneous vs ventilated (same patients): cross-table, success by severity, ventilated failure timing
  C  COPD direction at fixed severity (logistic: severity, COPD, fibrosis) in v2.2, v3 spontaneous, v3 ventilated
  D  initialisation failures (27) vs the rest: profile, permutation tests (10,000, seed 0)
  E  Paper 1 C2 lessons: best single pre-challenge reading (oriented univariate AUC; best-cutoff accuracy, in sample) and the
     trial response (first sweep step deltas) without and with sourced measurement noise at lambda = 1 (Paper 1 sigma_1:
     PaCO2 max(5 mmHg, 8%)/1.96, pH 0.04/1.96, RR 3.15/1.96, PaO2 max(15 mmHg, 15%)/1.96; FACTS.md E4), 5 repetitions
  F  ventilated arm: pre-challenge sweep-wean failures on the median rule, and what trips them
Usage (repo root): ~/pulse440/venv/bin/python -I experiments/v3/analysis/v3_first_analysis.py
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
SP = os.path.join(ROOT, 'data/v3/from_box/full_spont_2026-10-26/x/data/v3/vv_ecmo_v3_spont_5000')
VE = os.path.join(ROOT, 'data/v3/from_box/full_vent_2026-10-28/x/data/v3/vv_ecmo_v3_vent_5000')
SEV_BINS = [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 1.0]


def auc(score, y):
    """Rank (Mann-Whitney) AUC of score for y = 1, ties averaged."""
    s = pd.Series(np.asarray(score, float)); y = np.asarray(y, int)
    r = s.rank().to_numpy(); n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def oriented(a):
    return max(a, 1 - a)


def best_cut_acc(x, y):
    x = np.asarray(x, float); y = np.asarray(y, int); o = np.argsort(x); xs, ys = x[o], y[o]
    best = 0.0
    for direction in (1, -1):
        yy = ys if direction == 1 else ys[::-1]
        c1 = np.concatenate([[0], np.cumsum(yy)]); n = len(yy); tot1 = yy.sum()
        k = np.arange(n + 1)                     # first k predicted 0, rest predicted 1
        acc = ((k - c1) + (tot1 - c1)) / n
        best = max(best, float(acc.max()))
    return best


def logit(X, y):
    X = np.column_stack([np.ones(len(X)), X]); b = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ b)); H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(X.shape[1])
        s = np.linalg.solve(H, X.T @ (y - p)); b += s
        if np.abs(s).max() < 1e-10:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return b, se


def perm_p(x, g, stat, n=10000, seed=0):
    rng = np.random.default_rng(seed); x = np.asarray(x, float); g = np.asarray(g, bool)
    obs = stat(x[g]) - stat(x[~g]); cnt = 0
    for _ in range(n):
        gg = rng.permutation(g)
        cnt += abs(stat(x[gg]) - stat(x[~gg])) >= abs(obs) - 1e-12
    return float(obs), float((cnt + 1) / (n + 1))


def by_sev(df, lab, sev='entry_severity'):
    c = pd.cut(df[sev], SEV_BINS, right=False)
    g = df.groupby(c, observed=True)[lab].agg(['size', 'mean'])
    return {str(k): {'n': int(v['size']), 'success': round(float(v['mean']), 3)} for k, v in g.iterrows()}


def main():
    v22 = pd.read_csv(os.path.join(ROOT, 'data/vv_ecmo_pulse_v22_5000.csv'))
    sp, ve = pd.read_csv(SP + '.csv'), pd.read_csv(VE + '.csv')
    er = pd.read_csv(SP + '.errors.csv').drop_duplicates('patient_id')
    out = {}

    # A: engines
    m = sp.merge(v22[['patient_id', 'weaning_success', 'trial_120min_pao2', 'entry_ards_severity']], on='patient_id')
    d = m.off_125min_pao2 - m.trial_120min_pao2
    out['A_engines'] = {
        'n': len(m), 'success_v22': round(float(m.weaning_success.mean()), 4), 'success_v3': round(float(m.label_elso_sustained.mean()), 4),
        'agreement': round(float((m.weaning_success == m.label_elso_sustained).mean()), 4),
        'v22_fail_v3_wean': int(((m.weaning_success == 0) & (m.label_elso_sustained == 1)).sum()),
        'v22_wean_v3_fail': int(((m.weaning_success == 1) & (m.label_elso_sustained == 0)).sum()),
        'final_pao2_v3_minus_v22': {'median': round(float(d.median()), 2), 'q25': round(float(d.quantile(.25)), 2),
                                    'q75': round(float(d.quantile(.75)), 2), 'share_higher': round(float((d > 0).mean()), 3)},
        'by_severity_v22': by_sev(m.assign(s=m.weaning_success), 's'), 'by_severity_v3': by_sev(m, 'label_elso_sustained')}

    # B: arms
    b = sp.merge(ve, on='patient_id', suffixes=('_s', '_v'))
    ls, lv = b.label_elso_sustained_s, b.label_elso_sustained_v
    f = ve[ve.label_elso_sustained == 0]
    out['B_arms'] = {'n': len(b), 'success_spont': round(float(ls.mean()), 4), 'success_vent': round(float(lv.mean()), 4),
                     'both_wean': int(((ls == 1) & (lv == 1)).sum()), 'spont_only': int(((ls == 1) & (lv == 0)).sum()),
                     'vent_only': int(((ls == 0) & (lv == 1)).sum()), 'neither': int(((ls == 0) & (lv == 0)).sum()),
                     'vent_by_severity': by_sev(ve, 'label_elso_sustained'),
                     'vent_failure_min_after_off': {'median': float(f.ff_elso_sustained_min.median()),
                                                    'q25': float(f.ff_elso_sustained_min.quantile(.25)),
                                                    'q75': float(f.ff_elso_sustained_min.quantile(.75))}}

    # C: COPD direction
    res = {}
    for name, df, sev, lab in (('v22_full', v22, 'entry_ards_severity', 'weaning_success'),
                               ('v3_spontaneous', sp, 'entry_severity', 'label_elso_sustained'),
                               ('v3_ventilated', ve, 'entry_severity', 'label_elso_sustained')):
        bb, se = logit(df[[sev, 'has_copd', 'has_pulmonary_fibrosis']].to_numpy(float), df[lab].to_numpy(float))
        res[name] = {'copd_coef': round(float(bb[2]), 3), 'ci95': [round(float(bb[2] - 1.96 * se[2]), 3), round(float(bb[2] + 1.96 * se[2]), 3)],
                     'success_copd': round(float(df.loc[df.has_copd == 1, lab].mean()), 3),
                     'success_no_copd': round(float(df.loc[df.has_copd == 0, lab].mean()), 3)}
    out['C_copd'] = res

    # D: initialisation failures
    prof = v22.copy(); prof['bmi'] = prof.weight / (prof.height / 100) ** 2
    prof['male'] = (prof.sex == 'male').astype(int) if prof.sex.dtype == object else (prof.sex == 1).astype(int)
    g = prof.patient_id.isin(set(er.patient_id))
    dd = {'n_fail': int(g.sum())}
    for col, stat in (('has_copd', np.mean), ('has_pulmonary_fibrosis', np.mean), ('male', np.mean),
                      ('bmi', np.median), ('age', np.median), ('entry_ards_severity', np.median), ('weaning_success', np.mean)):
        diff, p = perm_p(prof[col], g, stat)
        dd[col] = {'fail': round(float(stat(prof.loc[g, col])), 3), 'rest': round(float(stat(prof.loc[~g, col])), 3), 'perm_p': round(p, 4)}
    out['D_init_failures'] = dd

    # E: Paper 1 C2 lessons
    rng_reps = 5
    sig = {'paco2': lambda x: np.maximum(5, 0.08 * np.abs(x)) / 1.96, 'ph': lambda x: np.full_like(x, 0.04 / 1.96),
           'rr': lambda x: np.full_like(x, 3.15 / 1.96), 'pao2': lambda x: np.maximum(15, 0.15 * np.abs(x)) / 1.96}
    E = {}
    for name, df in (('spontaneous', sp), ('ventilated', ve)):
        y = df.label_elso_sustained.to_numpy(int)
        cands = [f'{k}_{v}{s}' for k in ('fs', 'fdo2_21', 'sg_3', 'sg_1') for v in ('pao2', 'paco2', 'ph', 'rr', 'vt_ml', 'hr', 'map', 'spo2')
                 for s in ('', '_med')]
        cands = [c for c in cands if c in df.columns]
        ranks = sorted(((oriented(auc(df[c], y)), c) for c in cands), reverse=True)[:5]
        top = ranks[0][1]
        deltas = {}
        for v in ('paco2', 'rr', 'ph', 'pao2'):
            a0, a1 = df[f'fdo2_21_{v}'].to_numpy(float), df[f'sg_3_{v}'].to_numpy(float)
            clean = oriented(auc(a1 - a0, y)); noisy = []
            for rep in range(rng_reps):
                r = np.random.default_rng(1000 + rep)
                n0 = a0 + r.normal(0, 1, len(a0)) * sig[v](a0); n1 = a1 + r.normal(0, 1, len(a1)) * sig[v](a1)
                noisy.append(oriented(auc(n1 - n0, y)))
            deltas[v] = {'clean': round(clean, 4), 'noisy_lambda1': round(float(np.mean(noisy)), 4),
                         'median_delta': round(float(np.median(a1 - a0)), 3)}
        E[name] = {'top_single_readings_auc': [[c, round(a, 4)] for a, c in ranks],
                   'best_reading_cutoff_accuracy_in_sample': [top, round(best_cut_acc(df[top], y), 4)],
                   'first_sweep_step_delta_auc': deltas}
    out['E_paper1_lessons'] = E

    # F: ventilated sweep-wean failures before switch-off (median rule)
    sw = ve[ve.fail_sweep_wean_med == 1]
    keys = [c for c in ('sg_3', 'sg_2', 'sg_1')]
    trip_ph = sw.apply(lambda r: any(r[f'{k}_ph_med'] < 7.25 for k in keys), axis=1)
    trip_rr = sw.apply(lambda r: any(r[f'{k}_rr_med'] > 28 for k in keys), axis=1)
    out['F_vent_sweep_wean'] = {'n_fail_sweep_wean_med': int(len(sw)), 'by_rr': int(trip_rr.sum()), 'by_ph': int(trip_ph.sum()),
                                'of_them_label_wean': int((sw.label_elso_sustained == 1).sum()),
                                'readiness_fail_med': int(ve.fail_readiness_med.sum()),
                                'full_protocol_sustained_success': round(float(ve.label_elso_full_protocol_sustained.mean()), 4)}
    path = os.path.join(HERE, 'v3_first_analysis.json')
    json.dump(out, open(path, 'w'), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
