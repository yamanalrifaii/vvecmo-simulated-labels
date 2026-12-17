#!/usr/bin/env python3
"""
POST HOC (2026-11-30), follow-up to rank_agreement.py: is the engine's reordering real, how large is it, where is it,
and does recalibration fix the rest?

A  Within entry-severity bands (0.05 wide): Spearman of the final off-sweep PaO2, engine only (run B vs v3
   spontaneous) beside protocol only (v2.2 vs run B), with the PaO2 spread per band (range restriction lowers any
   within-band correlation, so the protocol-only column is the control).
B  Patient bootstrap (2,000 resamples, seed 7): 95% CIs for Spearman (run B vs v3), the bottom-q overlap (q = run B's
   failure share) and the labels differing at matched success rate (v3 relabelled at run B's rate).
C  Yardsticks from saved outputs: labels flipped by the PaO2 error model at lambda 0.25/0.5/1/2 (v22_claim_diff.json
   N7) and v2 vs v2.2 disagreement (N8); the lambda giving the same flip share as the matched-rate count (linear
   interpolation).
D  Where the matched-rate differences sit: by severity band and COPD / fibrosis status, with direction.
E  Recalibration (transport v2.2 -> v3 spontaneous and back, the split of the transport analysis): the source model's
   logit refitted on the target's training patients (intercept only; intercept and slope), scored on the target's
   held-out patients: mean predicted vs observed success, Brier, AUC.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/rank_agreement_detail.py
Output: experiments/v3/eval/rank_agreement_detail.json (+ .stdout via tee)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
P = lambda *a: os.path.join(ROOT, *a)
sys.path.insert(0, HERE)

b = pd.read_csv(P('data', 'v3', 'vv_ecmo_v22e_5000.csv'), low_memory=False).set_index('patient_id')
c = pd.read_csv(P('data', 'v3', 'vv_ecmo_v3_spont_5000.csv'), low_memory=False).set_index('patient_id')
a = pd.read_csv(P('data', 'vv_ecmo_pulse_v22_5000.csv'), low_memory=False).set_index('patient_id')
ids = b.index.intersection(c.index).intersection(a.index)
b, c, a = b.loc[ids], c.loc[ids], a.loc[ids]
xB, xC, xA = b.off_125min_pao2_med.astype(float), c.off_125min_pao2_med.astype(float), a.trial_120min_pao2.astype(float)
yB = b.label_elso_sustained.astype(int)
sev = c.entry_severity.astype(float)
copd = a.has_copd.astype(int)
fib = a.has_pulmonary_fibrosis.astype(int)
n = len(ids)
k_fail = int((yB == 0).sum())
out = {'n': n}


def matched(u_lab, v):
    """v relabelled with the cut-off giving u_lab's number of failures; returns the relabel series."""
    r = pd.Series(1, index=v.index)
    r[v.nsmallest(int((u_lab == 0).sum())).index] = 0
    return r


relab = matched(yB, xC)
diff = relab != yB
print(f'n = {n}; run B failures {k_fail}; matched-rate labels differing {int(diff.sum())} ({diff.mean():.4f})')

# ---------------- A: bands
band = (np.floor(sev / 0.05) * 0.05).round(2)
rows = []
for lo in sorted(band.unique()):
    m = band == lo
    if m.sum() < 50:
        continue
    rows.append({'band': f'{lo:.2f}-{lo + 0.05:.2f}', 'n': int(m.sum()),
                 'pao2_sd_runB': round(float(xB[m].std()), 2), 'pao2_sd_v3': round(float(xC[m].std()), 2),
                 'spearman_engine_only': round(float(stats.spearmanr(xB[m], xC[m]).correlation), 3),
                 'spearman_protocol_only': round(float(stats.spearmanr(xA[m], xB[m]).correlation), 4),
                 'matched_rate_differing': int(diff[m].sum()), 'share_differing': round(float(diff[m].mean()), 4),
                 'runB_success': round(float(yB[m].mean()), 3)})
A = pd.DataFrame(rows)
out['A_bands'] = rows
print('\nA. within-band Spearman, engine only vs protocol only\n' + A.to_string(index=False))

# ---------------- B: bootstrap
rng = np.random.default_rng(7)
idx = np.arange(n)
boot = {'spearman': [], 'overlap': [], 'differing': []}
xBv, xCv, yBv = xB.values, xC.values, yB.values
for _ in range(2000):
    s = rng.choice(idx, n, replace=True)
    u, v, y = xBv[s], xCv[s], yBv[s]
    boot['spearman'].append(stats.spearmanr(u, v).correlation)
    k = int((y == 0).sum())
    lu = set(np.argsort(u, kind='stable')[:k]); lv = set(np.argsort(v, kind='stable')[:k])
    boot['overlap'].append(len(lu & lv) / k)
    r = np.ones(n, int); r[np.argsort(v, kind='stable')[:k]] = 0
    boot['differing'].append(int((r != y).sum()))
lu = set(xB.nsmallest(k_fail).index); lv = set(xC.nsmallest(k_fail).index)
est = {'spearman': float(stats.spearmanr(xB, xC).correlation), 'overlap': len(lu & lv) / k_fail,
       'differing': int(diff.sum())}
out['B_bootstrap'] = {}
for kname, vals in boot.items():
    lo_, hi_ = np.percentile(vals, [2.5, 97.5])
    out['B_bootstrap'][kname] = {'estimate': round(est[kname], 4), 'ci95': [round(float(lo_), 4), round(float(hi_), 4)]}
out['B_bootstrap']['differing_share'] = {'estimate': round(est['differing'] / n, 4),
                                         'ci95': [round(x / n, 4) for x in out['B_bootstrap']['differing']['ci95']]}
print('\nB. bootstrap 95% CIs:', json.dumps(out['B_bootstrap']))

# ---------------- C: yardsticks
N = json.load(open(P('experiments', 'v2', 'evidence', 'v22_claim_diff.json')))['N']
flip = {lam: N['N7_near_threshold']['v22'][f'expected_label_flip_rate_lambda_{lam}'] for lam in ('0.25', '0.5', '1', '2')}
lams = np.array([0.0, 0.25, 0.5, 1.0, 2.0]); rates = np.array([0.0] + [flip[k] for k in ('0.25', '0.5', '1', '2')])
eq = lambda share: float(np.interp(share, rates, lams))
out['C_yardsticks'] = {'pao2_error_flip_share_by_lambda': flip,
                       'v2_vs_v22_share_changed': N['N8_paired_labels']['share_changed'],
                       'lambda_equivalent_of_matched_rate_share': round(eq(est['differing'] / n), 3),
                       'lambda_equivalent_ci': [round(eq(x / n), 3) for x in out['B_bootstrap']['differing']['ci95']]}
print('\nC. yardsticks:', json.dumps(out['C_yardsticks']))

# ---------------- D: where the differences sit
d = pd.DataFrame({'band': band, 'copd': copd, 'fib': fib, 'diff': diff.astype(int),
                  'B_fail_v3_wean': ((yB == 0) & (relab == 1)).astype(int), 'B_wean_v3_fail': ((yB == 1) & (relab == 0)).astype(int)})
by = d.groupby(['band', 'copd']).agg(n=('diff', 'size'), differing=('diff', 'sum'), B_fail_v3_wean=('B_fail_v3_wean', 'sum'),
                                     B_wean_v3_fail=('B_wean_v3_fail', 'sum')).reset_index()
by['share'] = (by.differing / by.n).round(4)
out['D_by_band_copd'] = by.to_dict('records')
out['D_by_copd'] = d.groupby('copd').agg(n=('diff', 'size'), differing=('diff', 'sum'), B_fail_v3_wean=('B_fail_v3_wean', 'sum'),
                                         B_wean_v3_fail=('B_wean_v3_fail', 'sum')).reset_index().to_dict('records')
out['D_by_fibrosis'] = d.groupby('fib').agg(n=('diff', 'size'), differing=('diff', 'sum')).reset_index().to_dict('records')
lr = LogisticRegression(max_iter=1000).fit(pd.DataFrame({'sev': sev, 'copd': copd, 'sevxcopd': sev * copd}), d['diff'])
out['D_logit_coef'] = dict(zip(['severity', 'copd', 'severity_x_copd'], [round(float(x), 3) for x in lr.coef_[0]]))
print('\nD. matched-rate differences by severity band and COPD\n' + by.to_string(index=False))
print('   by COPD:', out['D_by_copd'], '\n   by fibrosis:', out['D_by_fibrosis'])

# ---------------- E: recalibration of the transported model
import v3_experiments as E3          # noqa: E402  (same features, model and split as the transport analysis)
ve = E3.ve
d22, X22, y22 = E3.load_v22()
dsp, Xsp, ysp, _ = E3.load('spontaneous', 'med')
sets = {'v2.2': (X22.set_index(d22.patient_id), pd.Series(y22, index=d22.patient_id)),
        'v3 spontaneous': (Xsp.set_index(dsp.patient_id), pd.Series(ysp, index=dsp.patient_id))}
dv, Xv, yv, _ = E3.load('ventilated', 'med')
dp, Xp, yp, _ = E3.load('ventilated_pct', 'med')
third = {'v3 ventilated': pd.Series(yv, index=dv.patient_id)}
idsT = sorted(set(sets['v2.2'][1].index) & set(sets['v3 spontaneous'][1].index) & set(third['v3 ventilated'].index)
              & set(pd.Series(yp, index=dp.patient_id).index))
strat = sum((2 ** k) * s.loc[idsT].values for k, s in enumerate([sets['v2.2'][1], sets['v3 spontaneous'][1], third['v3 ventilated']]))
tr, te = train_test_split(np.array(idsT), test_size=0.2, random_state=42, stratify=strat)
logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1))
out['E_recalibration'] = []
for src, tgt in (('v2.2', 'v3 spontaneous'), ('v3 spontaneous', 'v2.2')):
    Xs, ys = sets[src]; Xt, yt = sets[tgt]
    m = ve.lr().fit(Xs.loc[tr, ve.DEPLOYED], ys.loc[tr])
    z_tr, z_te = logit(m.predict_proba(Xt.loc[tr, ve.DEPLOYED])[:, 1]), logit(m.predict_proba(Xt.loc[te, ve.DEPLOYED])[:, 1])
    y_tr, y_te = yt.loc[tr].values, yt.loc[te].values
    res = {'source': src, 'target': tgt, 'n_recal': len(tr), 'n_test': len(te), 'observed_success': round(float(y_te.mean()), 4)}
    p0 = 1 / (1 + np.exp(-z_te))
    res['none'] = {'mean_predicted': round(float(p0.mean()), 4), 'brier': round(float(brier_score_loss(y_te, p0)), 4),
                   'auc': round(float(roc_auc_score(y_te, p0)), 4)}
    for kind, Xr, Xe in (('intercept', np.zeros((len(z_tr), 1)), np.zeros((len(z_te), 1))),
                         ('intercept_slope', z_tr.reshape(-1, 1), z_te.reshape(-1, 1))):
        if kind == 'intercept':
            from scipy.optimize import minimize_scalar
            f = lambda b0: -np.sum(y_tr * np.log(1 / (1 + np.exp(-(z_tr + b0))) + 1e-12) + (1 - y_tr) * np.log(1 - 1 / (1 + np.exp(-(z_tr + b0))) + 1e-12))
            b0 = minimize_scalar(f, bounds=(-20, 20), method='bounded').x
            p1 = 1 / (1 + np.exp(-(z_te + b0)))
        else:
            cal = LogisticRegression(C=1e6, max_iter=1000).fit(Xr, y_tr)
            p1 = cal.predict_proba(Xe)[:, 1]
        res[kind] = {'mean_predicted': round(float(p1.mean()), 4), 'brier': round(float(brier_score_loss(y_te, p1)), 4),
                     'auc': round(float(roc_auc_score(y_te, p1)), 4)}
    out['E_recalibration'].append(res)
    print(f"\nE. {src} -> {tgt} (recalibrated on {len(tr)} target training patients, scored on {len(te)}): observed {res['observed_success']}")
    for kind in ('none', 'intercept', 'intercept_slope'):
        print(f"   {kind:16s} {res[kind]}")

json.dump(out, open(os.path.join(HERE, 'rank_agreement_detail.json'), 'w'), indent=1, default=float)
print('\nwritten experiments/v3/eval/rank_agreement_detail.json')
