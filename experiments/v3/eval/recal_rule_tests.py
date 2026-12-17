#!/usr/bin/env python3
"""
POST HOC (2026-12-14, supervisor review): test the "about five failures" recalibration rule beyond the one direction of
recal_curve.py (v2.2 -> v3 spontaneous):
  R1  v3 spontaneous -> v2.2 (the reverse direction; same failure type, PaO2)
  R2  v3 ventilated, fixed pressure -> v3 ventilated, pressure per patient (same failure type, RR; a ventilated arm)
  R3  v3 ventilated, pressure per patient -> v3 ventilated, fixed pressure
  R0  v2.2 -> v3 spontaneous (the direction of recal_curve.py, repeated last with this script's draws, for the table)
Same split, features, model and intercept-only recalibration as recal_curve.py: the model is trained on the source's
training split, its intercept refitted on m labelled target patients drawn from the target's training split (m = 10, 25,
50, 100, 200; 500 repetitions each, seed 11), and scored on the target's held-out patients. For each direction: the
transported AUC (unchanged by recalibration), observed success, the uncalibrated prediction and Brier score, the curve,
and the samples grouped by number of failures, with the share whose predicted success lies within 0.03 of observed.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/recal_rule_tests.py | tee experiments/v3/eval/recal_rule_tests.stdout
Output: experiments/v3/eval/recal_rule_tests.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v3_experiments as E3  # noqa: E402
ve = E3.ve
d22, X22, y22 = E3.load_v22()
dsp, Xsp, ysp, _ = E3.load('spontaneous', 'med')
dv, Xv, yv, _ = E3.load('ventilated', 'med')
dp, Xp, yp, _ = E3.load('ventilated_pct', 'med')
S = {'v2.2': (X22.set_index(d22.patient_id), pd.Series(y22, index=d22.patient_id)),
     'v3 spontaneous': (Xsp.set_index(dsp.patient_id), pd.Series(ysp, index=dsp.patient_id)),
     'v3 ventilated, fixed': (Xv.set_index(dv.patient_id), pd.Series(yv, index=dv.patient_id)),
     'v3 ventilated, per patient': (Xp.set_index(dp.patient_id), pd.Series(yp, index=dp.patient_id))}
# the split of recal_curve.py / the transport analysis
idsT = sorted(set.intersection(*(set(s[1].index) for s in S.values())))
strat = sum((2 ** k) * S[n][1].loc[idsT].values for k, n in enumerate(['v2.2', 'v3 spontaneous', 'v3 ventilated, fixed']))
tr, te = train_test_split(np.array(idsT), test_size=0.2, random_state=42, stratify=strat)
logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1))
sig = lambda z: 1 / (1 + np.exp(-z))


def fit_b0(z, y):
    f = lambda b0: -np.sum(y * np.log(sig(z + b0) + 1e-12) + (1 - y) * np.log(1 - sig(z + b0) + 1e-12))
    return minimize_scalar(f, bounds=(-20, 20), method='bounded').x


out = {'split': {'train': len(tr), 'test': len(te)}}
rng = np.random.default_rng(11)
for src, tgt in (('v3 spontaneous', 'v2.2'), ('v3 ventilated, fixed', 'v3 ventilated, per patient'),
                 ('v3 ventilated, per patient', 'v3 ventilated, fixed'),
                 ('v2.2', 'v3 spontaneous')):          # R0, the direction of recal_curve.py, appended last (fresh draws)
    Xs, ys = S[src]; Xt, yt = S[tgt]
    model = ve.lr().fit(Xs.loc[tr, ve.DEPLOYED], ys.loc[tr])
    z_tr = pd.Series(logit(model.predict_proba(Xt.loc[tr, ve.DEPLOYED])[:, 1]), index=tr)
    z_te = logit(model.predict_proba(Xt.loc[te, ve.DEPLOYED])[:, 1])
    y_tr, y_te = yt.loc[tr], yt.loc[te].values
    p0 = sig(z_te)
    o = {'auc_transported': round(float(roc_auc_score(y_te, p0)), 4), 'observed_success_test': round(float(y_te.mean()), 4),
         'uncalibrated': {'mean_predicted': round(float(p0.mean()), 4), 'brier': round(float(brier_score_loss(y_te, p0)), 4)}}
    curve, samples = [], []
    for m in (10, 25, 50, 100, 200):
        pr, br = [], []
        for _ in range(500):
            s = rng.choice(tr, m, replace=False)
            b0 = fit_b0(z_tr.loc[s].values, y_tr.loc[s].values)
            p1 = sig(z_te + b0)
            pr.append(p1.mean()); br.append(brier_score_loss(y_te, p1))
            samples.append((m, int((y_tr.loc[s] == 0).sum()), pr[-1], br[-1]))
        curve.append({'labels': m, 'predicted_median': round(float(np.median(pr)), 4),
                      'predicted_p2.5_p97.5': [round(float(x), 4) for x in np.percentile(pr, [2.5, 97.5])],
                      'brier_median': round(float(np.median(br)), 4),
                      'share_within_0.03': round(float(np.mean(np.abs(np.array(pr) - y_te.mean()) <= 0.03)), 3)})
    T = pd.DataFrame(samples, columns=['labels', 'failures', 'pred', 'brier'])
    T['grp'] = T.failures.clip(upper=10)
    obs = y_te.mean()
    by = T.groupby('grp').apply(lambda g: pd.Series({'n_samples': len(g),
                                                     'share_within_0.03': round(float((g.pred - obs).abs().le(0.03).mean()), 3),
                                                     'brier_median': round(float(g.brier.median()), 4)})).reset_index()
    o['curve'] = curve
    o['by_failures'] = by.rename(columns={'grp': 'failures (10 = 10+)'}).to_dict('records')
    five = T[T.failures.between(4, 6)]
    o['samples_with_4_to_6_failures'] = {'n': int(len(five)),
                                         'share_within_0.03': round(float((five.pred - obs).abs().le(0.03).mean()), 3)}
    o['samples_with_5_or_more_failures'] = {'n': int((T.failures >= 5).sum()),
                                            'share_within_0.03': round(float((T[T.failures >= 5].pred - obs).abs().le(0.03).mean()), 3)}
    out[f'{src} -> {tgt}'] = o
    print(f'\n{src} -> {tgt}:', json.dumps({k: v for k, v in o.items() if k != 'by_failures'}, indent=1))
    print(by.to_string(index=False))
json.dump(out, open(os.path.join(HERE, 'recal_rule_tests.json'), 'w'), indent=1, default=float)
