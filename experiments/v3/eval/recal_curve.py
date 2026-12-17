#!/usr/bin/env python3
"""
POST HOC (2026-11-30), follow-up to rank_agreement_detail.py.

F  Unconstrained COPD effect: within entry-severity bands, the change in final off-sweep PaO2 from run B (Pulse 4.3.2)
   to v3 spontaneous (Pulse 4.4.0), patients with vs without COPD (mmHg; median and the difference of medians with a
   patient-bootstrap 95% CI). Unlike ranks or matched-rate labels, this is not forced to balance between groups.
G  How many new-engine labels does recalibration need? The model trained on v2.2 (transport split) is recalibrated by
   its intercept alone on m labelled v3 patients drawn from the target's training patients (m = 10, 25, 50, 100, 200,
   500 repetitions each, seed 11), and scored on the 995 held-out v3 patients: predicted success rate and Brier score
   (median and 2.5-97.5 percentiles). Intercept-only recalibration leaves the AUC unchanged by construction.
   Recalibration samples come only from the training split; every score is on the 995 held-out patients, which
   no recalibration sample contains (the v2.2 model was also trained on training-split patients only).
H  The same samples grouped by the number of failures they contained.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/recal_curve.py
Output: experiments/v3/eval/recal_curve.json, recal_curve.pdf/.png (+ .stdout via tee)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
P = lambda *a: os.path.join(ROOT, *a)
sys.path.insert(0, HERE)
out = {}

# ---------------- F
b = pd.read_csv(P('data', 'v3', 'vv_ecmo_v22e_5000.csv'), low_memory=False).set_index('patient_id')
c = pd.read_csv(P('data', 'v3', 'vv_ecmo_v3_spont_5000.csv'), low_memory=False).set_index('patient_id')
a = pd.read_csv(P('data', 'vv_ecmo_pulse_v22_5000.csv'), low_memory=False).set_index('patient_id')
ids = b.index.intersection(c.index).intersection(a.index)
dP = (c.loc[ids, 'off_125min_pao2_med'] - b.loc[ids, 'off_125min_pao2_med']).astype(float)
copd = a.loc[ids, 'has_copd'].astype(int)
band = (np.floor(c.loc[ids, 'entry_severity'].astype(float) / 0.05) * 0.05).round(2)
rng = np.random.default_rng(11)
rows = []
for lo in sorted(band.unique()):
    m = band == lo
    g1, g0 = dP[m & (copd == 1)].values, dP[m & (copd == 0)].values
    if len(g1) < 20 or len(g0) < 20:
        continue
    bs = [np.median(rng.choice(g1, len(g1))) - np.median(rng.choice(g0, len(g0))) for _ in range(2000)]
    rows.append({'band': f'{lo:.2f}-{lo + 0.05:.2f}', 'n_copd': len(g1), 'n_no_copd': len(g0),
                 'median_change_copd': round(float(np.median(g1)), 2), 'median_change_no_copd': round(float(np.median(g0)), 2),
                 'difference': round(float(np.median(g1) - np.median(g0)), 2),
                 'ci95': [round(float(x), 2) for x in np.percentile(bs, [2.5, 97.5])]})
out['F_pao2_change_by_copd'] = rows
print('F. change in final off-sweep PaO2, v3 minus run B (mmHg), by COPD within severity bands')
print(pd.DataFrame(rows).to_string(index=False))

# ---------------- G
import v3_experiments as E3          # noqa: E402  (features, model and split of the transport analysis)
ve = E3.ve
d22, X22, y22 = E3.load_v22()
dsp, Xsp, ysp, _ = E3.load('spontaneous', 'med')
dv, _, yv, _ = E3.load('ventilated', 'med')
dp, _, yp, _ = E3.load('ventilated_pct', 'med')
S22, Ssp = pd.Series(y22, index=d22.patient_id), pd.Series(ysp, index=dsp.patient_id)
Sv, Sp = pd.Series(yv, index=dv.patient_id), pd.Series(yp, index=dp.patient_id)
idsT = sorted(set(S22.index) & set(Ssp.index) & set(Sv.index) & set(Sp.index))
strat = sum((2 ** k) * s.loc[idsT].values for k, s in enumerate([S22, Ssp, Sv]))
tr, te = train_test_split(np.array(idsT), test_size=0.2, random_state=42, stratify=strat)
X22i, Xspi = X22.set_index(d22.patient_id), Xsp.set_index(dsp.patient_id)
model = ve.lr().fit(X22i.loc[tr, ve.DEPLOYED], S22.loc[tr])
logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / np.clip(1 - p, 1e-9, 1))
z_tr = pd.Series(logit(model.predict_proba(Xspi.loc[tr, ve.DEPLOYED])[:, 1]), index=tr)
z_te = logit(model.predict_proba(Xspi.loc[te, ve.DEPLOYED])[:, 1])
y_tr, y_te = Ssp.loc[tr], Ssp.loc[te].values


def fit_b0(z, y):
    f = lambda b0: -np.sum(y * np.log(1 / (1 + np.exp(-(z + b0))) + 1e-12) + (1 - y) * np.log(1 - 1 / (1 + np.exp(-(z + b0))) + 1e-12))
    return minimize_scalar(f, bounds=(-20, 20), method='bounded').x


p0 = 1 / (1 + np.exp(-z_te))
out['G_observed_success_test'] = round(float(y_te.mean()), 4)
out['G_uncalibrated'] = {'mean_predicted': round(float(p0.mean()), 4), 'brier': round(float(brier_score_loss(y_te, p0)), 4)}
curve, samples = [], []
for mlab in (10, 25, 50, 100, 200):
    pr, br, nf = [], [], []
    for _ in range(500):
        s = rng.choice(tr, mlab, replace=False)
        b0 = fit_b0(z_tr.loc[s].values, y_tr.loc[s].values)
        p1 = 1 / (1 + np.exp(-(z_te + b0)))
        pr.append(p1.mean()); br.append(brier_score_loss(y_te, p1)); nf.append(int((y_tr.loc[s] == 0).sum()))
        samples.append((mlab, nf[-1], pr[-1], br[-1]))
    curve.append({'labels': mlab, 'predicted_median': round(float(np.median(pr)), 4),
                  'predicted_p2.5_p97.5': [round(float(x), 4) for x in np.percentile(pr, [2.5, 97.5])],
                  'brier_median': round(float(np.median(br)), 4), 'brier_p2.5_p97.5': [round(float(x), 4) for x in np.percentile(br, [2.5, 97.5])],
                  'share_of_samples_with_no_failure': round(float(np.mean(np.array(nf) == 0)), 3)})
b_all = fit_b0(z_tr.values, y_tr.values)
p_all = 1 / (1 + np.exp(-(z_te + b_all)))
out['G_curve'] = curve
out['G_all_training_labels'] = {'labels': len(tr), 'mean_predicted': round(float(p_all.mean()), 4),
                                'brier': round(float(brier_score_loss(y_te, p_all)), 4)}
print(f"\nG. v2.2 model on v3 spontaneous: observed {out['G_observed_success_test']}; uncalibrated {out['G_uncalibrated']}")
print(pd.DataFrame(curve).to_string(index=False))
print(f"   all {len(tr)} training labels: {out['G_all_training_labels']}")

# H: the same samples grouped by the number of failures they contained (any size): recalibration is reliable once
#    the sample holds about five failures, which is why the rule is stated in failures (n ~ 5 / failure rate).
S = pd.DataFrame(samples, columns=['labels', 'failures', 'pred', 'brier'])
S['grp'] = S.failures.clip(upper=10)
obs = out['G_observed_success_test']
H = S.groupby('grp').apply(lambda g: pd.Series({
    'n_samples': len(g), 'pred_median': round(float(g.pred.median()), 4),
    'pred_p2.5': round(float(g.pred.quantile(0.025)), 4), 'pred_p97.5': round(float(g.pred.quantile(0.975)), 4),
    'share_within_0.03_of_observed': round(float((g.pred - obs).abs().le(0.03).mean()), 3),
    'brier_median': round(float(g.brier.median()), 4)})).reset_index().rename(columns={'grp': 'failures (10 = 10+)'})
out['H_by_failures'] = H.to_dict('records')
print('\nH. recalibration by number of failures in the sample (all sizes pooled; observed', obs, ')')
print(H.to_string(index=False))

import matplotlib                      # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt         # noqa: E402
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
xs = [r['labels'] for r in curve]
for k, (key, rng_key, lab) in enumerate((('predicted_median', 'predicted_p2.5_p97.5', 'Predicted success rate'),
                                          ('brier_median', 'brier_p2.5_p97.5', 'Brier score'))):
    med = [r[key] for r in curve]
    lo_ = [r[rng_key][0] for r in curve]
    hi_ = [r[rng_key][1] for r in curve]
    ax[k].fill_between(xs, lo_, hi_, color='#2a78d6', alpha=0.2, lw=0)
    ax[k].plot(xs, med, 'o-', color='#2a78d6', ms=4, label='recalibrated (median, 95% range)')
    ax[k].axhline(out['G_uncalibrated']['mean_predicted' if k == 0 else 'brier'], color='#d9772b', ls='--', lw=1, label='no recalibration')
    if k == 0:
        ax[k].axhline(out['G_observed_success_test'], color='0.3', ls=':', lw=1, label='observed')
    ax[k].set_xscale('log'); ax[k].set_xticks(xs); ax[k].set_xticklabels([str(x) for x in xs])
    ax[k].set_xlabel('New-engine labels used'); ax[k].set_ylabel(lab); ax[k].grid(alpha=0.3)
ax[0].legend(fontsize=7, loc='lower right')
fig.tight_layout()
for ext in ('pdf', 'png'):
    fig.savefig(os.path.join(HERE, f'recal_curve.{ext}'), dpi=200)
json.dump(out, open(os.path.join(HERE, 'recal_curve.json'), 'w'), indent=1, default=float)
print('\nwritten experiments/v3/eval/recal_curve.{json,pdf,png}')
