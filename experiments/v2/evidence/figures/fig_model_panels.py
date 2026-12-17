"""Figures 2-4 regenerated from saved v2 experiment outputs, in the shared style.

fig_auc_vs_reserve : experiments/v2/e3_reserve_band.csv
fig_auc_vs_noise   : experiments/v2/e4_noise_sweep.csv
fig_reliability    : deployed v2 model (rho = 0.04) on its held-out test set, predictions
                     from v2_experiments.load() + e6(); 10 quantile bins; Brier from
                     e6_headline.json. e6() rewrites e6_headline.json / e6_coefficients.csv;
                     we back them up first and verify byte-identity afterwards.

Writes paper/methods/figures/<name>.{pdf,png} and
experiments/v2/evidence/figures/fig_model_panels_numbers.json, fig_reliability_bins.csv
"""
import filecmp
import importlib.util
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402

S.apply()
V2 = os.path.join(S.REPO, 'experiments', 'v2')
N = {}
RHO_DEP = 0.04

# ---------------- Fig 2: AUC vs reserve fraction ----------------
t3 = pd.read_csv(os.path.join(V2, 'e3_reserve_band.csv'))
fig, ax = plt.subplots(figsize=(S.SINGLE, 2.3))
ax.axvline(RHO_DEP, color=S.MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
ax.errorbar(t3.rho, t3.cv_auc_mean, yerr=t3.cv_auc_sd, color=S.BLUE, marker='o', ms=4,
            mec='white', mew=0.8, capsize=2, elinewidth=0.8, label='vs. labels with reserve (CV mean ± SD)', zorder=3)
ax.plot(t3.rho, t3.auc_vs_clean_labels, color=S.ORANGE, marker='s', ms=3.6, mec='white', mew=0.8,
        ls=(0, (4, 2)), label='vs. labels without reserve', zorder=3)
r = t3[np.isclose(t3.rho, RHO_DEP)].iloc[0]
ax.annotate(f'{r.cv_auc_mean:.3f}', (RHO_DEP, r.cv_auc_mean), xytext=(-5, -6), textcoords='offset points',
            fontsize=7, color=S.INK, ha='right', va='top')
ax.text(RHO_DEP + 0.002, 0.735, 'deployed\nρ = 0.04', fontsize=7, color=S.INK2, ha='left', va='bottom',
        linespacing=1.1)
ax.set_xlabel('Unobserved-reserve fraction ρ')
ax.set_ylabel('AUC')
ax.set_xlim(-0.005, 0.155)
ax.set_ylim(0.72, 1.01)
ax.legend(loc='upper right', bbox_to_anchor=(1.0, 0.95), handlelength=2.2)
S.save(fig, 'fig_auc_vs_reserve')
N['fig2_cv_auc_at_rho_0.04'] = float(r.cv_auc_mean)
N['fig2_cv_auc_sd_at_rho_0.04'] = float(r.cv_auc_sd)
N['fig2_auc_vs_clean_at_rho_0.04'] = float(r.auc_vs_clean_labels)
N['fig2_cv_auc_range'] = [float(t3.cv_auc_mean.min()), float(t3.cv_auc_mean.max())]
N['fig2_auc_vs_clean_range'] = [float(t3.auc_vs_clean_labels.min()), float(t3.auc_vs_clean_labels.max())]

# ---------------- Fig 3: AUC vs measurement noise ----------------
t4 = pd.read_csv(os.path.join(V2, 'e4_noise_sweep.csv'))
fig, ax = plt.subplots(figsize=(S.SINGLE, 2.3))
styles = {0.0: (S.AQUA, 's', 'ρ = 0 (no unobserved reserve)'), 0.04: (S.BLUE, 'o', 'ρ = 0.04 (deployed)')}
for rho, g in t4.groupby('rho'):
    col, mk, lab = styles[round(rho, 2)]
    g = g.sort_values('lam')
    ax.errorbar(g.lam, g.cv_auc_mean, yerr=g.cv_auc_sd, color=col, marker=mk, ms=4, mec='white', mew=0.8,
                capsize=2, elinewidth=0.8, label=lab, zorder=3)
    last = g.iloc[-1]
    ax.annotate(f'{last.cv_auc_mean:.3f}', (last.lam, last.cv_auc_mean), xytext=(5, 0),
                textcoords='offset points', fontsize=7, color=S.INK, ha='left', va='center')
    N[f'fig3_cv_auc_rho{rho:g}_lam{last.lam:g}'] = float(last.cv_auc_mean)
    N[f'fig3_cv_auc_rho{rho:g}_lam0'] = float(g.iloc[0].cv_auc_mean)
ax.set_xlabel('Noise severity λ (× published 1σ measurement error)')
ax.set_ylabel('5-fold CV AUC (mean ± SD)')
ax.set_xlim(-0.1, 2.4)
ax.set_xticks([0, 0.25, 0.5, 1.0, 1.5, 2.0])
ax.set_xticklabels(['0', '0.25', '0.5', '1', '1.5', '2'])
ax.set_ylim(0.90, 1.005)
ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.55))
S.save(fig, 'fig_auc_vs_noise')

# ---------------- Fig 4: reliability ----------------
hj = os.path.join(V2, 'e6_headline.json')
cj = os.path.join(V2, 'e6_coefficients.csv')
bak_h = os.path.join(S.EVID, 'e6_headline.before_run.json')
bak_c = os.path.join(S.EVID, 'e6_coefficients.before_run.csv')
shutil.copy2(hj, bak_h)
shutil.copy2(cj, bak_c)
before = json.load(open(bak_h))

spec = importlib.util.spec_from_file_location('v2x', os.path.join(S.REPO, 'experiments', 'v2_experiments.py'))
v2x = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2x)
d, X, y = v2x.load()
h, coef, p, yt = v2x.e6(X, y, d)

same_h = filecmp.cmp(hj, bak_h, shallow=False)
same_c = filecmp.cmp(cj, bak_c, shallow=False)
N['e6_headline_byte_identical'] = bool(same_h)
N['e6_coefficients_byte_identical'] = bool(same_c)
if not same_h:
    print('WARNING: e6_headline.json changed; restoring backup')
    shutil.copy2(bak_h, hj)
if not same_c:
    print('WARNING: e6_coefficients.csv changed; restoring backup')
    shutil.copy2(bak_c, cj)

brier_json = before['brier']
brier_recomputed = float(brier_score_loss(yt, p))
auc_recomputed = float(roc_auc_score(yt, p))
q = pd.qcut(p, 10, duplicates='drop')
cal = pd.DataFrame({'p': p, 'y': yt}).groupby(q, observed=True).agg(mean_pred=('p', 'mean'),
                                                                     obs_freq=('y', 'mean'), n=('y', 'size'))
cal.index = cal.index.astype(str)
cal.to_csv(os.path.join(S.EVID, 'fig_reliability_bins.csv'))
ece = float((cal.n * (cal.mean_pred - cal.obs_freq).abs()).sum() / cal.n.sum())

fig, ax = plt.subplots(figsize=(S.SINGLE, 2.6))
ax.plot([0, 1], [0, 1], color=S.MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1, label='Perfect calibration')
ax.plot(cal.mean_pred, cal.obs_freq, color=S.BLUE, marker='o', ms=4.5, mec='white', mew=0.8, zorder=3,
        label='Deployed model, 10 quantile bins')
ax.plot(p, np.full_like(p, -0.035), '|', color=S.BLUE, ms=4, alpha=0.25, mew=0.5, rasterized=True, zorder=2)
ax.text(0.03, 0.93, f'Brier score = {brier_json:.3f}\nn = {len(p):,} held-out patients',
        transform=ax.transAxes, ha='left', va='top', fontsize=7, color=S.INK, linespacing=1.2)
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.07, 1.03)
ax.set_xlabel('Predicted probability of weaning success')
ax.set_ylabel('Observed frequency')
ax.set_aspect('equal', adjustable='box')
ax.legend(loc='lower right', bbox_to_anchor=(1.02, 0.2))
S.save(fig, 'fig_reliability')

N.update(fig4_brier_annotated=brier_json, fig4_brier_recomputed=round(brier_recomputed, 6),
         fig4_auc_recomputed=round(auc_recomputed, 6), fig4_auc_json=before['auc'],
         fig4_n_test=int(len(p)), fig4_test_positive_rate=float(yt.mean()),
         fig4_n_bins=int(len(cal)), fig4_ece_quantile10=round(ece, 4),
         fig4_bins=cal.reset_index().round(4).to_dict(orient='records'),
         headline_returned_equals_json=bool(h == before))
json.dump(N, open(os.path.join(S.EVID, 'fig_model_panels_numbers.json'), 'w'), indent=1, default=str)
print(json.dumps(N, indent=1, default=str))
