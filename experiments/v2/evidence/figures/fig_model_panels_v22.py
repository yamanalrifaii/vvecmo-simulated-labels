"""Fig. 3(a)-(c) on the v2.2 dataset of record, from the saved v2.2 experiment outputs, in the shared style.

Port of fig_model_panels.py (v2 script left unchanged; its figures are preserved in
paper/methods/figures/v2/). Inputs are the outputs of
    experiments/v2_experiments.py --data data/vv_ecmo_pulse_v22_5000.csv --out experiments/v22

fig_auc_vs_reserve : experiments/v22/e3_reserve_band.csv
fig_auc_vs_noise   : experiments/v22/e4_noise_sweep.csv
fig_reliability    : reference model on v2.2 (rho = 0.04, reserve seed 3010) on its held-out test set.
                     Predictions come from v2_experiments.load() + e6() with the module's CSV pointed at
                     the v2.2 dataset and its OUT pointed at a TEMPORARY directory, so the saved
                     experiments/v22/e6_headline.json and e6_coefficients.csv are never opened for
                     writing. The recomputed files must be byte-identical to the saved ones, and the saved
                     files' sha256 / size / mtime must be unchanged afterwards; otherwise the script stops
                     before any figure is written. 10 quantile bins; the Brier score shown is the saved
                     experiments/v22/e6_headline.json value.

All checks run before any figure is saved. The script refuses to write a paper figure unless its v2
version is preserved in paper/methods/figures/v2/.

Revision 2026-10-21 (Section VII layout): the three panels sit side by side in one figure* (panels a-c),
so each is drawn at its printed size (about one third of the 7.16 in text width) and its fonts print at
the shared style's native size; labels are shortened to fit. Panel (a) adds the perfect-ranker value
(a + b)/2 under independent label flips, computed analytically from the v2.2 success rate and checked
against experiments/v2/evidence/v22_claim_diff.json (N.N1_flip_ceiling.v22) before anything is saved.
No experiment output is recomputed differently; experiments/v22 is read only.

Revision 2026-10-22 (style review ST01, ST08; plotted values unchanged): the paper places each panel at
height 1.5 in, which prints it at 0.874 of its saved size, so text is enlarged by about 1/0.87
(figstyle.apply_v22) and each page keeps its saved size (figstyle.fit_saved_size): (a) and (b) as on
2026-10-21; (c) is fitted to the same 123.5 pt height (it was 129.1 pt, print scale 0.837). In (a) the
y axis starts at 0.6 so that the larger legend clears the curves, rho is labelled as a label-flip
probability, rho = 0.04 is the "main setting" (was "deployed"), and the unperturbed-label series is aqua
(orange is reserved for v1 / defective). In (b) the 0.25 tick is unlabelled; its label touched 0.5.

Writes paper/methods/figures/{fig_auc_vs_reserve,fig_auc_vs_noise,fig_reliability}.{pdf,png} and
experiments/v2/evidence/figures/fig_model_panels_v22_numbers.json, fig_reliability_bins_v22.csv
Run: backend/.venv/bin/python -B experiments/v2/evidence/figures/fig_model_panels_v22.py
"""
import filecmp
import importlib.util
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as S  # noqa: E402
import v22_figutil as U  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.metrics import brier_score_loss, roc_auc_score  # noqa: E402

S.apply_v22()
V22 = os.path.join(S.REPO, 'experiments', 'v22')
V22_CSV = os.path.join(S.REPO, 'data', 'vv_ecmo_pulse_v22_5000.csv')
V2_NUMBERS = os.path.join(S.EVID, 'fig_model_panels_numbers.json')        # read only
OUT_JSON = os.path.join(S.EVID, 'fig_model_panels_v22_numbers.json')
BINS_CSV = os.path.join(S.EVID, 'fig_reliability_bins_v22.csv')
RHO_MAIN = 0.04
HJ = os.path.join(V22, 'e6_headline.json')
CJ = os.path.join(V22, 'e6_coefficients.csv')


def rel(p):
    return os.path.relpath(p, S.REPO)


N = {'dataset': 'v2.2 (data/vv_ecmo_pulse_v22_5000.csv)', 'script': rel(os.path.abspath(__file__))}

# ---------------- provenance ----------------
man = json.load(open(os.path.splitext(V22_CSV)[0] + '.manifest.json'))
got = U.sha256(V22_CSV)
if got != man['output_sha256']:
    raise SystemExit(f'{V22_CSV}: sha256 {got} does not match its manifest')
log_head = open(os.path.join(V22, 'run.log')).read().splitlines()[:3]
if not log_head or os.path.abspath(log_head[0].split(None, 1)[1]) != os.path.abspath(V22_CSV):
    raise SystemExit(f'experiments/v22/run.log does not name the v2.2 dataset: {log_head[:1]}')
inputs = [os.path.join(V22, f) for f in ('e3_reserve_band.csv', 'e4_noise_sweep.csv', 'e6_headline.json',
                                         'e6_coefficients.csv', 'run.log')]
N['provenance'] = dict(v22_dataset=dict(path=rel(V22_CSV), sha256=got, sha256_matches_manifest=True),
                       experiments_run_log_head=log_head,
                       experiment_inputs={rel(p): U.sha256(p) for p in inputs},
                       experiments_script=rel(os.path.join(S.REPO, 'experiments', 'v2_experiments.py')),
                       experiments_script_sha256=U.sha256(os.path.join(S.REPO, 'experiments', 'v2_experiments.py')))

# ---------------- E6 recompute (never writes into experiments/v22) ----------------
saved_before = {rel(p): U.file_state(p) for p in (HJ, CJ)}
saved_h = json.load(open(HJ))
spec = importlib.util.spec_from_file_location('v2x', os.path.join(S.REPO, 'experiments', 'v2_experiments.py'))
v2x = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v2x)
with tempfile.TemporaryDirectory(prefix='e6_v22_recompute_') as tmp:
    v2x.CSV, v2x.OUT = V22_CSV, tmp            # load() reads CSV, e6() writes into OUT (module globals)
    d, X, y = v2x.load()
    h, coef, p, yt = v2x.e6(X, y, d)
    rec_h, rec_c = os.path.join(tmp, 'e6_headline.json'), os.path.join(tmp, 'e6_coefficients.csv')
    same_h = filecmp.cmp(rec_h, HJ, shallow=False)
    same_c = filecmp.cmp(rec_c, CJ, shallow=False)
    rec_sha = {'e6_headline.json': U.sha256(rec_h), 'e6_coefficients.csv': U.sha256(rec_c)}
saved_after = {rel(p): U.file_state(p) for p in (HJ, CJ)}
N['e6_recompute'] = dict(
    method='v2_experiments.e6() with OUT = temporary directory (deleted); saved files not opened for writing',
    recomputed_sha256=rec_sha,
    headline_byte_identical_to_saved=bool(same_h), coefficients_byte_identical_to_saved=bool(same_c),
    returned_headline_equals_saved_json=bool(h == saved_h),
    saved_files_before=saved_before, saved_files_after=saved_after,
    saved_files_untouched=bool(saved_before == saved_after))
if not (same_h and same_c and h == saved_h and saved_before == saved_after):
    raise SystemExit('E6 recompute does not match the saved v2.2 outputs (or they changed); no figure written:\n'
                     + json.dumps(N['e6_recompute'], indent=1))

# ---------------- reliability numbers ----------------
brier_json = saved_h['brier']
q = pd.qcut(p, 10, duplicates='drop')
cal = pd.DataFrame({'p': p, 'y': yt}).groupby(q, observed=True).agg(mean_pred=('p', 'mean'),
                                                                     obs_freq=('y', 'mean'), n=('y', 'size'))
cal.index = cal.index.astype(str)
ece = float((cal.n * (cal.mean_pred - cal.obs_freq).abs()).sum() / cal.n.sum())

# Panel sizes for the Section VII figure* (three panels in one row of the 7.16 in text width). The paper
# places each panel at height 1.5 in (108 pt), so every saved page is fitted to PAGE_H (print scale 0.874)
# and must stay narrower than its minipage (0.335, 0.33 and 0.26 \textwidth = 172.2, 169.6, 133.7 pt placed).
PAGE_H = 123.508                 # pt, as the 2026-10-21 panels (a) and (b)
RES_W, NOISE_W = 170.068, 167.448  # pt, as on 2026-10-21; (c) has square axes, so its width follows
MINIPAGE_PT = dict(fig_auc_vs_reserve=172.2, fig_auc_vs_noise=169.6, fig_reliability=133.7)
PANEL_W, PANEL_H = 2.4, 1.75     # panels (a) and (b), starting size (inches) before the fit
REL_W, REL_H = 1.95, 1.85        # panel (c), starting size

# ---------------- Fig 2: AUC vs reserve fraction (panel a) ----------------
t3 = pd.read_csv(os.path.join(V22, 'e3_reserve_band.csv'))
# Perfect-ranker value under independent label flips (as in v22_claim_diff.py, N1_flip_ceiling): with success
# rate s and flip probability rho, a and b are the shares of observed weans and of observed failures whose
# label is unflipped; a ranker that orders patients by their unperturbed label scores (a + b)/2.
SUCC = float(y.mean())


def perfect_ranker(rho, s=SUCC):
    rho = np.asarray(rho, float)
    a = s * (1 - rho) / (s * (1 - rho) + (1 - s) * rho)
    b = (1 - s) * (1 - rho) / ((1 - s) * (1 - rho) + s * rho)
    return (a + b) / 2


CLAIM_DIFF = os.path.join(S.REPO, 'experiments', 'v2', 'evidence', 'v22_claim_diff.json')   # read only
cd = json.load(open(CLAIM_DIFF))['N']['N1_flip_ceiling']['v22']
if abs(cd['prevalence'] - SUCC) > 1e-9:
    raise SystemExit(f'success rate {SUCC} does not match v22_claim_diff.json prevalence {cd["prevalence"]}')
pr_check = []
for rho in t3.rho:
    ref = cd[f'rho_{rho:g}']['analytic']['auc_perfect_ranker']
    mine = float(perfect_ranker(rho))
    model = float(t3.loc[np.isclose(t3.rho, rho), 'cv_auc_mean'].iloc[0])
    pr_check.append(dict(rho=float(rho), perfect_ranker=round(mine, 6), claim_diff_value=round(ref, 6),
                         model_cv_mean_csv=model, model_minus_bound=round(model - mine, 4)))
    if abs(mine - ref) > 1e-9:
        raise SystemExit(f'perfect-ranker value at rho={rho} ({mine}) does not match {rel(CLAIM_DIFF)} ({ref})')
# the CSV means are rounded to 3 dp, so allow 0.0005 on top of the 0.002 stated in the paper
if max(abs(r_['model_minus_bound']) for r_ in pr_check) > 0.0025:
    raise SystemExit(f'model CV mean is not within 0.002 of the perfect-ranker value: {pr_check}')

LEG = dict(labelspacing=0.3, borderpad=0.25, handletextpad=0.5)   # compact legends for the larger text
fig2, ax = plt.subplots(figsize=(PANEL_W, PANEL_H))
ax.plot(t3.rho, t3.auc_vs_clean_labels, color=S.AQUA, marker='s', ms=3.2, mec='white', mew=0.7,
        ls=(0, (4, 2)), label='unperturbed labels', zorder=3)
ax.errorbar(t3.rho, t3.cv_auc_mean, yerr=t3.cv_auc_sd, color=S.BLUE, marker='o', ms=3.6,
            mec='white', mew=0.7, capsize=1.8, elinewidth=0.8, label='labels with reserve', zorder=3)
rr = np.linspace(0.0, float(t3.rho.max()), 301)
ax.plot(rr, perfect_ranker(rr), color=S.INK, lw=1.0, ls=(0, (1, 1.5)), label='perfect ranker',
        zorder=4)
r = t3[np.isclose(t3.rho, RHO_MAIN)].iloc[0]
ann2 = f'{r.cv_auc_mean:.3f}'
ax.annotate(ann2, (RHO_MAIN, r.cv_auc_mean), xytext=(-4, -5), textcoords='offset points',
            fontsize=S.TEXT_V22, color=S.INK, ha='right', va='top')
note2 = 'ρ = 0.04 (main setting)'
ax.text(RHO_MAIN + 0.003, 0.978, note2, fontsize=S.TEXT_V22, color=S.INK2, ha='left', va='top')
ax.set_xlabel('Label-flip probability ρ (reserve)')
ax.set_ylabel('AUC')
ax.set_xlim(-0.005, 0.155)
ax.set_xticks([0, 0.05, 0.10, 0.15])
ax.set_ylim(0.60, 1.01)
ax.set_yticks([0.6, 0.7, 0.8, 0.9, 1.0])
assert t3.cv_auc_mean.min() - t3.cv_auc_sd.max() > 0.60 and t3.auc_vs_clean_labels.max() < 1.01
leg2 = ax.legend(loc='lower left', bbox_to_anchor=(0.0, 0.0), handlelength=2.0, borderaxespad=0.3, **LEG)
page_pt = {'fig_auc_vs_reserve': S.fit_saved_size(fig2, RES_W, PAGE_H)}
# main-setting rho marker line: drawn from just above the legend to the top, so it never runs through the
# legend (after the fit, which moves the legend top in axes coordinates)
fig2.canvas.draw()
leg_top = ax.transAxes.inverted().transform(leg2.get_window_extent(fig2.canvas.get_renderer()))[1, 1]
ax.axvline(RHO_MAIN, ymin=min(leg_top + 0.03, 1.0), ymax=1.0, color=S.MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1)
N['fig2_points'] = t3.to_dict(orient='records')
N['fig2_cv_auc_at_rho_0.04'] = float(r.cv_auc_mean)
N['fig2_cv_auc_sd_at_rho_0.04'] = float(r.cv_auc_sd)
N['fig2_auc_vs_clean_at_rho_0.04'] = float(r.auc_vs_clean_labels)
N['fig2_cv_auc_range'] = [float(t3.cv_auc_mean.min()), float(t3.cv_auc_mean.max())]
N['fig2_auc_vs_clean_range'] = [float(t3.auc_vs_clean_labels.min()), float(t3.auc_vs_clean_labels.max())]
N['fig2_perfect_ranker'] = dict(success_rate=SUCC, source_checked=rel(CLAIM_DIFF), points=pr_check,
                                max_abs_model_minus_bound=max(abs(r_['model_minus_bound']) for r_ in pr_check))
N['fig2_shown_text'] = [ann2, note2]
N['fig2_layout_check'] = U.layout_check(fig2)

# ---------------- Fig 3: AUC vs measurement noise ----------------
t4 = pd.read_csv(os.path.join(V22, 'e4_noise_sweep.csv'))
fig3, ax = plt.subplots(figsize=(PANEL_W, PANEL_H))
styles = {0.0: (S.AQUA, 's', 'ρ = 0'), 0.04: (S.BLUE, 'o', 'ρ = 0.04 (main setting)')}
N['fig3_shown_text'] = []
for rho, g in t4.groupby('rho'):
    col, mk, lab = styles[round(rho, 2)]
    g = g.sort_values('lam')
    ax.errorbar(g.lam, g.cv_auc_mean, yerr=g.cv_auc_sd, color=col, marker=mk, ms=3.6, mec='white', mew=0.7,
                capsize=1.8, elinewidth=0.8, label=lab, zorder=3)
    last = g.iloc[-1]
    s = f'{last.cv_auc_mean:.3f}'
    ax.annotate(s, (last.lam, last.cv_auc_mean), xytext=(5, 0),
                textcoords='offset points', fontsize=S.TEXT_V22, color=S.INK, ha='left', va='center')
    N['fig3_shown_text'].append(s)
    N[f'fig3_cv_auc_rho{rho:g}_lam{last.lam:g}'] = float(last.cv_auc_mean)
    N[f'fig3_cv_auc_rho{rho:g}_lam0'] = float(g.iloc[0].cv_auc_mean)
ax.set_xlabel('Noise λ (× sourced 1σ error)')
ax.set_ylabel('CV AUC (mean ± SD)')
ax.set_xlim(-0.1, 2.45)
ax.set_xticks([0, 0.25, 0.5, 1.0, 1.5, 2.0])
ax.set_xticklabels(['0', '', '0.5', '1', '1.5', '2'])     # 0.25 keeps its tick and grid line, unlabelled
ax.set_ylim(0.90, 1.005)
assert (t4.cv_auc_mean - t4.cv_auc_sd).min() > 0.90 and (t4.cv_auc_mean + t4.cv_auc_sd).max() < 1.005
ax.legend(loc='center right', bbox_to_anchor=(1.0, 0.55), **LEG)
page_pt['fig_auc_vs_noise'] = S.fit_saved_size(fig3, NOISE_W, PAGE_H)
N['fig3_points'] = t4.to_dict(orient='records')
N['fig3_layout_check'] = U.layout_check(fig3)

# ---------------- Fig 4: reliability ----------------
fig4, ax = plt.subplots(figsize=(REL_W, REL_H))
ax.plot([0, 1], [0, 1], color=S.MUTED, lw=0.8, ls=(0, (3, 2)), zorder=1, label='ideal')
# Legend in the empty lower-right corner; at the v2 position the calibration curve and the diagonal ran
# through the legend text. Labels shortened for the one-third-width panel.
ax.plot(cal.mean_pred, cal.obs_freq, color=S.BLUE, marker='o', ms=3.8, mec='white', mew=0.7, zorder=3,
        label='model')
ax.plot(p, np.full_like(p, -0.035), '|', color=S.BLUE, ms=3.5, alpha=0.25, mew=0.5, rasterized=True, zorder=2)
txt4 = f'Brier {brier_json:.3f}\nn = {len(p):,}'
ax.text(0.04, 0.96, txt4, transform=ax.transAxes, ha='left', va='top', fontsize=S.TEXT_V22, color=S.INK,
        linespacing=1.2)
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(-0.07, 1.03)
ax.set_xticks([0, 0.5, 1.0])
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_xlabel('Predicted P(wean)')
ax.set_ylabel('Observed frequency')
ax.set_aspect('equal', adjustable='box')
ax.legend(loc='lower right', bbox_to_anchor=(1.02, 0.06), **LEG)
page_pt['fig_reliability'] = S.fit_saved_size(fig4, h_pt=PAGE_H, uniform=True)
N['fig4_layout_check'] = U.layout_check(fig4)

N.update(fig4_shown_text=txt4, fig4_brier_annotated=brier_json,
         fig4_brier_recomputed=round(float(brier_score_loss(yt, p)), 6),
         fig4_auc_recomputed=round(float(roc_auc_score(yt, p)), 6), fig4_auc_json=saved_h['auc'],
         fig4_auc_ci95_json=saved_h['auc_ci95'],
         fig4_n_test=int(len(p)), fig4_test_positive_rate=float(yt.mean()),
         fig4_n_bins=int(len(cal)), fig4_bin_n=sorted(set(int(v) for v in cal.n)),
         fig4_ece_quantile10=round(ece, 4),
         fig4_pred_range=[float(p.min()), float(p.max())],
         fig4_bins=cal.reset_index().round(4).to_dict(orient='records'))

# v2 values for comparison (read from the v2 numbers file, not recomputed)
v2n = json.load(open(V2_NUMBERS))
N['v2_figure_values_for_comparison'] = dict(source=rel(V2_NUMBERS), **{k: v2n[k] for k in (
    'fig2_cv_auc_at_rho_0.04', 'fig2_cv_auc_sd_at_rho_0.04', 'fig2_auc_vs_clean_at_rho_0.04', 'fig2_cv_auc_range',
    'fig3_cv_auc_rho0_lam0', 'fig3_cv_auc_rho0_lam2', 'fig3_cv_auc_rho0.04_lam0', 'fig3_cv_auc_rho0.04_lam2',
    'fig4_brier_annotated', 'fig4_auc_json', 'fig4_n_test', 'fig4_test_positive_rate', 'fig4_ece_quantile10')})

# ---------------- placement check: each page prints at height 1.5 in (108 pt) inside its minipage ----------------
place = {}
for name, (w, h) in page_pt.items():
    k = 108.0 / h
    place[name] = dict(page_pt=[round(w, 2), round(h, 2)], placed_pt=[round(w * k, 1), 108.0], scale=round(k, 4),
                       printed_text_pt=round(S.TEXT_V22 * k, 2), printed_label_pt=round(S.LABEL_V22 * k, 2))
    if abs(h - PAGE_H) > 0.1 or w * k > MINIPAGE_PT[name] - 2:
        raise SystemExit(f'{name} does not fit its 1.5 in slot; no figure written: {place[name]}')

# ---------------- save (only after every check above passed) ----------------
N['outputs'] = {}
for name, f in (('fig_auc_vs_reserve', fig2), ('fig_auc_vs_noise', fig3), ('fig_reliability', fig4)):
    U.guard_v2_preserved(name)
    for path in S.save(f, name):
        N['outputs'][rel(path)] = U.sha256(path)
cal.to_csv(BINS_CSV)
N['outputs'][rel(BINS_CSV)] = U.sha256(BINS_CSV)
json.dump(N, open(OUT_JSON, 'w'), indent=1, default=str)
print(json.dumps(N, indent=1, default=str))
print('\nPLACEMENT (height 1.5 in): ' + json.dumps(place))
issues = N['fig2_layout_check'] + N['fig3_layout_check'] + N['fig4_layout_check']
if issues:
    print('\nLAYOUT ISSUES:\n  ' + '\n  '.join(issues))
