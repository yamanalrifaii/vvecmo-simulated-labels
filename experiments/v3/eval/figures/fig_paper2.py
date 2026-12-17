#!/usr/bin/env python3
"""
Paper 2 figures from saved outputs only (no fitting, no simulation), in Paper 1's shared style
(experiments/v2/evidence/figures/figstyle.py: palette slots 1-3, print sizes of apply_v22).

Colour by configuration, validated as a set with the dataviz validator (--pairs all, light surface: all checks pass;
aqua below 3:1 contrast, so every series is direct-labelled and has its own marker):
  v2.2 (Pulse 4.3.2)  blue  #2a78d6  circle
  v3 spontaneous      aqua  #1baf7a  square
  v3 ventilated       orange #eb6834 triangle

fig_simulator  (a) success by entry severity, three configurations, the same 4,973 patients
               [experiments/v3/analysis/v3_first_analysis.json A_engines.by_severity_v22 / _v3, B_arms.vent_by_severity]
               (b) ventilated success by predicted-body-weight quintile within entry-severity bins (POST HOC)
               [experiments/v3/eval/vent_label_drivers.json]
fig_lessons    (a) reserve: deployed CV AUC (20-seed mean +/- SD) vs label-flip probability rho, with the expected
               perfect-ranker value (a + b)/2 as a dashed line [experiments/v22/e3_reserve_band.csv,
               v22_claim_diff.json N1_flip_ceiling; experiments/v3/eval/<arm>_med/e3_reserve_band.csv, perfect_ranker.json]
               (b) the seven sweep-step deltas alone under sourced noise, rho 0 [v22_claim_diff.json N4_noise;
               experiments/v3/eval/<arm>_med/noise_by_block.csv]
Writes paper/v3/figures/{fig_simulator,fig_lessons}.{pdf,png} and fig_paper2_numbers.json (every plotted value).
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/figures/fig_paper2.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'experiments', 'v2', 'evidence', 'figures'))
import figstyle as fs  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

OUT = os.path.join(ROOT, 'paper', 'v3', 'figures')
EV = os.path.join(ROOT, 'experiments', 'v3', 'eval')
CFG = [('v2.2 (Pulse 4.3.2)', fs.BLUE, 'o'), ('v3 spontaneous', fs.AQUA, 's'), ('v3 ventilated', fs.ORANGE, '^')]
SEQ = ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b']   # reference blue ramp, 100-700
BIN_LABELS = ['<0.10', '0.10–0.15', '0.15–0.20', '0.20–0.25', '0.25–0.30', '0.30–0.35', '0.35–0.40']
NUM = {}


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + '.pdf'), **fs.SAVE_PDF)
    fig.savefig(os.path.join(OUT, name + '.png'), bbox_inches='tight', pad_inches=0.02, dpi=300)
    plt.close(fig)


def legend(ax, loc):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=m, markersize=4.5, markeredgecolor='white', markeredgewidth=0.6, lw=1.4)
         for _, c, m in CFG]
    ax.legend(h, [nm for nm, _, _ in CFG], loc=loc, fontsize=fs.TEXT_V22 - 0.6, handlelength=1.8)


def end_label(ax, x, y, text, color_marker, dy=0.0):
    ax.annotate(text, (x, y), xytext=(4, dy), textcoords='offset points', va='center', ha='left',
                color=fs.INK, fontsize=fs.TEXT_V22)


def heatmap(ax, tab, edges, xlabel, fmt, panel, ylabel=True):
    """Success by quintile (columns) within entry-severity bins (rows); sequential blue, values printed in cells."""
    rows = list(tab.keys())
    M = np.array([[tab[r][str(q)] for q in range(5)] for r in rows])
    cmap = LinearSegmentedColormap.from_list('seq_blue', SEQ)
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect='auto')
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, f'{v:.2f}', ha='center', va='center', fontsize=fs.TEXT_V22 - 0.6,
                    color='white' if v > 0.55 else fs.INK)
    ax.set_xticks(range(5))
    ax.set_xticklabels([fmt.format(edges[q], edges[q + 1]) for q in range(5)], rotation=30, ha='right')
    row_labels = {'[0.0, 0.15)': '<0.15', '[0.15, 0.2)': '0.15–0.20', '[0.2, 0.25)': '0.20–0.25',
                  '[0.25, 0.3)': '0.25–0.30', '[0.3, 0.35)': '0.30–0.35', '[0.35, 0.4)': '0.35–0.40'}
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([row_labels[r] for r in rows] if ylabel else [])
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel('Entry ARDS severity')
    for sp in ('top', 'right', 'left', 'bottom'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0)
    fs.panel_label(ax, panel)
    return dict(rows=rows, edges=edges, success=M.tolist())


def fig_simulator():
    """Success by entry severity, five configurations (the three ventilated designs share orange, told apart by line style
    and marker, so no fourth hue is needed); run C on its 4,950 patients (configs_runc.json). Direct labels only, no
    legend box (2026-11-24 review)."""
    fa = json.load(open(os.path.join(ROOT, 'experiments', 'v3', 'analysis', 'v3_first_analysis.json')))
    chk = json.load(open(os.path.join(ROOT, 'experiments', 'v3', 'evidence', 'check_full_v3.json')))
    series = {'v2.2 (Pulse 4.3.2)': fa['A_engines']['by_severity_v22'], 'v3 spontaneous': fa['A_engines']['by_severity_v3'],
              'v3 ventilated': fa['B_arms']['vent_by_severity'],
              'v3 ventilated, pressure per patient': chk['ventilated_pct']['outcome']['by_entry_severity'],
              'v3 ventilated, metabolic rate from PBW': json.load(open(os.path.join(ROOT, 'experiments', 'v3', 'eval',
                                                                                   'configs_runc.json')))['by_entry_severity']}
    keys = list(series['v3 ventilated'].keys())
    assert len(keys) == len(BIN_LABELS) and all(list(series[n].keys()) == keys for n in series)
    style = {'v2.2 (Pulse 4.3.2)': (fs.BLUE, 'o', '-'), 'v3 spontaneous': (fs.AQUA, 's', '-'),
             'v3 ventilated': (fs.ORANGE, '^', '-'), 'v3 ventilated, pressure per patient': (fs.ORANGE, 'D', (0, (4, 2))),
             'v3 ventilated, metabolic rate from PBW': (fs.ORANGE, 'v', (0, (1, 1.5)))}
    label = {'v2.2 (Pulse 4.3.2)': 'v2.2', 'v3 spontaneous': 'v3 spontaneous', 'v3 ventilated': 'ventilated, fixed',
             'v3 ventilated, pressure per patient': 'ventilated, per patient',
             'v3 ventilated, metabolic rate from PBW': 'metabolism from PBW'}
    nudge = {'v2.2 (Pulse 4.3.2)': 0, 'v3 spontaneous': -9, 'v3 ventilated': -1, 'v3 ventilated, pressure per patient': 0,
             'v3 ventilated, metabolic rate from PBW': 0}
    fig, a = plt.subplots(figsize=(fs.SINGLE * 1.25, 2.6))
    x = np.arange(len(keys))
    NUM['simulator'] = {}
    for nm, (col, mk, ls) in style.items():
        y = [series[nm][k]['success'] for k in keys]
        NUM['simulator'][nm] = dict(zip(BIN_LABELS, y))
        a.plot(x, y, color=col, marker=mk, ls=ls, markersize=4.5, markeredgecolor='white', markeredgewidth=0.6, lw=1.6,
               clip_on=False, zorder=3)
        end_label(a, x[-1], y[-1], label[nm], col, nudge[nm])
    a.set_xticks(x)
    a.set_xticklabels(BIN_LABELS, rotation=35, ha='right')
    a.set_xlim(-0.3, len(keys) - 0.3)
    a.set_ylim(0, 1.02)
    a.set_xlabel('Entry ARDS severity')
    a.set_ylabel('Weaning success')
    NUM['simulator']['n_per_bin'] = dict(zip(BIN_LABELS, [series['v3 ventilated'][k]['n'] for k in keys]))
    fig.tight_layout()
    save(fig, 'fig_simulator')


def fig_ventilation():
    """Where body size enters the ventilated label: fixed pressure by PBW; pressure per patient by PBW and by weight / PBW."""
    vld = json.load(open(os.path.join(EV, 'vent_label_drivers.json')))['ventilated']
    vr = json.load(open(os.path.join(EV, 'ventpct_reading.json')))['per_patient_pressure']
    ph = json.load(open(os.path.join(EV, 'ventpct_drivers_posthoc.json')))['per-patient pressure']
    assert [round(v, 6) for v in vld['pbw_quintile_edges_kg']] == [round(v, 6) for v in vr['pbw_quintile_edges_kg']]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(fs.DOUBLE, 2.55))
    NUM['ventilation'] = dict(
        a_fixed_by_pbw=heatmap(a, vld['success_by_severity_x_pbw_quintile'], vld['pbw_quintile_edges_kg'],
                               'PBW quintile (kg)', '{:.0f}–{:.0f}', '(a)'),
        b_per_patient_by_pbw=heatmap(b, vr['success_by_severity_x_pbw_quintile'], vr['pbw_quintile_edges_kg'],
                                     'PBW quintile (kg)', '{:.0f}–{:.0f}', '(b)', ylabel=False),
        c_per_patient_by_weight_over_pbw=heatmap(c, ph['success_by_severity_x_weight_over_pbw_quintile'],
                                                 ph['weight_over_pbw_quintile_edges'], 'Weight / PBW quintile',
                                                 '{:.2f}–{:.2f}', '(c)', ylabel=False))
    fig.tight_layout(w_pad=1.0)
    save(fig, 'fig_ventilation')


def fig_lessons():
    cd = json.load(open(os.path.join(ROOT, 'experiments', 'v2', 'evidence', 'v22_claim_diff.json')))['N']
    arms = {'v3 spontaneous': 'spontaneous_med', 'v3 ventilated': 'ventilated_med',
            'v3 ventilated, pressure per patient': 'ventilated_pct_med'}
    e3 = {'v2.2 (Pulse 4.3.2)': pd.read_csv(os.path.join(ROOT, 'experiments', 'v22', 'e3_reserve_band.csv'))}
    e3.update({k: pd.read_csv(os.path.join(EV, v, 'e3_reserve_band.csv')) for k, v in arms.items()})
    pr = {k: json.load(open(os.path.join(EV, v, 'perfect_ranker.json'))) for k, v in arms.items()}
    # v2.2 perfect ranker: Paper 1's analytic values (N1_flip_ceiling, success rate 0.7924)
    fc22 = cd['N1_flip_ceiling']['v22']
    assert abs(fc22['prevalence'] - 0.7924) < 1e-9
    noise = {'v2.2 (Pulse 4.3.2)': pd.DataFrame(cd['N4_noise'])}
    noise.update({k: pd.read_csv(os.path.join(EV, v, 'noise_by_block.csv')) for k, v in arms.items()})
    # the two ventilated designs share orange and differ by marker (and, in (b), line style), as in Fig. 1
    style = {'v2.2 (Pulse 4.3.2)': (fs.BLUE, 'o', '-', 'v2.2'), 'v3 spontaneous': (fs.AQUA, 's', '-', 'v3 spontaneous'),
             'v3 ventilated': (fs.ORANGE, '^', '-', 'ventilated, fixed'),
             'v3 ventilated, pressure per patient': (fs.ORANGE, 'D', (0, (4, 2)), 'ventilated, per patient')}

    fig, (a, b) = plt.subplots(1, 2, figsize=(fs.DOUBLE, 2.45))
    NUM['lessons_a'], NUM['lessons_b'] = {}, {}
    # end points at rho 0.15: fixed 0.818, per patient 0.788, v2.2 0.776 -> labels spread above, level and below
    nudge_a = {'v2.2 (Pulse 4.3.2)': -10, 'v3 spontaneous': 0, 'v3 ventilated': 10, 'v3 ventilated, pressure per patient': 0}
    for nm, (col, mk, _, lab) in style.items():
        t = e3[nm]
        a.errorbar(t.rho, t.cv_auc_mean, yerr=t.cv_auc_sd, color=col, marker=mk, markersize=4.5, lw=0, elinewidth=0.8,
                   capsize=0, markeredgecolor='white', markeredgewidth=0.6, zorder=3)
        if nm in pr:
            prv = [pr[nm][str(r)]['auc_perfect_ranker'] for r in t.rho]
        else:
            prv = [fc22[f'rho_{r:g}']['analytic']['auc_perfect_ranker'] for r in t.rho]
        a.plot(t.rho, prv, color=col, lw=1.0, ls=(0, (3, 2)), zorder=2)
        NUM['lessons_a'][nm] = dict(rho=t.rho.tolist(), cv_auc_mean=t.cv_auc_mean.tolist(), cv_auc_sd=t.cv_auc_sd.tolist(),
                                    perfect_ranker=[float(v) for v in prv])
        end_label(a, t.rho.iloc[-1], t.cv_auc_mean.iloc[-1], lab, col, nudge_a[nm])
    a.set_xlim(-0.005, 0.24)
    a.set_xticks([0, 0.04, 0.08, 0.12, 0.15])
    a.set_ylim(0.55, 1.01)
    a.set_xlabel('Label-flip probability ρ')
    a.set_ylabel('CV AUC (20 seeds)')
    a.text(0.02, 0.06, 'markers: model; dashed: perfect ranker (a + b)/2', transform=a.transAxes, fontsize=fs.TEXT_V22 - 0.6,
           color=fs.INK2)
    fs.panel_label(a, '(a)')

    nudge_b = {'v2.2 (Pulse 4.3.2)': -9, 'v3 spontaneous': 2, 'v3 ventilated': 6, 'v3 ventilated, pressure per patient': -3}
    for nm, (col, mk, ls, lab) in style.items():
        t = noise[nm]
        t = t[(t.set == 'sweep-step deltas only (7)') & (t.rho == 0)].sort_values('lam')
        b.errorbar(t.lam, t.cv_auc_mean, yerr=t.cv_auc_sd, color=col, marker=mk, ls=ls, markersize=4.5, lw=1.4,
                   elinewidth=0.8, capsize=0, markeredgecolor='white', markeredgewidth=0.6, zorder=3)
        NUM['lessons_b'][nm] = dict(lam=t.lam.tolist(), cv_auc_mean=t.cv_auc_mean.tolist(), cv_auc_sd=t.cv_auc_sd.tolist())
        end_label(b, t.lam.iloc[-1], t.cv_auc_mean.iloc[-1], lab, col, nudge_b[nm])
    b.axhline(0.5, color=fs.MUTED, lw=0.8, ls=(0, (2, 2)), zorder=1)
    b.text(0.02, 0.505, 'chance', fontsize=fs.TEXT_V22 - 0.6, color=fs.INK2, va='bottom')
    b.set_xlim(-0.05, 3.3)
    b.set_xticks([0, 0.5, 1, 1.5, 2])
    b.set_ylim(0.45, 1.01)
    b.set_xlabel('Measurement-error multiple λ')
    b.set_ylabel('CV AUC, sweep-step deltas only')
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, marker=m, ls=l, markersize=4.5, markeredgecolor='white', markeredgewidth=0.6, lw=1.4)
         for c, m, l, _ in style.values()]
    b.legend(h, [v[3] for v in style.values()], loc='upper right', fontsize=fs.TEXT_V22 - 0.6, handlelength=2.2)
    fs.panel_label(b, '(b)')
    fig.tight_layout(w_pad=2.0)
    save(fig, 'fig_lessons')


def main():
    fs.apply_v22()
    fig_simulator()
    fig_ventilation()
    fig_lessons()
    json.dump(NUM, open(os.path.join(OUT, 'fig_paper2_numbers.json'), 'w'), indent=1)
    print('written', sorted(os.listdir(OUT)))


if __name__ == '__main__':
    main()
