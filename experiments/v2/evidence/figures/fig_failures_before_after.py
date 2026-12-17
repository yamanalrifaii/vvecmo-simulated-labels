"""Figure 1: three sanity checks, v1 versus v2.

(a) change in PaCO2 across the first sweep-gas withdrawal
    v1: sg_75pct_paco2 - bf_2_0L_paco2, v1 modelling cohort (review_response.cohort())
    v2: sg_75pct_paco2 - fdo2_21pct_paco2, all v2 patients
(b) PaO2 at the first sweep step (sg_75pct_pao2), log axis, 700 mmHg reference
(c) distinct trial_120min_pao2 values (rounded to 4 dp) per entry severity,
    pilot_grid.csv (standard patient files) vs pilot_grid_v2.csv (per-patient profile)

Writes paper/methods/figures/fig_failures_before_after.{pdf,png} and
experiments/v2/evidence/figures/fig_failures_before_after_numbers.json
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as S  # noqa: E402

sys.path.insert(0, os.path.join(S.REPO, 'experiments'))
import review_response as rr  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

S.apply()
V2_CSV = os.path.join(S.REPO, 'data', 'vv_ecmo_pulse_v2_5000.csv')
PG1 = os.path.join(S.REPO, 'data', 'pilot_grid.csv')
PG2 = os.path.join(S.REPO, 'data', 'pilot_grid_v2.csv')
REF_PAO2 = 700.0

# ---------------- data ----------------
v1, info = rr.cohort()
v2 = pd.read_csv(V2_CSV)
a1 = (v1.sg_75pct_paco2 - v1.bf_2_0L_paco2).dropna().values
a2 = (v2.sg_75pct_paco2 - v2.fdo2_21pct_paco2).dropna().values
b1 = v1.sg_75pct_pao2.dropna().values
b2 = v2.sg_75pct_pao2.dropna().values


def distinct(path):
    d = pd.read_csv(path)
    g = d.groupby('entry_ards_severity')
    return (g.trial_120min_pao2.apply(lambda s: int(s.round(4).nunique())),
            g.size().astype(int))


c1, n1 = distinct(PG1)
_pg1 = pd.read_csv(PG1)
per_sex = _pg1.groupby(['entry_ards_severity', 'sex']).trial_120min_pao2.apply(lambda s: s.round(4).nunique())
ONE_PER_SEX = bool((per_sex == 1).all())
c2, n2 = distinct(PG2)
assert list(c1.index) == list(c2.index)

N = dict(
    v1_cohort_n=int(len(v1)), v1_cohort_info=info, v2_n=int(len(v2)),
    a_v1_n=int(len(a1)), a_v2_n=int(len(a2)),
    a_v1_frac_rising=float((a1 > 0).mean()), a_v2_frac_rising=float((a2 > 0).mean()),
    a_v1_n_rising=int((a1 > 0).sum()), a_v2_n_rising=int((a2 > 0).sum()),
    a_v1_median=float(np.median(a1)), a_v2_median=float(np.median(a2)),
    b_v1_n=int(len(b1)), b_v2_n=int(len(b2)),
    b_v1_median=float(np.median(b1)), b_v2_median=float(np.median(b2)),
    b_v1_max=float(b1.max()), b_v2_max=float(b2.max()),
    b_v1_frac_above_700=float((b1 > REF_PAO2).mean()), b_v2_frac_above_700=float((b2 > REF_PAO2).mean()),
    c_standard_files_distinct={f'{k:g}': int(v) for k, v in c1.items()},
    c_profile_distinct={f'{k:g}': int(v) for k, v in c2.items()},
    c_patients_per_severity_standard={f'{k:g}': int(v) for k, v in n1.items()},
    c_standard_one_value_per_sex=ONE_PER_SEX,
    c_patients_per_severity_profile={f'{k:g}': int(v) for k, v in n2.items()},
)


def pct(x):
    return f'{100 * x:.1f}%'


# ---------------- figure ----------------
rng = np.random.default_rng(0)
fig, axs = plt.subplots(1, 3, figsize=(S.DOUBLE, 2.2),
                        gridspec_kw=dict(width_ratios=[0.92, 0.92, 1.55], wspace=0.5))


def strip_box(ax, data, colors):
    for i, (vals, col) in enumerate(zip(data, colors)):
        x = i + rng.uniform(-0.22, 0.22, len(vals))
        ax.scatter(x, vals, s=1.2, color=col, alpha=0.35, linewidths=0, rasterized=True, zorder=2)
        bp = ax.boxplot([vals], positions=[i], widths=0.55, showfliers=False, patch_artist=True,
                        medianprops=dict(color=S.INK, lw=1.0),
                        boxprops=dict(facecolor='none', edgecolor=S.INK, lw=0.7),
                        whiskerprops=dict(color=S.INK, lw=0.7), capprops=dict(color=S.INK, lw=0.7))
        for k in bp:
            for art in bp[k]:
                art.set_zorder(3)
    ax.set_xticks([0, 1])
    ax.set_xlim(-0.6, 1.6)
    ax.grid(axis='x', visible=False)


# (a) symlog: v1 spans tens of mmHg (negative), v2 sub-1 mmHg (positive)
ax = axs[0]
strip_box(ax, [a1, a2], [S.ORANGE, S.BLUE])
ax.set_yscale('symlog', linthresh=1, linscale=1)
ax.axhline(0, color=S.INK2, lw=0.8, zorder=1)
ticks = [-50, -10, -1, 0, 1, 10]
ax.yaxis.set_major_locator(FixedLocator(ticks))
ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'.replace('-', '−')))
ax.set_ylim(-80, 40)
ax.set_xticklabels([f'v1\nn={len(a1):,}', f'v2\nn={len(a2):,}'])
ax.set_ylabel('ΔPaCO$_2$, first sweep step (mmHg)\n(symmetric log scale)')
for i, f in enumerate([N['a_v1_frac_rising'], N['a_v2_frac_rising']]):
    ax.text(i, 13, f'{pct(f)}\nrise', ha='center', va='top', fontsize=7, color=S.INK, linespacing=1.1)
S.panel_label(ax, 'a', x=-0.30)

# (b) PaO2, log axis
ax = axs[1]
strip_box(ax, [b1, b2], [S.ORANGE, S.BLUE])
ax.set_yscale('log')
ax.set_ylim(40, 20000)
ax.yaxis.set_major_locator(FixedLocator([50, 100, 200, 500, 1000, 2000, 5000]))
ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
ax.axhline(REF_PAO2, color=S.INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
ax.text(1.0, REF_PAO2 * 0.86, '≈700 mmHg:\napprox. maximum\non 100% O$_2$\nat sea level',
        ha='center', va='top', fontsize=7, color=S.INK2, linespacing=1.1)
ax.set_xticklabels([f'v1\nn={len(b1):,}', f'v2\nn={len(b2):,}'])
ax.set_ylabel('PaO$_2$, first sweep step (mmHg, log)')
for i, f in enumerate([N['b_v1_frac_above_700'], N['b_v2_frac_above_700']]):
    ax.text(i, 19000, f'{pct(f)}\nabove 700', ha='center', va='top', fontsize=7, color=S.INK, linespacing=1.1)
S.panel_label(ax, 'b', x=-0.30)

# (c) distinct physiologies per severity
ax = axs[2]
sev = np.array(c1.index, float)
xi = np.arange(len(sev))
w = 0.36
ax.bar(xi - w / 2 - 0.01, c1.values, width=w, color=S.ORANGE, label='Standard files', zorder=2)
ax.bar(xi + w / 2 + 0.01, c2.values, width=w, color=S.BLUE, label='Own profile', zorder=2)
for x, v in zip(xi, c1.values):
    ax.text(x - w / 2 - 0.01, v + 0.4, str(int(v)), ha='center', va='bottom', fontsize=7, color=S.INK)
ax.set_xticks(xi)
ax.set_xticklabels([f'{s:.2f}' for s in sev])
ax.set_xlim(-0.6, len(sev) - 0.4)
ax.set_ylim(0, 33)
ax.set_yticks([0, 5, 10, 15, 20, 25])
ax.grid(axis='x', visible=False)
ax.set_xlabel('Entry ARDS severity')
ax.set_ylabel('Distinct off-sweep PaO$_2$\nvalues (of 25 patients)')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=2, handlelength=1.0, columnspacing=1.0)
S.panel_label(ax, 'c', x=-0.20)

pdf, png = S.save(fig, 'fig_failures_before_after')
N['outputs'] = [pdf, png]
json.dump(N, open(os.path.join(S.EVID, 'fig_failures_before_after_numbers.json'), 'w'), indent=1)
print(json.dumps(N, indent=1))
