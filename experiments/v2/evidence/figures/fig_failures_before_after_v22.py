"""Fig. 2 on the v2.2 dataset of record: three sanity checks, v1 versus v2.2.

Port of fig_failures_before_after.py (v2 script left unchanged; its figure is preserved in
paper/methods/figures/v2/). Same panels, same style (figstyle.py), same v1 inputs.

(a) change in PaCO2 across the first sweep-gas withdrawal
    v1:   sg_75pct_paco2 - bf_2_0L_paco2, v1 modelling cohort (review_response.cohort())
    v2.2: sg_75pct_paco2 - fdo2_21pct_paco2, all v2.2 patients
    Layout change vs v2: y-limit 300 (v2: 40; 2026-10-21: 100) and the "% rise" labels moved up into a
    band above the 10 mmHg gridline; at the v2 position they sat on that gridline and hid the largest v1
    rise (+4.08 mmHg).
(b) PaO2 at the first sweep step (sg_75pct_pao2), log axis, 700 mmHg reference.
    Layout change vs v2: the note on the 700 mmHg line now sits ABOVE the line (shifted right to clear
    the v1 cloud). On FiO2 0.30 the v2.2 values reach ~143 mmHg, and the v2 position (below the line)
    would overlap the v2.2 strip.
    Note text changed 2026-10-21 to agree with the paper caption: the line is at 700 mmHg, near the
    PO2 of humidified 100% O2 at sea level (713 mmHg); it was "approx. maximum on 100% O2 at sea level".
    Shortened 2026-10-22 to "700 mmHg: near the PO2 of 100% O2"; the caption keeps the full statement.
(c) distinct trial_120min_pao2 values (rounded to 4 dp) per fixed entry severity:
    data/pilot_grid.csv     standard patient files; generator c2ecaaf2 (archived as
                            simulations/generate_labeled_dataset.py.bak-pre-patients), room air
    data/pilot_grid_v22.csv own profile; v2.2 generator cad1829b, FiO2 0.30, gas-off refresh 60 s
    (the two pilots differ in generator version as well as in the patient model; see caption_notes)

Every input is hashed and checked against its manifest. The script refuses to write a paper figure
unless the v2 version of that file is preserved in paper/methods/figures/v2/.

Revision 2026-10-22 (style review ST01, ST08; plotted values unchanged): the paper places the figure at
75% of the text width, which prints it at 0.873 of its saved size, so text is enlarged by about 1/0.87
(figstyle.apply_v22) and the saved page is held at its 2026-10-21 size, 441.57 x 158.40 pt
(figstyle.fit_saved_size). To fit the larger text, the panels sit in a five-column grid whose gaps hold
the next panel's y labels; (b) writes "% above 700" as "> 700"; (c) labels every other severity and
stacks its legend. Panel tags are "(a)"-"(c)" in regular weight, as in the captions.

Writes paper/methods/figures/fig_failures_before_after.{pdf,png} and
experiments/v2/evidence/figures/fig_failures_before_after_v22_numbers.json
Run: backend/.venv/bin/python -B experiments/v2/evidence/figures/fig_failures_before_after_v22.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle as S  # noqa: E402
import v22_figutil as U  # noqa: E402

sys.path.insert(0, os.path.join(S.REPO, 'experiments'))
import review_response as rr  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

S.apply_v22()
NAME = 'fig_failures_before_after'
# The paper places this figure at width 0.75\textwidth (385.6 pt), so the saved page width sets the print
# scale; the page is held at its 2026-10-21 size (scale 0.873, placed height 138.3 pt).
PAGE_PT = (441.57, 158.403)
DATA = os.path.join(S.REPO, 'data')
V22_CSV = os.path.join(DATA, 'vv_ecmo_pulse_v22_5000.csv')
PG_STD = os.path.join(DATA, 'pilot_grid.csv')        # standard patient files
PG_V22 = os.path.join(DATA, 'pilot_grid_v22.csv')    # own profile, v2.2
CHECK_FULL = os.path.join(S.REPO, 'experiments', 'v2', 'evidence', 'check_full_vv_ecmo_pulse_v22_5000.json')
V2_NUMBERS = os.path.join(S.EVID, 'fig_failures_before_after_numbers.json')   # read only
OUT_JSON = os.path.join(S.EVID, 'fig_failures_before_after_v22_numbers.json')
REF_PAO2 = 700.0
PIO2_100 = (760.0 - 47.0) * 1.0   # inspired PO2 of humidified 100% O2 at sea level (caption: 713 mmHg)


def rel(p):
    return os.path.relpath(p, S.REPO)


# ---------------- provenance ----------------
prov = {}
for key, path in (('v22_dataset', V22_CSV), ('pilot_standard_files', PG_STD), ('pilot_v22_own_profile', PG_V22)):
    m = json.load(open(os.path.splitext(path)[0] + '.manifest.json'))
    got = U.sha256(path)
    if got != m['output_sha256']:
        raise SystemExit(f'{path}: sha256 {got} does not match its manifest {m["output_sha256"]}')
    prov[key] = dict(path=rel(path), sha256=got, sha256_matches_manifest=True,
                     generator_sha256=m['generator_sha256'], driver_sha256=m['driver_sha256'],
                     started=m.get('started'), severity_grid=m.get('severity_grid'),
                     patients_written=m.get('patients_written'), errors=m.get('errors'))
prov['v1_dataset'] = dict(path=rel(rr.CSV), sha256=U.sha256(rr.CSV), cohort='experiments/review_response.py cohort()')
chk = json.load(open(CHECK_FULL))
prov['v22_check_full'] = dict(file=rel(CHECK_FULL), all_pass=chk['all_pass'],
                              failed_checks=[k for k, v in chk['checks'].items() if not v['pass']],
                              sha256_check_detail=chk['checks']['file sha256 = manifest']['detail'])

# ---------------- data ----------------
v1, info = rr.cohort()
v22 = pd.read_csv(V22_CSV, usecols=['patient_id', 'sg_75pct_paco2', 'fdo2_21pct_paco2', 'sg_75pct_pao2'])
a1 = (v1.sg_75pct_paco2 - v1.bf_2_0L_paco2).dropna().values
a2 = (v22.sg_75pct_paco2 - v22.fdo2_21pct_paco2).dropna().values
b1 = v1.sg_75pct_pao2.dropna().values
b2 = v22.sg_75pct_pao2.dropna().values


def distinct(path):
    d = pd.read_csv(path)
    assert d.trial_120min_pao2.notna().all(), f'{path}: missing off-sweep PaO2'
    g = d.groupby('entry_ards_severity')
    return (g.trial_120min_pao2.apply(lambda s: int(s.round(4).nunique())), g.size().astype(int), d)


c1, n1, pg1 = distinct(PG_STD)
c2, n2, pg2 = distinct(PG_V22)
assert list(c1.index) == list(c2.index), 'pilots use different severity grids'
per_sex = pg1.groupby(['entry_ards_severity', 'sex']).trial_120min_pao2.apply(lambda s: s.round(4).nunique())
ONE_PER_SEX = bool((per_sex == 1).all())
n_per = sorted(set(n1.tolist()) | set(n2.tolist()))
assert len(n_per) == 1, f'unequal patients per severity: {n_per}'
N_PER = int(n_per[0])
for key, d in (('pilot_standard_files', pg1), ('pilot_v22_own_profile', pg2)):
    prov[key]['patient_fio2_column'] = sorted(float(x) for x in d.patient_fio2.unique())
    prov[key]['ambient_o2_fraction_readback'] = (sorted(float(x) for x in d.ambient_o2_fraction_readback.unique())
                                                 if 'ambient_o2_fraction_readback' in d else 'column absent')
    prov[key]['gasoff_refresh_s'] = (sorted(float(x) for x in d.gasoff_refresh_s.unique())
                                     if 'gasoff_refresh_s' in d else 'column absent (no refresh: pre-v2.1)')
    prov[key]['pulse_patient_model'] = (sorted(d.pulse_patient_model.unique().tolist())
                                        if 'pulse_patient_model' in d else 'column absent (standard files)')


def pct(x):
    return f'{100 * x:.1f}%'


N = dict(
    dataset='v2.2 (data/vv_ecmo_pulse_v22_5000.csv)', script=rel(os.path.abspath(__file__)), provenance=prov,
    v1_cohort_n=int(len(v1)), v1_cohort_info=info, v22_n=int(len(v22)),
    a_v1_n=int(len(a1)), a_v22_n=int(len(a2)),
    a_v1_frac_rising=float((a1 > 0).mean()), a_v22_frac_rising=float((a2 > 0).mean()),
    a_v1_n_rising=int((a1 > 0).sum()), a_v22_n_rising=int((a2 > 0).sum()),
    a_v1_median=float(np.median(a1)), a_v22_median=float(np.median(a2)),
    a_v22_iqr=[float(np.percentile(a2, 25)), float(np.percentile(a2, 75))],
    a_v22_min=float(a2.min()), a_v22_max=float(a2.max()),
    b_v1_n=int(len(b1)), b_v22_n=int(len(b2)),
    b_v1_median=float(np.median(b1)), b_v22_median=float(np.median(b2)),
    b_v1_max=float(b1.max()), b_v22_min=float(b2.min()), b_v22_max=float(b2.max()),
    b_v22_iqr=[float(np.percentile(b2, 25)), float(np.percentile(b2, 75))],
    b_v1_frac_above_700=float((b1 > REF_PAO2).mean()), b_v22_frac_above_700=float((b2 > REF_PAO2).mean()),
    b_v1_n_above_700=int((b1 > REF_PAO2).sum()), b_v22_n_above_700=int((b2 > REF_PAO2).sum()),
    b_reference_line_mmHg=REF_PAO2, b_caption_pio2_humidified_100pct_O2_mmHg=PIO2_100,
    c_standard_files_distinct={f'{k:g}': int(v) for k, v in c1.items()},
    c_profile_v22_distinct={f'{k:g}': int(v) for k, v in c2.items()},
    c_patients_per_severity_standard={f'{k:g}': int(v) for k, v in n1.items()},
    c_patients_per_severity_profile_v22={f'{k:g}': int(v) for k, v in n2.items()},
    c_patients_per_severity=N_PER,
    c_standard_one_value_per_sex=ONE_PER_SEX,
    c_standard_total_distinct=int(pg1.trial_120min_pao2.round(4).nunique()),
    c_profile_v22_total_distinct=int(pg2.trial_120min_pao2.round(4).nunique()),
    c_pilot_patients=[int(len(pg1)), int(len(pg2))],
)

# v1 and the standard-file pilot are unchanged inputs: their numbers must equal the v2 figure's.
v2n = json.load(open(V2_NUMBERS))
same_keys = ['v1_cohort_n', 'v1_cohort_info', 'a_v1_n', 'a_v1_frac_rising', 'a_v1_n_rising', 'a_v1_median',
             'b_v1_n', 'b_v1_median', 'b_v1_max', 'b_v1_frac_above_700', 'c_standard_files_distinct',
             'c_patients_per_severity_standard', 'c_standard_one_value_per_sex']
N['unchanged_inputs_equal_v2_figure_numbers'] = {k: N[k] == v2n[k] for k in same_keys}
assert all(N['unchanged_inputs_equal_v2_figure_numbers'].values()), N['unchanged_inputs_equal_v2_figure_numbers']
N['v2_figure_values_for_comparison'] = dict(
    source=rel(V2_NUMBERS), **{k: v2n[k] for k in ('v2_n', 'a_v2_frac_rising', 'a_v2_n_rising', 'a_v2_median',
                                                   'b_v2_median', 'b_v2_max', 'b_v2_frac_above_700',
                                                   'c_profile_distinct')})

# ---------------- figure ----------------
rng = np.random.default_rng(0)
# Columns in pt for the 441.6 pt page: the three panels and, between them, gaps that hold the next panel's
# y label and tick labels. fit_saved_size() below scales them together to the page.
fig = plt.figure(figsize=(S.DOUBLE, 2.2))
gs = fig.add_gridspec(1, 5, width_ratios=[77, 61, 88.5, 48, 119], wspace=0, left=0.12, right=0.98,
                      bottom=0.2, top=0.88)
axs = [fig.add_subplot(gs[0, i]) for i in (0, 2, 4)]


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
    ax.set_xlim(-0.5, 1.5)
    ax.grid(axis='x', visible=False)


def panel_tag(ax, s):
    """'(a)' etc. above the top-left corner of a panel, flush with the outer edge of its y label. The offset is
    in points, so fitting the page size moves the tag with the label."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    dx = (ax.yaxis.label.get_window_extent(r).x0 - ax.get_window_extent(r).x0) * 72 / fig.dpi
    ax.annotate(s, (0, 1), xycoords='axes fraction', xytext=(dx, 4), textcoords='offset points',
                ha='left', va='bottom', fontsize=S.LABEL_V22, color=S.INK)


shown = {}
# (a) symlog: v1 spans tens of mmHg (negative), v2.2 sub-2 mmHg (positive)
ax = axs[0]
strip_box(ax, [a1, a2], [S.ORANGE, S.BLUE])
ax.set_yscale('symlog', linthresh=1, linscale=1)
ax.axhline(0, color=S.INK2, lw=0.8, zorder=1)
ticks = [-50, -10, -1, 0, 1, 10]
ax.yaxis.set_major_locator(FixedLocator(ticks))
ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'.replace('-', '−')))
# Layout change vs v2 (ylim -80..40, labels at 13): the labels sat on the 10 mmHg gridline and hid the
# largest v1 rise (+4.08 mmHg). They now sit in a band above the top gridline (ylim 300 for the larger text).
ax.set_ylim(-80, 300)
xt = [f'v1\nn={len(a1):,}', f'v2.2\nn={len(a2):,}']
ax.set_xticklabels(xt)
ax.set_ylabel('ΔPaCO$_2$, first sweep step\n(mmHg, symmetric log)')
shown['a_xticklabels'] = xt
shown['a_texts'] = []
for i, f in enumerate([N['a_v1_frac_rising'], N['a_v22_frac_rising']]):
    s = f'{pct(f)}\nrise'
    ax.text(i, 270, s, ha='center', va='top', fontsize=S.TEXT_V22, color=S.INK, linespacing=1.1)
    shown['a_texts'].append(s)

# (b) PaO2, log axis
ax = axs[1]
strip_box(ax, [b1, b2], [S.ORANGE, S.BLUE])
ax.set_yscale('log')
ax.set_ylim(40, 20000)
ax.yaxis.set_major_locator(FixedLocator([50, 100, 200, 500, 1000, 2000, 5000]))
ax.yaxis.set_minor_locator(NullLocator())
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:,.0f}'))
ax.axhline(REF_PAO2, color=S.INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
# Shortened 2026-10-22 for the larger text (it was "700 mmHg: near the PO2 of humidified 100% O2 (713)");
# the caption keeps the full statement.
note = f'{REF_PAO2:.0f} mmHg:\nnear the PO$_2$\nof 100% O$_2$'
ax.text(1.48, REF_PAO2 * 1.16, note, ha='right', va='bottom', fontsize=S.TEXT_V22, color=S.INK2, linespacing=1.1)
xt = [f'v1\nn={len(b1):,}', f'v2.2\nn={len(b2):,}']
ax.set_xticklabels(xt)
ax.set_ylabel('PaO$_2$, first sweep step\n(mmHg, log)')
shown['b_xticklabels'] = xt
shown['b_reference_note'] = note
shown['b_texts'] = []
for i, f in enumerate([N['b_v1_frac_above_700'], N['b_v22_frac_above_700']]):
    s = f'{pct(f)}\n> 700'
    ax.text(i, 19000, s, ha='center', va='top', fontsize=S.TEXT_V22, color=S.INK, linespacing=1.1)
    shown['b_texts'].append(s)

# (c) distinct physiologies per severity
ax = axs[2]
sev = np.array(c1.index, float)
xi = np.arange(len(sev))
w = 0.36
ax.bar(xi - w / 2 - 0.01, c1.values, width=w, color=S.ORANGE, label='Standard files', zorder=2)
ax.bar(xi + w / 2 + 0.01, c2.values, width=w, color=S.BLUE, label='Own profile', zorder=2)
shown['c_bar_labels'] = []
for x, v in zip(xi, c1.values):
    ax.text(x - w / 2 - 0.01, v + 0.4, str(int(v)), ha='center', va='bottom', fontsize=S.TEXT_V22, color=S.INK)
    shown['c_bar_labels'].append(int(v))
for x, v, n in zip(xi, c2.values, n2.values):      # label an own-profile bar only if it is not all-distinct
    if v != n:
        ax.text(x + w / 2 + 0.01, v + 0.4, str(int(v)), ha='center', va='bottom', fontsize=S.TEXT_V22, color=S.INK)
        shown['c_bar_labels'].append(int(v))
SEV_TXT = [f'{s:.2f}' for s in sev]
ax.set_xticks(xi)
ax.set_xticklabels([t if i % 2 else '' for i, t in enumerate(SEV_TXT)])   # every other severity: 0.10 ... 0.40
ax.set_xlim(-0.6, len(sev) - 0.4)
ax.set_ylim(0, 35)
ax.set_yticks([0, 5, 10, 15, 20, 25])
ax.grid(axis='x', visible=False)
ax.set_xlabel('Entry ARDS severity')
ylab = f'Distinct off-sweep PaO$_2$\nvalues (of {N_PER} patients)'
ax.set_ylabel(ylab)
ax.legend(loc='upper left', handlelength=1.0, labelspacing=0.3, borderpad=0.25, handletextpad=0.5)
shown['c_ylabel'] = ylab
shown['c_xticklabels'] = [t.get_text() for t in ax.get_xticklabels()]
shown['c_legend'] = ['Standard files', 'Own profile']
for ax, s in zip(axs, ('(a)', '(b)', '(c)')):
    panel_tag(ax, s)

page_pt = S.fit_saved_size(fig, *PAGE_PT)
N['layout_check'] = U.layout_check(fig)
N['shown_on_figure'] = shown
N['caption_numbers'] = dict(
    a_v1_cohort_n=N['v1_cohort_n'], a_v1_pct_rise=pct(N['a_v1_frac_rising']),
    a_v22_pct_rise=pct(N['a_v22_frac_rising']), a_v22_n_rise=f"{N['a_v22_n_rising']:,} of {N['a_v22_n']:,}",
    b_reference_line='700 mmHg', b_pio2_100pct_O2='%.0f mmHg' % PIO2_100,
    b_v1_pct_above_700=pct(N['b_v1_frac_above_700']), b_v22_pct_above_700=pct(N['b_v22_frac_above_700']),
    b_v22_n_above_700=f"{N['b_v22_n_above_700']} of {N['b_v22_n']:,}",
    c_patients_per_fixed_severity=N_PER, c_severities=SEV_TXT)
N['caption_notes'] = [
    'Panel (c): the standard-file pilot (data/pilot_grid.csv) was generated by the pre-profile v2 development '
    'generator c2ecaaf2 on room air (patient_fio2 0.21, no gas-off refresh); the own-profile pilot is v2.2 '
    'Pilot A (data/pilot_grid_v22.csv: generator cad1829b, FiO2 0.30, gas-off refresh 60 s). The bars therefore '
    'differ in generator version as well as in the patient model. Same 8 fixed severities and 25 patients each.',
    'Panel (b): v2.2 patients breathe FiO2 0.30 for the whole protocol, so first-step PaO2 is higher than in v2; '
    'the 700 mmHg note was moved above the dashed line to keep it clear of the v2.2 strip.',
]

U.guard_v2_preserved(NAME)
pdf, png = S.save(fig, NAME)
N['outputs'] = {rel(pdf): U.sha256(pdf), rel(png): U.sha256(png)}
json.dump(N, open(OUT_JSON, 'w'), indent=1)
print(json.dumps(N, indent=1))
k = 0.75 * 514.08 / page_pt[0]          # placed at 0.75 of the IEEEtran text width (516 TeX pt = 514.08 pt)
print('\nPLACEMENT (0.75 text width): ' + json.dumps(dict(
    page_pt=[round(v, 2) for v in page_pt], placed_pt=[round(page_pt[0] * k, 1), round(page_pt[1] * k, 1)],
    scale=round(k, 4), printed_text_pt=round(S.TEXT_V22 * k, 2), printed_label_pt=round(S.LABEL_V22 * k, 2))))
if N['layout_check']:
    print('\nLAYOUT ISSUES:\n  ' + '\n  '.join(N['layout_check']))
