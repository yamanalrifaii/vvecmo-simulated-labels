#!/usr/bin/env python3
"""C1 after-values: the checklist facts on v2.2 (dataset of record) and on v2, with the same definitions.

v2.2 = ELSO protocol, frozen injury, v2 oxygenator, gas-off refresh 60 s (v2.1 fix), supplemental O2 FiO2 0.30.
v2   = the previous dataset (gas-off outlet matched to venous gas once, at switch-off; room air).
v1 values for the same checks are already in paper/methods/FACTS.md; they are not recomputed here.

Reads only (no Pulse, no simulation, no model fitting):
  data/vv_ecmo_pulse_v22_5000.csv + .manifest.json
  data/vv_ecmo_pulse_v2_5000.csv  + .manifest.json
  for cross-checks only (experiments/v2/evidence/): c2_evidence.json, f2_datasets.json, f3_results.json,
  f3_supplement.json (v2) and check_full_vv_ecmo_pulse_v22_5000.json (v2.2)
Writes: experiments/v2/evidence/v22_after_facts.json

Items (one code path, applied to each dataset; all 5,000 patients, since every patient completes the protocol):
  1 direction test at the first sweep step, fdo2_21pct -> sg_75pct (sweep 4 -> 3 L/min at FdO2 0.21):
    PaCO2, RR, pH (other vitals listed too)
  2 PaO2 at the first sweep step (sg_75pct_pao2): share > 700 mmHg, median, max
  3 full-support PaCO2 (bf_4_0L_paco2); PaO2 over the 13 protocol steps; minimum incl. baseline and final
  4 distinct off-sweep PaO2 values (trial_120min_pao2 rounded to 4 decimals)
  5 gas-off fidelity: trial_120min_rx_po2 - trial_120min_pvo2; maximum over the 4 trial checkpoints
  6 patients with both the COPD and the fibrosis engine condition
  7 does pH or RR ever bind (pH < 7.25 or RR > 28) at any protocol step, on or off sweep
  8 blood flow constant (which bf_* columns are populated), so v1's flow-ramp response check is n/a
  9 success overall, by COPD, by recovery class; entry severity quantiles; failures by failure_reason

Run: backend/.venv/bin/python experiments/v2/evidence/v22_after_facts.py \
         | tee experiments/v2/evidence/v22_after_facts.stdout
"""
import datetime
import hashlib
import json
import os
import platform
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
DATA = os.path.join(ROOT, 'data')
OUT_JSON = os.path.join(HERE, 'v22_after_facts.json')
SRC = 'experiments/v2/evidence/v22_after_facts.py -> experiments/v2/evidence/v22_after_facts.json'
DATASETS = {'v2': 'vv_ecmo_pulse_v2_5000.csv', 'v22': 'vv_ecmo_pulse_v22_5000.csv'}
NAMES = {'v2': 'v2', 'v22': 'v2.2'}

PROTOCOL13 = ['bf_4_0L', 'fdo2_80pct', 'fdo2_60pct', 'fdo2_40pct', 'fdo2_21pct', 'sg_75pct', 'sg_50pct',
              'sg_25pct', 'sg_0pct', 'trial_15min', 'trial_30min', 'trial_60min', 'trial_120min']
ON_SWEEP = PROTOCOL13[:8]      # full support, FdO2 wean, sweep 3 / 2 / 1 L/min
OFF_SWEEP = PROTOCOL13[8:]     # sweep off (sg_0pct) and the 2 h challenge checkpoints
TRIAL = ['trial_15min', 'trial_30min', 'trial_60min', 'trial_120min']
PRE, SW = 'fdo2_21pct', 'sg_75pct'   # first sweep step: 4 -> 3 L/min, FdO2 0.21
VIT = ['spo2', 'pao2', 'paco2', 'ph', 'map', 'hr', 'rr']
EXPECTED = {'paco2': 'rise', 'rr': 'rise', 'ph': 'fall'}   # less CO2 removal when sweep gas is reduced
PH_FAIL, RR_FAIL = 7.25, 28.0       # generator: pH < 7.25 fails, RR > 28 fails (FACTS section 6)
GASOFF_TOL = 0.05                   # threshold used by check_full_v22.py (mmHg)
RECOVERY = {0: 'slow', 1: 'medium', 2: 'fast'}   # generator: row['recovery_rate'] = {'slow': 0, 'medium': 1, 'fast': 2}
QS = [0.0, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 1.0]
ITEM_KEYS = {'1': '1_direction_test', '2': '2_first_sweep_step_pao2', '3': '3_full_support_paco2_and_pao2_range',
             '4': '4_distinct_offsweep_pao2', '5': '5_gas_off_fidelity', '6': '6_copd_and_fibrosis',
             '7': '7_ph_rr_binding', '8': '8_blood_flow', '9': '9_outcome'}


# ----------------------------------------------------------------------------------------------- helpers
def num(x, nd=6):
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if np.isfinite(x) else None


def desc(s, nd=6):
    s = pd.to_numeric(pd.Series(s), errors='coerce').astype(float)
    s = s[np.isfinite(s)]
    return {'n': int(len(s)), 'min': num(s.min(), nd), 'q25': num(s.quantile(.25), nd), 'median': num(s.median(), nd),
            'q75': num(s.quantile(.75), nd), 'max': num(s.max(), nd), 'mean': num(s.mean(), nd)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def frame(d, steps, v):
    return d[[f'{s}_{v}' for s in steps]].apply(pd.to_numeric, errors='coerce').astype(float)


def step_of(col):
    return col.rsplit('_', 1)[0]


def to_py(o):
    if isinstance(o, dict):
        return {str(k): to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


# ----------------------------------------------------------------------------------------------- items
def item1(d):
    """Direction test at the first sweep step (fdo2_21pct -> sg_75pct)."""
    out = {'from_step': PRE, 'to_step': SW}
    for v in VIT:
        dl = (pd.to_numeric(d[f'{SW}_{v}'], errors='coerce') - pd.to_numeric(d[f'{PRE}_{v}'], errors='coerce')).astype(float)
        dl = dl[np.isfinite(dl)]
        n = len(dl)
        r = {'n': n, 'n_rise': int((dl > 0).sum()), 'n_fall': int((dl < 0).sum()), 'n_unchanged': int((dl == 0).sum())}
        for k in ('rise', 'fall', 'unchanged'):
            r[f'frac_{k}'] = num(r[f'n_{k}'] / n)
        r['change'] = desc(dl)
        if v in EXPECTED:
            r['expected_direction'] = EXPECTED[v]
            r['n_expected_direction'] = r[f'n_{EXPECTED[v]}']
            r['frac_expected_direction'] = r[f'frac_{EXPECTED[v]}']
        out[v] = r
    return out


def item2(d):
    """PaO2 at the first sweep step."""
    p = pd.to_numeric(d[f'{SW}_pao2'], errors='coerce').astype(float)
    r = desc(p)
    r.update(n_gt_700=int((p > 700).sum()), frac_gt_700=num((p > 700).mean()))
    return r


def item3(d):
    """Full-support PaCO2; PaO2 over the 13 protocol steps; minimum incl. baseline and final."""
    p13 = frame(d, PROTOCOL13, 'pao2')
    p14 = frame(d, PROTOCOL13 + ['final'], 'pao2')
    p15 = frame(d, ['baseline'] + PROTOCOL13 + ['final'], 'pao2')
    rr_fs = pd.to_numeric(d['bf_4_0L_rr'], errors='coerce').astype(float)
    ratio = (pd.to_numeric(d['fdo2_21pct_pao2'], errors='coerce') / pd.to_numeric(d['bf_4_0L_pao2'], errors='coerce'))
    return {
        'full_support_paco2': desc(d['bf_4_0L_paco2']),
        'pao2_13_protocol_steps': {'steps': PROTOCOL13, 'min': num(p13.min().min()), 'max': num(p13.max().max()),
                                   'step_of_min': step_of(p13.min().idxmin()), 'step_of_max': step_of(p13.max().idxmax())},
        'pao2_13_steps_plus_final': {'min': num(p14.min().min()), 'max': num(p14.max().max()),
                                     'step_of_min': step_of(p14.min().idxmin())},
        'pao2_incl_baseline_and_final': {'min': num(p15.min().min()), 'max': num(p15.max().max()),
                                         'step_of_min': step_of(p15.min().idxmin()),
                                         'step_of_max': step_of(p15.max().idxmax())},
        'baseline_pao2': desc(d['baseline_pao2']),
        'final_pao2': desc(d['final_pao2']),
        'n_patients_below_13step_min_at_baseline': int((pd.to_numeric(d['baseline_pao2'], errors='coerce') < p13.min().min()).sum()),
        'n_patients_below_13step_min_at_final': int((pd.to_numeric(d['final_pao2'], errors='coerce') < p13.min().min()).sum()),
        'pao2_per_step': {step_of(c): desc(p15[c]) for c in p15.columns},
        'extra_full_support_rr': desc(rr_fs),
        'extra_full_support_n_apnoea_rr_lt_2': int((rr_fs < 2).sum()),
        'extra_fdo2_21pct_over_full_support_pao2_ratio': desc(ratio),
        'extra_first_sweep_step_pao2_change': desc(pd.to_numeric(d[f'{SW}_pao2'], errors='coerce')
                                                   - pd.to_numeric(d[f'{PRE}_pao2'], errors='coerce')),
    }


def item4(d):
    """Distinct off-sweep PaO2 values."""
    x = pd.to_numeric(d['trial_120min_pao2'], errors='coerce').astype(float)
    r4 = x.round(4)
    return {'n': int(x.notna().sum()), 'n_distinct_4dp': int(r4.nunique()), 'n_distinct_raw': int(x.nunique()),
            'n_patients_sharing_a_4dp_value': int(r4.duplicated(keep=False).sum()),
            'trial_120min_pao2': desc(x)}


def item5(d):
    """Gas-off fidelity: prescribed outlet PO2 minus engine venous PO2 while sweep is off."""
    G = pd.concat({t: (pd.to_numeric(d[f'{t}_rx_po2'], errors='coerce')
                       - pd.to_numeric(d[f'{t}_pvo2'], errors='coerce')).astype(float) for t in TRIAL}, axis=1)
    g = G['trial_120min']
    r120 = desc(g)
    r120.update(iqr=[r120['q25'], r120['q75']], p99=num(g.quantile(.99)),
                n_positive=int((g > 0).sum()), frac_positive=num((g > 0).mean()),
                n_abs_gt_tol=int((g.abs() > GASOFF_TOL).sum()), abs=desc(g.abs()))
    am = G.abs().max(axis=1)
    over = am > GASOFF_TOL
    r4 = {'definition': 'per patient: max over trial_15/30/60/120min of |rx_po2 - pvo2|',
          'per_patient_max_abs': {**desc(am), 'p99': num(am.quantile(.99))},
          'max_abs': num(am.max()), 'checkpoint_of_max_abs': G.abs().max().idxmax(),
          'signed_min': num(G.min().min()), 'signed_max': num(G.max().max()),
          'checkpoint_of_signed_min': G.min().idxmin(), 'checkpoint_of_signed_max': G.max().idxmax(),
          'n_patients_gt_tol': int(over.sum()), 'tol_mmHg': GASOFF_TOL,
          'offsweep_pao2_of_patients_gt_tol': [num(v) for v in pd.to_numeric(d.loc[over, 'trial_120min_pao2']).tolist()],
          'n_positive_at_all_4': int((G > 0).all(axis=1).sum()),
          'per_checkpoint_signed': {t: desc(G[t]) for t in TRIAL}}
    return {'trial_120min_rx_minus_pvo2': r120, 'four_checkpoints': r4}


def item6(d):
    """Patients with both the COPD and the fibrosis engine condition."""
    c = d.pulse_copd_condition.astype(int)
    f = d.pulse_fibrosis_condition.astype(int)
    return {'n_copd_and_fibrosis': int(((c == 1) & (f == 1)).sum()), 'n_copd': int(c.sum()), 'n_fibrosis': int(f.sum()),
            'n_fibrosis_without_copd': int(((c == 0) & (f == 1)).sum()), 'n': int(len(d)),
            'has_copd_equals_engine_condition': bool((d.has_copd.astype(int) == c).all()),
            'has_fibrosis_equals_engine_condition': bool((d.has_pulmonary_fibrosis.astype(int) == f).all())}


def bind(d, steps):
    ph, rr = frame(d, steps, 'ph'), frame(d, steps, 'rr')
    return {'steps': steps, 'n_readings': int(ph.size),
            'ph_min': num(ph.min().min()), 'ph_max': num(ph.max().max()), 'step_of_ph_min': step_of(ph.min().idxmin()),
            'rr_min': num(rr.min().min()), 'rr_max': num(rr.max().max()), 'step_of_rr_max': step_of(rr.max().idxmax()),
            'n_readings_ph_lt_7_25': int((ph < PH_FAIL).sum().sum()),
            'n_patients_ph_lt_7_25': int((ph < PH_FAIL).any(axis=1).sum()),
            'n_readings_rr_gt_28': int((rr > RR_FAIL).sum().sum()),
            'n_patients_rr_gt_28': int((rr > RR_FAIL).any(axis=1).sum()),
            'n_readings_ph_lt_7_25_or_rr_gt_28': int(((ph.values < PH_FAIL) | (rr.values > RR_FAIL)).sum()),
            'n_patients_ph_lt_7_25_or_rr_gt_28': int(((ph.values < PH_FAIL) | (rr.values > RR_FAIL)).any(axis=1).sum()),
            'margin_ph_min_minus_7_25': num(ph.min().min() - PH_FAIL), 'margin_28_minus_rr_max': num(RR_FAIL - rr.max().max())}


def item7(d):
    """Does pH or RR ever bind?"""
    return {'protocol_13_steps': bind(d, PROTOCOL13),
            'on_sweep_8_steps': bind(d, ON_SWEEP),
            'off_sweep_5_steps': bind(d, OFF_SWEEP),
            'label_reading_trial_120min': bind(d, ['trial_120min']),
            'protocol_13_steps_plus_final': bind(d, PROTOCOL13 + ['final']),
            'incl_baseline_and_final': bind(d, ['baseline'] + PROTOCOL13 + ['final'])}


def item8(d):
    """Blood flow: which bf_* levels hold data."""
    pref = {}
    for c in d.columns:
        m = re.match(r'^(bf_\d_\dL|fdo2_\d+pct|sg_\d+pct|trial_\d+min)_', c)
        if m:
            pref.setdefault(m.group(1), []).append(c)
    table = {p: {'n_columns': len(cs), 'n_nonnull_cells': int(d[cs].notna().sum().sum()),
                 'n_patients_with_any_value': int(d[cs].notna().any(axis=1).sum())} for p, cs in pref.items()}
    flow = lambda p: float(p[3:-1].replace('_', '.'))
    bf = sorted([p for p in table if p.startswith('bf_')], key=flow, reverse=True)
    pop = [p for p in bf if table[p]['n_nonnull_cells'] > 0]
    full = [p for p in pop if table[p]['n_patients_with_any_value'] == len(d)]
    bfv = sorted(float(v) for v in pd.unique(d.blood_flow_L_min.dropna()))
    ramp = len(pop) > 1
    return {'blood_flow_L_min_values': bfv,
            'bf_levels_in_csv_schema': bf, 'bf_levels_populated': pop, 'bf_levels_populated_for_all_patients': full,
            'bf_levels_empty': [p for p in bf if p not in pop],
            'step_prefixes_populated': [p for p in table if table[p]['n_nonnull_cells'] > 0],
            'step_prefixes_empty': [p for p in table if table[p]['n_nonnull_cells'] == 0],
            'prefix_table': table, 'n_flow_levels_simulated': len(pop),
            'v1_flow_ramp_response_check': ('applicable' if ramp else
                                            f'n/a: one flow level ({", ".join(pop)}), blood_flow_L_min = '
                                            f'{", ".join(f"{v:g}" for v in bfv)} for every patient')}


def rate(g):
    y = g.weaning_success.astype(int)
    return {'n': int(len(y)), 'n_success': int(y.sum()), 'n_fail': int(len(y) - y.sum()), 'success_rate': num(y.mean())}


def item9(d):
    """Success overall, by COPD, by recovery class; entry severity; failures by failure_reason."""
    r = {'overall': rate(d),
         'by_copd': {f'copd_{int(k)}': rate(g) for k, g in d.groupby(d.pulse_copd_condition.astype(int))},
         'by_recovery_class': {RECOVERY[int(k)]: rate(g) for k, g in d.groupby(d.recovery_rate.astype(int))},
         'extra_by_fibrosis': {f'fibrosis_{int(k)}': rate(g) for k, g in d.groupby(d.pulse_fibrosis_condition.astype(int))}}
    es = pd.to_numeric(d.entry_ards_severity, errors='coerce').astype(float)
    r['entry_severity'] = {'quantiles': {f'q{int(round(q * 100)):03d}': num(es.quantile(q)) for q in QS},
                           'mean': num(es.mean()), 'sd': num(es.std(ddof=1)),
                           'share_le_0_20': num((es <= 0.20 + 1e-9).mean()), 'n': int(es.notna().sum())}
    r['entry_severity_median_by_recovery_class'] = {RECOVERY[int(k)]: num(g.median())
                                                     for k, g in es.groupby(d.recovery_rate.astype(int))}
    y = d.weaning_success.astype(int)
    fr = d.failure_reason
    cat = fr.dropna().astype(str).str.replace(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?', '#', regex=True)
    r['failures'] = {'n_fail': int((y == 0).sum()), 'n_failure_reason_nonnull': int(fr.notna().sum()),
                     'n_fail_without_reason': int(fr[y == 0].isna().sum()),
                     'n_success_with_reason': int(fr[y == 1].notna().sum()),
                     'by_reason': {k: int(v) for k, v in cat.value_counts().items()},
                     'protocol_phase_reached': {str(k): int(v) for k, v in d.protocol_phase_reached.value_counts().items()},
                     'offsweep_pao2_among_failures': desc(d.loc[y == 0, 'trial_120min_pao2'])}
    return r


def config(d):
    out = {}
    for k in ['protocol', 'injury_mode', 'ecmo_actuation', 'pulse_patient_model', 'blood_flow_L_min', 'sweep_full_L_min',
              'patient_fio2', 'ambient_o2_fraction_readback', 'gasoff_refresh_s', 'step_minutes', 'trial_off_minutes',
              'trial_checkpoints_min', 'generation_seed', 'pulse_available']:
        if k not in d.columns:
            out[k] = 'column absent'
            continue
        u = pd.unique(d[k].dropna())
        out[k] = to_py(u[0]) if len(u) == 1 else to_py(sorted(u.tolist()))
    return out


def provenance(path, d):
    man = json.load(open(path.replace('.csv', '.manifest.json')))
    h = sha256(path)
    return {'csv': os.path.relpath(path, ROOT), 'sha256': h, 'manifest_output_sha256': man.get('output_sha256'),
            'sha256_matches_manifest': h == man.get('output_sha256'), 'generator_sha256': man.get('generator_sha256'),
            'driver_sha256': man.get('driver_sha256'), 'pulse': man.get('pulse'), 'manifest_errors': man.get('errors'),
            'n_rows': int(len(d)), 'n_cols': int(d.shape[1]), 'unique_patient_ids': int(d.patient_id.nunique())}


# ----------------------------------------------------------------------------------------------- flat table
PCT = lambda x: None if x is None else 100.0 * x
SPEC = [
    # item, key, definition, unit, getter(R[ds]), decimals for display (None = as is)
    ('1', 'paco2_rise_n', 'patients whose PaCO2 rises from fdo2_21pct to sg_75pct (first sweep step, 4 -> 3 L/min)',
     'patients', lambda r: r['1']['paco2']['n_rise'], 0),
    ('1', 'paco2_rise_pct', 'share of patients whose PaCO2 rises at the first sweep step', '%',
     lambda r: PCT(r['1']['paco2']['frac_rise']), 1),
    ('1', 'paco2_fall_n', 'patients whose PaCO2 falls at the first sweep step', 'patients',
     lambda r: r['1']['paco2']['n_fall'], 0),
    ('1', 'paco2_change_median', 'median PaCO2 change at the first sweep step', 'mmHg',
     lambda r: r['1']['paco2']['change']['median'], 3),
    ('1', 'paco2_change_iqr', 'IQR of the PaCO2 change at the first sweep step', 'mmHg',
     lambda r: [r['1']['paco2']['change']['q25'], r['1']['paco2']['change']['q75']], None),
    ('1', 'rr_rise_pct', 'share of patients whose RR rises at the first sweep step', '%',
     lambda r: PCT(r['1']['rr']['frac_rise']), 1),
    ('1', 'rr_unchanged_pct', 'share of patients whose RR is unchanged at the first sweep step', '%',
     lambda r: PCT(r['1']['rr']['frac_unchanged']), 1),
    ('1', 'rr_fall_pct', 'share of patients whose RR falls at the first sweep step', '%',
     lambda r: PCT(r['1']['rr']['frac_fall']), 1),
    ('1', 'rr_change_median', 'median RR change at the first sweep step', 'breaths/min',
     lambda r: r['1']['rr']['change']['median'], 3),
    ('1', 'ph_fall_pct', 'share of patients whose pH falls at the first sweep step', '%',
     lambda r: PCT(r['1']['ph']['frac_fall']), 1),
    ('1', 'ph_rise_pct', 'share of patients whose pH rises at the first sweep step', '%',
     lambda r: PCT(r['1']['ph']['frac_rise']), 1),
    ('1', 'ph_change_median', 'median pH change at the first sweep step', 'pH units',
     lambda r: r['1']['ph']['change']['median'], 4),
    ('2', 'sg75_pao2_gt700_n', 'patients with PaO2 > 700 mmHg at the first sweep step (sg_75pct_pao2)', 'patients',
     lambda r: r['2']['n_gt_700'], 0),
    ('2', 'sg75_pao2_gt700_pct', 'share with PaO2 > 700 mmHg at the first sweep step', '%',
     lambda r: PCT(r['2']['frac_gt_700']), 1),
    ('2', 'sg75_pao2_median', 'median PaO2 at the first sweep step', 'mmHg', lambda r: r['2']['median'], 1),
    ('2', 'sg75_pao2_min', 'minimum PaO2 at the first sweep step', 'mmHg', lambda r: r['2']['min'], 1),
    ('2', 'sg75_pao2_max', 'maximum PaO2 at the first sweep step', 'mmHg', lambda r: r['2']['max'], 1),
    ('2', 'extra_sg75_minus_fdo2_21_pao2_median', 'extra: median PaO2 change at the first sweep step', 'mmHg',
     lambda r: r['3']['extra_first_sweep_step_pao2_change']['median'], 2),
    ('3', 'fs_paco2_min', 'minimum full-support PaCO2 (bf_4_0L_paco2)', 'mmHg',
     lambda r: r['3']['full_support_paco2']['min'], 2),
    ('3', 'fs_paco2_median', 'median full-support PaCO2', 'mmHg', lambda r: r['3']['full_support_paco2']['median'], 2),
    ('3', 'fs_paco2_max', 'maximum full-support PaCO2', 'mmHg', lambda r: r['3']['full_support_paco2']['max'], 2),
    ('3', 'pao2_13steps_min', 'minimum PaO2 over the 13 protocol steps (bf_4_0L ... trial_120min)', 'mmHg',
     lambda r: r['3']['pao2_13_protocol_steps']['min'], 2),
    ('3', 'pao2_13steps_max', 'maximum PaO2 over the 13 protocol steps', 'mmHg',
     lambda r: r['3']['pao2_13_protocol_steps']['max'], 2),
    ('3', 'pao2_13steps_step_of_min', 'step holding the 13-step minimum', 'step',
     lambda r: r['3']['pao2_13_protocol_steps']['step_of_min'], None),
    ('3', 'pao2_13steps_step_of_max', 'step holding the 13-step maximum', 'step',
     lambda r: r['3']['pao2_13_protocol_steps']['step_of_max'], None),
    ('3', 'pao2_13steps_plus_final_min', 'minimum PaO2 over the 13 steps plus final (post-decannulation)', 'mmHg',
     lambda r: r['3']['pao2_13_steps_plus_final']['min'], 2),
    ('3', 'pao2_incl_baseline_final_min', 'minimum PaO2 including baseline and final', 'mmHg',
     lambda r: r['3']['pao2_incl_baseline_and_final']['min'], 2),
    ('3', 'pao2_incl_baseline_final_step_of_min', 'reading holding that minimum', 'step',
     lambda r: r['3']['pao2_incl_baseline_and_final']['step_of_min'], None),
    ('3', 'pao2_incl_baseline_final_max', 'maximum PaO2 including baseline and final', 'mmHg',
     lambda r: r['3']['pao2_incl_baseline_and_final']['max'], 2),
    ('3', 'baseline_pao2_min', 'minimum baseline PaO2', 'mmHg', lambda r: r['3']['baseline_pao2']['min'], 2),
    ('3', 'final_pao2_min', 'minimum final (post-decannulation) PaO2', 'mmHg', lambda r: r['3']['final_pao2']['min'], 2),
    ('3', 'extra_fs_rr_min', 'extra: minimum full-support RR (bf_4_0L_rr)', 'breaths/min',
     lambda r: r['3']['extra_full_support_rr']['min'], 2),
    ('3', 'extra_fs_rr_median', 'extra: median full-support RR', 'breaths/min',
     lambda r: r['3']['extra_full_support_rr']['median'], 2),
    ('3', 'extra_fs_apnoea_n', 'extra: full-support RR < 2/min', 'patients',
     lambda r: r['3']['extra_full_support_n_apnoea_rr_lt_2'], 0),
    ('3', 'extra_pao2_median_full_support', 'extra: median PaO2 at full support (bf_4_0L, FdO2 1.0)', 'mmHg',
     lambda r: r['3']['pao2_per_step']['bf_4_0L']['median'], 1),
    ('3', 'extra_pao2_median_fdo2_21pct', 'extra: median PaO2 after the FdO2 wean (fdo2_21pct)', 'mmHg',
     lambda r: r['3']['pao2_per_step']['fdo2_21pct']['median'], 1),
    ('3', 'extra_fdo2_wean_pao2_ratio_median', 'extra: median per-patient PaO2 ratio fdo2_21pct / bf_4_0L', 'ratio',
     lambda r: r['3']['extra_fdo2_21pct_over_full_support_pao2_ratio']['median'], 3),
    ('4', 'offsweep_pao2_distinct_4dp', 'distinct trial_120min_pao2 values rounded to 4 decimals', 'values',
     lambda r: r['4']['n_distinct_4dp'], 0),
    ('4', 'offsweep_pao2_distinct_raw', 'distinct trial_120min_pao2 values, unrounded', 'values',
     lambda r: r['4']['n_distinct_raw'], 0),
    ('4', 'offsweep_pao2_n', 'patients with an off-sweep PaO2', 'patients', lambda r: r['4']['n'], 0),
    ('4', 'offsweep_pao2_min', 'minimum off-sweep PaO2 (trial_120min_pao2)', 'mmHg',
     lambda r: r['4']['trial_120min_pao2']['min'], 2),
    ('4', 'offsweep_pao2_median', 'median off-sweep PaO2', 'mmHg', lambda r: r['4']['trial_120min_pao2']['median'], 2),
    ('4', 'offsweep_pao2_max', 'maximum off-sweep PaO2', 'mmHg', lambda r: r['4']['trial_120min_pao2']['max'], 2),
    ('5', 'gap120_median', 'trial_120min_rx_po2 - trial_120min_pvo2, median', 'mmHg',
     lambda r: r['5']['trial_120min_rx_minus_pvo2']['median'], 4),
    ('5', 'gap120_iqr', 'trial_120min_rx_po2 - trial_120min_pvo2, IQR', 'mmHg',
     lambda r: [num(v, 4) for v in r['5']['trial_120min_rx_minus_pvo2']['iqr']], None),
    ('5', 'gap120_min', 'trial_120min_rx_po2 - trial_120min_pvo2, minimum', 'mmHg',
     lambda r: r['5']['trial_120min_rx_minus_pvo2']['min'], 4),
    ('5', 'gap120_max', 'trial_120min_rx_po2 - trial_120min_pvo2, maximum', 'mmHg',
     lambda r: r['5']['trial_120min_rx_minus_pvo2']['max'], 4),
    ('5', 'gap120_n_positive', 'patients with a positive 120-min gap', 'patients',
     lambda r: r['5']['trial_120min_rx_minus_pvo2']['n_positive'], 0),
    ('5', 'gap120_pct_positive', 'share of patients with a positive 120-min gap', '%',
     lambda r: PCT(r['5']['trial_120min_rx_minus_pvo2']['frac_positive']), 1),
    ('5', 'gap4_max_abs', 'max over the 4 trial checkpoints and all patients of |rx_po2 - pvo2|', 'mmHg',
     lambda r: r['5']['four_checkpoints']['max_abs'], 4),
    ('5', 'gap4_checkpoint_of_max_abs', 'checkpoint holding that maximum', 'step',
     lambda r: r['5']['four_checkpoints']['checkpoint_of_max_abs'], None),
    ('5', 'gap4_signed_range', 'signed rx_po2 - pvo2 over the 4 checkpoints, [min, max]', 'mmHg',
     lambda r: [num(r['5']['four_checkpoints']['signed_min'], 4), num(r['5']['four_checkpoints']['signed_max'], 4)], None),
    ('5', 'gap4_per_patient_max_abs_median', 'per-patient max |gap| over the 4 checkpoints, median', 'mmHg',
     lambda r: r['5']['four_checkpoints']['per_patient_max_abs']['median'], 4),
    ('5', 'gap4_per_patient_max_abs_p99', 'per-patient max |gap| over the 4 checkpoints, 99th percentile', 'mmHg',
     lambda r: r['5']['four_checkpoints']['per_patient_max_abs']['p99'], 4),
    ('5', 'gap4_n_patients_gt_0_05', 'patients whose max |gap| over the 4 checkpoints exceeds 0.05 mmHg', 'patients',
     lambda r: r['5']['four_checkpoints']['n_patients_gt_tol'], 0),
    ('6', 'n_copd_and_fibrosis', 'patients with both pulse_copd_condition and pulse_fibrosis_condition', 'patients',
     lambda r: r['6']['n_copd_and_fibrosis'], 0),
    ('6', 'n_copd', 'patients with the COPD engine condition', 'patients', lambda r: r['6']['n_copd'], 0),
    ('6', 'n_fibrosis', 'patients with the fibrosis engine condition', 'patients', lambda r: r['6']['n_fibrosis'], 0),
    ('7', 'ph_min_13steps', 'minimum pH over the 13 protocol steps (on and off sweep)', 'pH',
     lambda r: r['7']['protocol_13_steps']['ph_min'], 3),
    ('7', 'ph_max_13steps', 'maximum pH over the 13 protocol steps', 'pH', lambda r: r['7']['protocol_13_steps']['ph_max'], 3),
    ('7', 'rr_min_13steps', 'minimum RR over the 13 protocol steps', 'breaths/min',
     lambda r: r['7']['protocol_13_steps']['rr_min'], 2),
    ('7', 'rr_max_13steps', 'maximum RR over the 13 protocol steps', 'breaths/min',
     lambda r: r['7']['protocol_13_steps']['rr_max'], 2),
    ('7', 'ph_min_13steps_step', 'step holding the 13-step pH minimum', 'step',
     lambda r: r['7']['protocol_13_steps']['step_of_ph_min'], None),
    ('7', 'rr_max_13steps_step', 'step holding the 13-step RR maximum (first column on ties)', 'step',
     lambda r: r['7']['protocol_13_steps']['step_of_rr_max'], None),
    ('7', 'rr_max_13steps_plus_final', 'maximum RR over the 13 steps plus final (FACTS section 0 range uses these 14)',
     'breaths/min', lambda r: r['7']['protocol_13_steps_plus_final']['rr_max'], 2),
    ('7', 'n_readings_ph_lt_7_25', 'readings with pH < 7.25 over the 13 steps (5,000 x 13)', 'readings',
     lambda r: r['7']['protocol_13_steps']['n_readings_ph_lt_7_25'], 0),
    ('7', 'n_readings_rr_gt_28', 'readings with RR > 28 over the 13 steps', 'readings',
     lambda r: r['7']['protocol_13_steps']['n_readings_rr_gt_28'], 0),
    ('7', 'ph_min_off_sweep', 'minimum pH while sweep is off (sg_0pct, trial_15 ... 120min)', 'pH',
     lambda r: r['7']['off_sweep_5_steps']['ph_min'], 3),
    ('7', 'rr_max_off_sweep', 'maximum RR while sweep is off', 'breaths/min',
     lambda r: r['7']['off_sweep_5_steps']['rr_max'], 2),
    ('7', 'ph_min_label_reading', 'minimum pH at the label reading (trial_120min)', 'pH',
     lambda r: r['7']['label_reading_trial_120min']['ph_min'], 3),
    ('7', 'rr_max_label_reading', 'maximum RR at the label reading (trial_120min)', 'breaths/min',
     lambda r: r['7']['label_reading_trial_120min']['rr_max'], 2),
    ('7', 'ph_range_incl_baseline_final', 'pH [min, max] including baseline and final', 'pH',
     lambda r: [num(r['7']['incl_baseline_and_final']['ph_min'], 3), num(r['7']['incl_baseline_and_final']['ph_max'], 3)], None),
    ('7', 'rr_range_incl_baseline_final', 'RR [min, max] including baseline and final', 'breaths/min',
     lambda r: [num(r['7']['incl_baseline_and_final']['rr_min'], 2), num(r['7']['incl_baseline_and_final']['rr_max'], 2)], None),
    ('7', 'n_patients_ph_lt_7_25_or_rr_gt_28', 'patients with pH < 7.25 or RR > 28 at any of the 13 steps', 'patients',
     lambda r: r['7']['protocol_13_steps']['n_patients_ph_lt_7_25_or_rr_gt_28'], 0),
    ('7', 'n_readings_binding_incl_baseline_final', 'readings with pH < 7.25 or RR > 28 incl. baseline and final',
     'readings', lambda r: r['7']['incl_baseline_and_final']['n_readings_ph_lt_7_25_or_rr_gt_28'], 0),
    ('8', 'blood_flow_L_min_values', 'distinct blood_flow_L_min values', 'L/min', lambda r: r['8']['blood_flow_L_min_values'], None),
    ('8', 'bf_levels_populated', 'bf_* flow levels holding any data', 'levels', lambda r: r['8']['bf_levels_populated'], None),
    ('8', 'bf_levels_empty', 'bf_* flow levels in the CSV schema with no data (v1 columns)', 'levels',
     lambda r: r['8']['bf_levels_empty'], None),
    ('8', 'v1_flow_ramp_response_check', 'v1 flow-ramp response check', 'text',
     lambda r: r['8']['v1_flow_ramp_response_check'], None),
    ('9', 'n', 'patients', 'patients', lambda r: r['9']['overall']['n'], 0),
    ('9', 'n_success', 'patients weaned (weaning_success = 1)', 'patients', lambda r: r['9']['overall']['n_success'], 0),
    ('9', 'success_rate', 'success overall', 'fraction', lambda r: r['9']['overall']['success_rate'], 4),
    ('9', 'success_copd', 'success with COPD (pulse_copd_condition = 1)', 'fraction',
     lambda r: r['9']['by_copd']['copd_1']['success_rate'], 4),
    ('9', 'n_copd_group', 'patients with COPD', 'patients', lambda r: r['9']['by_copd']['copd_1']['n'], 0),
    ('9', 'success_no_copd', 'success without COPD', 'fraction', lambda r: r['9']['by_copd']['copd_0']['success_rate'], 4),
    ('9', 'n_no_copd_group', 'patients without COPD', 'patients', lambda r: r['9']['by_copd']['copd_0']['n'], 0),
    ('9', 'success_slow', 'success, recovery class slow', 'fraction',
     lambda r: r['9']['by_recovery_class']['slow']['success_rate'], 4),
    ('9', 'n_slow', 'patients, recovery class slow', 'patients', lambda r: r['9']['by_recovery_class']['slow']['n'], 0),
    ('9', 'success_medium', 'success, recovery class medium', 'fraction',
     lambda r: r['9']['by_recovery_class']['medium']['success_rate'], 4),
    ('9', 'n_medium', 'patients, recovery class medium', 'patients', lambda r: r['9']['by_recovery_class']['medium']['n'], 0),
    ('9', 'success_fast', 'success, recovery class fast', 'fraction',
     lambda r: r['9']['by_recovery_class']['fast']['success_rate'], 4),
    ('9', 'n_fast', 'patients, recovery class fast', 'patients', lambda r: r['9']['by_recovery_class']['fast']['n'], 0),
    ('9', 'entry_severity_min', 'entry severity, minimum', 'severity', lambda r: r['9']['entry_severity']['quantiles']['q000'], 4),
    ('9', 'entry_severity_q05', 'entry severity, 5th percentile', 'severity', lambda r: r['9']['entry_severity']['quantiles']['q005'], 4),
    ('9', 'entry_severity_q25', 'entry severity, 25th percentile', 'severity', lambda r: r['9']['entry_severity']['quantiles']['q025'], 4),
    ('9', 'entry_severity_median', 'entry severity, median', 'severity', lambda r: r['9']['entry_severity']['quantiles']['q050'], 4),
    ('9', 'entry_severity_q75', 'entry severity, 75th percentile', 'severity', lambda r: r['9']['entry_severity']['quantiles']['q075'], 4),
    ('9', 'entry_severity_q95', 'entry severity, 95th percentile', 'severity', lambda r: r['9']['entry_severity']['quantiles']['q095'], 4),
    ('9', 'entry_severity_max', 'entry severity, maximum', 'severity', lambda r: r['9']['entry_severity']['quantiles']['q100'], 4),
    ('9', 'entry_severity_share_le_0_20', 'share with entry severity <= 0.20', '%',
     lambda r: PCT(r['9']['entry_severity']['share_le_0_20']), 1),
    ('9', 'n_fail', 'failures (weaning_success = 0)', 'patients', lambda r: r['9']['failures']['n_fail'], 0),
    ('9', 'failures_by_reason', 'failures by failure_reason (numbers replaced by #)', 'patients',
     lambda r: r['9']['failures']['by_reason'], None),
]


def show(v, nd):
    if nd is None or v is None or isinstance(v, (str, list, dict, bool)):
        return v
    return int(round(v)) if nd == 0 else round(float(v), nd)


# ----------------------------------------------------------------------------------------------- cross-checks
def check(name, recomputed, stored, nd, source):
    if isinstance(stored, (str, bool)) or isinstance(recomputed, (str, bool)):
        ok = recomputed == stored
    else:
        ok = abs(float(recomputed) - float(stored)) <= 0.5 * 10 ** (-nd) + 1e-9
    shown = recomputed if isinstance(recomputed, (str, bool)) else show(recomputed, 0 if nd == 0 else nd + 2)
    return {'check': name, 'recomputed': shown,
            'stored': stored, 'decimals_compared': nd, 'match': bool(ok), 'stored_in': source}


def cross_checks(R):
    ev = lambda f: json.load(open(os.path.join(HERE, f)))
    c2 = ev('c2_evidence.json')['values']
    f2 = ev('f2_datasets.json')['v2']
    f3 = ev('f3_results.json')['D_distinct_values']
    s3 = ev('f3_supplement.json')['v2_dataset']
    ck = ev('check_full_vv_ecmo_pulse_v22_5000.json')
    a, b = R['v2'], R['v22']
    C2, F2, F3, S3 = 'c2_evidence.json', 'f2_datasets.json', 'f3_results.json', 'f3_supplement.json'
    v2_saved = [
        check('1 PaCO2 rise fraction', a['1']['paco2']['frac_rise'], c2['ds.frac_paco2_rises_first_sweep_step'], 4, C2),
        check('1 PaCO2 median change', a['1']['paco2']['change']['median'], c2['ds.median_paco2_change_first_sweep_step'], 3, C2),
        check('3 full-support PaCO2 min', a['3']['full_support_paco2']['min'], c2['ds.fs_paco2_min'], 2, C2),
        check('3 full-support PaCO2 max', a['3']['full_support_paco2']['max'], c2['ds.fs_paco2_max'], 2, C2),
        check('3 full-support PaCO2 median', a['3']['full_support_paco2']['median'], f2['bf4_paco2_median'], 1, F2),
        check('3 PaO2 13-step min', a['3']['pao2_13_protocol_steps']['min'], c2['ds.pao2_min_13_protocol_steps_excl_final'], 2, C2),
        check('3 PaO2 13-step max', a['3']['pao2_13_protocol_steps']['max'], c2['ds.pao2_max_13_protocol_steps_excl_final'], 2, C2),
        check('3 PaO2 min, 13 steps + final', a['3']['pao2_13_steps_plus_final']['min'], c2['ds.pao2_min_all_steps'], 2, C2),
        check('3 PaO2 min incl. baseline and final', a['3']['pao2_incl_baseline_and_final']['min'], c2['ds.pao2_min_incl_baseline'], 2, C2),
        check('3 baseline PaO2 min', a['3']['baseline_pao2']['min'], c2['ds.baseline_pao2_min'], 2, C2),
        check('3 final PaO2 min', a['3']['final_pao2']['min'], c2['ds.final_pao2_min'], 2, C2),
        check('3 full-support RR min', a['3']['extra_full_support_rr']['min'], f2['bf4_rr_min'], 2, F2),
        check('3 full-support apnoea count', a['3']['extra_full_support_n_apnoea_rr_lt_2'], f2['bf4_apnoea_rr_lt2_count'], 0, F2),
        check('4 distinct off-sweep PaO2 (4 dp)', a['4']['n_distinct_4dp'], f3['v2_trial_120min_pao2_distinct_4dp'], 0, F3),
        check('4 distinct off-sweep PaO2 (raw)', a['4']['n_distinct_raw'], c2['ds.n_distinct_trial120_pao2'], 0, C2),
        check('4 off-sweep PaO2 min', a['4']['trial_120min_pao2']['min'], c2['ds.trial120_pao2_min'], 2, C2),
        check('4 off-sweep PaO2 max', a['4']['trial_120min_pao2']['max'], c2['ds.trial120_pao2_max'], 2, C2),
        check('6 COPD and fibrosis', a['6']['n_copd_and_fibrosis'], s3['copd_and_fibrosis'], 0, S3),
        check('6 COPD condition', a['6']['n_copd'], s3['copd_condition'], 0, S3),
        check('6 fibrosis condition', a['6']['n_fibrosis'], s3['fibrosis_condition'], 0, S3),
        check('7 pH min, 13 steps + final', a['7']['protocol_13_steps_plus_final']['ph_min'], c2['ds.ph_min_all_steps'], 3, C2),
        check('7 pH max, 13 steps + final', a['7']['protocol_13_steps_plus_final']['ph_max'], c2['ds.ph_max_all_steps'], 3, C2),
        check('7 RR min, 13 steps + final', a['7']['protocol_13_steps_plus_final']['rr_min'], c2['ds.rr_min_all_steps'], 2, C2),
        check('7 RR max, 13 steps + final', a['7']['protocol_13_steps_plus_final']['rr_max'], c2['ds.rr_max_all_steps'], 2, C2),
        check('7 pH min incl. baseline and final', a['7']['incl_baseline_and_final']['ph_min'], c2['ds.ph_min_incl_baseline'], 3, C2),
        check('7 pH max incl. baseline and final', a['7']['incl_baseline_and_final']['ph_max'], c2['ds.ph_max_incl_baseline'], 3, C2),
        check('8 blood flow constant', a['8']['blood_flow_L_min_values'] == [4.0], c2['ds.const.blood_flow_L_min'] == 4.0, 0, C2),
        check('9 success rate', a['9']['overall']['success_rate'], c2['ds.success_rate'], 4, C2),
        check('9 n success', a['9']['overall']['n_success'], c2['ds.n_success'], 0, C2),
        check('9 n failure reasons', a['9']['failures']['n_failure_reason_nonnull'], c2['ds.n_failure_reason_nonnull'], 0, C2),
        check('9 entry severity min', a['9']['entry_severity']['quantiles']['q000'], c2['ds.entry_sev_min'], 4, C2),
        check('9 entry severity median', a['9']['entry_severity']['quantiles']['q050'], c2['ds.entry_sev_median'], 4, C2),
        check('9 entry severity max', a['9']['entry_severity']['quantiles']['q100'], c2['ds.entry_sev_max'], 4, C2),
    ]
    FX = 'paper/methods/FACTS.md (value as written)'
    g120a = a['5']['trial_120min_rx_minus_pvo2']
    v2_facts = [
        check('s1 PaCO2 rises in 97.8%', PCT(a['1']['paco2']['frac_rise']), 97.8, 1, FX + ' section 1'),
        check('s1 PaCO2 rises in 4,888 / 5,000', a['1']['paco2']['n_rise'], 4888, 0, FX + ' section 1'),
        check('s1 median +0.32 mmHg', a['1']['paco2']['change']['median'], 0.32, 2, FX + ' section 1'),
        check('s2 full-support PaCO2 min 38.0', a['3']['full_support_paco2']['min'], 38.0, 1, FX + ' section 2'),
        check('s2 full-support PaCO2 max 41.4', a['3']['full_support_paco2']['max'], 41.4, 1, FX + ' section 2'),
        check('s2 full-support PaCO2 median 40.2', a['3']['full_support_paco2']['median'], 40.2, 1, FX + ' section 2'),
        check('s2 PaO2 57.6 over protocol steps', a['3']['pao2_13_protocol_steps']['min'], 57.6, 1, FX + ' section 2'),
        check('s2 PaO2 115.4 over protocol steps', a['3']['pao2_13_protocol_steps']['max'], 115.4, 1, FX + ' section 2'),
        check('s2 PaO2 53.1 incl. post-decannulation', a['3']['pao2_13_steps_plus_final']['min'], 53.1, 1, FX + ' section 2'),
        check('s2 no patient below RR 9.1/min (full support)', a['3']['extra_full_support_rr']['min'], 9.1, 1, FX + ' section 2'),
        check('s2 gas-off gap median 7.2', g120a['median'], 7.2, 1, FX + ' section 2'),
        check('s2 gas-off gap IQR low 6.9', g120a['q25'], 6.9, 1, FX + ' section 2'),
        check('s2 gas-off gap IQR high 7.4', g120a['q75'], 7.4, 1, FX + ' section 2'),
        check('s2 gas-off gap positive in all 5,000', g120a['n_positive'], 5000, 0, FX + ' section 2'),
        check('s3 4,951 distinct off-sweep PaO2 (4 dp)', a['4']['n_distinct_4dp'], 4951, 0, FX + ' section 3'),
        check('s3 266 with COPD and fibrosis', a['6']['n_copd_and_fibrosis'], 266, 0, FX + ' section 3'),
        check('s0 pH min 7.387 at every step', a['7']['protocol_13_steps_plus_final']['ph_min'], 7.387, 3, FX + ' section 0'),
        check('s0 pH max 7.436 at every step', a['7']['protocol_13_steps_plus_final']['ph_max'], 7.436, 3, FX + ' section 0'),
        check('s0 RR min 9.1 at every step', a['7']['protocol_13_steps_plus_final']['rr_min'], 9.1, 1, FX + ' section 0'),
        check('s0 RR max 24.0 at every step', a['7']['protocol_13_steps_plus_final']['rr_max'], 24.0, 1, FX + ' section 0'),
        check('s0 success 0.800', a['9']['overall']['success_rate'], 0.800, 3, FX + ' section 0'),
        check('s0 4,002 weaned', a['9']['overall']['n_success'], 4002, 0, FX + ' section 0'),
        check('s0 998 failures', a['9']['failures']['n_fail'], 998, 0, FX + ' section 0'),
        check('s6 entry severity min 0.052', a['9']['entry_severity']['quantiles']['q000'], 0.052, 3, FX + ' section 6'),
        check('s6 entry severity max 0.394', a['9']['entry_severity']['quantiles']['q100'], 0.394, 3, FX + ' section 6'),
        check('s6 entry severity median 0.171', a['9']['entry_severity']['quantiles']['q050'], 0.171, 3, FX + ' section 6'),
    ]
    CK = 'check_full_vv_ecmo_pulse_v22_5000.json'
    lab = re.search(r'min pH ([\d.]+), max RR ([\d.]+)', ck['checks']['label == ELSO step-4 rule on the 120-min reading']['detail'])
    gmax = re.search(r'max ([\d.]+)', ck['checks']['gas-off outlet = venous PO2 (<= 0.05 mmHg)']['detail'])
    nfail = re.search(r'(\d+) failures', ck['checks']['every failure is off-sweep PaO2 < 70']['detail'])
    es = b['9']['entry_severity']
    v22_saved = [
        check('9 success rate', b['9']['overall']['success_rate'], ck['success'], 6, CK),
        check('9 success with COPD', b['9']['by_copd']['copd_1']['success_rate'], ck['success_copd'], 6, CK),
        check('9 success without COPD', b['9']['by_copd']['copd_0']['success_rate'], ck['success_no_copd'], 6, CK),
        check('9 entry severity min', es['quantiles']['q000'], ck['entry_severity']['min'], 6, CK),
        check('9 entry severity q25', es['quantiles']['q025'], ck['entry_severity']['q25'], 6, CK),
        check('9 entry severity median', es['quantiles']['q050'], ck['entry_severity']['median'], 6, CK),
        check('9 entry severity q75', es['quantiles']['q075'], ck['entry_severity']['q75'], 6, CK),
        check('9 entry severity max', es['quantiles']['q100'], ck['entry_severity']['max'], 6, CK),
        check('9 entry severity share <= 0.20', es['share_le_0_20'], ck['entry_severity']['share_le_0.20'], 6, CK),
        check('9 n failures', b['9']['failures']['n_fail'], int(nfail.group(1)), 0, CK),
        check('6 COPD share', b['6']['n_copd'] / b['6']['n'], ck['copd_share'], 6, CK),
        check('6 fibrosis share', b['6']['n_fibrosis'] / b['6']['n'], ck['fibrosis_share'], 6, CK),
        check('7 label-reading pH min', b['7']['label_reading_trial_120min']['ph_min'], float(lab.group(1)), 3, CK),
        check('7 label-reading RR max', b['7']['label_reading_trial_120min']['rr_max'], float(lab.group(2)), 1, CK),
        check('5 gas-off max over 4 checkpoints', b['5']['four_checkpoints']['max_abs'], float(gmax.group(1)), 4, CK),
    ]
    g4b = b['5']['four_checkpoints']
    v22_facts = [
        check('s2 success 0.7924', b['9']['overall']['success_rate'], 0.7924, 4, FX + ' section 2'),
        check('s2 3,962 weaned', b['9']['overall']['n_success'], 3962, 0, FX + ' section 2'),
        check('s2 1,038 failures', b['9']['failures']['n_fail'], 1038, 0, FX + ' section 2'),
        check('s2 success with COPD 0.551', b['9']['by_copd']['copd_1']['success_rate'], 0.551, 3, FX + ' section 2'),
        check('s2 success without COPD 0.890', b['9']['by_copd']['copd_0']['success_rate'], 0.890, 3, FX + ' section 2'),
        check('s2 entry severity min 0.0725', es['quantiles']['q000'], 0.0725, 4, FX + ' section 2'),
        check('s2 entry severity q25 0.179', es['quantiles']['q025'], 0.179, 3, FX + ' section 2'),
        check('s2 entry severity median 0.2325', es['quantiles']['q050'], 0.2325, 4, FX + ' section 2'),
        check('s2 entry severity q75 0.2925', es['quantiles']['q075'], 0.2925, 4, FX + ' section 2'),
        check('s2 entry severity max 0.3985', es['quantiles']['q100'], 0.3985, 4, FX + ' section 2'),
        check('s2 34.2% <= 0.20', PCT(es['share_le_0_20']), 34.2, 1, FX + ' section 2'),
        check('s2 label min pH 7.372', b['7']['label_reading_trial_120min']['ph_min'], 7.372, 3, FX + ' section 2'),
        check('s2 label max RR 23.4', b['7']['label_reading_trial_120min']['rr_max'], 23.4, 1, FX + ' section 2'),
        check('s2 gas-off median 0.0057 (per-patient max |gap| over 4 checkpoints)', g4b['per_patient_max_abs']['median'],
              0.0057, 4, FX + ' section 2'),
        check('s2 gas-off p99 0.031', g4b['per_patient_max_abs']['p99'], 0.031, 3, FX + ' section 2'),
        check('s2 gas-off max 0.0519', g4b['max_abs'], 0.0519, 4, FX + ' section 2'),
        check('s2 3 patients exceed 0.05', g4b['n_patients_gt_tol'], 3, 0, FX + ' section 2'),
        check('s2 COPD 28.7%', PCT(b['6']['n_copd'] / b['6']['n']), 28.7, 1, FX + ' section 2'),
        check('s2 fibrosis 18.1%', PCT(b['6']['n_fibrosis'] / b['6']['n']), 18.1, 1, FX + ' section 2'),
    ]
    groups = {'v2_vs_saved_v2_evidence': v2_saved, 'v2_vs_FACTS_text': v2_facts,
              'v22_vs_check_full_v22': v22_saved, 'v22_vs_FACTS_text': v22_facts}
    out = dict(groups)
    out['n_checks'] = sum(len(v) for v in groups.values())
    out['n_mismatch'] = sum(1 for v in groups.values() for c in v if not c['match'])
    out['all_match'] = out['n_mismatch'] == 0
    return out


# ----------------------------------------------------------------------------------------------- main
def main():
    R, PROV, CONF = {}, {}, {}
    for ds, fn in DATASETS.items():
        path = os.path.join(DATA, fn)
        d = pd.read_csv(path, low_memory=False)
        PROV[ds] = provenance(path, d)
        CONF[ds] = config(d)
        R[ds] = {'1': item1(d), '2': item2(d), '3': item3(d), '4': item4(d), '5': item5(d), '6': item6(d),
                 '7': item7(d), '8': item8(d), '9': item9(d)}
        print(f"read {PROV[ds]['csv']}: {PROV[ds]['n_rows']} x {PROV[ds]['n_cols']}, sha256 {PROV[ds]['sha256'][:12]} "
              f"matches manifest: {PROV[ds]['sha256_matches_manifest']}")

    table = []
    for item, key, definition, unit, get, nd in SPEC:
        row = {'item': item, 'key': key, 'definition': definition, 'unit': unit,
               'v2': to_py(show(get(R['v2']), nd)), 'v22': to_py(show(get(R['v22']), nd))}
        if nd not in (None, 0):   # unrounded (6 decimals) next to the display value, to round once from these
            row['v2_exact'], row['v22_exact'] = num(get(R['v2'])), num(get(R['v22']))
        table.append(row)
    xc = cross_checks(R)

    item_titles = {
        '1': 'direction test at the first sweep step (fdo2_21pct -> sg_75pct, sweep 4 -> 3 L/min, FdO2 0.21)',
        '2': 'PaO2 at the first sweep step (sg_75pct_pao2)',
        '3': 'full-support PaCO2; PaO2 over the 13 protocol steps; minimum incl. baseline and final',
        '4': 'distinct off-sweep PaO2 values (trial_120min_pao2, 4 decimals)',
        '5': 'gas-off fidelity (prescribed outlet PO2 minus engine venous PO2 while sweep is off)',
        '6': 'patients with both COPD and fibrosis engine conditions',
        '7': 'does pH (< 7.25) or RR (> 28) ever bind',
        '8': 'blood flow constant: populated bf_* columns (v1 flow-ramp response check)',
        '9': 'success overall, by COPD, by recovery class; entry severity; failures by reason'}
    out = {
        'script': 'experiments/v2/evidence/v22_after_facts.py', 'output': 'experiments/v2/evidence/v22_after_facts.json',
        'generated': datetime.datetime.now().isoformat(timespec='seconds'),
        'environment': {'python': sys.version.split()[0], 'pandas': pd.__version__, 'numpy': np.__version__,
                        'platform': platform.platform()},
        'datasets': {'v2': 'data/vv_ecmo_pulse_v2_5000.csv (previous dataset)',
                     'v22': 'data/vv_ecmo_pulse_v22_5000.csv (dataset of record)'},
        'v1_values': 'not recomputed here; see paper/methods/FACTS.md sections 1-3 and 5',
        'definitions': {
            'protocol_13_steps': PROTOCOL13, 'on_sweep_steps': ON_SWEEP, 'off_sweep_steps': OFF_SWEEP,
            'first_sweep_step': f'{PRE} (FdO2 0.21, sweep 4 L/min) -> {SW} (sweep 3 L/min)',
            'direction': 'rise = change > 0, fall = change < 0, unchanged = change == 0 (same rule as f1_shared_latent.py)',
            'expected_direction_on_sweep_reduction': EXPECTED,
            'binding_thresholds': {'ph_fails_below': PH_FAIL, 'rr_fails_above': RR_FAIL},
            'gas_off_gap': 'trial_<t>_rx_po2 - trial_<t>_pvo2 (prescribed oxygenator outlet PO2 minus engine venous PO2)',
            'gas_off_tolerance_mmHg': GASOFF_TOL,
            'recovery_class_coding': RECOVERY,
            'entry_severity_share_rule': 'entry_ards_severity <= 0.20 + 1e-9 (as check_full_v22.py)',
            'failure_reason_category': "numbers not preceded by a letter replaced by '#'",
            'percent_and_rounding': 'detail sections: 6 decimals; before_after table: display rounding per key'},
        'item_titles': item_titles,
        'provenance': PROV, 'config': CONF,
        'items': {ITEM_KEYS[k]: {'v2': R['v2'][k], 'v22': R['v22'][k]} for k in item_titles},
        'before_after': table,
        'cross_checks': xc,
        'notes': [
            'All 5,000 patients complete the protocol in both datasets, so item 1 uses all 5,000 (v1 used its modelling '
            'cohort, n = 3,957).',
            'Gas-off: FACTS section 2 gives v2 as the 120-min signed gap (median 7.2, IQR 6.9-7.4) and v2.2 as the '
            'per-patient maximum |gap| over the 4 checkpoints (median 0.0057, p99 0.031, max 0.0519). These are '
            'different statistics; item 5 reports both definitions for both datasets (like-for-like pairs).',
            'Item 4: the raw (unrounded) off-sweep PaO2 values are all distinct in both datasets; values below n at 4 '
            'decimals are coincidences at that rounding.',
            'Item 8: the bf_* columns other than bf_4_0L are v1 schema columns kept empty; FdO2 steps 90/70/50/30% are '
            'likewise empty (the ELSO wean uses 80/60/40/21%).'],
    }
    out = to_py(out)
    with open(OUT_JSON, 'w') as fh:
        json.dump(out, fh, indent=1)

    w = max(len(r['key']) for r in table)
    print(f"\n{'item':<4} {'key':<{w}}  {'v2':>28}  {'v2.2':>28}")
    for r in table:
        fmt = lambda v: json.dumps(v) if isinstance(v, (list, dict)) else str(v)
        print(f"{r['item']:<4} {r['key']:<{w}}  {fmt(r['v2']):>28}  {fmt(r['v22']):>28}")
    print(f"\ncross-checks: {xc['n_checks']} run, {xc['n_mismatch']} mismatch(es)")
    for grp in ('v2_vs_saved_v2_evidence', 'v2_vs_FACTS_text', 'v22_vs_check_full_v22', 'v22_vs_FACTS_text'):
        bad = [c for c in xc[grp] if not c['match']]
        print(f"  {grp}: {len(xc[grp]) - len(bad)} / {len(xc[grp])} match")
        for c in bad:
            print(f"    MISMATCH {c['check']}: recomputed {c['recomputed']} vs stored {c['stored']} ({c['stored_in']})")
    print(f'\nwritten {os.path.relpath(OUT_JSON, ROOT)}')


if __name__ == '__main__':
    main()
