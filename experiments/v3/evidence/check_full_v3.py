#!/usr/bin/env python3
"""
Record checks for the two v3 full runs (2026-10-28), stored data only. Source of every number in
data/cards/DATA_CARD_v3.md and the v3 section of data/DATASET_OF_RECORD.md.
Inputs: the canonical copies data/v3/vv_ecmo_v3_{spont,vent}_5000.{csv,manifest.json,errors.csv}; the v2.2 dataset of
record (pairing); the unpacked box archives under data/v3/from_box/ (per-patient file counts and archive hashes, if present).
  1  integrity: CSV sha256 vs manifest, code and engine hashes, rows + initialisation failures = 5,000, unique ids
  2  pairing: seed rule, profiles and entry severities vs v2.2 and across arms
  3  actuation: read-backs, delivered FiO2, circuit volumes; missing or non-finite cells in the per-reading columns
  4  labels: rates of every label column, first sustained failure criterion and timing, pre-challenge flags, engine flags
  5  conservation at zero sweep (membrane transfer from 10 min off sweep)
  6  outcome by entry severity and COPD; agreement with v2.2 and between arms
  7  population, initialisation failures, wall time
Usage (repo root): backend/.venv/bin/python -I experiments/v3/evidence/check_full_v3.py
"""
import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
V22 = os.path.join(ROOT, 'data/vv_ecmo_pulse_v22_5000.csv')
ARMS = {'spontaneous': 'data/v3/vv_ecmo_v3_spont_5000', 'ventilated': 'data/v3/vv_ecmo_v3_vent_5000',
        'ventilated_pct': 'data/v3/vv_ecmo_v3_ventpct_5000'}    # added 2026-11-03: pressure set per patient
BOX = {'spontaneous': 'data/v3/from_box/full_spont_2026-10-26', 'ventilated': 'data/v3/from_box/full_vent_2026-10-28',
       'ventilated_pct': 'data/v3/from_box/full_ventpct_2026-11-03'}
# generator per arm: the per-patient-pressure run used fde82806 (frozen simulations/generate_v3.v3_fde82806.py)
GEN = {'spontaneous': '3b6d6924610729712a727d0464ec801b600f0253da529438d66e609362c262a9',
       'ventilated': '3b6d6924610729712a727d0464ec801b600f0253da529438d66e609362c262a9',
       'ventilated_pct': 'fde8280666c1ab414edfd409fc5d62ab5dd61c9c3a3146eda7a5453522d82f65'}
EXPECT = {'generator_sha256': '3b6d6924610729712a727d0464ec801b600f0253da529438d66e609362c262a9',
          'driver_sha256': 'b1067d98d0377d4d7ca66fc2a94d44a2d086a03398dd469f658c17bc3f8bd344',
          'profile_code_sha256': 'cad1829ba011dbaf03ecbea1ea212eb141ee3e9f41fccd61c39b62e57464e804',
          'pulse_commit': '5e29e5b13710a08cec90874be7d36ecb192ebcda'}
SEED, N = 20261010, 5000
READINGS = ['baseline', 'fs', 'fdo2_80', 'fdo2_60', 'fdo2_40', 'fdo2_21', 'sg_3', 'sg_2', 'sg_1',
            'off_5min', 'off_20min', 'off_35min', 'off_65min', 'off_125min']
VITALS = ['pao2', 'paco2', 'ph', 'rr', 'spo2', 'hr', 'map']
ELSO = {'pao2_lt_70': 'PaO2 < 70', 'ph_lt_7_25': 'pH < 7.25', 'rr_gt_28': 'RR > 28'}
PROFILE = [('age', 'age'), ('sex', 'sex'), ('weight', 'weight'), ('height', 'height'), ('bsa', 'bsa'),
           ('ards_class', 'ards_severity'), ('etiology', 'etiology'), ('days_on_ecmo', 'days_on_ecmo'),
           ('has_copd', 'has_copd'), ('has_pulmonary_fibrosis', 'has_pulmonary_fibrosis'),
           ('recovery_rate', 'recovery_rate'), ('entry_severity', 'entry_ards_severity'),
           ('entry_severity_left', 'entry_ards_severity_left'), ('entry_severity_right', 'entry_ards_severity_right')]
CODES = {'ards_class': {'mild': 0, 'moderate': 1, 'severe': 2},          # v3 writes words, v2.2 the codes
         'recovery_rate': {'slow': 0, 'medium': 1, 'fast': 2}}
SEV_BINS = [0.0, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def r(x, n=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def q(s, n=3):
    s = pd.to_numeric(s, errors='coerce').dropna()
    return {'n': int(len(s)), 'min': r(s.min(), n), 'p25': r(s.quantile(.25), n), 'median': r(s.median(), n),
            'p75': r(s.quantile(.75), n), 'max': r(s.max(), n)}


def same(a, b):
    a, b = a.to_numpy(), b.to_numpy()
    if a.dtype.kind in 'fiub' and b.dtype.kind in 'fiub':
        return bool(np.array_equal(a.astype(float), b.astype(float), equal_nan=True))
    return bool((a.astype(str) == b.astype(str)).all())


def check_arm(arm, stem, v22):
    out = {}
    csv, man = os.path.join(ROOT, stem + '.csv'), json.load(open(os.path.join(ROOT, stem + '.manifest.json')))
    df = pd.read_csv(csv, low_memory=False)
    err = pd.read_csv(os.path.join(ROOT, stem + '.errors.csv'))
    cfg = man['config']
    # 1 integrity
    out['integrity'] = {
        'csv_sha256': sha256(csv), 'csv_bytes': os.path.getsize(csv),
        'csv_sha256_matches_manifest': sha256(csv) == man['output_sha256'],
        'code_hashes_expected': cfg['generator_sha256'] == GEN[arm] and all(cfg[k] == EXPECT[k] for k in ('driver_sha256', 'profile_code_sha256')),
        'pulse_commit_expected': cfg['v3_defaults']['pulse_commit'] == EXPECT['pulse_commit'],
        'pulse_version_column': sorted(df['pulse_version'].astype(str).unique()),
        'label_rule_version': sorted(df['label_rule_version'].astype(str).unique()),
        'overrides': cfg['overrides'], 'platform': man['platform'], 'sessions': man['sessions'],
        'rows': int(len(df)), 'columns': int(df.shape[1]), 'ids_unique': bool(df['patient_id'].is_unique),
        'error_lines': int(len(err)), 'error_patients': sorted(err['patient_id'].unique()),
        'error_messages': sorted(err['error'].astype(str).str.replace(r"VV_\d+: ", '', regex=True).unique()),
        'rows_plus_failures_cover_all': sorted(set(df['patient_id']) | set(err['patient_id'])) ==
                                        [f'VV_{i + 1:04d}' for i in range(N)],
        'rows_and_failures_disjoint': not (set(df['patient_id']) & set(err['patient_id'])),
    }
    box = os.path.join(ROOT, BOX[arm])
    tgz = glob.glob(os.path.join(box, '*.tgz'))
    if tgz:
        x = os.path.join(box, 'x', stem)
        out['integrity']['box_archive'] = {'file': os.path.relpath(tgz[0], ROOT), 'sha256': sha256(tgz[0]),
                                           'bytes': os.path.getsize(tgz[0]),
                                           'timeseries_files': len(os.listdir(x + '_ts')),
                                           'log_files': len(os.listdir(x + '_logs')),
                                           'csv_identical_to_canonical': sha256(x + '.csv') == sha256(csv)}
    # 2 pairing
    df = df.set_index('patient_id', drop=False)
    v = v22.set_index('patient_id').loc[df.index]
    out['pairing'] = {
        'seed_rule': bool((df['patient_seed'] == SEED + df['patient_index']).all() and
                          (df['patient_id'] == df['patient_index'].map(lambda i: f'VV_{i + 1:04d}')).all()),
        'equal_to_v22': {a: same(df[a].map(CODES[a]) if a in CODES else df[a], v[b]) for a, b in PROFILE},
        'entry_severity_max_abs_diff_v22': r((df['entry_severity'] - v['entry_ards_severity']).abs().max(), 12),
    }
    # 3 actuation and completeness
    cells = [f'{k}_{x}' for k in READINGS for x in VITALS] + [f'{k}_{x}_med' for k in READINGS for x in VITALS]
    vals = df[cells].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    out['actuation'] = {
        'readback_ok': {c: int(df[c].sum()) for c in ('readback_sweep_ok', 'readback_flow_ok', 'readback_fio2_ok')},
        'fio2_readback_baseline': q(df['baseline_fio2_readback'], 6),
        'circuit_readback_ok': int(pd.to_numeric(df['readback_circuit_ok'], errors='coerce').fillna(0).sum()),
        'ypiece_ml': q(df['vent_ypiece_ml_readback'], 4), 'connection_ml': q(df['vent_connection_ml_readback'], 4),
        'vital_cells_checked': int(vals.size), 'vital_cells_nonfinite': int((~np.isfinite(vals)).sum()),
    }
    # 4 labels
    labels = [c for c in df.columns if c.startswith('label_elso')]
    y = df['label_elso_sustained']
    fail = df[y == 0]
    first = {}
    for pid, row in fail.iterrows():
        t = {k: row[f'ffs_{k}_min'] for k in ELSO if pd.notna(row[f'ffs_{k}_min'])}
        tmin = min(t.values())
        key = ' + '.join(ELSO[k] for k in ELSO if k in t and t[k] == tmin)
        first[key] = first.get(key, 0) + 1
    out['labels'] = {
        'rates': {c: r(df[c].mean()) for c in labels},
        'sustained_failures': int((y == 0).sum()),
        'sustained_label_equals_no_sustained_failure': bool(((df['ff_elso_sustained_min'].isna()).astype(int) == y).all()),
        'first_sustained_criterion': dict(sorted(first.items(), key=lambda kv: -kv[1])),
        'minutes_to_sustained_failure': q(fail['ff_elso_sustained_min'], 2),
        'agreement_sustained_vs_end': r((df['label_elso_end'] == y).mean()),
        'pre_challenge': {c: int(df[c].sum()) for c in df.columns if c.startswith('fail_')},
        'engine_flags': {c: int(df[c].sum()) for c in ('flag_apnoea_any', 'flag_paco2_gt_100_any')},
        'engine_flags_in_sustained_weans': {c: int(df.loc[y == 1, c].sum()) for c in ('flag_apnoea_any', 'flag_paco2_gt_100_any')},
        'off_sweep_rr0_sample_in_sustained_weans': int(df.loc[y == 1, 'ff_apnoea_min'].notna().sum()),
    }
    # 5 conservation at zero sweep
    o2, co2 = df['offsweep_max_abs_o2_transfer_late'], df['offsweep_max_abs_co2_transfer_late']
    out['conservation'] = {
        'late_from_min': sorted(df['offsweep_late_from_min'].unique().tolist()),
        'all': {'o2_max': r(o2.max()), 'co2_max': r(co2.max())},
        'sustained_weans': {'o2_max': r(o2[y == 1].max()), 'co2_max': r(co2[y == 1].max())},
        'runs_above_1_mlmin': int(((o2 > 1) | (co2 > 1)).sum()),
        'runs_above_1_mlmin_all_failures': bool((y[(o2 > 1) | (co2 > 1)] == 0).all()),
        'runs_above_1_mlmin_paco2_gt_100': int(df.loc[(o2 > 1) | (co2 > 1), 'flag_paco2_gt_100_any'].sum()),
    }
    # 6 outcome by severity and COPD
    sev = pd.cut(df['entry_severity'], SEV_BINS + [1.0], right=False)
    out['outcome'] = {
        'by_entry_severity': {str(k): {'n': int(g.size), 'success': r(g.mean(), 3)} for k, g in y.groupby(sev, observed=True)},
        'by_copd': {int(k): {'n': int(g.size), 'success': r(g.mean(), 3)} for k, g in y.groupby(df['has_copd'])},
        'v22_agreement': r((y == v['weaning_success']).mean()),
        'v22_crosstab': {f'v22_{a}_v3_{b}': int(((v['weaning_success'] == a) & (y == b)).sum()) for a in (0, 1) for b in (0, 1)},
    }
    # 7 population, initialisation failures, wall time
    bmi = df['weight'] / (df['height'] / 100) ** 2
    out['population'] = {'age': q(df['age'], 1), 'bmi': q(bmi, 2), 'male': r(df['sex'].mean(), 3),
                         'copd': r(df['has_copd'].mean(), 3), 'fibrosis': r(df['has_pulmonary_fibrosis'].mean(), 3),
                         'entry_severity': q(df['entry_severity'], 4)}
    out['wall_s'] = q(df['wall_s'], 1)
    return out, df, err


def main():
    v22 = pd.read_csv(V22, low_memory=False, usecols=['patient_id', 'weaning_success'] + [b for _, b in PROFILE])
    res, frames, errs = {}, {}, {}
    for arm, stem in ARMS.items():
        res[arm], frames[arm], errs[arm] = check_arm(arm, stem, v22)
    s, v = frames['spontaneous'], frames['ventilated'].loc[frames['spontaneous'].index]
    ys, yv = s['label_elso_sustained'], v['label_elso_sustained']
    prof = [a for a, _ in PROFILE] + ['patient_seed']
    init = sorted(errs['spontaneous']['patient_id'].unique())
    v22i = v22.set_index('patient_id')
    res['across_arms'] = {
        'same_patients': sorted(s.index) == sorted(frames['ventilated'].index),
        'same_initialisation_failures': init == sorted(errs['ventilated']['patient_id'].unique()),
        'profiles_identical': {a: same(s[a], v[a]) for a in prof},
        'crosstab_sustained': {'both_wean': int(((ys == 1) & (yv == 1)).sum()), 'spont_only': int(((ys == 1) & (yv == 0)).sum()),
                               'vent_only': int(((ys == 0) & (yv == 1)).sum()), 'neither': int(((ys == 0) & (yv == 0)).sum())},
        'initialisation_failures': {'n': len(init), 'patients': init,
                                    'entry_severity': q(v22i.loc[init, 'entry_ards_severity'], 4),
                                    'v22_success': r(v22i.loc[init, 'weaning_success'].mean(), 3)},
    }
    w = frames['ventilated_pct'].loc[frames['spontaneous'].index]
    yw = w['label_elso_sustained']
    res['across_arms']['ventilated_pct'] = {
        'same_patients': sorted(s.index) == sorted(frames['ventilated_pct'].index),
        'same_initialisation_failures': init == sorted(errs['ventilated_pct']['patient_id'].unique()),
        'profiles_identical_to_spontaneous': {a: same(s[a], w[a]) for a in prof},
        'crosstab_vs_fixed_pressure': {'both_wean': int(((yv == 1) & (yw == 1)).sum()),
                                       'fixed_only': int(((yv == 1) & (yw == 0)).sum()),
                                       'per_patient_only': int(((yv == 0) & (yw == 1)).sum()),
                                       'neither': int(((yv == 0) & (yw == 0)).sum())},
        'agreement_with_spontaneous': r((ys == yw).mean()),
    }
    print(json.dumps(res, indent=1, default=str))
    with open(os.path.join(HERE, 'check_full_v3.json'), 'w') as f:
        json.dump(res, f, indent=1, default=str)


if __name__ == '__main__':
    main()
