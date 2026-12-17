#!/usr/bin/env python3
"""
C2 (evaluation) evidence + v2 generator facts, consolidated for the methods paper.

Reads only; writes only to experiments/v2/evidence/:
  c2_evidence.json        every number below, keyed
  c2_numbers.tsv          flat key<TAB>value<TAB>source list (same content as json['numbers'])

Sections
  1. every value in experiments/v2/e1..e8 (read verbatim from the CSV/JSON outputs)
  2. independent recomputation of E3 (rho 0.04, seed 3010), E6 headline, E2 full-support rho 0
  3. single-variable AUCs, PaO2 FdO2-0.21 vs off-sweep-120 min linearity
  4. calibration replay (OLS on Pilot A v2, patient-draw replay without Pulse)
  5. generator constants (ELSO_DEFAULTS with source comments, membrane, comorbidity, limits)
  6. dataset verification + manifest provenance
Run: <analysis python> experiments/v2/evidence/c2_evidence.py
"""
import contextlib
import hashlib
import io
import json
import os
import random
import re
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
E2DIR = os.path.join(ROOT, 'experiments', 'v2')
DATA = os.path.join(ROOT, 'data')
V2 = os.path.join(DATA, 'vv_ecmo_pulse_v2_5000.csv')
MANIFEST = os.path.join(DATA, 'vv_ecmo_pulse_v2_5000.manifest.json')
PILOT2 = os.path.join(DATA, 'pilot_grid_v2.csv')
REHEARSAL = os.path.join(DATA, 'rehearsal.csv')
GEN = os.path.join(ROOT, 'simulations', 'generate_labeled_dataset.py')
DRIVER = os.path.join(ROOT, 'vastai', 'generate_parallel_v2.py')
SRC = 'experiments/v2/evidence/c2_evidence.py -> c2_evidence.json'

NUM = []          # (key, value-string, source)
OUT = {}


def put(key, val, src=SRC, nd=None):
    if isinstance(val, (np.floating, float)) and nd is not None:
        val = round(float(val), nd)
    if isinstance(val, np.integer):
        val = int(val)
    if isinstance(val, np.floating):
        val = float(val)
    NUM.append((key, str(val), src))
    OUT.setdefault('values', {})[key] = val
    return val


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


# ============================================================================ 1. read e1..e8
def slug(s):
    s = str(s).lower()
    s = re.sub(r'[^a-z0-9.]+', '_', s).strip('_')
    return s


def section1():
    f = lambda n: os.path.join(E2DIR, n)
    src = lambda n: f'experiments/v2/{n} (read by c2_evidence.py)'
    t = pd.read_csv(f('e1_failure_budget.csv'))
    for _, r in t.iterrows():
        put(f'e1.{slug(r.outcome)}.n', int(r.n), src('e1_failure_budget.csv'))
        put(f'e1.{slug(r.outcome)}.served_as', r.served_as, src('e1_failure_budget.csv'))
    t = pd.read_csv(f('e2_signal_location.csv'))
    for _, r in t.iterrows():
        k = slug(r.feature_set)
        for c in ('n_features', 'auc_rho0', 'auc_rho004_mean', 'auc_rho004_sd'):
            put(f'e2.{k}.{c}', r[c], src('e2_signal_location.csv'))
    t = pd.read_csv(f('e3_reserve_band.csv'))
    for _, r in t.iterrows():
        for c in ('induced_rate', 'cv_auc_mean', 'cv_auc_sd', 'auc_vs_clean_labels'):
            put(f'e3.rho{r.rho:g}.{c}', r[c], src('e3_reserve_band.csv'))
    t = pd.read_csv(f('e4_noise_sweep.csv'))
    for _, r in t.iterrows():
        for c in ('cv_auc_mean', 'cv_auc_sd'):
            put(f'e4.lam{r.lam:g}.rho{r.rho:g}.{c}', r[c], src('e4_noise_sweep.csv'))
    t = pd.read_csv(f('e5_model_comparison.csv'))
    for _, r in t.iterrows():
        k = slug(r.model)
        for c in ('auc', 'delong_p_vs_lr', 'brier', 'acc', 'seed_mean', 'seed_sd'):
            if pd.notna(r[c]):
                put(f'e5.{k}.{c}', r[c], src('e5_model_comparison.csv'))
    h = json.load(open(f('e6_headline.json')))
    for k, v in h.items():
        if isinstance(v, list):
            put(f'e6.{k}.lo', v[0], src('e6_headline.json'))
            put(f'e6.{k}.hi', v[1], src('e6_headline.json'))
        else:
            put(f'e6.{k}', v, src('e6_headline.json'))
    t = pd.read_csv(f('e6_coefficients.csv'), index_col=0)
    for i, (n, r) in enumerate(t.iterrows()):
        put(f'e6.coef.{n}', r.std_coef, src('e6_coefficients.csv'))
    t = pd.read_csv(f('e7_ablation.csv'))
    for _, r in t.iterrows():
        for c in ('demographics_only', 'plus_trial_response', 'delta'):
            put(f'e7.ards_{r.ards_descriptor}.rho{r.rho:g}.{c}', r[c], src('e7_ablation.csv'))
    t = pd.read_csv(f('e8_boundary.csv'))
    for _, r in t.iterrows():
        k = slug(r.boundary.split('(')[0])
        for c in ('held_out_auc', 'delong_p_vs_deployed', 'seed_mean', 'seed_sd'):
            if pd.notna(r[c]):
                put(f'e8.rho{r.rho:g}.{k}.{c}', r[c], src('e8_boundary.csv'))


# ============================================================================ 2. recompute
VIT = ['spo2', 'pao2', 'paco2', 'ph', 'map', 'hr', 'rr']
ETI = {"aspiration": 0, "covid": 1, "pneumonia": 2, "sepsis": 3, "trauma": 4}
DEMO = ['age', 'sex', 'bsa', 'ards_severity', 'etiology', 'has_copd', 'has_pulmonary_fibrosis', 'days_on_ecmo']


def features(d):
    X = pd.DataFrame(index=d.index)
    for c in DEMO:
        X[c] = (d[c].map(ETI) if c == 'etiology' else d[c]).astype(float)
    for v in VIT:
        X[f'fs_{v}'] = d[f'bf_4_0L_{v}'].astype(float)
        X[f'pre_{v}'] = d[f'fdo2_21pct_{v}'].astype(float)
        X[f'sw_{v}'] = d[f'sg_75pct_{v}'].astype(float)
        X[f'd_{v}'] = X[f'sw_{v}'] - X[f'pre_{v}']
    return X


def flip(y, rho, seed):
    m = np.random.default_rng(seed).random(len(y)) < rho
    z = y.copy()
    z[m] = 1 - z[m]
    return z, m


def pipe():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def cvauc(X, y, cols):
    p = cross_val_predict(pipe(), X[cols], y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                          method='predict_proba')[:, 1]
    return roc_auc_score(y, p)


def section2(d):
    d = d.sort_values('patient_id').reset_index(drop=True)
    X = features(d)
    y = d.weaning_success.astype(int).values
    FS = [f'fs_{v}' for v in VIT]
    DEP = DEMO + [f'{s}_{v}' for s in ('pre', 'sw', 'd') for v in VIT]
    put('check.deployed_n_features', len(DEP))
    # E2 full-support rho 0
    RAW = {}
    a = cvauc(X, y, FS)
    RAW['e2fs'] = a
    put('check.e2.full_support.rho0.cv_auc', a, nd=4)
    # E3 rho .04 seed 3010
    y4, m4 = flip(y, 0.04, 3010)
    put('check.e3.rho0.04.seed3010.induced_rate', m4.mean(), nd=4)
    RAW['e3s3010'] = cvauc(X, y4, DEP)
    put('check.e3.rho0.04.seed3010.cv_auc', RAW['e3s3010'], nd=4)
    put('check.e3.rho0.04.seed3010.cv_auc_6dp', RAW['e3s3010'], nd=6)
    allseeds = [cvauc(X, flip(y, 0.04, s)[0], DEP) for s in range(3000, 3020)]
    put('check.e3.rho0.04.seed3010.rank_among_20_seeds(1=highest)', int(1 + sum(a_ > RAW['e3s3010'] + 1e-12 for a_ in allseeds)))
    put('check.e3.rho0.04.20seed.cv_auc_mean', np.mean(allseeds), nd=4)
    put('check.e3.rho0.04.20seed.cv_auc_sd', np.std(allseeds, ddof=1), nd=4)
    put('check.e3.rho0.04.20seed.cv_auc_min', np.min(allseeds), nd=4)
    put('check.e3.rho0.04.20seed.cv_auc_max', np.max(allseeds), nd=4)
    # E6 headline
    tr, te = train_test_split(np.arange(len(y)), test_size=0.2, random_state=42, stratify=y)
    m = pipe().fit(X[DEP].iloc[tr], y4[tr])
    p = m.predict_proba(X[DEP].iloc[te])[:, 1]
    yt = y4[te]
    put('check.e6.n_train', len(tr))
    put('check.e6.n_test', len(te))
    RAW['auc'], RAW['brier'], RAW['acc'] = roc_auc_score(yt, p), brier_score_loss(yt, p), ((p >= .5) == yt).mean()
    RAW['accc'] = ((p >= .5) == y[te]).mean()
    put('check.e6.auc', RAW['auc'], nd=4)
    put('check.e6.auc_6dp', RAW['auc'], nd=6)
    put('check.e6.brier', RAW['brier'], nd=4)
    put('check.e6.acc_at_0_5', RAW['acc'], nd=4)
    tn, fp, fn, tp = confusion_matrix(yt, (p >= .5).astype(int)).ravel()
    for k, v in dict(TP=tp, TN=tn, FP=fp, FN=fn).items():
        put(f'check.e6.{k}', int(v))
    put('check.e6.recall_wean', tp / (tp + fn), nd=4)
    put('check.e6.recall_fail', tn / (tn + fp), nd=4)
    put('check.e6.n_perturbed_in_test', int(m4[te].sum()))
    put('check.e6.test_positive_rate', yt.mean(), nd=4)
    put('check.e6.acc_vs_clean_labels', ((p >= .5) == y[te]).mean(), nd=4)

    # agreement with published files
    e2 = pd.read_csv(os.path.join(E2DIR, 'e2_signal_location.csv'))
    e3 = pd.read_csv(os.path.join(E2DIR, 'e3_reserve_band.csv'))
    e6 = json.load(open(os.path.join(E2DIR, 'e6_headline.json')))
    v = OUT['values']
    agree = {
        'e2_full_support_rho0': (float(e2.loc[e2.feature_set.str.startswith('Full-support'), 'auc_rho0'].iloc[0]),
                                 round(RAW['e2fs'], 3)),
        'e3_rho0.04_cv_auc_mean_20seed': (float(e3.loc[np.isclose(e3.rho, .04), 'cv_auc_mean'].iloc[0]),
                                          round(float(np.mean(allseeds)), 3)),
        'e3_rho0.04_cv_auc_sd_20seed': (float(e3.loc[np.isclose(e3.rho, .04), 'cv_auc_sd'].iloc[0]),
                                        round(float(np.std(allseeds, ddof=1)), 3)),
        'e3_rho0.04_seed3010_vs_20seed_mean(file)': (float(e3.loc[np.isclose(e3.rho, .04), 'cv_auc_mean'].iloc[0]),
                                                     round(RAW['e3s3010'], 3)),
        'e6_auc': (e6['auc'], round(RAW['auc'], 3)),
        'e6_brier': (e6['brier'], round(RAW['brier'], 3)),
        'e6_acc': (e6['acc_at_0_5'], round(RAW['acc'], 3)),
        'e6_TP': (e6['TP'], v['check.e6.TP']), 'e6_TN': (e6['TN'], v['check.e6.TN']),
        'e6_FP': (e6['FP'], v['check.e6.FP']), 'e6_FN': (e6['FN'], v['check.e6.FN']),
        'e6_n_perturbed_in_test': (e6['n_perturbed_in_test'], v['check.e6.n_perturbed_in_test']),
        'e6_acc_vs_clean_labels': (e6['acc_vs_clean_labels'], round(RAW['accc'], 3)),
        'e6_recall_fail': (e6['recall_fail'], round(tn / (tn + fp), 3)),
        'e6_recall_wean': (e6['recall_wean'], round(tp / (tp + fn), 3)),
    }
    OUT['agreement'] = {k: dict(file=a, recomputed=b, match=bool(np.isclose(float(a), float(b))))
                        for k, (a, b) in agree.items()}


# ============================================================================ 3. single-variable
def section3(d):
    y = d.weaning_success.astype(int).values
    for c in ['bf_4_0L_pao2', 'fdo2_21pct_pao2', 'sg_75pct_pao2', 'entry_ards_severity', 'age',
              'pulse_copd_condition', 'pulse_fibrosis_condition', 'bf_4_0L_paco2', 'sg_75pct_paco2']:
        a = roc_auc_score(y, d[c].astype(float))
        put(f'uni_auc.{c}', max(a, 1 - a), nd=4)
        put(f'uni_auc_raw.{c}', a, nd=4)
    x = d.fdo2_21pct_pao2.astype(float).values
    z = d.trial_120min_pao2.astype(float).values
    put('pao2_link.n', int(np.isfinite(x * z).sum()))
    put('pao2_link.pearson_r', np.corrcoef(x, z)[0, 1], nd=4)
    b1, b0 = np.polyfit(x, z, 1)
    put('pao2_link.slope', b1, nd=4)
    put('pao2_link.intercept', b0, nd=3)
    res = z - (b0 + b1 * x)
    sd2 = np.sqrt((res ** 2).sum() / (len(z) - 2))
    put('pao2_link.resid_sd_mmHg', sd2, nd=3)
    put('pao2_link.resid_sd_ddof0_mmHg', res.std(), nd=3)
    pred = b0 + b1 * x
    put('pao2_link.frac_pred_within_1sd_of_70', np.mean(np.abs(pred - 70) <= sd2), nd=4)
    put('pao2_link.n_pred_within_1sd_of_70', int(np.sum(np.abs(pred - 70) <= sd2)))
    put('pao2_link.frac_obs_within_1sd_of_70', np.mean(np.abs(z - 70) <= sd2), nd=4)
    put('pao2_link.fdo2_21pct_pao2_threshold_for_70', (70 - b0) / b1, nd=2)
    put('pao2_link.r2', np.corrcoef(x, z)[0, 1] ** 2, nd=4)


# ============================================================================ 4. calibration replay
CAL_COLS = ['sev', 'sex', 'age', 'bmi', 'copd', 'fib']


def design(df):
    return np.column_stack([np.ones(len(df))] + [df[c].astype(float).values for c in CAL_COLS])


def section4(v2):
    pg = pd.read_csv(PILOT2)
    pg = pg[(pg.entry_severity_override >= 0.15 - 1e-9) & (pg.entry_severity_override <= 0.35 + 1e-9)].copy()
    pg['sev'] = pg.entry_severity_override
    pg['bmi'] = pg.weight / (pg.height / 100) ** 2
    pg['copd'] = pg.pulse_copd_condition
    pg['fib'] = pg.pulse_fibrosis_condition
    A = design(pg)
    yv = pg.trial_120min_pao2.astype(float).values
    beta, *_ = np.linalg.lstsq(A, yv, rcond=None)
    fit = A @ beta
    res = yv - fit
    r2 = 1 - (res ** 2).sum() / ((yv - yv.mean()) ** 2).sum()
    put('cal.ols.n_rows', len(pg))
    put('cal.ols.severity_levels', sorted(pg.sev.round(2).unique().tolist()))
    put('cal.ols.r2', r2, nd=4)
    put('cal.ols.resid_sd_mmHg', np.sqrt((res ** 2).sum() / (len(yv) - A.shape[1])), nd=3)
    put('cal.ols.resid_sd_ddof0_mmHg', res.std(), nd=3)
    for n, b in zip(['intercept'] + CAL_COLS, beta):
        put(f'cal.ols.coef.{n}', b, nd=4)
    put('cal.ols.rule_accuracy_vs_label', np.mean((fit >= 70).astype(int) == pg.weaning_success.values), nd=4)
    put('cal.pilot_rows.observed_success', pg.weaning_success.mean(), nd=4)
    put('cal.pilot_rows.predicted_success', np.mean(fit >= 70), nd=4)
    # pilot success by level
    for s, g in pg.groupby(pg.sev.round(2)):
        put(f'cal.pilot_v2.success_at_sev{s:g}', g.weaning_success.mean(), nd=3)
    pall = pd.read_csv(PILOT2)
    for s, g in pall.groupby(pall.entry_severity_override.round(2)):
        put(f'cal.pilot_v2_all.success_at_sev{s:g}', g.weaning_success.mean(), nd=3)
        put(f'cal.pilot_v2_all.median_trial120_pao2_at_sev{s:g}', g.trial_120min_pao2.median(), nd=2)

    # --- replay the generator's own draws (profile code only)
    sys.path.insert(0, os.path.dirname(GEN))
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        import generate_labeled_dataset as G
    OUT['generator_import_stdout'] = buf.getvalue().strip()
    OUT['generator_PULSE_AVAILABLE_at_import'] = bool(G.PULSE_AVAILABLE)
    CAL = {'fast': 0.565, 'medium': 0.315, 'slow': 0.015}

    def replay(seed, n, retire):
        rows = []
        for i in range(n):
            random.seed(seed + i)
            np.random.seed(seed + i)
            p = G.generate_patient_profile(f'VV_{i + 1:04d}', pulse_valid=True)
            L, R = G._entry_severity(p, 'frozen', retire, None)
            rows.append(dict(patient_id=p.patient_id, age=p.age, weight=p.weight, height=p.height,
                             sex=1 if p.sex == 'male' else 0, has_copd=int(p.has_copd),
                             has_pulmonary_fibrosis=int(p.has_pulmonary_fibrosis),
                             recovery_rate=p.recovery_rate, entry_L=L, entry_R=R, sev=(L + R) / 2))
        r = pd.DataFrame(rows)
        r['bmi'] = r.weight / (r.height / 100) ** 2
        r['copd'] = r.has_copd
        r['fib'] = r.has_pulmonary_fibrosis
        r['pred_pao2'] = design(r) @ beta
        return r

    reh = replay(777, 200, CAL)
    full = replay(20261010, 5000, CAL)
    full_def = replay(20261010, 5000, None)
    reh_def = replay(777, 200, None)
    put('cal.replay.rehearsal_seed777_n200.predicted_success', np.mean(reh.pred_pao2 >= 70), nd=4)
    put('cal.replay.full_seed20261010_n5000.predicted_success', np.mean(full.pred_pao2 >= 70), nd=4)
    put('cal.replay.full_default_retire.predicted_success', np.mean(full_def.pred_pao2 >= 70), nd=4)
    put('cal.replay.rehearsal_default_retire.predicted_success', np.mean(reh_def.pred_pao2 >= 70), nd=4)
    put('cal.replay.default_retire', dict(G.DEFAULT_ENTRY_RETIRE))
    put('cal.replay.calibrated_retire', CAL)
    put('cal.replay.retire_offset_fast', round(CAL['fast'] - G.DEFAULT_ENTRY_RETIRE['fast'], 3))
    put('cal.replay.retire_offset_medium', round(CAL['medium'] - G.DEFAULT_ENTRY_RETIRE['medium'], 3))
    put('cal.replay.retire_offset_slow', round(CAL['slow'] - G.DEFAULT_ENTRY_RETIRE['slow'], 3))
    put('cal.replay.full.entry_sev_median', full.sev.median(), nd=4)
    put('cal.replay.full_default.entry_sev_median', full_def.sev.median(), nd=4)
    reh_obs = pd.read_csv(REHEARSAL)
    put('cal.observed.rehearsal_success', reh_obs.weaning_success.mean(), nd=4)
    put('cal.observed.rehearsal_n', len(reh_obs))
    put('cal.observed.v2_success', v2.weaning_success.mean(), nd=4)
    # how well does the OLS rule predict the realised labels per patient (out of sample)?
    mv = v2.sort_values('patient_id').reset_index(drop=True).merge(full, on='patient_id', suffixes=('', '_rp'))
    put('cal.replay.full.rule_accuracy_vs_observed_label', np.mean((mv.pred_pao2 >= 70).astype(int) == mv.weaning_success), nd=4)
    mr = reh_obs.merge(reh, on='patient_id', suffixes=('', '_rp'))
    put('cal.replay.rehearsal.rule_accuracy_vs_observed_label', np.mean((mr.pred_pao2 >= 70).astype(int) == mr.weaning_success), nd=4)

    # exact profile match on 200 random patients
    rng = np.random.default_rng(12345)
    idx = rng.choice(5000, 200, replace=False)
    smp = mv.iloc[idx]
    cols = ['age', 'weight', 'height', 'has_copd']
    match = {c: int((smp[c].astype(float).values == smp[f'{c}_rp'].astype(float).values).sum()) for c in cols}
    for c in cols:
        put(f'cal.replay.profile_match_200.{c}', f"{match[c]}/200")
    put('cal.replay.profile_match_200.all_four', int(np.all([smp[c].astype(float).values == smp[f'{c}_rp'].astype(float).values for c in cols], axis=0).sum()))
    # stronger checks on all 5000 (sex, fibrosis, entry severity)
    for c in cols + ['sex', 'has_pulmonary_fibrosis']:
        put(f'cal.replay.profile_match_5000.{c}', int((mv[c].astype(float).values == mv[f'{c}_rp'].astype(float).values).sum()))
    put('cal.replay.entry_sev_match_5000(abs<1e-9)', int((np.abs(mv.entry_ards_severity - mv.sev) < 1e-9).sum()))
    put('cal.replay.entry_sev_match_rehearsal_200(abs<1e-9)', int((np.abs(mr.entry_ards_severity - mr.sev) < 1e-9).sum()))
    return G


# ============================================================================ 5. generator constants
def section5(G):
    put('gen.ELSO_DEFAULTS', {k: (list(v) if isinstance(v, tuple) else v) for k, v in G.ELSO_DEFAULTS.items()})
    src = open(GEN).read().splitlines()
    start = next(i for i, l in enumerate(src) if l.startswith('ELSO_DEFAULTS = {'))
    comments, block, header, orphans = {}, [], [], []
    # header comment block above the dict (sources)
    j = start - 1
    while j >= 0 and src[j].startswith('#'):
        header.insert(0, src[j])
        j -= 1
    for l in src[start + 1:]:
        if l.startswith('}'):
            break
        s = l.strip()
        if not s:
            if block:   # comment group not attached to a key (e.g. the sweep->CO2-clearance note)
                orphans.append('\n'.join(block))
            block = []
            continue
        if s.startswith('#'):
            block.append(s)
        else:
            m = re.match(r"'(\w+)'\s*:", s)
            if m:
                comments[m.group(1)] = '\n'.join(block)
                block = []
    OUT['gen.ELSO_DEFAULTS_source_comments'] = comments
    OUT['gen.ELSO_DEFAULTS_trailing_comment'] = '\n'.join(block)
    OUT['gen.ELSO_DEFAULTS_unattached_comments'] = orphans
    OUT['gen.ELSO_header_comment'] = '\n'.join(header)
    P = G.PulseSimulator
    put('gen.MEMBRANE_PCO2_MMHG', P.MEMBRANE_PCO2_MMHG)
    put('gen.MEMBRANE_PO2_SLOPE', P.MEMBRANE_PO2_SLOPE)
    put('gen.MEMBRANE_PO2_OFFSET', P.MEMBRANE_PO2_OFFSET)
    put('gen.COPD_BRONCHITIS_SEVERITY', P.COPD_BRONCHITIS_SEVERITY)
    put('gen.COPD_EMPHYSEMA_SEVERITY', P.COPD_EMPHYSEMA_SEVERITY)
    put('gen.FIBROSIS_SEVERITY', P.FIBROSIS_SEVERITY)
    put('gen.PULSE_AGE_RANGE', list(G.PULSE_AGE_RANGE))
    put('gen.PULSE_BMI_RANGE', list(G.PULSE_BMI_RANGE))
    put('gen.DEFAULT_ENTRY_RETIRE', dict(G.DEFAULT_ENTRY_RETIRE))

    def grab(pat, before=12, after=0):
        i = next(k for k, l in enumerate(src) if re.search(pat, l))
        lo = i
        while lo - 1 >= 0 and src[lo - 1].strip().startswith('#') and i - lo < before:
            lo -= 1
        return '\n'.join(src[lo:i + 1 + after])
    OUT['gen.source_comment.membrane'] = grab(r'MEMBRANE_PCO2_MMHG = ', before=8, after=2)
    OUT['gen.source_comment.comorbidity'] = grab(r'COPD_BRONCHITIS_SEVERITY = ', before=10, after=2)
    OUT['gen.source_comment.pulse_limits'] = grab(r'^PULSE_AGE_RANGE', before=6, after=1)
    OUT['gen.source_comment.entry_retire'] = grab(r'^DEFAULT_ENTRY_RETIRE', before=8)


# ============================================================================ 6. dataset verification
STEPS = ['bf_4_0L', 'fdo2_80pct', 'fdo2_60pct', 'fdo2_40pct', 'fdo2_21pct', 'sg_75pct', 'sg_50pct',
         'sg_25pct', 'sg_0pct', 'trial_15min', 'trial_30min', 'trial_60min', 'trial_120min', 'final']


def section6(d):
    d = d.sort_values('patient_id').reset_index(drop=True)
    put('ds.n_rows', len(d))
    put('ds.n_cols', d.shape[1])
    put('ds.unique_ids', d.patient_id.nunique())
    put('ds.duplicate_ids', int(d.patient_id.duplicated().sum()))
    exp = {f'VV_{i:04d}' for i in range(1, 5001)}
    put('ds.ids_equal_VV_0001_to_VV_5000', set(d.patient_id) == exp)
    put('ds.success_rate', d.weaning_success.mean(), nd=4)
    put('ds.n_success', int(d.weaning_success.sum()))
    num = d.patient_id.str[3:].astype(int)
    blk = ((num - 1) // 1000)
    for b, g in d.groupby(blk):
        put(f'ds.success_block_{b * 1000 + 1}_{b * 1000 + 1000}', g.weaning_success.mean(), nd=4)
    fr = d.failure_reason.dropna()
    cat = fr.str.replace(r'[-+]?\d+(\.\d+)?', '#', regex=True)
    for c, n in cat.value_counts().items():
        put(f'ds.failure_reason[{c}]', int(n))
    put('ds.n_failure_reason_nonnull', len(fr))
    for c, n in d.protocol_phase_reached.value_counts().items():
        put(f'ds.protocol_phase_reached.{c}', int(n))
    vcols = [f'{s}_{v}' for s in STEPS for v in VIT]
    put('ds.n_per_step_vital_cols', len(vcols))
    put('ds.missing_in_per_step_vitals', int(d[vcols].isna().sum().sum()))
    numcols = d.select_dtypes(include=[np.number])
    put('ds.nonfinite_numeric_cells(inf)', int(np.isinf(numcols.values).sum()))
    put('ds.nan_numeric_cells_total', int(np.isnan(numcols.values.astype(float)).sum()))
    pao2 = d[[f'{s}_pao2' for s in STEPS]].values
    put('ds.pao2_min_all_steps', pao2.min(), nd=2)
    put('ds.pao2_max_all_steps', pao2.max(), nd=2)
    p13 = d[[f'{s}_pao2' for s in STEPS[:-1]]].values
    put('ds.pao2_min_13_protocol_steps_excl_final', p13.min(), nd=2)
    put('ds.pao2_max_13_protocol_steps_excl_final', p13.max(), nd=2)
    put('ds.pao2_min_incl_baseline', min(pao2.min(), d.baseline_pao2.min()), nd=2)
    put('ds.baseline_pao2_min', d.baseline_pao2.min(), nd=2)
    put('ds.final_pao2_min', d.final_pao2.min(), nd=2)
    put('ds.n_all_nan_columns(unused_v1_step_cols)', int(d.isna().all().sum()))
    put('ds.fs_paco2_min', d.bf_4_0L_paco2.min(), nd=2)
    put('ds.fs_paco2_max', d.bf_4_0L_paco2.max(), nd=2)
    ph = d[[f'{s}_ph' for s in STEPS]].values
    put('ds.ph_min_all_steps', ph.min(), nd=3)
    put('ds.ph_min_incl_baseline', min(ph.min(), d.baseline_ph.min()), nd=3)
    put('ds.ph_max_incl_baseline', max(ph.max(), d.baseline_ph.max()), nd=3)
    put('ds.ph_max_all_steps', ph.max(), nd=3)
    rr = d[[f'{s}_rr' for s in STEPS]].values
    put('ds.rr_min_all_steps', rr.min(), nd=2)
    put('ds.rr_max_all_steps', rr.max(), nd=2)
    dpc = d.sg_75pct_paco2 - d.fdo2_21pct_paco2
    put('ds.frac_paco2_rises_first_sweep_step', (dpc > 0).mean(), nd=4)
    put('ds.median_paco2_change_first_sweep_step', dpc.median(), nd=3)
    put('ds.n_distinct_trial120_pao2', d.trial_120min_pao2.nunique())
    put('ds.trial120_pao2_min', d.trial_120min_pao2.min(), nd=2)
    put('ds.trial120_pao2_max', d.trial_120min_pao2.max(), nd=2)
    es = d.entry_ards_severity
    put('ds.entry_sev_min', es.min(), nd=4)
    put('ds.entry_sev_max', es.max(), nd=4)
    put('ds.entry_sev_median', es.median(), nd=4)
    put('ds.age_min', int(d.age.min()))
    put('ds.age_max', int(d.age.max()))
    bmi = d.weight / (d.height / 100) ** 2
    put('ds.bmi_min', bmi.min(), nd=2)
    put('ds.bmi_max', bmi.max(), nd=2)
    put('ds.male_fraction', d.sex.mean(), nd=4)
    put('ds.copd_condition_fraction', d.pulse_copd_condition.mean(), nd=4)
    put('ds.fibrosis_condition_fraction', d.pulse_fibrosis_condition.mean(), nd=4)
    put('ds.has_copd_eq_condition', bool((d.has_copd == d.pulse_copd_condition).all()))
    put('ds.has_fibrosis_eq_condition', bool((d.has_pulmonary_fibrosis == d.pulse_fibrosis_condition).all()))
    for c in ['injury_mode', 'ecmo_actuation', 'protocol', 'blood_flow_L_min', 'sweep_full_L_min',
              'patient_fio2', 'step_minutes', 'pulse_patient_model', 'generation_seed', 'pulse_available']:
        u = d[c].unique()
        put(f'ds.const.{c}', u[0] if len(u) == 1 else f'NOT CONSTANT: {list(u)}')
    put('ds.patient_seed_rule_holds', bool((d.patient_seed == 20261010 + num - 1).all()))

    m = json.load(open(MANIFEST))
    for k in ['generator_sha256', 'driver_sha256', 'pulse', 'started', 'finished', 'wall_s', 'workers',
              'errors', 'patients_written', 'output_sha256', 'patients_per_hour', 'mean_wall_s_per_patient',
              'cpu_count', 'seed_rule']:
        put(f'manifest.{k}', m[k], src='data/vv_ecmo_pulse_v2_5000.manifest.json (read by c2_evidence.py)')
    put('manifest.args.seed', m['args']['seed'], src='data/vv_ecmo_pulse_v2_5000.manifest.json (read by c2_evidence.py)')
    put('manifest.args.entry_retire', m['args']['entry_retire'], src='data/vv_ecmo_pulse_v2_5000.manifest.json (read by c2_evidence.py)')
    h = sha256(V2)
    put('prov.csv_sha256_computed', h)
    put('prov.csv_sha256_matches_manifest', h == m['output_sha256'])
    hg, hd = sha256(GEN), sha256(DRIVER)
    put('prov.local_generator_sha256', hg)
    put('prov.local_generator_matches_manifest', hg == m['generator_sha256'])
    put('prov.local_driver_sha256', hd)
    put('prov.local_driver_matches_manifest', hd == m['driver_sha256'])


if __name__ == '__main__':
    v2 = pd.read_csv(V2)
    section1()
    section2(v2)
    section3(v2)
    G = section4(v2)
    section5(G)
    section6(v2)
    OUT['numbers'] = [dict(key=k, value=v, source=s) for k, v, s in NUM]
    json.dump(OUT, open(os.path.join(HERE, 'c2_evidence.json'), 'w'), indent=1, default=str)
    with open(os.path.join(HERE, 'c2_numbers.tsv'), 'w') as f:
        for k, v, s in NUM:
            f.write(f'{k}\t{v}\t{s}\n')
    for k, v, s in NUM:
        if not s.startswith('experiments/v2/e') and not k.startswith('gen.ELSO_DEFAULTS'):
            print(f'{k} = {v}')
    print('\nAGREEMENT')
    for k, v in OUT['agreement'].items():
        print(k, v)
