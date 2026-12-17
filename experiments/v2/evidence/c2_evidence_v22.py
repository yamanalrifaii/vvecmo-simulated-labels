#!/usr/bin/env python3
"""
C2 (evaluation) evidence + generator facts on the v2.2 dataset of record, consolidated for the methods paper.

Copied from c2_evidence.py (v2) and pointed at v2.2:
  v2.2 = ELSO protocol, frozen injury, v2 oxygenator, gas-off refresh 60 s (v2.1 fix), supplemental O2 FiO2 0.30.
  Dataset: data/vv_ecmo_pulse_v22_5000.csv (+ .manifest.json).
  E1-E8: experiments/v2_experiments.py --data data/vv_ecmo_pulse_v22_5000.csv --out experiments/v22

Reads only. No Pulse, no simulation, no profile replay: the generator is parsed as source text and never imported, so
the Pulse library is not loaded (in the v2 run the import found no PyPulse; this venv now has it on its path).
Writes only to experiments/v2/evidence/:
  c2_evidence_v22.json      every number below, keyed; agreement blocks; v2 counterparts; headline table
  c2_numbers_v22.tsv        flat key<TAB>value<TAB>source list (same content as json['numbers'])
  c2_v22_vs_v2.tsv          key<TAB>v2.2<TAB>v2<TAB>v2 source<TAB>note for every v2.2 key (v2 blank when none)

Sections (numbering as in c2_evidence.py)
  1. every value in experiments/v22/e1..e8 (read verbatim from the CSV/JSON outputs)
  2. independent recomputation of E3 (rho 0.04, seed 3010; 20 seeds), the E6 headline (all fields, bootstrap CI,
     coefficients, ECE) and E2 full-support rho 0; agreement block against the experiments/v22 files
  3. single-variable AUCs (the 7 observed vitals at full support, after the FdO2 wean and at the first sweep step;
     entry severity, COPD, fibrosis, age) and PaO2 after the FdO2 wean vs the off-sweep 120-min PaO2 (linearity;
     the same for full-support and first-sweep-step PaO2 as a supplement). The same code is run on the v2 CSV: it
     must reproduce the v2 values in c2_evidence.json, and it gives v2 counterparts for the keys v2 did not have.
  4. calibration: read from calibration_pilot_v22_grid_fine_stratified_fibxsev.json (the v2 OLS is NOT refitted);
     comparison values from calibration_pilot_v22_grid_fine_stratified.json (no fibrosis x severity term); realised
     calibration from check_full_vv_ecmo_pulse_v22_5000.json and check_full_rehearsal_v22.json; observed rates
  5. generator constants (ELSO_DEFAULTS with source comments, membrane, comorbidity, limits) parsed from the frozen
     v2.2 generator; the parser is checked against the v2 values in c2_evidence.json and against the manifest
  6. dataset verification: CSV facts (same code as v2, plus added items that are also computed on the v2 CSV for v2
     counterparts), check_full_vv_ecmo_pulse_v22_5000.json, manifest, hashes; agreement block CSV vs check_full
  7. v2 counterparts (experiments/v2/evidence/c2_evidence.json; mapped keys where the v2 method differs) and the
     headline table
Run: backend/.venv/bin/python experiments/v2/evidence/c2_evidence_v22.py \
         | tee experiments/v2/evidence/c2_evidence_v22.stdout
"""
import ast
import hashlib
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
EDIR = os.path.join(ROOT, 'experiments', 'v22')
DATA = os.path.join(ROOT, 'data')
V22 = os.path.join(DATA, 'vv_ecmo_pulse_v22_5000.csv')
MANIFEST = os.path.join(DATA, 'vv_ecmo_pulse_v22_5000.manifest.json')
REHEARSAL = os.path.join(DATA, 'rehearsal_v22.csv')
REHEARSAL_MANIFEST = os.path.join(DATA, 'rehearsal_v22.manifest.json')
V2CSV = os.path.join(DATA, 'vv_ecmo_pulse_v2_5000.csv')
GEN = os.path.join(ROOT, 'simulations', 'generate_labeled_dataset.v22_cad1829b.py')        # frozen v2.2 generator
GEN_WORKING = os.path.join(ROOT, 'simulations', 'generate_labeled_dataset.py')
GEN_V2 = os.path.join(ROOT, 'simulations', 'generate_labeled_dataset.v2_d8492790.py')      # parser check only
DRIVER = os.path.join(ROOT, 'vastai', 'generate_parallel_v2.v22_65fa008c.py')             # frozen v2.2 driver
DRIVER_WORKING = os.path.join(ROOT, 'vastai', 'generate_parallel_v2.py')
CAL = os.path.join(HERE, 'calibration_pilot_v22_grid_fine_stratified_fibxsev.json')
CAL_NOFIB = os.path.join(HERE, 'calibration_pilot_v22_grid_fine_stratified.json')
CHECK_FULL = os.path.join(HERE, 'check_full_vv_ecmo_pulse_v22_5000.json')
CHECK_REH = os.path.join(HERE, 'check_full_rehearsal_v22.json')
FIGNUM_V22 = os.path.join(HERE, 'figures', 'fig_model_panels_v22_numbers.json')
FIGNUM_V2 = os.path.join(HERE, 'figures', 'fig_model_panels_numbers.json')
V2EVID = os.path.join(HERE, 'c2_evidence.json')

SRC = 'experiments/v2/evidence/c2_evidence_v22.py -> c2_evidence_v22.json'
CAL_SRC = 'experiments/v2/evidence/calibration_pilot_v22_grid_fine_stratified_fibxsev.json (read by c2_evidence_v22.py)'
NOFIB_SRC = 'experiments/v2/evidence/calibration_pilot_v22_grid_fine_stratified.json (read by c2_evidence_v22.py)'
CF_SRC = 'experiments/v2/evidence/check_full_vv_ecmo_pulse_v22_5000.json (read by c2_evidence_v22.py)'
CR_SRC = 'experiments/v2/evidence/check_full_rehearsal_v22.json (read by c2_evidence_v22.py)'
MAN_SRC = 'data/vv_ecmo_pulse_v22_5000.manifest.json (read by c2_evidence_v22.py)'
REHMAN_SRC = 'data/rehearsal_v22.manifest.json (read by c2_evidence_v22.py)'
V2_SRC = 'experiments/v2/evidence/c2_evidence.json'

NUM = []          # (key, value-string, source)
OUT = {}


def native(v):
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    if isinstance(v, tuple):
        return [native(x) for x in v]
    if isinstance(v, list):
        return [native(x) for x in v]
    if isinstance(v, dict):
        return {k: native(x) for k, x in v.items()}
    return v


def put(key, val, src=SRC, nd=None):
    assert key not in OUT.get('values', {}), f'duplicate key {key}'
    if isinstance(val, (np.floating, float)) and nd is not None:
        val = round(float(val), nd)
    val = native(val)
    NUM.append((key, str(val), src))
    OUT.setdefault('values', {})[key] = val
    return val


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _rnd(v, nd):
    if nd is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_rnd(x, nd) for x in v]
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_)):
        return round(float(v), nd)
    return v


def _same(a, b):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    num = (int, float, np.integer, np.floating)
    if isinstance(a, num) and isinstance(b, num) and not isinstance(a, (bool, np.bool_)) and not isinstance(b, (bool, np.bool_)):
        return bool(np.isclose(float(a), float(b), rtol=0.0, atol=1e-12))
    return a == b


def agreement(block, items):
    """items: (key, value in the file being checked, recomputed value, decimals (None = exact), expected_to_match, note).
    Both sides are rounded to `decimals` before comparing."""
    out = {}
    for key, a, b, nd, expect, note in items:
        a2, b2 = native(_rnd(a, nd)), native(_rnd(b, nd))
        e = dict(file=a2, recomputed=b2, match=bool(_same(a2, b2)), expected_to_match=bool(expect))
        if note:
            e['note'] = note
        out[key] = e
    OUT[block] = out
    return out


# ============================================================================ 1. read e1..e8
def slug(s):
    s = str(s).lower()
    s = re.sub(r'[^a-z0-9.]+', '_', s).strip('_')
    return s


def section1():
    f = lambda n: os.path.join(EDIR, n)
    src = lambda n: f'experiments/v22/{n} (read by c2_evidence_v22.py)'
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
SEEDS = list(range(3000, 3020))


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


def cvpred(X, y, cols):
    return cross_val_predict(pipe(), X[cols], y, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                             method='predict_proba')[:, 1]


def cvauc(X, y, cols):
    return roc_auc_score(y, cvpred(X, y, cols))


def design_rank(d):
    """Rank of the standardised 29-feature deployed design (the deltas are SW - PRE, so exact dependencies exist)."""
    d = d.sort_values('patient_id').reset_index(drop=True)
    X = features(d)
    DEP = DEMO + [f'{s}_{v}' for s in ('pre', 'sw', 'd') for v in VIT]
    r = int(np.linalg.matrix_rank(StandardScaler().fit_transform(X[DEP].values)))
    return {'check.deployed_design_rank_standardised': (r, None), 'check.deployed_n_exact_linear_dependencies': (len(DEP) - r, None)}


def section2(d):
    d = d.sort_values('patient_id').reset_index(drop=True)
    X = features(d)
    y = d.weaning_success.astype(int).values
    FS = [f'fs_{v}' for v in VIT]
    DEP = DEMO + [f'{s}_{v}' for s in ('pre', 'sw', 'd') for v in VIT]
    put('check.deployed_n_features', len(DEP))
    for k, (val, nd) in design_rank(d).items():
        put(k, val, nd=nd)
    put('check.cohort_n', len(y))
    put('check.cohort_positive_rate', y.mean(), nd=4)
    RAW = {}
    # E2 full-support rho 0
    RAW['e2fs'] = cvauc(X, y, FS)
    put('check.e2.full_support.rho0.cv_auc', RAW['e2fs'], nd=4)
    put('check.e2.full_support.rho0.cv_auc_6dp', RAW['e2fs'], nd=6)
    # deployed set at rho 0 (E3 rho 0 row and E2 deployed rho 0)
    RAW['dep0'] = cvauc(X, y, DEP)
    put('check.e3.rho0.cv_auc', RAW['dep0'], nd=4)
    put('check.e3.rho0.cv_auc_6dp', RAW['dep0'], nd=6)
    # E3 rho .04 seed 3010
    y4, m4 = flip(y, 0.04, 3010)
    put('check.e3.rho0.04.seed3010.induced_rate', m4.mean(), nd=4)
    p3010 = cvpred(X, y4, DEP)
    RAW['e3s3010'] = roc_auc_score(y4, p3010)
    RAW['e3s3010_clean'] = roc_auc_score(y, p3010)
    put('check.e3.rho0.04.seed3010.cv_auc', RAW['e3s3010'], nd=4)
    put('check.e3.rho0.04.seed3010.cv_auc_6dp', RAW['e3s3010'], nd=6)
    put('check.e3.rho0.04.seed3010.auc_vs_clean_labels', RAW['e3s3010_clean'], nd=4)
    allseeds, rates = [], []
    for s in SEEDS:
        ys, ms = flip(y, 0.04, s)
        allseeds.append(cvauc(X, ys, DEP))
        rates.append(ms.mean())
    put('check.e3.rho0.04.seed3010.rank_among_20_seeds(1=highest)', int(1 + sum(a_ > RAW['e3s3010'] + 1e-12 for a_ in allseeds)))
    put('check.e3.rho0.04.20seed.cv_auc_mean', np.mean(allseeds), nd=4)
    put('check.e3.rho0.04.20seed.cv_auc_sd', np.std(allseeds, ddof=1), nd=4)
    put('check.e3.rho0.04.20seed.cv_auc_min', np.min(allseeds), nd=4)
    put('check.e3.rho0.04.20seed.cv_auc_max', np.max(allseeds), nd=4)
    put('check.e3.rho0.04.20seed.best_seed', SEEDS[int(np.argmax(allseeds))])
    put('check.e3.rho0.04.20seed.worst_seed', SEEDS[int(np.argmin(allseeds))])
    put('check.e3.rho0.04.seed3010.minus_20seed_mean', RAW['e3s3010'] - np.mean(allseeds), nd=4)
    put('check.e3.rho0.04.20seed.induced_rate_mean', np.mean(rates), nd=4)
    put('check.e3.rho0.04.20seed.induced_rate_min', np.min(rates), nd=4)
    put('check.e3.rho0.04.20seed.induced_rate_max', np.max(rates), nd=4)
    OUT['check.e3.rho0.04.per_seed_cv_auc'] = {str(s): round(float(a_), 6) for s, a_ in zip(SEEDS, allseeds)}
    # E6 headline (held-out split, reserve seed 3010)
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
    # E6 fields that c2_evidence.py (v2) did not recompute: bootstrap CI, Youden threshold, error structure
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        b = rng.integers(0, len(te), len(te))
        if yt[b].min() != yt[b].max():
            boots.append(roc_auc_score(yt[b], p[b]))
    RAW['ci'] = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))
    put('check.e6.auc_ci95_lo', RAW['ci'][0], nd=4)
    put('check.e6.auc_ci95_hi', RAW['ci'][1], nd=4)
    put('check.e6.n_bootstrap_used', len(boots))
    fpr, tpr, thr = roc_curve(yt, p)
    RAW['youden'] = float(thr[np.argmax(tpr - fpr)])
    put('check.e6.youden_threshold', RAW['youden'], nd=4)
    pred = (p >= .5).astype(int)
    err = pred != yt
    fl = m4[te]
    RAW['fgshare'] = fp / (fp + tn)
    RAW['share_err_pert'] = (err & fl).sum() / max(err.sum(), 1)
    RAW['err_pert'] = err[fl].mean()
    RAW['err_clean'] = err[~fl].mean()
    RAW['fg_pert'] = int(((pred == 1) & (yt == 0) & fl).sum())
    put('check.e6.false_go_share_of_true_failures', RAW['fgshare'], nd=4)
    put('check.e6.n_errors', int(err.sum()))
    put('check.e6.share_of_errors_from_perturbed', RAW['share_err_pert'], nd=4)
    put('check.e6.error_rate_perturbed', RAW['err_pert'], nd=4)
    put('check.e6.error_rate_clean', RAW['err_clean'], nd=4)
    put('check.e6.false_go_from_perturbed', RAW['fg_pert'])
    # expected calibration error, 10 quantile bins (definition of figures/fig_model_panels*.py)
    q = pd.qcut(p, 10, duplicates='drop')
    cal = pd.DataFrame({'p': p, 'y': yt}).groupby(q, observed=True).agg(mean_pred=('p', 'mean'), obs_freq=('y', 'mean'),
                                                                         n=('y', 'size'))
    RAW['ece'] = float((cal.n * (cal.mean_pred - cal.obs_freq).abs()).sum() / cal.n.sum())
    put('check.e6.ece_quantile10', RAW['ece'], nd=4)
    # coefficients (standardised), sorted by |coef| as in v2_experiments.e6()
    coef = pd.Series(m[-1].coef_[0], index=DEP).sort_values(key=np.abs, ascending=False)
    cfile = pd.read_csv(os.path.join(EDIR, 'e6_coefficients.csv'), index_col=0).std_coef
    cdiff = float(np.max(np.abs(coef.round(4).reindex(cfile.index).values - cfile.values)))
    put('check.e6.coef_max_abs_diff_vs_file_4dp', cdiff, nd=6)

    # agreement with the experiments/v22 files
    e2 = pd.read_csv(os.path.join(EDIR, 'e2_signal_location.csv'))
    e3 = pd.read_csv(os.path.join(EDIR, 'e3_reserve_band.csv'))
    e6 = json.load(open(os.path.join(EDIR, 'e6_headline.json')))
    fig = json.load(open(FIGNUM_V22))
    v = OUT['values']
    r04 = np.isclose(e3.rho, .04)
    items = [
        # the 15 comparisons of c2_evidence.py (same keys, same rounding)
        ('e2_full_support_rho0', float(e2.loc[e2.feature_set.str.startswith('Full-support'), 'auc_rho0'].iloc[0]), RAW['e2fs'], 3, True, ''),
        ('e3_rho0.04_cv_auc_mean_20seed', float(e3.loc[r04, 'cv_auc_mean'].iloc[0]), float(np.mean(allseeds)), 3, True, ''),
        ('e3_rho0.04_cv_auc_sd_20seed', float(e3.loc[r04, 'cv_auc_sd'].iloc[0]), float(np.std(allseeds, ddof=1)), 3, True, ''),
        ('e3_rho0.04_seed3010_vs_20seed_mean(file)', float(e3.loc[r04, 'cv_auc_mean'].iloc[0]), RAW['e3s3010'], 3, False,
         'informational, kept from c2_evidence.py: the single deployed seed 3010 against the 20-seed mean; a mismatch is not a reproduction failure'),
        ('e6_auc', e6['auc'], RAW['auc'], 3, True, ''),
        ('e6_brier', e6['brier'], RAW['brier'], 3, True, ''),
        ('e6_acc', e6['acc_at_0_5'], RAW['acc'], 3, True, ''),
        ('e6_TP', e6['TP'], v['check.e6.TP'], None, True, ''), ('e6_TN', e6['TN'], v['check.e6.TN'], None, True, ''),
        ('e6_FP', e6['FP'], v['check.e6.FP'], None, True, ''), ('e6_FN', e6['FN'], v['check.e6.FN'], None, True, ''),
        ('e6_n_perturbed_in_test', e6['n_perturbed_in_test'], v['check.e6.n_perturbed_in_test'], None, True, ''),
        ('e6_acc_vs_clean_labels', e6['acc_vs_clean_labels'], RAW['accc'], 3, True, ''),
        ('e6_recall_fail', e6['recall_fail'], tn / (tn + fp), 3, True, ''),
        ('e6_recall_wean', e6['recall_wean'], tp / (tp + fn), 3, True, ''),
        # added in c2_evidence_v22.py
        ('e2_deployed_rho0', float(e2.loc[e2.feature_set.str.startswith('Deployed'), 'auc_rho0'].iloc[0]), RAW['dep0'], 3, True, ''),
        ('e3_rho0_cv_auc', float(e3.loc[np.isclose(e3.rho, 0), 'cv_auc_mean'].iloc[0]), RAW['dep0'], 3, True, ''),
        ('e3_rho0.04_induced_rate_20seed', float(e3.loc[r04, 'induced_rate'].iloc[0]), float(np.mean(rates)), 4, True, ''),
        ('e3_rho0.04_auc_vs_clean_labels_seed3010', float(e3.loc[r04, 'auc_vs_clean_labels'].iloc[0]), RAW['e3s3010_clean'], 3, True, ''),
        ('e6_n_train', e6['n_train'], len(tr), None, True, ''), ('e6_n_test', e6['n_test'], len(te), None, True, ''),
        ('e6_test_positive_rate', e6['test_positive_rate'], float(yt.mean()), 4, True, ''),
        ('e6_cohort_positive_rate', e6['cohort_positive_rate'], float(y.mean()), 4, True, ''),
        ('e6_auc_ci95_lo', e6['auc_ci95'][0], RAW['ci'][0], 3, True, ''),
        ('e6_auc_ci95_hi', e6['auc_ci95'][1], RAW['ci'][1], 3, True, ''),
        ('e6_youden_threshold', e6['youden_threshold'], RAW['youden'], 3, True, ''),
        ('e6_false_go_share_of_true_failures', e6['false_go_share_of_true_failures'], RAW['fgshare'], 3, True, ''),
        ('e6_share_of_errors_from_perturbed', e6['share_of_errors_from_perturbed'], RAW['share_err_pert'], 3, True, ''),
        ('e6_error_rate_perturbed', e6['error_rate_perturbed'], RAW['err_pert'], 3, True, ''),
        ('e6_error_rate_clean', e6['error_rate_clean'], RAW['err_clean'], 3, True, ''),
        ('e6_false_go_from_perturbed', e6['false_go_from_perturbed'], RAW['fg_pert'], None, True, ''),
        ('e6_coefficients_4dp(max abs diff)', 0.0, cdiff, 6, True, 'recomputed standardised coefficients rounded to 4 dp vs e6_coefficients.csv'),
        ('e6_coefficient_order', list(cfile.index), list(coef.index), None, True, 'features sorted by |coefficient|'),
        ('e6_ece_quantile10 (figures/fig_model_panels_v22_numbers.json)', fig['fig4_ece_quantile10'], RAW['ece'], 4, True,
         'ECE is not in e6_headline.json; the saved value is the figure script\'s'),
    ]
    agreement('agreement', items)


# ============================================================================ 3. single-variable
UNI_STEPS = ('bf_4_0L', 'fdo2_21pct', 'sg_75pct')     # full support, after the FdO2 wean (full sweep), first sweep step
UNI_COLS = [f'{s}_{v}' for s in UNI_STEPS for v in VIT] + ['entry_ards_severity', 'pulse_copd_condition',
                                                           'pulse_fibrosis_condition', 'age']
LINKS = (('pao2_link', 'fdo2_21pct_pao2'),           # the c2_evidence.py analysis
         ('pao2_link_fs', 'bf_4_0L_pao2'),           # supplement: full-support PaO2
         ('pao2_link_sw', 'sg_75pct_pao2'))          # supplement: first-sweep-step PaO2


def section3_values(d):
    """Definitions of c2_evidence.py section 3, extended to every observed vital. Returns {key: (value, decimals)}."""
    r = {}
    y = d.weaning_success.astype(int).values
    for c in UNI_COLS:
        a = roc_auc_score(y, d[c].astype(float))
        r[f'uni_auc.{c}'] = (max(a, 1 - a), 4)
        r[f'uni_auc_raw.{c}'] = (a, 4)
    z = d.trial_120min_pao2.astype(float).values
    for k, col in LINKS:
        x = d[col].astype(float).values
        r[f'{k}.n'] = (int(np.isfinite(x * z).sum()), None)
        rr = np.corrcoef(x, z)[0, 1]
        r[f'{k}.pearson_r'] = (rr, 4)
        b1, b0 = np.polyfit(x, z, 1)
        r[f'{k}.slope'] = (b1, 4)
        r[f'{k}.intercept'] = (b0, 3)
        res = z - (b0 + b1 * x)
        sd2 = np.sqrt((res ** 2).sum() / (len(z) - 2))
        r[f'{k}.resid_sd_mmHg'] = (sd2, 3)
        r[f'{k}.resid_sd_ddof0_mmHg'] = (res.std(), 3)
        pred = b0 + b1 * x
        r[f'{k}.frac_pred_within_1sd_of_70'] = (np.mean(np.abs(pred - 70) <= sd2), 4)
        r[f'{k}.n_pred_within_1sd_of_70'] = (int(np.sum(np.abs(pred - 70) <= sd2)), None)
        r[f'{k}.frac_obs_within_1sd_of_70'] = (np.mean(np.abs(z - 70) <= sd2), 4)
        r[f'{k}.{col}_threshold_for_70'] = ((70 - b0) / b1, 2)
        r[f'{k}.r2'] = (rr ** 2, 4)
    return r


def section3(d22, d2, v2vals):
    for k, (val, nd) in section3_values(d22).items():
        put(k, val, nd=nd)
    v2s3 = {k: native(_rnd(val, nd)) for k, (val, nd) in section3_values(d2).items()}
    OUT['v2_section3_recomputed'] = v2s3
    items = [(k, v2vals[k], v2s3[k], None, True, 'same code on data/vv_ecmo_pulse_v2_5000.csv vs c2_evidence.json')
             for k in v2s3 if k in v2vals]
    agreement('agreement_v2_section3_reproduction', items)
    return v2s3


# ============================================================================ 4. calibration (read, not refitted)
def section4(d22, gen_mod, man, rman, v2vals):
    c = json.load(open(CAL))
    OUT['cal.model_description'] = (
        'COPD-stratified outcome model (calibrate_v21_stratified.py --cov fibxsev) fitted on both v2.2 pilots: per COPD '
        'stratum, mean off-sweep PaO2 at each pilot severity interpolated piecewise-linearly in entry severity (flat '
        'beyond the grid ends), plus a per-stratum OLS of the residual on sex, age, BMI, fibrosis and fibrosis x '
        'severity. Rule = predicted PaO2 >= 70; expected = mean of Phi((pred - 70) / sd) with sd the stratum\'s '
        'cross-validated residual SD. The common retirement offset was chosen so that the expected rate on the '
        '5,000 full-run seeds is closest to 0.79.')
    put('cal.pilots', c['pilot'], src=CAL_SRC)
    put('cal.cov', c['cov'], src=CAL_SRC)
    put('cal.covariates', c['covariates'], src=CAL_SRC)
    put('cal.n_rows', c['n'], src=CAL_SRC)
    put('cal.pilot_observed_success', c['observed_success'], src=CAL_SRC, nd=4)
    put('cal.threshold_mmHg', c['threshold'], src=CAL_SRC)
    sevs = sorted({float(k.split('|')[0]) for k in c['pilot_by_severity_copd']})
    put('cal.pilot_severity_levels', sevs, src=CAL_SRC)
    for key, cell in c['pilot_by_severity_copd'].items():
        s, cp = key.split('|')
        base = f'cal.pilot_surface.sev{float(s):g}.{cp.replace("=", "")}'
        put(f'{base}.n', int(cell['n']), src=CAL_SRC)
        put(f'{base}.pao2_mean', cell['pao2_mean'], src=CAL_SRC, nd=2)
        put(f'{base}.pao2_sd', cell['pao2_sd'], src=CAL_SRC, nd=2)
        put(f'{base}.success', cell['success'], src=CAL_SRC, nd=3)
    for block, name in (('cv_stratified', 'cal.cv'), ('cv_linear_v2', 'cal.cv_linear_v2')):
        b = c[block]
        for grp, vals in b.items():
            if isinstance(vals, dict) and 'rule_accuracy' in vals:
                for f in ('n', 'rule_accuracy', 'mean_residual', 'resid_sd', 'observed_success', 'pred_success_rule'):
                    put(f'{name}.{grp}.{f}', vals[f], src=CAL_SRC, nd=None if f == 'n' else 4)
        put(f'{name}.resid_sd_by_copd.0', b['resid_sd_by_copd']['0'], src=CAL_SRC, nd=4)
        put(f'{name}.resid_sd_by_copd.1', b['resid_sd_by_copd']['1'], src=CAL_SRC, nd=4)
        put(f'{name}.pred_success_expected_all', b['pred_success_expected_all'], src=CAL_SRC, nd=4)
    put('cal.target', c['target'], src=CAL_SRC)
    put('cal.target_reachable', c['target_reachable'], src=CAL_SRC)
    put('cal.target_reachable_in_v2_window', c['target_reachable_in_v2_window'], src=CAL_SRC)
    put('cal.expected_range_full.lo', c['stratified_expected_range_full'][0], src=CAL_SRC, nd=4)
    put('cal.expected_range_full.hi', c['stratified_expected_range_full'][1], src=CAL_SRC, nd=4)
    w = c['stratified_expected_range_full_in_v2_window_-0.40_+0.15']
    put('cal.expected_range_v2_window_-0.40_+0.15.lo', w[0], src=CAL_SRC, nd=4)
    put('cal.expected_range_v2_window_-0.40_+0.15.hi', w[1], src=CAL_SRC, nd=4)
    put('cal.offset', c['closest_offset'], src=CAL_SRC)
    for k in ('fast', 'medium', 'slow'):
        put(f'cal.retire.{k}', c['closest_retire'][k], src=CAL_SRC)
    put('cal.closest_at_scan_edge', c['closest_at_scan_edge'], src=CAL_SRC)
    for blk, nm in (('at_closest', 'cal.at_offset'), ('at_default_offset_0', 'cal.at_default_offset_0'),
                    ('at_v2_offset_-0.235', 'cal.at_v2_offset_-0.235')):
        for model in ('stratified', 'linear_v2'):
            for f, val in c[blk][model].items():
                put(f'{nm}.{model}.{f}', val, src=CAL_SRC, nd=4)
    for f, val in c['at_closest_rehearsal']['stratified'].items():
        put(f'cal.rehearsal_at_offset.stratified.{f}', val, src=CAL_SRC, nd=4)
    lv = c['linear_v2_choice']
    put('cal.linear_v2_choice.offset', lv['offset'], src=CAL_SRC)
    put('cal.linear_v2_choice.linear_rule', lv['linear_rule'], src=CAL_SRC, nd=4)
    put('cal.linear_v2_choice.stratified_expected_there', lv['stratified_expected_there'], src=CAL_SRC, nd=4)
    rf = c['replay_full']
    put('cal.replay_full.n', rf['n'], src=CAL_SRC)
    put('cal.replay_full.copd_share', rf['copd_share'], src=CAL_SRC, nd=4)
    put('cal.replay_full.fibrosis_share', rf['fibrosis_share'], src=CAL_SRC, nd=4)
    for k, val in rf['class_share'].items():
        put(f'cal.replay_full.class_share.{k}', val, src=CAL_SRC, nd=4)
    offs = [s_['offset'] for s_ in c['scan']]
    put('cal.scan.n_offsets', len(offs), src=CAL_SRC)
    put('cal.scan.offset_min', min(offs), src=CAL_SRC)
    put('cal.scan.offset_max', max(offs), src=CAL_SRC)
    put('cal.scan.offset_step', float(np.median(np.diff(sorted(offs)))), src=CAL_SRC, nd=4)
    dflt = gen_mod['DEFAULT_ENTRY_RETIRE']
    for k in ('fast', 'medium', 'slow'):
        put(f'cal.retire_offset_{k}', round(c['closest_retire'][k] - dflt[k], 3))
    # the same calibration without the fibrosis x severity term (comparison only)
    n = json.load(open(CAL_NOFIB))
    put('cal.nofib.offset', n['closest_offset'], src=NOFIB_SRC)
    put('cal.nofib.at_offset.stratified.expected', n['at_closest']['stratified']['expected'], src=NOFIB_SRC, nd=4)
    put('cal.nofib.at_offset.stratified.rule', n['at_closest']['stratified']['rule'], src=NOFIB_SRC, nd=4)
    put('cal.nofib.cv.all.rule_accuracy', n['cv_stratified']['all']['rule_accuracy'], src=NOFIB_SRC, nd=4)
    put('cal.nofib.cv.all.resid_sd', n['cv_stratified']['all']['resid_sd'], src=NOFIB_SRC, nd=4)
    put('cal.nofib.cv.fibrosis_sev0.25-0.30.mean_residual', n['cv_stratified']['fibrosis_sev0.25-0.30']['mean_residual'],
        src=NOFIB_SRC, nd=4)
    put('cal.nofib.linear_v2_choice.offset', n['linear_v2_choice']['offset'], src=NOFIB_SRC)
    # realised calibration (recorded by check_full_v22.py on the full run and on the rehearsal)
    cf = json.load(open(CHECK_FULL))
    cr = json.load(open(CHECK_REH))
    for f, val in cf['calibration'].items():
        put(f'cal.realised.full.{f}', val, src=CF_SRC, nd=4)
    for f, val in cr['calibration'].items():
        put(f'cal.realised.rehearsal.{f}', val, src=CR_SRC, nd=4)
    reh = pd.read_csv(REHEARSAL)
    put('cal.observed.rehearsal_success', reh.weaning_success.mean(), nd=4)
    put('cal.observed.rehearsal_n', len(reh))
    put('cal.observed.v22_success', d22.weaning_success.mean(), nd=4)
    put('cal.observed.v22_minus_expected', d22.weaning_success.mean() - c['at_closest']['stratified']['expected'], nd=4)
    put('cal.observed.rehearsal_minus_expected',
        reh.weaning_success.mean() - c['at_closest_rehearsal']['stratified']['expected'], nd=4)
    es = d22.entry_ards_severity
    res = reh.entry_ards_severity
    retire_str = lambda r_: ','.join(f'{r_[k]:g}' for k in ('fast', 'medium', 'slow'))
    items = [
        ('full: check_full predicted_before_run == calibration at_closest expected', cf['calibration']['predicted_before_run'],
         c['at_closest']['stratified']['expected'], None, True, ''),
        ('full: check_full predicted_rule_before_run == calibration at_closest rule', cf['calibration']['predicted_rule_before_run'],
         c['at_closest']['stratified']['rule'], None, True, ''),
        ('rehearsal: check predicted_before_run == calibration at_closest_rehearsal expected',
         cr['calibration']['predicted_before_run'], c['at_closest_rehearsal']['stratified']['expected'], None, True, ''),
        ('rehearsal: check predicted_rule_before_run == calibration at_closest_rehearsal rule',
         cr['calibration']['predicted_rule_before_run'], c['at_closest_rehearsal']['stratified']['rule'], None, True, ''),
        ('full: check_full observed == v2.2 CSV success', cf['calibration']['observed'], float(d22.weaning_success.mean()), None, True, ''),
        ('rehearsal: check observed == rehearsal_v22.csv success', cr['calibration']['observed'], float(reh.weaning_success.mean()),
         None, True, ''),
        ('manifest entry_retire == calibration closest_retire', retire_str(man['entry_retire']), retire_str(c['closest_retire']),
         None, True, ''),
        ('manifest args.entry_retire == calibration closest_retire', man['args']['entry_retire'], retire_str(c['closest_retire']),
         None, True, ''),
        ('rehearsal manifest entry_retire == calibration closest_retire', retire_str(rman['entry_retire']),
         retire_str(c['closest_retire']), None, True, ''),
        ('offset is common to the three classes', [round(c['closest_retire'][k] - dflt[k], 3) for k in ('fast', 'medium', 'slow')],
         [c['closest_offset']] * 3, 6, True, 'closest_retire minus DEFAULT_ENTRY_RETIRE of the frozen v2.2 generator'),
        ('full: CSV entry severity median == calibration at_closest sev_median (predicted before the run)',
         c['at_closest']['stratified']['sev_median'], float(es.median()), 9, True, ''),
        ('full: CSV entry severity q25 == calibration at_closest sev_q25', c['at_closest']['stratified']['sev_q25'],
         float(es.quantile(.25)), 9, True, ''),
        ('full: CSV entry severity q75 == calibration at_closest sev_q75', c['at_closest']['stratified']['sev_q75'],
         float(es.quantile(.75)), 9, True, ''),
        ('full: CSV share entry severity <= 0.20 == calibration at_closest', c['at_closest']['stratified']['share_sev_le_0.20'],
         float((es <= 0.20 + 1e-9).mean()), 9, True, ''),
        ('rehearsal: CSV entry severity median == calibration at_closest_rehearsal sev_median',
         c['at_closest_rehearsal']['stratified']['sev_median'], float(res.median()), 9, True, ''),
        ('full: CSV COPD share == calibration replay_full copd_share', rf['copd_share'], float(d22.pulse_copd_condition.mean()),
         9, True, ''),
        ('full: CSV fibrosis share == calibration replay_full fibrosis_share', rf['fibrosis_share'],
         float(d22.pulse_fibrosis_condition.mean()), 9, True, ''),
        ('cross-version: v2 default-retire entry severity median (c2_evidence.json) == v2.2 calibration at offset 0',
         v2vals['cal.replay.full_default.entry_sev_median'], c['at_default_offset_0']['stratified']['sev_median'], 4, True,
         'same seeds and same profile code, two independent replays'),
        ('cross-version: v2 calibrated entry severity median (c2_evidence.json) == v2.2 calibration at offset -0.235',
         v2vals['cal.replay.full.entry_sev_median'], c['at_v2_offset_-0.235']['stratified']['sev_median'], 4, True,
         'same seeds and same profile code, two independent replays'),
    ]
    agreement('agreement_calibration', items)


# ============================================================================ 5. generator constants (source parse)
def read_generator_constants(path):
    """Module- and PulseSimulator-level literal assignments, by ast.literal_eval; the module is not imported."""
    tree = ast.parse(open(path).read())
    mod, cls = {}, {}

    def take(store, node):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                store[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError, SyntaxError):
                pass
    for node in tree.body:
        take(mod, node)
        if isinstance(node, ast.ClassDef) and node.name == 'PulseSimulator':
            for b in node.body:
                take(cls, b)
    return mod, cls


def section5(mod, cls, man, v2vals):
    OUT['generator_read_method'] = ('source parse of ' + os.path.relpath(GEN, ROOT) + ' (ast.literal_eval of module- and '
                                    'class-level literal assignments); the module is not imported, so Pulse is not loaded')
    put('gen.ELSO_DEFAULTS', {k: (list(v) if isinstance(v, tuple) else v) for k, v in mod['ELSO_DEFAULTS'].items()})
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
    put('gen.MEMBRANE_PCO2_MMHG', cls['MEMBRANE_PCO2_MMHG'])
    put('gen.MEMBRANE_PO2_SLOPE', cls['MEMBRANE_PO2_SLOPE'])
    put('gen.MEMBRANE_PO2_OFFSET', cls['MEMBRANE_PO2_OFFSET'])
    put('gen.COPD_BRONCHITIS_SEVERITY', cls['COPD_BRONCHITIS_SEVERITY'])
    put('gen.COPD_EMPHYSEMA_SEVERITY', cls['COPD_EMPHYSEMA_SEVERITY'])
    put('gen.FIBROSIS_SEVERITY', cls['FIBROSIS_SEVERITY'])
    put('gen.AMBIENT_CO2_FRACTION', cls['AMBIENT_CO2_FRACTION'])
    put('gen.PULSE_AGE_RANGE', list(mod['PULSE_AGE_RANGE']))
    put('gen.PULSE_BMI_RANGE', list(mod['PULSE_BMI_RANGE']))
    put('gen.DEFAULT_ENTRY_RETIRE', dict(mod['DEFAULT_ENTRY_RETIRE']))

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
    OUT['gen.source_comment.inspired_o2'] = grab(r'AMBIENT_CO2_FRACTION = ', before=8)

    # parser check: the same reader on the frozen v2 generator must give c2_evidence.json's import-based values
    m2, c2 = read_generator_constants(GEN_V2)
    items = [('gen.ELSO_DEFAULTS', v2vals['gen.ELSO_DEFAULTS'],
              {k: (list(v) if isinstance(v, tuple) else v) for k, v in m2['ELSO_DEFAULTS'].items()}, None, True, '')]
    for k in ('MEMBRANE_PCO2_MMHG', 'MEMBRANE_PO2_SLOPE', 'MEMBRANE_PO2_OFFSET', 'COPD_BRONCHITIS_SEVERITY',
              'COPD_EMPHYSEMA_SEVERITY', 'FIBROSIS_SEVERITY'):
        items.append((f'gen.{k}', v2vals[f'gen.{k}'], c2[k], None, True, ''))
    items.append(('gen.PULSE_AGE_RANGE', v2vals['gen.PULSE_AGE_RANGE'], list(m2['PULSE_AGE_RANGE']), None, True, ''))
    items.append(('gen.PULSE_BMI_RANGE', v2vals['gen.PULSE_BMI_RANGE'], list(m2['PULSE_BMI_RANGE']), None, True, ''))
    items.append(('gen.DEFAULT_ENTRY_RETIRE', v2vals['gen.DEFAULT_ENTRY_RETIRE'], dict(m2['DEFAULT_ENTRY_RETIRE']), None, True, ''))
    agreement('agreement_generator_parser_on_v2', [(k, a, b, nd, e, n_ or 'source parse of '
                                                    + os.path.relpath(GEN_V2, ROOT) + ' vs c2_evidence.json (import)')
                                                   for k, a, b, nd, e, n_ in items])
    # generator defaults vs what the run recorded as effective
    eff = man['elso_effective']
    items = [(f'ELSO_DEFAULTS[{k}] == manifest elso_effective[{k}]', native(eff.get(k)),
              native(list(v) if isinstance(v, tuple) else v), None, True, '') for k, v in mod['ELSO_DEFAULTS'].items()]
    items += [('manifest elso_effective has no extra keys', sorted(eff), sorted(mod['ELSO_DEFAULTS']), None, True, ''),
              ('manifest elso_overrides is empty', man['elso_overrides'], {}, None, True, ''),
              ('MEMBRANE_PCO2_MMHG == manifest membrane_pco2_mmHg', man['membrane_pco2_mmHg'], cls['MEMBRANE_PCO2_MMHG'], None, True, ''),
              ('MEMBRANE_PO2_SLOPE == manifest membrane_po2_slope', man['membrane_po2_slope'], cls['MEMBRANE_PO2_SLOPE'], None, True, '')]
    agreement('agreement_generator_vs_manifest', items)


# ============================================================================ 6. dataset verification
STEPS = ['bf_4_0L', 'fdo2_80pct', 'fdo2_60pct', 'fdo2_40pct', 'fdo2_21pct', 'sg_75pct', 'sg_50pct',
         'sg_25pct', 'sg_0pct', 'trial_15min', 'trial_30min', 'trial_60min', 'trial_120min', 'final']


def ds_extra_values(d):
    """Dataset items added for v2.2 (not in c2_evidence.py). Returns {key: (value, decimals)}; runs on v2 and v2.2."""
    r = {}
    es = d.entry_ards_severity
    r['ds.entry_sev_q25'] = (es.quantile(.25), 4)
    r['ds.entry_sev_q75'] = (es.quantile(.75), 4)
    r['ds.entry_sev_share_le_0.20'] = ((es <= 0.20 + 1e-9).mean(), 4)
    r['ds.success_copd'] = (d[d.pulse_copd_condition == 1].weaning_success.mean(), 4)
    r['ds.success_no_copd'] = (d[d.pulse_copd_condition == 0].weaning_success.mean(), 4)
    r['ds.n_failures'] = (int((d.weaning_success == 0).sum()), None)
    r['ds.all_failures_offsweep_pao2'] = (
        bool(d[d.weaning_success == 0].failure_reason.fillna('').str.startswith('Off-sweep PaO2').all()), None)
    rule = (d.trial_120min_pao2 >= 70) & (d.trial_120min_ph >= 7.25) & (d.trial_120min_rr <= 28)
    r['ds.label_equals_elso_rule_120min'] = (bool((rule.astype(int) == d.weaning_success).all()), None)
    r['ds.trial120_ph_min'] = (d.trial_120min_ph.min(), 3)
    r['ds.trial120_rr_max'] = (d.trial_120min_rr.max(), 1)
    dpc = d.sg_75pct_paco2 - d.fdo2_21pct_paco2
    r['ds.n_paco2_rises_first_sweep_step'] = (int((dpc > 0).sum()), None)
    gap = pd.concat([(d[f'trial_{t}min_rx_po2'] - d[f'trial_{t}min_pvo2']).abs() for t in (15, 30, 60, 120)], axis=1).max(axis=1)
    r['ds.gasoff_absgap_max4ckpt.median'] = (gap.median(), 4)
    r['ds.gasoff_absgap_max4ckpt.p99'] = (gap.quantile(.99), 4)
    r['ds.gasoff_absgap_max4ckpt.max'] = (gap.max(), 4)
    r['ds.gasoff_absgap_max4ckpt.n_gt_0.05'] = (int((gap > 0.05).sum()), None)
    g120 = d.trial_120min_rx_po2 - d.trial_120min_pvo2
    r['ds.gasoff_gap_120min_signed.median'] = (g120.median(), 4)
    near = (d.trial_120min_pao2 - 70).abs() <= 2
    s1 = d.trial_120min_pao2 - d.trial_60min_pao2
    r['ds.labels_differ_60_vs_120'] = (int(((d.trial_60min_pao2 >= 70) != (d.trial_120min_pao2 >= 70)).sum()), None)
    r['ds.drift_60_120_within2_of_70.n'] = (int(near.sum()), None)
    r['ds.drift_60_120_within2_of_70.min'] = (s1[near].min(), 3)
    r['ds.drift_60_120_within2_of_70.max'] = (s1[near].max(), 3)
    return r


def section6(d, d2, man, rman, mod):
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
              'patient_fio2', 'step_minutes', 'pulse_patient_model', 'generation_seed', 'pulse_available',
              'gasoff_refresh_s', 'ambient_o2_fraction_readback']:
        u = d[c].unique()
        put(f'ds.const.{c}', u[0] if len(u) == 1 else f'NOT CONSTANT: {list(u)}')
    put('ds.patient_seed_rule_holds', bool((d.patient_seed == 20261010 + num - 1).all()))

    # v2.2 items (not in c2_evidence.py); the same function is run on the v2 CSV for v2 counterparts
    for k, (val, nd) in ds_extra_values(d).items():
        put(k, val, nd=nd)
    v2_extra = {k: native(_rnd(val, nd)) for k, (val, nd) in ds_extra_values(d2).items()}
    OUT['v2_ds_extra_recomputed'] = v2_extra
    nfail = int((d.weaning_success == 0).sum())
    gap = pd.concat([(d[f'trial_{t}min_rx_po2'] - d[f'trial_{t}min_pvo2']).abs() for t in (15, 30, 60, 120)], axis=1).max(axis=1)
    near = (d.trial_120min_pao2 - 70).abs() <= 2
    s1 = d.trial_120min_pao2 - d.trial_60min_pao2
    flips60 = int(((d.trial_60min_pao2 >= 70) != (d.trial_120min_pao2 >= 70)).sum())
    rb = pd.to_numeric(d.ambient_o2_fraction_readback, errors='coerce')
    put('ds.fio2_readback_min', rb.min(), nd=6)
    put('ds.fio2_readback_max', rb.max(), nd=6)
    m2 = d.merge(d2[['patient_id', 'weaning_success']], on='patient_id', suffixes=('', '_v2'))
    put('ds.same_patient_ids_as_v2', bool(len(m2) == len(d) == len(d2)))
    put('ds.v2_success_same_patients', m2.weaning_success_v2.mean(), nd=4)
    put('ds.paired_labels.v2_wean_to_v22_fail', int(((m2.weaning_success_v2 == 1) & (m2.weaning_success == 0)).sum()))
    put('ds.paired_labels.v2_fail_to_v22_wean', int(((m2.weaning_success_v2 == 0) & (m2.weaning_success == 1)).sum()))

    # check_full_v22.py record
    cf = json.load(open(CHECK_FULL))
    OUT['check_full_checks'] = cf['checks']
    for name, ck in cf['checks'].items():
        put(f'check_full.{slug(name)}.pass', ck['pass'], src=CF_SRC)
        put(f'check_full.{slug(name)}.detail', ck['detail'], src=CF_SRC)
    put('check_full.all_pass', cf['all_pass'], src=CF_SRC)
    failed = [k for k, ck in cf['checks'].items() if not ck['pass']]
    put('check_full.n_checks', len(cf['checks']), src=CF_SRC)
    put('check_full.n_failed', len(failed), src=CF_SRC)
    put('check_full.failed_checks', failed, src=CF_SRC)
    for i, s in enumerate(cf['success_by_block_of_1000']):
        put(f'check_full.success_block_{i * 1000 + 1}_{i * 1000 + 1000}', s, src=CF_SRC)
    for k in ('n', 'success', 'success_copd', 'success_no_copd', 'male_share', 'copd_share', 'fibrosis_share', 'wall_h',
              'patients_per_hour', 'workers', 'v2_success_same_patients'):
        put(f'check_full.{k}', cf[k], src=CF_SRC, nd=4)
    for k, val in cf['entry_severity'].items():
        put(f'check_full.entry_severity.{k}', val, src=CF_SRC, nd=4)
    put('check_full.age', cf['age'], src=CF_SRC)
    put('check_full.bmi', cf['bmi'], src=CF_SRC)
    put('check_full.resumed', cf['resumed'], src=CF_SRC)
    cr = json.load(open(CHECK_REH))
    put('check_rehearsal.all_pass', cr['all_pass'], src=CR_SRC)
    put('check_rehearsal.n_checks', len(cr['checks']), src=CR_SRC)
    put('check_rehearsal.n', cr['n'], src=CR_SRC)
    put('check_rehearsal.success', cr['success'], src=CR_SRC, nd=4)

    # manifest
    for k in ['generator_sha256', 'driver_sha256', 'pulse', 'started', 'finished', 'wall_s', 'workers',
              'errors', 'patients_written', 'output_sha256', 'patients_per_hour', 'mean_wall_s_per_patient',
              'cpu_count', 'seed_rule', 'resumed', 'injury_mode', 'ecmo_actuation', 'protocol', 'membrane_pco2_mmHg',
              'membrane_po2_slope', 'trial_checkpoints_min', 'o2_conc_scale', 'errors_file', 'elso_overrides']:
        put(f'manifest.{k}', man[k], src=MAN_SRC)
    put('manifest.args.seed', man['args']['seed'], src=MAN_SRC)
    put('manifest.args.entry_retire', man['args']['entry_retire'], src=MAN_SRC)
    put('manifest.args.n_samples', man['args']['n_samples'], src=MAN_SRC)
    put('manifest.args.resume', man['args']['resume'], src=MAN_SRC)
    for k, val in man['elso_effective'].items():
        put(f'manifest.elso_effective.{k}', val, src=MAN_SRC)
    put('manifest.wall_h', round(man['wall_s'] / 3600, 2))

    # provenance (hashes recomputed here)
    h = sha256(V22)
    put('prov.csv_sha256_computed', h)
    put('prov.csv_sha256_matches_manifest', h == man['output_sha256'])
    for tag, path, key in (('generator', GEN, 'generator_sha256'), ('generator_working_copy', GEN_WORKING, 'generator_sha256'),
                           ('driver', DRIVER, 'driver_sha256'), ('driver_working_copy', DRIVER_WORKING, 'driver_sha256')):
        hh = sha256(path)
        put(f'prov.local_{tag}_file', os.path.relpath(path, ROOT))
        put(f'prov.local_{tag}_sha256', hh)
        put(f'prov.local_{tag}_matches_manifest', hh == man[key])
    hr = sha256(REHEARSAL)
    put('prov.rehearsal_csv_sha256_matches_manifest', hr == rman['output_sha256'])
    put('prov.rehearsal_generator_driver_equal_full_run',
        rman['generator_sha256'] == man['generator_sha256'] and rman['driver_sha256'] == man['driver_sha256'])
    put('prov.rehearsal_manifest.args.seed', rman['args']['seed'], src=REHMAN_SRC)
    put('prov.rehearsal_manifest.errors', rman['errors'], src=REHMAN_SRC)
    put('prov.rehearsal_manifest.patients_written', rman['patients_written'], src=REHMAN_SRC)

    # agreement: CSV facts recomputed here vs the check_full record and the manifest
    sub = d[vcols].apply(pd.to_numeric, errors='coerce')
    blocks = d.assign(b=(num - 1) // 1000).groupby('b').weaning_success.mean().round(3).tolist()
    det = {k: ck['detail'] for k, ck in cf['checks'].items()}
    items = [
        ('n', cf['n'], len(d), None, True, ''),
        ('success', cf['success'], float(d.weaning_success.mean()), None, True, ''),
        ('success_copd', cf['success_copd'], float(d[d.pulse_copd_condition == 1].weaning_success.mean()), None, True, ''),
        ('success_no_copd', cf['success_no_copd'], float(d[d.pulse_copd_condition == 0].weaning_success.mean()), None, True, ''),
        ('success_by_block_of_1000', cf['success_by_block_of_1000'], blocks, 3, True, ''),
        ('entry_severity.min', cf['entry_severity']['min'], float(es.min()), None, True, ''),
        ('entry_severity.q25', cf['entry_severity']['q25'], float(es.quantile(.25)), None, True, ''),
        ('entry_severity.median', cf['entry_severity']['median'], float(es.median()), None, True, ''),
        ('entry_severity.q75', cf['entry_severity']['q75'], float(es.quantile(.75)), None, True, ''),
        ('entry_severity.max', cf['entry_severity']['max'], float(es.max()), None, True, ''),
        ('entry_severity.share_le_0.20', cf['entry_severity']['share_le_0.20'], float((es <= 0.20 + 1e-9).mean()), None, True, ''),
        ('age range', cf['age'], [int(d.age.min()), int(d.age.max())], None, True, ''),
        ('bmi range (1 dp)', cf['bmi'], [round(float(bmi.min()), 1), round(float(bmi.max()), 1)], None, True, ''),
        ('male_share', cf['male_share'], float(d.sex.mean()), None, True, 'check_full: from the replayed profiles; here: CSV sex'),
        ('copd_share', cf['copd_share'], float(d.pulse_copd_condition.mean()), None, True, ''),
        ('fibrosis_share', cf['fibrosis_share'], float(d.pulse_fibrosis_condition.mean()), None, True, ''),
        ('v2_success_same_patients', cf['v2_success_same_patients'], float(m2.weaning_success_v2.mean()), None, True, ''),
        ('calibration.observed', cf['calibration']['observed'], float(d.weaning_success.mean()), None, True, ''),
        ('detail: file sha256 = manifest', det['file sha256 = manifest'], h[:16], None, True, ''),
        ('detail: errors == 0', det['errors == 0'], f"errors={man['errors']}, written={man['patients_written']}", None, True, ''),
        ('detail: delivered FiO2 read-back', det['delivered FiO2 read-back'], f'min {rb.min():.6f} max {rb.max():.6f}', None, True, ''),
        ('detail: missing / non-finite per-step vitals', det[f'no missing / non-finite in the {len(vcols)} per-step vitals'],
         f'{int((~np.isfinite(sub.values)).sum())} bad cells', None, True, ''),
        ('detail: all patients complete the protocol', det['all patients complete the protocol'],
         str(d.protocol_phase_reached.value_counts().to_dict()), None, True, ''),
        ('detail: every failure is off-sweep PaO2 < 70', det['every failure is off-sweep PaO2 < 70'], f'{nfail} failures', None, True, ''),
        ('detail: label == ELSO step-4 rule', det['label == ELSO step-4 rule on the 120-min reading'],
         f'min pH {d.trial_120min_ph.min():.3f}, max RR {d.trial_120min_rr.max():.1f}', None, True, ''),
        ('detail: gas-off outlet = venous PO2', det['gas-off outlet = venous PO2 (<= 0.05 mmHg)'],
         f'max {gap.max():.4f} (v2 defect: 7.2)', None, True, ''),
        ('detail: labels stable between 60 and 120 min', det['labels stable between 60 and 120 min'],
         f'{flips60} differ; 60->120 drift within 2 mmHg of 70: {s1[near].min():.3f}..{s1[near].max():.3f} (n={int(near.sum())})',
         None, True, ''),
        ('wall_h', cf['wall_h'], round(man['wall_s'] / 3600, 1), None, True, ''),
        ('patients_per_hour', cf['patients_per_hour'], man['patients_per_hour'], None, True, ''),
        ('workers', cf['workers'], man['workers'], None, True, ''),
        ('manifest patients_written == CSV rows', man['patients_written'], len(d), None, True, ''),
        ('manifest args.seed == CSV generation_seed', man['args']['seed'], native(d.generation_seed.unique()[0]), None, True, ''),
        ('manifest elso_effective.patient_fio2 == CSV patient_fio2', man['elso_effective']['patient_fio2'],
         native(d.patient_fio2.unique()[0]), None, True, ''),
        ('manifest elso_effective.gasoff_refresh_s == CSV gasoff_refresh_s', man['elso_effective']['gasoff_refresh_s'],
         native(d.gasoff_refresh_s.unique()[0]), None, True, ''),
        ('manifest output_sha256 == CSV sha256', man['output_sha256'], h, None, True, ''),
        ('manifest generator_sha256 == frozen v2.2 generator', man['generator_sha256'], sha256(GEN), None, True, ''),
        ('manifest driver_sha256 == frozen v2.2 driver', man['driver_sha256'], sha256(DRIVER), None, True, ''),
    ]
    agreement('agreement_dataset', items)
    return v2_extra


# ============================================================================ 7. v2 counterparts + headline
# v2.2 keys whose v2 counterpart has a different key (the v2 calibration was a linear OLS on Pilot A v2 with a hard rule)
MAP = {
    'cal.n_rows': ('cal.ols.n_rows', 'v2: OLS rows of Pilot A v2 at severities 0.15-0.35; v2.2: both v2.2 pilots, all severities'),
    'cal.cv.all.rule_accuracy': ('cal.ols.rule_accuracy_vs_label',
                                 'not like for like: v2 in-sample (OLS on its own 125 rows); v2.2 5-fold cross-validated on 300 rows'),
    'cal.cv.all.resid_sd': ('cal.ols.resid_sd_mmHg',
                            'not like for like: v2 in-sample OLS residual SD (df n-7); v2.2 cross-validated residual SD (ddof 1)'),
    'cal.offset': ('cal.replay.retire_offset_fast', 'common offset added to the default retirement fractions (all three classes)'),
    'cal.retire.fast': ('cal.replay.calibrated_retire[fast]', ''),
    'cal.retire.medium': ('cal.replay.calibrated_retire[medium]', ''),
    'cal.retire.slow': ('cal.replay.calibrated_retire[slow]', 'v2.2 slow fraction is negative; the generator clips f at 0'),
    'cal.at_offset.stratified.rule': ('cal.replay.full_seed20261010_n5000.predicted_success',
                                      'hard rule on the 5,000 full-run seeds; v2 outcome model = linear OLS, v2.2 = stratified (fib x sev)'),
    'cal.at_offset.stratified.expected': ('cal.replay.full_seed20261010_n5000.predicted_success',
                                          'v2.2 calibrates on the expected rate P(PaO2 >= 70); v2 had only the hard rule'),
    'cal.rehearsal_at_offset.stratified.rule': ('cal.replay.rehearsal_seed777_n200.predicted_success', 'hard rule, rehearsal seeds'),
    'cal.rehearsal_at_offset.stratified.expected': ('cal.replay.rehearsal_seed777_n200.predicted_success',
                                                    'v2.2 expected rate vs v2 hard rule'),
    'cal.at_default_offset_0.stratified.rule': ('cal.replay.full_default_retire.predicted_success', 'default fractions 0.80/0.55/0.25'),
    'cal.at_default_offset_0.stratified.expected': ('cal.replay.full_default_retire.predicted_success',
                                                    'v2.2 expected rate vs v2 hard rule'),
    'cal.at_offset.stratified.sev_median': ('cal.replay.full.entry_sev_median', 'median entry severity at the chosen offset'),
    'cal.at_default_offset_0.stratified.sev_median': ('cal.replay.full_default.entry_sev_median',
                                                      'same seeds and default fractions: identical by construction'),
    'cal.at_v2_offset_-0.235.stratified.sev_median': ('cal.replay.full.entry_sev_median',
                                                      'same seeds and the v2 offset: identical by construction'),
    'cal.observed.v22_success': ('cal.observed.v2_success', ''),
    'cal.realised.full.observed': ('cal.observed.v2_success', ''),
    'cal.realised.full.predicted_before_run': ('cal.replay.full_seed20261010_n5000.predicted_success',
                                               'v2.2 expected rate vs v2 hard rule'),
    'cal.realised.full.predicted_rule_before_run': ('cal.replay.full_seed20261010_n5000.predicted_success', 'hard rule in both'),
    'cal.realised.full.patient_agreement': ('cal.replay.full.rule_accuracy_vs_observed_label',
                                            'share of patients whose rule label equals the observed label'),
    'cal.realised.rehearsal.observed': ('cal.observed.rehearsal_success', ''),
    'cal.realised.rehearsal.predicted_before_run': ('cal.replay.rehearsal_seed777_n200.predicted_success',
                                                    'v2.2 expected rate vs v2 hard rule'),
    'cal.realised.rehearsal.predicted_rule_before_run': ('cal.replay.rehearsal_seed777_n200.predicted_success', 'hard rule in both'),
    'cal.realised.rehearsal.patient_agreement': ('cal.replay.rehearsal.rule_accuracy_vs_observed_label', ''),
    'cal.retire_offset_fast': ('cal.replay.retire_offset_fast', ''),
    'cal.retire_offset_medium': ('cal.replay.retire_offset_medium', ''),
    'cal.retire_offset_slow': ('cal.replay.retire_offset_slow', ''),
    'check_full.success': ('ds.success_rate', 'v2 value from c2_evidence.json ds.success_rate'),
    'check.e6.ece_quantile10': ('file:experiments/v2/evidence/figures/fig_model_panels_numbers.json#fig4_ece_quantile10',
                                'v2 ECE is not in c2_evidence.json; read from the v2 figure numbers'),
}

HEADLINE = [
    r'^e1\..*\.n$',
    r'^e2\..*\.(auc_rho0|auc_rho004_mean|auc_rho004_sd)$',
    r'^e3\..*\.(cv_auc_mean|cv_auc_sd|auc_vs_clean_labels)$',
    r'^e4\..*\.cv_auc_mean$',
    r'^e5\..*\.(auc|delong_p_vs_lr|seed_mean|seed_sd)$',
    r'^e6\.(?!coef\.|rho$|reserve_seed$)',
    r'^e7\.',
    r'^e8\.',
    r'^check\.e3\.rho0\.04\.(seed3010\.(cv_auc|induced_rate|rank_among_20_seeds\(1=highest\))|20seed\.(cv_auc_(mean|sd|min|max)|best_seed))$',
    r'^check\.e6\.ece_quantile10$',
    r'^check\.deployed_(n_features|design_rank_standardised|n_exact_linear_dependencies)$',
    r'^uni_auc\.',
    r'^pao2_link(_fs|_sw)?\.(pearson_r|resid_sd_mmHg|frac_pred_within_1sd_of_70)$',
    r'^pao2_link\.(slope|intercept|fdo2_21pct_pao2_threshold_for_70|n_pred_within_1sd_of_70)$',
    r'^cal\.(n_rows|offset|retire\.(fast|medium|slow)|cv\.all\.(rule_accuracy|resid_sd)|cv\.resid_sd_by_copd\.[01]'
    r'|cv\.fibrosis_sev0\.25-0\.30\.mean_residual|cv_linear_v2\.all\.rule_accuracy|cv_linear_v2\.copd_sev<=0\.20\.mean_residual'
    r'|at_offset\.stratified\.(rule|expected|expected_copd|expected_no_copd|sev_median|sev_q25|sev_q75|share_sev_le_0\.20)'
    r'|rehearsal_at_offset\.stratified\.(rule|expected)|at_default_offset_0\.stratified\.(rule|expected|sev_median)'
    r'|at_v2_offset_-0\.235\.stratified\.(expected|sev_median)|linear_v2_choice\.offset|expected_range_full\.(lo|hi)'
    r'|nofib\.(offset|at_offset\.stratified\.expected|cv\.fibrosis_sev0\.25-0\.30\.mean_residual)'
    r'|realised\.(full|rehearsal)\.(observed|predicted_before_run|patient_agreement|offsweep_pao2_residual_mean|offsweep_pao2_residual_sd)'
    r'|observed\.(rehearsal_success|v22_success))$',
    r'^ds\.(n_rows|n_success|n_failures|success_rate|success_block_.*|success_copd|success_no_copd|n_failure_reason_nonnull'
    r'|missing_in_per_step_vitals|nonfinite_numeric_cells\(inf\)|pao2_(min|max)_13_protocol_steps_excl_final|pao2_min_all_steps'
    r'|fs_paco2_(min|max)|ph_(min|max)_all_steps|rr_(min|max)_all_steps|frac_paco2_rises_first_sweep_step'
    r'|median_paco2_change_first_sweep_step|n_distinct_trial120_pao2|trial120_pao2_(min|max)|entry_sev_(min|max|median|q25|q75|share_le_0\.20)'
    r'|age_(min|max)|bmi_(min|max)|male_fraction|copd_condition_fraction|fibrosis_condition_fraction|const\.patient_fio2'
    r'|gasoff_absgap_max4ckpt\.(median|p99|max|n_gt_0\.05)|gasoff_gap_120min_signed\.median|labels_differ_60_vs_120'
    r'|trial120_ph_min|trial120_rr_max|n_paco2_rises_first_sweep_step|v2_success_same_patients|paired_labels\..*)$',
    r'^manifest\.(workers|wall_s|wall_h|errors|patients_written|patients_per_hour|mean_wall_s_per_patient|started|finished)$',
    r'^prov\.(csv_sha256_matches_manifest|local_generator_matches_manifest|local_driver_matches_manifest)$',
    r'^check_full\.(all_pass|n_failed)$',
]


def v2_counterpart(k, v2vals, v2s3):
    if k in MAP:
        key, note = MAP[k]
        if key is None:
            return None
        if key.startswith('file:'):
            path, field = key[5:].split('#')
            return dict(v2=json.load(open(os.path.join(ROOT, path)))[field], v2_source=f'{path} ({field})', note=note)
        m = re.match(r'^(.*)\[(\w+)\]$', key)
        if m:
            return dict(v2=v2vals[m.group(1)][m.group(2)], v2_source=f'{V2_SRC} ({key})', note=note)
        if key in v2vals:
            return dict(v2=v2vals[key], v2_source=f'{V2_SRC} ({key})', note=note)
        return None
    if k in v2vals:
        return dict(v2=v2vals[k], v2_source=V2_SRC, note='')
    if k in v2s3:
        return dict(v2=v2s3[k], v2_source='data/vv_ecmo_pulse_v2_5000.csv via c2_evidence_v22.py, same code as the v2.2 '
                                          'value (not in c2_evidence.json)', note='')
    return None


def section7(v2vals, v2s3):
    vals = OUT['values']
    src_of = {k: s for k, _, s in NUM}
    cp = {}
    for k in vals:
        c = v2_counterpart(k, v2vals, v2s3)
        if c is not None:
            cp[k] = dict(v22=vals[k], **c)
    OUT['v2_counterparts'] = cp
    OUT['keys_without_v2_counterpart'] = [k for k in vals if k not in cp]
    # top-10 standardised coefficients of each version (union), with the other version's value
    c22 = {k: v for k, v in vals.items() if k.startswith('e6.coef.')}
    c2_ = {k: v for k, v in v2vals.items() if k.startswith('e6.coef.')}
    top = lambda dct: [k for k, _ in sorted(dct.items(), key=lambda kv: -abs(kv[1]))[:10]]
    coef_keys = top(c22) + [k for k in top(c2_) if k not in top(c22)]
    pats = [re.compile(p) for p in HEADLINE]
    head = []
    for k in vals:
        if any(p.search(k) for p in pats) or k in coef_keys:
            c = cp.get(k)
            head.append(dict(name=k, v22=vals[k], v2=(c['v2'] if c else None),
                             source=f"v2.2: {src_of[k]}; v2: {c['v2_source'] if c else 'none'}"
                                    + (f" [{c['note']}]" if c and c['note'] else '')))
    OUT['headline'] = head
    with open(os.path.join(HERE, 'c2_v22_vs_v2.tsv'), 'w') as f:
        f.write('key\tv2.2\tv2\tv2_source\tnote\n')
        for k in vals:
            c = cp.get(k)
            f.write(f"{k}\t{vals[k]}\t{c['v2'] if c else ''}\t{c['v2_source'] if c else ''}\t{c['note'] if c else 'no v2 counterpart'}\n")


if __name__ == '__main__':
    d22 = pd.read_csv(V22)
    d2 = pd.read_csv(V2CSV)
    man = json.load(open(MANIFEST))
    rman = json.load(open(REHEARSAL_MANIFEST))
    v2vals = json.load(open(V2EVID))['values']
    gen_mod, gen_cls = read_generator_constants(GEN)
    section1()
    section2(d22)
    v2s3 = section3(d22, d2, v2vals)
    section4(d22, gen_mod, man, rman, v2vals)
    section5(gen_mod, gen_cls, man, v2vals)
    v2_extra = section6(d22, d2, man, rman, gen_mod)
    v2_rank = {k: val for k, (val, nd) in design_rank(d2).items()}
    OUT['v2_design_rank_recomputed'] = v2_rank
    section7(v2vals, {**v2s3, **v2_extra, **v2_rank})
    blocks = [k for k in OUT if k.startswith('agreement')]
    OUT['agreement_summary'] = {
        b: dict(n=len(OUT[b]), n_match=sum(e['match'] for e in OUT[b].values()),
                failures=[k for k, e in OUT[b].items() if not e['match'] and e['expected_to_match']],
                informational_mismatches=[k for k, e in OUT[b].items() if not e['match'] and not e['expected_to_match']])
        for b in blocks}
    OUT['environment'] = dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                              sklearn=__import__('sklearn').__version__)
    OUT['numbers'] = [dict(key=k, value=v, source=s) for k, v, s in NUM]
    json.dump(OUT, open(os.path.join(HERE, 'c2_evidence_v22.json'), 'w'), indent=1, default=str)
    with open(os.path.join(HERE, 'c2_numbers_v22.tsv'), 'w') as f:
        for k, v, s in NUM:
            f.write(f'{k}\t{v}\t{s}\n')
    for k, v, s in NUM:
        if not s.startswith('experiments/v22/e') and not k.startswith('gen.ELSO_DEFAULTS') and '.pilot_surface.' not in k:
            print(f'{k} = {v}')
    for b in blocks:
        print(f'\n{b.upper()}')
        for k, e in OUT[b].items():
            print(k, e)
    print('\nAGREEMENT SUMMARY')
    for b, s in OUT['agreement_summary'].items():
        print(f"{b}: {s['n_match']}/{s['n']} match; failures {s['failures']}; informational {s['informational_mismatches']}")
    print('\nHEADLINE (v2.2 | v2)')
    for e in OUT['headline']:
        print(f"{e['name']}\t{e['v22']}\t{e['v2']}")
