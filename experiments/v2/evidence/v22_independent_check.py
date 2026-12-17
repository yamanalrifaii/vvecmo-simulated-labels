#!/usr/bin/env python3
"""
Independent recomputation of the key v2.2 numbers reported by three agents (C1 before/after facts, the paper
figures, C2 evaluation evidence), plus the v2.2 bullets of paper/methods/FACTS.md.

Independence
  Written without reading or importing the three agents' scripts (v22_after_facts.py, c2_evidence_v22.py,
  figures/v22_figutil.py, figures/fig_*_v22.py) or their JSON outputs. Definitions come from
  paper/methods/FACTS.md sections 0-7 and from the E1-E8 protocol documented in experiments/v2_experiments.py:
  reserve seeds 3000-3019, deployed seed 3010, label flip = numpy default_rng(seed).random(n) < rho on the rows
  sorted by patient_id, held-out split train_test_split(test_size=0.2, random_state=42, stratify=clean labels),
  5-fold StratifiedKFold(shuffle=True, random_state=42) with pooled out-of-fold predictions, standardised
  logistic regression (max_iter 5000), 2,000 bootstrap resamples drawn with default_rng(0), E4 noise seeds 100-104.
  Everything else is a fresh implementation: rank AUC, paired DeLong test, the CV loop, the Youden search, ECE and
  reliability bins, all data-level statistics. scikit-learn / LightGBM / XGBoost supply only the estimators and
  the two splitters.
  To show the definitions are the paper's, the same code also runs on the v2 dataset and is compared with the v2
  values in FACTS.md and with the saved v2 outputs in experiments/v2/.

Reads only: data/*.csv and *.manifest.json, experiments/v22/*, experiments/v2/*, paper/methods/sections/*.tex (grep).
Writes only: experiments/v2/evidence/v22_independent_check.json (stdout is saved with tee).
No Pulse, no simulation. A before/after snapshot (sha256, size, mtime_ns) proves experiments/v22, experiments/v2,
FACTS.md and the dataset CSVs are untouched.

Run (a few minutes):
  backend/.venv/bin/python -B experiments/v2/evidence/v22_independent_check.py \
      | tee experiments/v2/evidence/v22_independent_check.stdout
  --skip-e5-spread   skip the 20-seed E5 refits of the nine non-deployed models (the slow part)
  --claims-only      rebuild only the claim table from the saved JSON (no recomputation)
"""
import hashlib
import json
import os
import platform
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
T0 = time.time()
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))


def P(*a):
    return os.path.join(ROOT, *a)


DATA = {'v22': P('data', 'vv_ecmo_pulse_v22_5000.csv'), 'v2': P('data', 'vv_ecmo_pulse_v2_5000.csv')}
MANIFEST = {'v22': P('data', 'vv_ecmo_pulse_v22_5000.manifest.json'),
            'v2': P('data', 'vv_ecmo_pulse_v2_5000.manifest.json')}
V1 = P('data', 'vv_ecmo_pulse_5000.csv')
PILOT = {'standard': 'pilot_grid', 'v2': 'pilot_grid_v2', 'v21': 'pilot_grid_v21', 'v22': 'pilot_grid_v22',
         'v22fine': 'pilot_fine_v22'}
REHEARSAL = {'v2': 'rehearsal', 'v22': 'rehearsal_v22'}
SAVED = {'v22': P('experiments', 'v22'), 'v2': P('experiments', 'v2')}
SECTION_F = P('paper', 'methods', 'sections', '04_failure_modes.tex')
OUT = os.path.join(HERE, 'v22_independent_check.json')
SKIP_E5_SPREAD = '--skip-e5-spread' in sys.argv

R = {}  # every recomputed value, flat keys "<dataset>.<group>.<name>"


def log(msg):
    print(f'[{time.time() - T0:6.1f}s] {msg}', flush=True)


def put(tag, key, val):
    R[f'{tag}.{key}'] = val


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def snapshot():
    s = {}
    for d in (SAVED['v22'], SAVED['v2']):
        for f in sorted(os.listdir(d)):
            fp = os.path.join(d, f)
            if os.path.isfile(fp):
                st = os.stat(fp)
                s[os.path.relpath(fp, ROOT)] = [sha256(fp), st.st_size, st.st_mtime_ns]
    for fp in (P('paper', 'methods', 'FACTS.md'), SECTION_F, DATA['v22'], DATA['v2']):
        st = os.stat(fp)
        s[os.path.relpath(fp, ROOT)] = [sha256(fp), st.st_size, st.st_mtime_ns]
    return s


# ============================================================================ metrics (own implementations)
def auc(y, s):
    """Rank (Mann-Whitney) AUC, mid-ranks for ties, positive class = 1."""
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    m = int(y.sum())
    n = y.size - m
    r = stats.rankdata(s)
    return float((r[y == 1].sum() - m * (m + 1) / 2.0) / (m * n))


def delong(y, pa, pb):
    """Paired DeLong test from the structural components (psi = 1, 0.5, 0)."""
    y = np.asarray(y).astype(int)
    pos, neg = y == 1, y == 0
    m, n = int(pos.sum()), int(neg.sum())

    def comp(s):
        s = np.asarray(s, dtype=float)
        a, b = s[pos][:, None], s[neg][None, :]
        psi = (a > b).astype(float) + 0.5 * (a == b)
        return psi.mean(), psi.mean(axis=1), psi.mean(axis=0)

    A, v10a, v01a = comp(pa)
    B, v10b, v01b = comp(pb)
    s10 = np.cov(v10a, v10b)
    s01 = np.cov(v01a, v01b)
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    if var <= 0:
        return float(A), float(B), 1.0
    z = (A - B) / np.sqrt(var)
    return float(A), float(B), float(2 * stats.norm.sf(abs(z)))


def youden(y, p):
    """Threshold maximising sensitivity + specificity - 1 (first, i.e. highest, threshold on ties)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    thr = np.unique(p)[::-1]
    ps, ns = np.sort(p[y == 1]), np.sort(p[y == 0])
    tpr = 1 - np.searchsorted(ps, thr, side='left') / ps.size
    fpr = 1 - np.searchsorted(ns, thr, side='left') / ns.size
    return float(thr[int(np.argmax(tpr - fpr))])


def reliability(p, y, nbins=10):
    q = pd.qcut(p, nbins, duplicates='drop')
    t = (pd.DataFrame({'p': p, 'y': y}).groupby(q, observed=True)
         .agg(n=('p', 'size'), mean_pred=('p', 'mean'), observed=('y', 'mean')).reset_index(drop=True))
    ece = float((t['n'] / t['n'].sum() * (t['mean_pred'] - t['observed']).abs()).sum())
    return t, ece


# ============================================================================ data-level facts
ORDER = ['bf_5_0L', 'bf_4_5L', 'bf_4_0L', 'bf_3_5L', 'bf_3_0L', 'bf_2_5L', 'bf_2_0L',
         'fdo2_90pct', 'fdo2_80pct', 'fdo2_70pct', 'fdo2_60pct', 'fdo2_50pct', 'fdo2_40pct', 'fdo2_30pct',
         'fdo2_21pct', 'sg_75pct', 'sg_50pct', 'sg_25pct', 'sg_0pct',
         'trial_15min', 'trial_30min', 'trial_60min', 'trial_120min']
PROFILE_COLS = ['age', 'weight', 'height', 'sex', 'bsa', 'ards_severity', 'etiology', 'days_on_ecmo', 'has_copd',
                'has_pulmonary_fibrosis', 'recovery_rate', 'initial_ards_severity']
FAIL_RE = r'Off-sweep PaO2 [0-9.]+ < 70(\.0)? mmHg \[ELSO T7\]'


def step_of(col):
    return col.rsplit('_', 1)[0]


def where_min(M):
    col = M.min().idxmin()
    return float(M[col].min()), step_of(col)


def where_max(M):
    col = M.max().idxmax()
    return float(M[col].max()), step_of(col)


def facts(d, tag):
    d = d.sort_values('patient_id').reset_index(drop=True)
    y = d['weaning_success'].astype(int)
    put(tag, 'n', len(d))
    put(tag, 'n_columns', int(d.shape[1]))
    steps = [s for s in ORDER if d[f'{s}_pao2'].notna().all()]
    empty = [s for s in ORDER if d[f'{s}_pao2'].isna().all()]
    put(tag, 'steps', ','.join(steps))
    put(tag, 'n_steps', len(steps))
    put(tag, 'n_partial_steps', len(ORDER) - len(steps) - len(empty))
    put(tag, 'phase_completed', int((d['protocol_phase_reached'] == 'completed').sum()))

    # 1 direction test across the first sweep step (FdO2 weaned, sweep 4 -> 3 L/min)
    dp = d['sg_75pct_paco2'] - d['fdo2_21pct_paco2']
    put(tag, 'dir.paco2_n_rise', int((dp > 0).sum()))
    put(tag, 'dir.paco2_n_fall', int((dp < 0).sum()))
    put(tag, 'dir.paco2_n_zero', int((dp == 0).sum()))
    put(tag, 'dir.paco2_pct_rise', 100 * float((dp > 0).mean()))
    for nm, qq in (('min', 0), ('q25', 25), ('median', 50), ('q75', 75), ('max', 100)):
        put(tag, f'dir.paco2_{nm}', float(np.percentile(dp, qq)))
    drr = d['sg_75pct_rr'] - d['fdo2_21pct_rr']
    put(tag, 'dir.rr_n_rise', int((drr > 0).sum()))
    put(tag, 'dir.rr_n_zero', int((drr == 0).sum()))
    put(tag, 'dir.rr_n_fall', int((drr < 0).sum()))
    put(tag, 'dir.rr_pct_rise', 100 * float((drr > 0).mean()))
    put(tag, 'dir.rr_median', float(drr.median()))
    dph = d['sg_75pct_ph'] - d['fdo2_21pct_ph']
    put(tag, 'dir.ph_n_fall', int((dph < 0).sum()))
    put(tag, 'dir.ph_n_rise', int((dph > 0).sum()))
    put(tag, 'dir.ph_pct_fall', 100 * float((dph < 0).mean()))
    put(tag, 'dir.ph_pct_rise', 100 * float((dph > 0).mean()))
    put(tag, 'dir.ph_median', float(dph.median()))

    # 2 PaO2 at the first sweep step
    s = d['sg_75pct_pao2']
    put(tag, 'sg75_pao2.n_gt700', int((s > 700).sum()))
    put(tag, 'sg75_pao2.pct_gt700', 100 * float((s > 700).mean()))
    for nm, qq in (('min', 0), ('q25', 25), ('median', 50), ('q75', 75), ('max', 100)):
        put(tag, f'sg75_pao2.{nm}', float(np.percentile(s, qq)))

    # 3 full support PaCO2; PaO2 ranges
    f = d['bf_4_0L_paco2']
    put(tag, 'fs_paco2.min', float(f.min()))
    put(tag, 'fs_paco2.max', float(f.max()))
    put(tag, 'fs_paco2.median', float(f.median()))
    M = d[[f'{x}_pao2' for x in steps]]
    v, c = where_min(M)
    put(tag, 'pao2_13.min', v)
    put(tag, 'pao2_13.min_step', c)
    v, c = where_max(M)
    put(tag, 'pao2_13.max', v)
    put(tag, 'pao2_13.max_step', c)
    put(tag, 'pao2.final_min', float(d['final_pao2'].min()))
    put(tag, 'pao2.baseline_min', float(d['baseline_pao2'].min()))
    M2 = pd.concat([M, d[['final_pao2']]], axis=1)
    v, c = where_min(M2)
    put(tag, 'pao2_13f.min', v)
    put(tag, 'pao2_13f.min_step', c)
    v, c = where_max(M2)
    put(tag, 'pao2_13f.max', v)
    put(tag, 'pao2_13f.max_step', c)
    M3 = pd.concat([d[['baseline_pao2']], M, d[['final_pao2']]], axis=1)
    v, c = where_min(M3)
    put(tag, 'pao2_all.min', v)
    put(tag, 'pao2_all.min_step', c)
    v, c = where_max(M3)
    put(tag, 'pao2_all.max', v)
    put(tag, 'pao2_all.max_step', c)

    # 4 distinct off-sweep PaO2 (the label-defining 120-min reading)
    t = d['trial_120min_pao2']
    put(tag, 'offsweep.n_distinct_4dp', int(t.round(4).nunique()))
    put(tag, 'offsweep.n_distinct_4dp_text', int(t.map(lambda x: f'{x:.4f}').nunique()))
    put(tag, 'offsweep.n_distinct_exact', int(t.nunique()))
    put(tag, 'offsweep.min', float(t.min()))
    put(tag, 'offsweep.median', float(t.median()))
    put(tag, 'offsweep.max', float(t.max()))

    # 5 gas-off conservation: prescribed outlet PO2 minus engine venous PO2 while sweep is off
    G = pd.DataFrame({m: (d[f'trial_{m}min_rx_po2'] - d[f'trial_{m}min_pvo2']).to_numpy() for m in (15, 30, 60, 120)})
    g = G[120]
    for nm, qq in (('min', 0), ('q25', 25), ('median', 50), ('q75', 75), ('max', 100)):
        put(tag, f'gap120.{nm}', float(np.percentile(g, qq)))
    put(tag, 'gap120.n_pos', int((g > 0).sum()))
    put(tag, 'gap120.pct_pos', 100 * float((g > 0).mean()))
    A = G.abs().to_numpy()
    i, j = np.unravel_index(int(np.argmax(A)), A.shape)
    put(tag, 'gap4.absmax', float(A[i, j]))
    put(tag, 'gap4.absmax_checkpoint', int(G.columns[j]))
    put(tag, 'gap4.absmax_signed', float(G.to_numpy()[i, j]))
    put(tag, 'gap4.signed_min', float(G.to_numpy().min()))
    put(tag, 'gap4.signed_max', float(G.to_numpy().max()))
    put(tag, 'gap4.n_pos_all4', int((G > 0).all(axis=1).sum()))
    pp = pd.Series(A.max(axis=1))
    put(tag, 'gap4.pp_median', float(pp.median()))
    put(tag, 'gap4.pp_p99', float(np.percentile(pp, 99)))
    put(tag, 'gap4.pp_max', float(pp.max()))
    sel = (pp > 0.05).to_numpy()
    put(tag, 'gap4.pp_n_gt_005', int(sel.sum()))
    if sel.sum() <= 20:
        rows = d.loc[sel, ['patient_id', 'trial_120min_pao2', 'weaning_success']]
        put(tag, 'gap4.pp_gt005_patients', [[r.patient_id, float(r.trial_120min_pao2), int(r.weaning_success),
                                            float(pp[k])] for k, r in rows.iterrows()])
        for k, val in enumerate(sorted(rows['trial_120min_pao2'].astype(float))):
            put(tag, f'gap4.pp_gt005_offsweep_sorted{k}', val)

    # 6 comorbidity conditions given to the engine
    put(tag, 'copdfib.n_both_pulse', int(((d['pulse_copd_condition'] == 1) & (d['pulse_fibrosis_condition'] == 1)).sum()))
    put(tag, 'copdfib.n_both_has', int(((d['has_copd'] == 1) & (d['has_pulmonary_fibrosis'] == 1)).sum()))
    put(tag, 'copdfib.n_copd', int((d['has_copd'] == 1).sum()))
    put(tag, 'copdfib.n_fib', int((d['has_pulmonary_fibrosis'] == 1).sum()))
    put(tag, 'copdfib.pulse_equals_has', bool((d['pulse_copd_condition'] == d['has_copd']).all()
                                              and (d['pulse_fibrosis_condition'] == d['has_pulmonary_fibrosis']).all()))

    # 7 pH and RR (do they ever bind?)
    PH = d[[f'{x}_ph' for x in steps]]
    RRm = d[[f'{x}_rr' for x in steps]]
    for nm, F_ in (('ph13', PH), ('rr13', RRm)):
        v, c = where_min(F_)
        put(tag, f'{nm}.min', v)
        put(tag, f'{nm}.min_step', c)
        v, c = where_max(F_)
        put(tag, f'{nm}.max', v)
        put(tag, f'{nm}.max_step', c)
    PHall = pd.concat([d[['baseline_ph']], PH, d[['final_ph']]], axis=1)
    RRall = pd.concat([d[['baseline_rr']], RRm, d[['final_rr']]], axis=1)
    for nm, F_ in (('phall', PHall), ('rrall', RRall)):
        v, c = where_min(F_)
        put(tag, f'{nm}.min', v)
        put(tag, f'{nm}.min_step', c)
        v, c = where_max(F_)
        put(tag, f'{nm}.max', v)
        put(tag, f'{nm}.max_step', c)
    put(tag, 'rr.baseline_max', float(d['baseline_rr'].max()))
    put(tag, 'rr.final_max', float(d['final_rr'].max()))
    bad13 = (PH.to_numpy() < 7.25) | (RRm.to_numpy() > 28)
    badall = (PHall.to_numpy() < 7.25) | (RRall.to_numpy() > 28)
    put(tag, 'bad.n_readings_13', int(bad13.sum()))
    put(tag, 'bad.n_readings_all', int(badall.sum()))
    put(tag, 'bad.n_patients', int(badall.any(axis=1).sum()))
    put(tag, 'label.min_ph', float(d['trial_120min_ph'].min()))
    put(tag, 'label.max_rr', float(d['trial_120min_rr'].max()))
    put(tag, 'claim.no_rr_below_9_1_over_13_steps', bool(RRm.to_numpy().min() >= 9.1))

    # 8 blood flow
    put(tag, 'flow.bf_populated', ','.join(x for x in steps if x.startswith('bf_')))
    put(tag, 'flow.bf_empty', ','.join(x for x in empty if x.startswith('bf_')))
    if 'blood_flow_L_min' in d:
        put(tag, 'flow.blood_flow_values', ','.join(str(float(x)) for x in sorted(d['blood_flow_L_min'].unique())))

    # 9 label, success, entry severity
    put(tag, 'succ.rate', float(y.mean()))
    put(tag, 'succ.n_success', int(y.sum()))
    put(tag, 'succ.n_fail', int((y == 0).sum()))
    cp = (d['has_copd'] == 1).to_numpy()
    put(tag, 'succ.copd', float(y[cp].mean()))
    put(tag, 'succ.n_copd', int(cp.sum()))
    put(tag, 'succ.nocopd', float(y[~cp].mean()))
    put(tag, 'succ.n_nocopd', int((~cp).sum()))
    e = d['entry_ards_severity'].astype(float)
    for code, name in ((0, 'slow'), (1, 'medium'), (2, 'fast')):   # generator: {'slow': 0, 'medium': 1, 'fast': 2}
        k = (d['recovery_rate'] == code).to_numpy()
        put(tag, f'succ.{name}', float(y[k].mean()))
        put(tag, f'succ.n_{name}', int(k.sum()))
        put(tag, f'entry.median_{name}', float(e[k].median()))
    for nm, qq in (('min', 0), ('q05', 5), ('q25', 25), ('median', 50), ('q75', 75), ('q95', 95), ('max', 100)):
        put(tag, f'entry.{nm}', float(np.percentile(e, qq)))
    put(tag, 'entry.pct_le_020', 100 * float((e <= 0.20).mean()))
    fr = d.loc[(y == 0).to_numpy(), 'failure_reason'].astype(str)
    put(tag, 'succ.n_fail_offsweep_reason', int(fr.str.fullmatch(FAIL_RE).sum()))
    put(tag, 'succ.n_success_with_reason', int(d.loc[(y == 1).to_numpy(), 'failure_reason'].notna().sum()))
    rule = ((d['trial_120min_pao2'] >= 70) & (d['trial_120min_ph'] >= 7.25) & (d['trial_120min_rr'] <= 28)).astype(int)
    put(tag, 'label.n_rule_mismatch', int((rule != y).sum()))
    rule60 = ((d['trial_60min_pao2'] >= 70) & (d['trial_60min_ph'] >= 7.25) & (d['trial_60min_rr'] <= 28)).astype(int)
    put(tag, 'label.n_diff_60', int((rule60 != y).sum()))
    drift = d['trial_120min_pao2'] - d['trial_60min_pao2']
    for nm, near in (('near120', (d['trial_120min_pao2'] - 70).abs() <= 2), ('near60', (d['trial_60min_pao2'] - 70).abs() <= 2)):
        put(tag, f'label.drift_{nm}_n', int(near.sum()))
        put(tag, f'label.drift_{nm}_min', float(drift[near].min()))
        put(tag, f'label.drift_{nm}_max', float(drift[near].max()))
    for b in range(5):
        put(tag, f'succ.block{b + 1}', float(y.iloc[b * 1000:(b + 1) * 1000].mean()))
    bmi = d['weight'] / (d['height'] / 100.0) ** 2
    put(tag, 'pop.age_min', float(d['age'].min()))
    put(tag, 'pop.age_max', float(d['age'].max()))
    put(tag, 'pop.bmi_min', float(bmi.min()))
    put(tag, 'pop.bmi_max', float(bmi.max()))
    put(tag, 'pop.male_pct', 100 * float((d['sex'] == 1).mean()))   # generator: sex 1 = male
    put(tag, 'pop.copd_pct', 100 * float((d['has_copd'] == 1).mean()))
    put(tag, 'pop.fib_pct', 100 * float((d['has_pulmonary_fibrosis'] == 1).mean()))
    if 'ambient_o2_fraction_readback' in d:
        put(tag, 'fio2.readback_min', float(d['ambient_o2_fraction_readback'].min()))
        put(tag, 'fio2.readback_max', float(d['ambient_o2_fraction_readback'].max()))

    # extras
    fsr = d['bf_4_0L_rr']
    put(tag, 'fs_rr.min', float(fsr.min()))
    put(tag, 'fs_rr.median', float(fsr.median()))
    put(tag, 'fs_rr.n_lt2', int((fsr < 2).sum()))
    put(tag, 'rr13.n_patients_lt2', int((RRm.to_numpy() < 2).any(axis=1).sum()))
    put(tag, 'fdo2wean.median_fs_pao2', float(d['bf_4_0L_pao2'].median()))
    put(tag, 'fdo2wean.median_pre_pao2', float(d['fdo2_21pct_pao2'].median()))
    put(tag, 'fdo2wean.median_ratio', float((d['fdo2_21pct_pao2'] / d['bf_4_0L_pao2']).median()))

    # E1 failure budget, recomputed from the raw phase columns
    ph = d['protocol_phase_reached']
    put(tag, 'e1.not_ready', int((ph == 'not_ready').sum()))
    put(tag, 'e1.fdo2', int((ph == 'fdo2').sum()))
    put(tag, 'e1.first_sweep', int(((ph == 'sweep_gas') & d['sg_50pct_paco2'].isna()).sum()))
    put(tag, 'e1.later_sweep', int(((ph == 'sweep_gas') & d['sg_50pct_paco2'].notna()).sum()))
    put(tag, 'e1.offsweep_fail', int(((ph == 'completed') & (y == 0)).sum()))
    put(tag, 'e1.weans', int((y == 1).sum()))
    return d


def single_variable_aucs(d, tag):
    y = d['weaning_success'].astype(int).to_numpy()
    cols = [f'{s}_{v}' for s in ('bf_4_0L', 'fdo2_21pct', 'sg_75pct') for v in VIT] + \
           ['entry_ards_severity', 'has_copd', 'has_pulmonary_fibrosis', 'age']
    for c in cols:
        a = auc(y, d[c].astype(float).to_numpy())
        put(tag, f'uni.{c}', max(a, 1 - a))          # direction-free, unperturbed label, all patients
        put(tag, f'uni_raw.{c}', a)


def linearity(d, tag):
    x = d['fdo2_21pct_pao2'].to_numpy(float)
    t = d['trial_120min_pao2'].to_numpy(float)
    b, a = np.polyfit(x, t, 1)
    fit = a + b * x
    res = t - fit
    put(tag, 'lin.r', float(np.corrcoef(x, t)[0, 1]))
    put(tag, 'lin.slope', float(b))
    put(tag, 'lin.intercept', float(a))
    for dd in (0, 1, 2):
        sd = float(res.std(ddof=dd))
        put(tag, f'lin.resid_sd_ddof{dd}', sd)
        put(tag, f'lin.pct_within_ddof{dd}', 100 * float(np.mean(np.abs(fit - 70) < sd)))
    put(tag, 'lin.resid_sd', R[f'{tag}.lin.resid_sd_ddof2'])
    put(tag, 'lin.pct_within', R[f'{tag}.lin.pct_within_ddof2'])


def same_profiles(a, b):
    a = a.sort_values('patient_id').reset_index(drop=True)
    b = b.sort_values('patient_id').reset_index(drop=True)
    assert (a['patient_id'].to_numpy() == b['patient_id'].to_numpy()).all()
    eq = np.ones(len(a), bool)
    for c in PROFILE_COLS:
        if pd.api.types.is_numeric_dtype(a[c]):
            eq &= a[c].to_numpy(float) == b[c].to_numpy(float)
        else:
            eq &= a[c].astype(str).to_numpy() == b[c].astype(str).to_numpy()
    R['v22.profiles_identical_to_v2'] = int(eq.sum())


# ============================================================================ v1 modelling cohort (Fig 1a/1b)
def v1_cohort():
    bf = ['bf_5_0L', 'bf_4_5L', 'bf_4_0L', 'bf_3_5L', 'bf_3_0L', 'bf_2_5L', 'bf_2_0L']
    cols = ['patient_id', 'weaning_success', 'sg_75pct_paco2', 'sg_75pct_ph', 'sg_75pct_pao2', 'bf_2_0L_paco2'] + \
           [f'{b}_{v}' for b in bf for v in ('spo2', 'map')]
    d = pd.read_csv(V1, usecols=cols)
    bad = np.zeros(len(d), bool)
    for b in bf:   # tolerated the flow ramp: SpO2 >= 85 and MAP >= 60 at every level
        bad |= ((d[f'{b}_spo2'] < 85) | (d[f'{b}_map'] < 60)).to_numpy()
    has75 = d['sg_75pct_paco2'].notna().to_numpy()
    fail75 = has75 & ((d['sg_75pct_paco2'] >= 65) | (d['sg_75pct_ph'] <= 7.20)).to_numpy()
    keep = has75 & ~bad & ~fail75
    c = d[keep]
    R['v1.n_all'] = len(d)
    R['v1.n'] = int(keep.sum())
    R['v1.n_excl_flow'] = int((~has75 | bad).sum())
    R['v1.n_excl_sweep'] = int(fail75.sum())
    R['v1.n_excl_both'] = int((bad & fail75).sum())
    R['v1.success_cohort'] = float(c['weaning_success'].astype(int).mean())
    R['v1.success_all'] = float(d['weaning_success'].astype(int).mean())
    dp = c['sg_75pct_paco2'] - c['bf_2_0L_paco2']    # v1 order: flow ramp ends at 2.0 L/min, then sweep 75%
    R['v1.paco2_n_rise'] = int((dp > 0).sum())
    R['v1.paco2_pct_rise'] = 100 * float((dp > 0).mean())
    R['v1.paco2_pct_fall'] = 100 * float((dp < 0).mean())
    R['v1.paco2_median'] = float(dp.median())
    s = c['sg_75pct_pao2']
    R['v1.sg75_n_gt700'] = int((s > 700).sum())
    R['v1.sg75_pct_gt700'] = 100 * float((s > 700).mean())
    R['v1.sg75_median'] = float(s.median())
    R['v1.sg75_max'] = float(s.max())


# ============================================================================ pilots (Fig 1c and FACTS section 2/3)
def pilot(k):
    base = PILOT[k]
    f = P('data', base + '.csv')
    man = json.load(open(P('data', base + '.manifest.json')))
    p = pd.read_csv(f).sort_values('patient_id').reset_index(drop=True)
    pre = f'pilot.{k}'
    R[f'{pre}.sha_match'] = sha256(f) == man.get('output_sha256')
    R[f'{pre}.generator8'] = man['generator_sha256'][:8]
    R[f'{pre}.errors'] = man.get('errors')
    R[f'{pre}.n'] = len(p)
    R[f'{pre}.args_seed'] = man.get('args', {}).get('seed')
    R[f'{pre}.args_start'] = man.get('args', {}).get('start')
    R[f'{pre}.fio2'] = float(p['patient_fio2'].iloc[0]) if 'patient_fio2' in p and p['patient_fio2'].nunique() == 1 else None
    if 'ambient_o2_fraction_readback' in p:
        R[f'{pre}.fio2_readback_min'] = float(p['ambient_o2_fraction_readback'].min())
        R[f'{pre}.fio2_readback_max'] = float(p['ambient_o2_fraction_readback'].max())
    R[f'{pre}.has_refresh_col'] = 'gasoff_refresh_s' in p.columns
    R[f'{pre}.refresh_s'] = float(p['gasoff_refresh_s'].iloc[0]) if 'gasoff_refresh_s' in p and p['gasoff_refresh_s'].nunique() == 1 else None
    R[f'{pre}.patient_model'] = str(p['pulse_patient_model'].iloc[0]) if 'pulse_patient_model' in p else 'column absent'
    g = p.groupby('entry_severity_override')['trial_120min_pao2']
    dist = g.nunique()
    R[f'{pre}.levels'] = ','.join(f'{v:g}' for v in dist.index)
    R[f'{pre}.n_per_level_min'] = int(g.size().min())
    R[f'{pre}.n_per_level_max'] = int(g.size().max())
    R[f'{pre}.min_distinct'] = int(dist.min())
    R[f'{pre}.max_distinct'] = int(dist.max())
    R[f'{pre}.min_distinct_4dp'] = int(g.agg(lambda s: s.round(4).nunique()).min())
    R[f'{pre}.total_distinct'] = int(p['trial_120min_pao2'].nunique())
    R[f'{pre}.max_distinct_within_sex'] = int(p.groupby(['entry_severity_override', 'sex'])['trial_120min_pao2'].nunique().max())
    y = p['weaning_success'].astype(int)
    R[f'{pre}.success'] = float(y.mean())
    R[f'{pre}.n_fail'] = int((y == 0).sum())
    R[f'{pre}.n_completed'] = int((p['protocol_phase_reached'] == 'completed').sum())
    R[f'{pre}.n_fail_offsweep_reason'] = int(p.loc[(y == 0).to_numpy(), 'failure_reason'].astype(str).str.fullmatch(FAIL_RE).sum())
    R[f'{pre}.min_offsweep_ph'] = float(p['trial_120min_ph'].min())
    R[f'{pre}.max_offsweep_rr'] = float(p['trial_120min_rr'].max())
    return p


def pair_pilots(a, b, ka, kb):
    seed = 'patient_seed' if 'patient_seed' in a and 'patient_seed' in b else 'generation_seed'
    m = a.merge(b, on='patient_id', suffixes=('_a', '_b'))
    pre = f'pair.{ka}_{kb}'
    R[f'{pre}.n'] = len(m)
    R[f'{pre}.same_design'] = bool((m['entry_severity_override_a'] == m['entry_severity_override_b']).all()
                                   and (m[f'{seed}_a'] == m[f'{seed}_b']).all())
    dlt = m['trial_120min_pao2_b'] - m['trial_120min_pao2_a']
    R[f'{pre}.n_higher'] = int((dlt > 0).sum())
    for nm, qq in (('min', 0), ('q25', 25), ('median', 50), ('q75', 75), ('max', 100)):
        R[f'{pre}.{nm}'] = float(np.percentile(dlt, qq))
    ya, yb = m['weaning_success_a'].astype(int), m['weaning_success_b'].astype(int)
    R[f'{pre}.fail_to_wean'] = int(((ya == 0) & (yb == 1)).sum())
    R[f'{pre}.wean_to_fail'] = int(((ya == 1) & (yb == 0)).sum())
    R[f'{pre}.success_a'] = float(ya.mean())
    R[f'{pre}.success_b'] = float(yb.mean())


def pilot_ols(p, k):
    """OLS of off-sweep PaO2 on severity, sex, age, BMI, COPD, fibrosis at severities 0.15-0.35 (FACTS section 3/6)."""
    s = p[(p['entry_severity_override'] > 0.149) & (p['entry_severity_override'] < 0.351)]
    bmi = s['weight'] / (s['height'] / 100.0) ** 2
    names = ['const', 'sev', 'sex', 'age', 'bmi', 'copd', 'fib']
    A = np.column_stack([np.ones(len(s)), s['entry_severity_override'], s['sex'], s['age'], bmi, s['has_copd'],
                         s['has_pulmonary_fibrosis']]).astype(float)
    t = s['trial_120min_pao2'].to_numpy(float)
    beta, *_ = np.linalg.lstsq(A, t, rcond=None)
    res = t - A @ beta
    pre = f'ols.{k}'
    R[f'{pre}.n'] = len(s)
    R[f'{pre}.r2'] = float(1 - res @ res / ((t - t.mean()) @ (t - t.mean())))
    for nm, bv in zip(names, beta):
        R[f'{pre}.{nm}'] = float(bv)
    R[f'{pre}.resid_sd'] = float(np.sqrt(res @ res / (len(t) - A.shape[1])))
    R[f'{pre}.rule_acc_pct'] = 100 * float((((A @ beta) >= 70).astype(int) == s['weaning_success'].astype(int)).mean())


def pilots_all():
    pl = {k: pilot(k) for k in PILOT}
    pair_pilots(pl['v21'], pl['v22'], 'v21', 'v22')
    pair_pilots(pl['v2'], pl['v21'], 'v2', 'v21')
    pilot_ols(pl['v2'], 'v2')
    pilot_ols(pl['v22'], 'v22')
    for k in ('v22', 'v22fine'):
        p = pl[k]
        for (sev, cp), grp in p.groupby(['entry_severity_override', 'has_copd']):
            R[f'pilot.{k}.surf.copd{int(cp)}.sev{sev:g}.pao2'] = float(grp['trial_120min_pao2'].mean())
            R[f'pilot.{k}.surf.copd{int(cp)}.sev{sev:g}.succ'] = float(grp['weaning_success'].mean())
            R[f'pilot.{k}.surf.copd{int(cp)}.sev{sev:g}.n'] = len(grp)
    pooled = pd.concat([pl['v22'], pl['v22fine']], ignore_index=True)
    for sev, grp in pooled.groupby('entry_severity_override'):
        R[f'pilot.pooled.sev{sev:g}.succ'] = float(grp['weaning_success'].mean())
        R[f'pilot.pooled.sev{sev:g}.n'] = len(grp)
    lv = pooled['entry_severity_override']
    R['pilot.pooled.n_fail'] = int((pooled['weaning_success'] == 0).sum())
    R['pilot.pooled.n_fail_028_029'] = int(((pooled['weaning_success'] == 0) & (lv > 0.275) & (lv < 0.295)).sum())
    R['pilot.pooled.min_succ_le_027'] = float(pooled[lv < 0.275].groupby('entry_severity_override')['weaning_success'].mean().min())
    for k, base in REHEARSAL.items():
        r = pd.read_csv(P('data', base + '.csv'))
        R[f'reh.{k}.n'] = len(r)
        R[f'reh.{k}.success'] = float(r['weaning_success'].astype(int).mean())


# ============================================================================ modelling (E1-E8 protocol)
VIT = ['spo2', 'pao2', 'paco2', 'ph', 'map', 'hr', 'rr']
ETI = {'aspiration': 0, 'covid': 1, 'pneumonia': 2, 'sepsis': 3, 'trauma': 4}
SEEDS = list(range(3000, 3020))
DSEED = 3010
RHOS = [0.0, 0.02, 0.04, 0.05, 0.08, 0.10, 0.15]
LAMS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]
DEMO = ['age', 'sex', 'bsa', 'ards_severity', 'etiology', 'has_copd', 'has_pulmonary_fibrosis', 'days_on_ecmo']
DEMO_NA = [c for c in DEMO if c != 'ards_severity']
FS = ['fs_' + v for v in VIT]
PRE = ['pre_' + v for v in VIT]
SW = ['sw_' + v for v in VIT]
DL = ['d_' + v for v in VIT]
DF = ['df_' + v for v in VIT]
DEPLOYED = DEMO + PRE + SW + DL
E2SETS = [('demo', 'Demographics only', DEMO),
          ('fs', 'Full-support vitals (flow 4.0, sweep 4 L/min, FdO2 1.0)', FS),
          ('pre', 'After FdO2 wean to 0.21 (full sweep)', PRE),
          ('sw', 'Values at first sweep step (3 L/min)', SW),
          ('dl', 'Sweep-step response deltas only', DL),
          ('deployed', 'Deployed set (29)', DEPLOYED)]
E8VAR = [('fs', 'full support only', DEMO + FS),
         ('fdo2', 'FdO2 wean (no sweep information)', DEMO + FS + PRE + DF),
         ('deployed', 'first sweep step (deployed boundary)', DEPLOYED)]
E5NAMES = ['Logistic reg. (deployed)', 'Gradient boosting', 'k-NN (k=25)', 'Gaussian naive Bayes', 'LightGBM',
           'SVM (RBF)', 'Extremely randomized trees', 'MLP (64-32-16)', 'XGBoost', 'Random forest']
E5KEY = {'Logistic reg. (deployed)': 'lr', 'Gradient boosting': 'gb', 'k-NN (k=25)': 'knn',
         'Gaussian naive Bayes': 'gnb', 'LightGBM': 'lgbm', 'SVM (RBF)': 'svm', 'Extremely randomized trees': 'et',
         'MLP (64-32-16)': 'mlp', 'XGBoost': 'xgb', 'Random forest': 'rf', 'Majority baseline': 'majority'}


def design(d):
    d = d.sort_values('patient_id').reset_index(drop=True)
    X = pd.DataFrame(index=d.index)
    for c in ('age', 'sex', 'bsa', 'ards_severity'):
        X[c] = d[c].astype(float)
    X['etiology'] = d['etiology'].map(ETI).astype(float)
    for c in ('has_copd', 'has_pulmonary_fibrosis', 'days_on_ecmo'):
        X[c] = d[c].astype(float)
    for v in VIT:
        X['fs_' + v] = d['bf_4_0L_' + v].astype(float)
        X['pre_' + v] = d['fdo2_21pct_' + v].astype(float)
        X['sw_' + v] = d['sg_75pct_' + v].astype(float)
    for v in VIT:
        X['d_' + v] = X['sw_' + v] - X['pre_' + v]
        X['df_' + v] = X['pre_' + v] - X['fs_' + v]
    assert not X.isna().any().any()
    return X, d['weaning_success'].astype(int).to_numpy()


def flip(y, rho, seed):
    if rho == 0:
        return y.copy(), np.zeros(y.size, bool)
    f = np.random.default_rng(seed).random(y.size) < rho
    return np.where(f, 1 - y, y), f


def LR():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def sigma1(v, x):
    if v == 'spo2':
        return np.full_like(x, 4.0)                          # ISO 80601-2-61 A_RMS
    if v == 'pao2':
        return np.maximum(15.0, 0.15 * np.abs(x)) / 1.96     # CLIA PT limit read as 95% bound
    if v == 'paco2':
        return np.maximum(5.0, 0.08 * np.abs(x)) / 1.96
    if v == 'ph':
        return np.full_like(x, 0.04 / 1.96)
    if v == 'hr':
        return np.maximum(5.0, 0.10 * np.abs(x)) / 1.96      # AAMI EC13
    if v == 'map':
        return np.full_like(x, 8.0)                          # ISO 81060-2 criterion 1
    if v == 'rr':
        return np.full_like(x, (3.88 + 2.42) / 2 / 1.96)     # LoA -3.88 / +2.42
    raise KeyError(v)


def noisy(X, lam, seed):
    if lam == 0:
        return X
    rng = np.random.default_rng(seed)
    Z = X.copy()
    for st in ('fs', 'pre', 'sw'):           # draw order: stage, then vital
        for v in VIT:
            c = f'{st}_{v}'
            x = X[c].to_numpy()
            Z[c] = x + rng.normal(0, 1, x.size) * lam * sigma1(v, x)
    for v in VIT:
        Z['d_' + v] = Z['sw_' + v] - Z['pre_' + v]
        Z['df_' + v] = Z['pre_' + v] - Z['fs_' + v]
    return Z


class Lab:
    def __init__(self, tag, X, y):
        self.tag, self.X, self.y, self.n = tag, X, y, y.size
        self.tr, self.te = train_test_split(np.arange(self.n), test_size=0.2, random_state=42, stratify=y)
        self.cv_cache, self.ho_cache = {}, {}

    def labels(self, rho, seed):
        return flip(self.y, rho, seed)[0]

    def oof(self, cols, rho, seed, X=None, xkey=None):
        key = (tuple(cols), rho, seed if rho > 0 else None, xkey)
        if key not in self.cv_cache:
            Xc = (self.X if X is None else X)[cols]
            yl = self.labels(rho, seed)
            p = np.empty(self.n)
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(self.n), yl):
                p[te] = LR().fit(Xc.iloc[tr], yl[tr]).predict_proba(Xc.iloc[te])[:, 1]
            self.cv_cache[key] = p
        return self.cv_cache[key]

    def cv_auc(self, cols, rho, seed, X=None, xkey=None):
        return auc(self.labels(rho, seed), self.oof(cols, rho, seed, X, xkey))

    def heldout(self, cols, rho, seed):
        key = (tuple(cols), rho, seed if rho > 0 else None)
        if key not in self.ho_cache:
            yl = self.labels(rho, seed)
            m = LR().fit(self.X[cols].iloc[self.tr], yl[self.tr])
            self.ho_cache[key] = (m, m.predict_proba(self.X[cols].iloc[self.te])[:, 1])
        return self.ho_cache[key]


def run_e2(L):
    out = {}
    for k, name, cols in E2SETS:
        r0 = L.cv_auc(cols, 0.0, None)
        r4 = [L.cv_auc(cols, 0.04, s) for s in SEEDS]
        out[k] = dict(name=name, rho0=r0, mean=float(np.mean(r4)), sd=float(np.std(r4, ddof=1)))
        put(L.tag, f'e2.{k}.rho0', r0)
        put(L.tag, f'e2.{k}.rho004_mean', out[k]['mean'])
        put(L.tag, f'e2.{k}.rho004_sd', out[k]['sd'])
    return out


def run_e3(L):
    out = {}
    for rho in RHOS:
        seeds = SEEDS if rho > 0 else [None]
        cvs = [L.cv_auc(DEPLOYED, rho, s) for s in seeds]
        ind = [float(flip(L.y, rho, s)[1].mean()) for s in seeds] if rho > 0 else [0.0]
        vc = auc(L.y, L.oof(DEPLOYED, rho, DSEED))
        out[rho] = dict(cv=cvs, mean=float(np.mean(cvs)), sd=float(np.std(cvs, ddof=1)) if len(cvs) > 1 else 0.0,
                        induced=float(np.mean(ind)), vs_clean=vc)
        for nm, val in (('cv_mean', out[rho]['mean']), ('cv_sd', out[rho]['sd']), ('induced', out[rho]['induced']),
                        ('vs_clean', vc)):
            put(L.tag, f'e3.{rho:g}.{nm}', val)
    put(L.tag, 'e3.cv_mean_first', out[RHOS[0]]['mean'])
    put(L.tag, 'e3.cv_mean_last', out[RHOS[-1]]['mean'])
    put(L.tag, 'e3.vs_clean_min', min(o['vs_clean'] for o in out.values()))
    put(L.tag, 'e3.vs_clean_max', max(o['vs_clean'] for o in out.values()))
    cv4 = np.array(out[0.04]['cv'])
    i3010 = SEEDS.index(DSEED)
    put(L.tag, 'seeds.s3010_cv', float(cv4[i3010]))
    put(L.tag, 'seeds.s3010_rank', int(1 + (cv4 > cv4[i3010]).sum()))
    put(L.tag, 'seeds.mean', float(cv4.mean()))
    put(L.tag, 'seeds.sd', float(cv4.std(ddof=1)))
    put(L.tag, 'seeds.min', float(cv4.min()))
    put(L.tag, 'seeds.max', float(cv4.max()))
    put(L.tag, 'seeds.best_seed', int(SEEDS[int(np.argmax(cv4))]))
    put(L.tag, 'seeds.s3010_induced', float(flip(L.y, 0.04, DSEED)[1].mean()))
    put(L.tag, 'seeds.all_cv', {s: float(v) for s, v in zip(SEEDS, cv4)})
    return out


def run_e4(L):
    out = {}
    for lam in LAMS:
        Zs = [noisy(L.X, lam, 100 + rep) for rep in range(5)]
        for rho in (0.0, 0.04):
            vals = [L.cv_auc(DEPLOYED, rho, SEEDS[rep], X=Zs[rep], xkey=(lam, rep) if lam > 0 else None)
                    for rep in range(5)]
            out[(lam, rho)] = dict(mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)))
            put(L.tag, f'e4.lam{lam:g}.rho{rho:g}.mean', out[(lam, rho)]['mean'])
            put(L.tag, f'e4.lam{lam:g}.rho{rho:g}.sd', out[(lam, rho)]['sd'])
    return out


def run_e6(L):
    yp, fl = flip(L.y, 0.04, DSEED)
    m, p = L.heldout(DEPLOYED, 0.04, DSEED)
    yt, ft, yc = yp[L.te], fl[L.te], L.y[L.te]
    pred = (p >= 0.5).astype(int)
    tp = int(((pred == 1) & (yt == 1)).sum())
    tn = int(((pred == 0) & (yt == 0)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    err = pred != yt
    h = dict(n_train=int(L.tr.size), n_test=int(L.te.size), test_positive_rate=float(yt.mean()),
             cohort_positive_rate=float(L.y.mean()), auc=auc(yt, p), brier=float(np.mean((p - yt) ** 2)),
             acc_at_0_5=float((pred == yt).mean()), youden_threshold=youden(yt, p),
             recall_wean=tp / (tp + fn), recall_fail=tn / (tn + fp), TP=tp, TN=tn, FP=fp, FN=fn,
             false_go_share_of_true_failures=fp / (fp + tn), n_perturbed_in_test=int(ft.sum()),
             share_of_errors_from_perturbed=float((err & ft).sum() / max(err.sum(), 1)),
             error_rate_perturbed=float(err[ft].mean()), error_rate_clean=float(err[~ft].mean()),
             false_go_from_perturbed=int(((pred == 1) & (yt == 0) & ft).sum()),
             acc_vs_clean_labels=float((pred == yc).mean()), n_errors=int(err.sum()))
    h['pct_perturbed_in_test'] = 100 * h['n_perturbed_in_test'] / h['n_test']

    def boot(seed):
        rng = np.random.default_rng(seed)
        bs = []
        for _ in range(2000):
            b = rng.integers(0, yt.size, yt.size)
            if yt[b].min() != yt[b].max():
                bs.append(auc(yt[b], p[b]))
        return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    h['auc_ci95_lo'], h['auc_ci95_hi'] = boot(0)
    sens = [boot(s) for s in range(1, 11)]
    h['ci_lo_other_boot_seeds_min'] = min(x[0] for x in sens)
    h['ci_lo_other_boot_seeds_max'] = max(x[0] for x in sens)
    h['ci_hi_other_boot_seeds_min'] = min(x[1] for x in sens)
    h['ci_hi_other_boot_seeds_max'] = max(x[1] for x in sens)
    tb, ece = reliability(p, yt)
    h['ece'] = ece
    for k, v in h.items():
        put(L.tag, f'e6.{k}', v)
    for i, row in tb.iterrows():
        put(L.tag, f'e6.bin{i + 1}.mean_pred', float(row['mean_pred']))
        put(L.tag, f'e6.bin{i + 1}.obs', float(row['observed']))
        put(L.tag, f'e6.bin{i + 1}.n', int(row['n']))
    coef = pd.Series(m[-1].coef_[0], index=DEPLOYED)
    for k in DEPLOYED:
        put(L.tag, f'coef.{k}', float(coef[k]))
    ranked = list(coef.abs().sort_values(ascending=False).index)
    put(L.tag, 'coef.top10', ','.join(ranked[:10]))
    put(L.tag, 'coef.rank_d_spo2', ranked.index('d_spo2') + 1)
    return h, coef


def run_e7(L):
    out = {}
    for ards, demo in (('included', DEMO), ('excluded', DEMO_NA)):
        for rho in (0.0, 0.04):
            seeds = SEEDS if rho > 0 else [None]
            a = [L.cv_auc(demo, rho, s) for s in seeds]
            b = [L.cv_auc(demo + PRE + SW + DL, rho, s) for s in seeds]
            out[(ards, rho)] = dict(demo=float(np.mean(a)), plus=float(np.mean(b)), delta=float(np.mean(b) - np.mean(a)))
            for nm, val in out[(ards, rho)].items():
                put(L.tag, f'e7.{ards}.rho{rho:g}.{nm}', val)
    return out


def run_e8(L):
    out = {}
    for rho in (0.0, 0.04, 0.10):
        yt = L.labels(rho, DSEED)[L.te]
        P_ = {k: L.heldout(cols, rho, DSEED)[1] for k, _, cols in E8VAR}
        seeds = SEEDS if rho > 0 else [None]
        for k, name, cols in E8VAR:
            sm = [auc(L.labels(rho, s)[L.te], L.heldout(cols, rho, s)[1]) for s in seeds]
            pv = None if k == 'deployed' else delong(yt, P_[k], P_['deployed'])[2]
            out[(rho, k)] = dict(auc=auc(yt, P_[k]), p=pv, seed_mean=float(np.mean(sm)),
                                 seed_sd=float(np.std(sm, ddof=1)) if len(sm) > 1 else 0.0)
            for nm, val in out[(rho, k)].items():
                put(L.tag, f'e8.rho{rho:g}.{k}.{nm}', val)
    return out


def e5_factories():
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC
    from xgboost import XGBClassifier
    return {
        'Logistic reg. (deployed)': LR,
        'Gradient boosting': lambda: GradientBoostingClassifier(random_state=0),
        'k-NN (k=25)': lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(25)),
        'Gaussian naive Bayes': lambda: GaussianNB(),
        'LightGBM': lambda: LGBMClassifier(random_state=0, verbose=-1),
        'SVM (RBF)': lambda: make_pipeline(StandardScaler(), SVC(probability=True, random_state=0)),
        'Extremely randomized trees': lambda: ExtraTreesClassifier(random_state=0),
        'MLP (64-32-16)': lambda: make_pipeline(StandardScaler(), MLPClassifier((64, 32, 16), max_iter=2000, random_state=0)),
        'XGBoost': lambda: XGBClassifier(random_state=0, eval_metric='logloss'),
        'Random forest': lambda: RandomForestClassifier(random_state=0),
    }


def run_e5(L, spread):
    fac = e5_factories()
    yp, _ = flip(L.y, 0.04, DSEED)
    yt = yp[L.te]
    Xtr, Xte = L.X[DEPLOYED].iloc[L.tr], L.X[DEPLOYED].iloc[L.te]
    preds = {n: fac[n]().fit(Xtr, yp[L.tr]).predict_proba(Xte)[:, 1] for n in E5NAMES}
    base = preds['Logistic reg. (deployed)']
    out = {}
    for n in E5NAMES:
        p = preds[n]
        out[n] = dict(auc=auc(yt, p), p=None if n == E5NAMES[0] else delong(yt, base, p)[2],
                      brier=float(np.mean((p - yt) ** 2)), acc=float(np.mean((p >= 0.5) == yt)))
    for n in E5NAMES:
        if n != E5NAMES[0] and not spread:
            continue
        v = []
        for s in SEEDS:
            ys = L.labels(0.04, s)
            pr = L.heldout(DEPLOYED, 0.04, s)[1] if n == E5NAMES[0] else \
                fac[n]().fit(Xtr, ys[L.tr]).predict_proba(Xte)[:, 1]
            v.append(auc(ys[L.te], pr))
        out[n]['seed_mean'] = float(np.mean(v))
        out[n]['seed_sd'] = float(np.std(v, ddof=1))
        log(f'{L.tag}: E5 20-seed spread done for {n}')
    maj = np.full(L.te.size, yp[L.tr].mean())
    out['Majority baseline'] = dict(auc=auc(yt, maj), p=None, brier=float(np.mean((maj - yt) ** 2)),
                                    acc=float(max(yt.mean(), 1 - yt.mean())))
    for n, o in out.items():
        for nm, val in o.items():
            put(L.tag, f'e5.{E5KEY[n]}.{nm}', val)
    return out


def run_models(tag, d, spread):
    X, y = design(d)
    L = Lab(tag, X, y)
    put(tag, 'design.n_features', len(DEPLOYED))
    rk = int(np.linalg.matrix_rank(StandardScaler().fit_transform(X[DEPLOYED])))
    put(tag, 'design.rank', rk)
    put(tag, 'design.n_dep', len(DEPLOYED) - rk)
    res = {}
    for nm, fn in (('e2', run_e2), ('e3', run_e3), ('e4', run_e4), ('e6', run_e6), ('e7', run_e7), ('e8', run_e8)):
        log(f'{tag}: {nm}')
        res[nm] = fn(L)
    log(f'{tag}: e5 (spread for all models: {spread})')
    res['e5'] = run_e5(L, spread)
    return res


# ============================================================================ saved outputs: do they reproduce?
SAVED_CMP = []


def cmp_saved(tag, what, saved, mine, k):
    if saved is None or (isinstance(saved, float) and np.isnan(saved)) or (isinstance(saved, str) and not saved.strip()):
        ok = mine is None
        saved = None
    elif mine is None:
        ok = False
    elif k == 'int':
        ok = int(saved) == int(mine)
    else:
        ok = abs(float(saved) - float(mine)) <= 0.5 * 10 ** (-k) + 1e-12
    SAVED_CMP.append(dict(dataset=tag, what=what, saved=saved, recomputed=mine, decimals=k, match=bool(ok)))
    return ok


def compare_saved(tag, res):
    S = SAVED[tag]
    t1 = pd.read_csv(os.path.join(S, 'e1_failure_budget.csv'))
    e1k = ['not_ready', 'fdo2', 'first_sweep', 'later_sweep', 'offsweep_fail', 'weans']
    for k, (_, r) in zip(e1k, t1.iterrows()):
        cmp_saved(tag, f'e1 {r["outcome"]}', int(r['n']), R[f'{tag}.e1.{k}'], 'int')
    t2 = pd.read_csv(os.path.join(S, 'e2_signal_location.csv'))
    for (k, name, _), (_, r) in zip(E2SETS, t2.iterrows()):
        assert r['feature_set'] == name
        cmp_saved(tag, f'e2 {name} auc_rho0', r['auc_rho0'], res['e2'][k]['rho0'], 3)
        cmp_saved(tag, f'e2 {name} auc_rho004_mean', r['auc_rho004_mean'], res['e2'][k]['mean'], 3)
        cmp_saved(tag, f'e2 {name} auc_rho004_sd', r['auc_rho004_sd'], res['e2'][k]['sd'], 3)
    t3 = pd.read_csv(os.path.join(S, 'e3_reserve_band.csv'))
    for _, r in t3.iterrows():
        o = res['e3'][min(RHOS, key=lambda x: abs(x - r['rho']))]
        cmp_saved(tag, f'e3 rho {r["rho"]:g} induced_rate', r['induced_rate'], o['induced'], 4)
        cmp_saved(tag, f'e3 rho {r["rho"]:g} cv_auc_mean', r['cv_auc_mean'], o['mean'], 3)
        cmp_saved(tag, f'e3 rho {r["rho"]:g} cv_auc_sd', r['cv_auc_sd'], o['sd'], 3)
        cmp_saved(tag, f'e3 rho {r["rho"]:g} auc_vs_clean_labels', r['auc_vs_clean_labels'], o['vs_clean'], 3)
    t4 = pd.read_csv(os.path.join(S, 'e4_noise_sweep.csv'))
    for _, r in t4.iterrows():
        o = res['e4'][(min(LAMS, key=lambda x: abs(x - r['lam'])), 0.04 if r['rho'] > 0 else 0.0)]
        cmp_saved(tag, f'e4 lam {r["lam"]:g} rho {r["rho"]:g} mean', r['cv_auc_mean'], o['mean'], 4)
        cmp_saved(tag, f'e4 lam {r["lam"]:g} rho {r["rho"]:g} sd', r['cv_auc_sd'], o['sd'], 4)
    t5 = pd.read_csv(os.path.join(S, 'e5_model_comparison.csv'))
    for _, r in t5.iterrows():
        o = res['e5'][r['model']]
        for col, kk in (('auc', 'auc'), ('delong_p_vs_lr', 'p'), ('brier', 'brier'), ('acc', 'acc')):
            cmp_saved(tag, f'e5 {r["model"]} {col}', r[col], o.get(kk), 3)
        if 'seed_mean' in o:
            cmp_saved(tag, f'e5 {r["model"]} seed_mean', r['seed_mean'], o['seed_mean'], 3)
            cmp_saved(tag, f'e5 {r["model"]} seed_sd', r['seed_sd'], o['seed_sd'], 3)
    h6 = json.load(open(os.path.join(S, 'e6_headline.json')))
    mine6 = res['e6'][0]
    ok6 = True
    for k, v in h6.items():
        if k in ('rho', 'reserve_seed'):
            continue
        if k == 'auc_ci95':
            ok6 &= cmp_saved(tag, 'e6 auc_ci95 lo', v[0], mine6['auc_ci95_lo'], 3)
            ok6 &= cmp_saved(tag, 'e6 auc_ci95 hi', v[1], mine6['auc_ci95_hi'], 3)
            continue
        kk = 'int' if isinstance(v, int) else (4 if k in ('test_positive_rate', 'cohort_positive_rate') else 3)
        ok6 &= cmp_saved(tag, f'e6 {k}', v, mine6[k], kk)
    put(tag, 'e6.equals_saved', bool(ok6))
    tc = pd.read_csv(os.path.join(S, 'e6_coefficients.csv'), index_col=0)
    okc = True
    for k, r in tc.iterrows():
        okc &= cmp_saved(tag, f'e6 coef {k}', r['std_coef'], float(res['e6'][1][k]), 4)
    put(tag, 'coef.equals_saved', bool(okc))
    put(tag, 'coef.saved_order_equals_recomputed', list(tc.index) == list(res['e6'][1].abs().sort_values(ascending=False).index))
    t7 = pd.read_csv(os.path.join(S, 'e7_ablation.csv'))
    for _, r in t7.iterrows():
        o = res['e7'][(r['ards_descriptor'], 0.04 if r['rho'] > 0 else 0.0)]
        for col, kk in (('demographics_only', 'demo'), ('plus_trial_response', 'plus'), ('delta', 'delta')):
            cmp_saved(tag, f'e7 {r["ards_descriptor"]} rho {r["rho"]:g} {col}', r[col], o[kk], 3)
    t8 = pd.read_csv(os.path.join(S, 'e8_boundary.csv'))
    bk = {name: k for k, name, _ in E8VAR}
    for _, r in t8.iterrows():
        o = res['e8'][(min((0.0, 0.04, 0.10), key=lambda x: abs(x - r['rho'])), bk[r['boundary']])]
        for col, kk in (('held_out_auc', 'auc'), ('delong_p_vs_deployed', 'p'), ('seed_mean', 'seed_mean'),
                        ('seed_sd', 'seed_sd')):
            cmp_saved(tag, f'e8 rho {r["rho"]:g} {r["boundary"]} {col}', r[col], o[kk], 3)
    put(tag, 'saved.e6_headline.sha8', sha256(os.path.join(S, 'e6_headline.json'))[:8])
    put(tag, 'saved.e6_coefficients.sha8', sha256(os.path.join(S, 'e6_coefficients.csv'))[:8])


# ============================================================================ reported values (from the task text)
REPORTED = []


def rep(agent, item, value, key, prec):
    REPORTED.append(dict(agent=agent, item=item, reported=value, key=key, prec=prec))


def pair(agent, item, v22, v2, key, prec):
    p22, p2 = prec if isinstance(prec, tuple) else (prec, prec)
    if v22 is not None:
        rep(agent, item + ' [v2.2]', v22, 'v22.' + key, p22)
    if v2 is not None:
        rep(agent, item + ' [v2]', v2, 'v2.' + key, p2)


def reported_values():
    A = 'c1_after'
    pair(A, '1 PaCO2 rises at first sweep step, share %', 100.0, 97.8, 'dir.paco2_pct_rise', 1)
    pair(A, '1 PaCO2 rises, n', 5000, 4888, 'dir.paco2_n_rise', 'int')
    pair(A, '1 PaCO2 falls, n', 0, 112, 'dir.paco2_n_fall', 'int')
    pair(A, '1 PaCO2 change median', 0.430, 0.321, 'dir.paco2_median', 3)
    pair(A, '1 PaCO2 change q25', 0.364, 0.183, 'dir.paco2_q25', 3)
    pair(A, '1 PaCO2 change q75', 0.500, 0.434, 'dir.paco2_q75', 3)
    pair(A, '1 RR rises, n', 5000, 5000, 'dir.rr_n_rise', 'int')
    pair(A, '1 RR unchanged, n', 0, 0, 'dir.rr_n_zero', 'int')
    pair(A, '1 RR falls, n', 0, 0, 'dir.rr_n_fall', 'int')
    pair(A, '1 RR change median', 0.441, 0.487, 'dir.rr_median', 3)
    pair(A, '1 pH falls, share %', 100.0, 97.8, 'dir.ph_pct_fall', 1)
    pair(A, '1 pH rises, share %', None, 2.2, 'dir.ph_pct_rise', 1)
    pair(A, '1 pH change median', -0.0042, -0.0032, 'dir.ph_median', 4)
    pair(A, '2 sg_75pct PaO2 > 700 mmHg, n', 0, 0, 'sg75_pao2.n_gt700', 'int')
    pair(A, '2 sg_75pct PaO2 median', 105.0, 85.0, 'sg75_pao2.median', 1)
    pair(A, '2 sg_75pct PaO2 max', 142.8, 98.0, 'sg75_pao2.max', 1)
    pair(A, '2 sg_75pct PaO2 min', 73.7, 64.5, 'sg75_pao2.min', 1)
    pair(A, '3 full-support PaCO2 min', 38.43, 38.03, 'fs_paco2.min', 2)
    pair(A, '3 full-support PaCO2 max', 41.05, 41.40, 'fs_paco2.max', 2)
    rep(A, '3 full-support PaCO2 exact max [v2.2]', 41.046, 'v22.fs_paco2.max', 3)
    rep(A, '3 full-support PaCO2 max at 1 dp [v2.2]', 41.0, 'v22.fs_paco2.max', 1)
    pair(A, '3 full-support PaCO2 median', 39.96, 40.18, 'fs_paco2.median', 2)
    pair(A, '3 PaO2 min over the 13 protocol steps', 59.73, 57.62, 'pao2_13.min', 2)
    pair(A, '3 step of that minimum', 'trial_15min', 'sg_0pct', 'pao2_13.min_step', 'str')
    pair(A, '3 PaO2 max over the 13 protocol steps', 167.42, 115.44, 'pao2_13.max', 2)
    pair(A, '3 step of that maximum', 'bf_4_0L', 'bf_4_0L', 'pao2_13.max_step', 'str')
    pair(A, '3 PaO2 min, 13 steps + final', 59.73, 53.09, 'pao2_13f.min', 2)
    pair(A, '3 location of that minimum', 'trial_15min', 'final', 'pao2_13f.min_step', 'str')
    rep(A, '3 final (post-decannulation) PaO2 min [v2.2]', 59.82, 'v22.pao2.final_min', 2)
    pair(A, '3 PaO2 min incl. baseline and final', 58.61, 52.50, 'pao2_all.min', 2)
    pair(A, '3 location of that minimum', 'baseline', 'baseline', 'pao2_all.min_step', 'str')
    pair(A, '3 PaO2 max incl. baseline and final', 167.42, 115.44, 'pao2_all.max', 2)
    pair(A, '4 distinct off-sweep PaO2 (4 decimals)', 4971, 4951, 'offsweep.n_distinct_4dp', 'int')
    pair(A, '4 distinct off-sweep PaO2 (unrounded)', 5000, 5000, 'offsweep.n_distinct_exact', 'int')
    pair(A, '5 gas-off gap at 120 min, median', 0.0026, 7.169, 'gap120.median', (4, 3))
    pair(A, '5 gas-off gap at 120 min, q25', -0.0004, 6.877, 'gap120.q25', (4, 3))
    pair(A, '5 gas-off gap at 120 min, q75', 0.0038, 7.420, 'gap120.q75', (4, 3))
    pair(A, '5 gas-off gap at 120 min, min', -0.0192, 6.142, 'gap120.min', (4, 3))
    pair(A, '5 gas-off gap at 120 min, max', 0.0098, 8.142, 'gap120.max', (4, 3))
    pair(A, '5 gas-off gap at 120 min, positive n', 3665, 5000, 'gap120.n_pos', 'int')
    rep(A, '5 gas-off gap at 120 min, positive % [v2.2]', 73.3, 'v22.gap120.pct_pos', 1)
    pair(A, '5 max |gap| over the 4 checkpoints', 0.0519, 8.142, 'gap4.absmax', (4, 3))
    pair(A, '5 checkpoint (min) of that max', 15, 120, 'gap4.absmax_checkpoint', 'int')
    rep(A, '5 signed value of that max [v2.2]', -0.0519, 'v22.gap4.absmax_signed', 4)
    rep(A, '5 signed range over 4 checkpoints, min [v2.2]', -0.0519, 'v22.gap4.signed_min', 4)
    rep(A, '5 signed range over 4 checkpoints, max [v2.2]', 0.0175, 'v22.gap4.signed_max', 4)
    rep(A, '5 patients positive at all 4 checkpoints [v2]', 5000, 'v2.gap4.n_pos_all4', 'int')
    pair(A, '5 per-patient max |gap|, median', 0.0057, 7.176, 'gap4.pp_median', (4, 3))
    pair(A, '5 per-patient max |gap|, p99', 0.031, 7.891, 'gap4.pp_p99', 3)
    pair(A, '5 patients with per-patient max |gap| > 0.05', 3, 5000, 'gap4.pp_n_gt_005', 'int')
    for k, v in enumerate(sorted([98.44, 91.75, 93.25])):
        rep(A, f'5 off-sweep PaO2 of those 3 patients, sorted #{k + 1} [v2.2]', v, f'v22.gap4.pp_gt005_offsweep_sorted{k}', 2)
    pair(A, '6 both COPD and fibrosis engine conditions', 266, 266, 'copdfib.n_both_pulse', 'int')
    pair(A, '6 COPD', 1435, 1435, 'copdfib.n_copd', 'int')
    pair(A, '6 fibrosis', 904, 904, 'copdfib.n_fib', 'int')
    pair(A, '7 pH min over the 13 steps', 7.372, 7.387, 'ph13.min', 3)
    pair(A, '7 pH max over the 13 steps', 7.431, 7.436, 'ph13.max', 3)
    pair(A, '7 step of the pH minimum', 'trial_120min', 'trial_120min', 'ph13.min_step', 'str')
    pair(A, '7 RR min over the 13 steps', 9.55, 9.06, 'rr13.min', 2)
    pair(A, '7 RR max over the 13 steps', 23.44, 22.56, 'rr13.max', 2)
    rep(A, '7 RR max incl. baseline and final [v2]', 24.0, 'v2.rrall.max', 1)
    rep(A, '7 RR max incl. baseline and final [v2.2]', 23.44, 'v22.rrall.max', 2)
    rep(A, '7 RR min incl. baseline and final [v2.2]', 9.55, 'v22.rrall.min', 2)
    pair(A, '7 readings with pH < 7.25 or RR > 28, 13 steps', 0, 0, 'bad.n_readings_13', 'int')
    pair(A, '7 such readings incl. baseline and final', 0, 0, 'bad.n_readings_all', 'int')
    pair(A, '7 patients with such a reading', 0, 0, 'bad.n_patients', 'int')
    pair(A, '7 label reading (trial_120min) min pH', 7.372, 7.387, 'label.min_ph', 3)
    pair(A, '7 label reading (trial_120min) max RR', 23.44, 22.56, 'label.max_rr', 2)
    pair(A, '8 populated bf_* levels', 'bf_4_0L', 'bf_4_0L', 'flow.bf_populated', 'str')
    pair(A, '8 blood_flow_L_min values', '4.0', '4.0', 'flow.blood_flow_values', 'str')
    pair(A, '9 success rate', 0.7924, 0.8004, 'succ.rate', 4)
    pair(A, '9 successes, n', 3962, 4002, 'succ.n_success', 'int')
    pair(A, '9 success with COPD', 0.5505, 0.6899, 'succ.copd', 4)
    pair(A, '9 n with COPD', 1435, 1435, 'succ.n_copd', 'int')
    pair(A, '9 success without COPD', 0.8898, 0.8449, 'succ.nocopd', 4)
    pair(A, '9 n without COPD', 3565, 3565, 'succ.n_nocopd', 'int')
    pair(A, '9 success, slow class', 0.4848, 0.2490, 'succ.slow', 4)
    pair(A, '9 n slow', 988, 988, 'succ.n_slow', 'int')
    pair(A, '9 success, medium class', 0.6768, 0.8436, 'succ.medium', 4)
    pair(A, '9 n medium', 1637, 1637, 'succ.n_medium', 'int')
    pair(A, '9 success, fast class', 1.000, 1.000, 'succ.fast', 3)
    pair(A, '9 n fast', 2375, 2375, 'succ.n_fast', 'int')
    pair(A, '9 entry severity min', 0.0725, 0.052, 'entry.min', (4, 3))
    pair(A, '9 entry severity q25', 0.179, 0.1285, 'entry.q25', (3, 4))
    pair(A, '9 entry severity median', 0.2325, 0.171, 'entry.median', (4, 3))
    pair(A, '9 entry severity q75', 0.2925, 0.2435, 'entry.q75', 4)
    pair(A, '9 entry severity max', 0.3985, 0.3935, 'entry.max', 4)
    pair(A, '9 entry severity q05', 0.116, 0.080, 'entry.q05', 3)
    pair(A, '9 entry severity q95', 0.3625, 0.3505, 'entry.q95', 4)
    pair(A, '9 entry severity share <= 0.20, %', 34.2, 62.8, 'entry.pct_le_020', 1)
    pair(A, '9 failures, n', 1038, 998, 'succ.n_fail', 'int')
    pair(A, '9 failures whose reason is the off-sweep PaO2 criterion', 1038, 998, 'succ.n_fail_offsweep_reason', 'int')
    pair(A, 'extra full-support RR min', 9.55, 9.06, 'fs_rr.min', 2)
    pair(A, 'extra full-support RR median', 13.45, 11.81, 'fs_rr.median', 2)
    pair(A, 'extra full-support RR < 2 (apnoea), n', 0, 0, 'fs_rr.n_lt2', 'int')
    pair(A, 'extra median PaO2 at full support (bf_4_0L)', 126.2, 98.0, 'fdo2wean.median_fs_pao2', 1)
    pair(A, 'extra median PaO2 after FdO2 wean (fdo2_21pct)', 103.1, 82.9, 'fdo2wean.median_pre_pao2', 1)
    pair(A, 'extra median per-patient PaO2 ratio fdo2_21pct / bf_4_0L', 0.823, 0.845, 'fdo2wean.median_ratio', 3)
    pair(A, 'extra off-sweep PaO2 min', 59.86, 57.69, 'offsweep.min', 2)
    pair(A, 'extra off-sweep PaO2 median', 89.33, 80.72, 'offsweep.median', 2)
    pair(A, 'extra off-sweep PaO2 max', 131.26, 94.85, 'offsweep.max', 2)
    pair(A, 'provenance sha256 prefix', '5e2abb25', '1962d15e', 'prov.sha8', 'str')
    pair(A, 'provenance sha256 = manifest', True, True, 'prov.sha_match', 'bool')
    rep(A, 'problem 7: entry severity median, slow [v2.2]', 0.305, 'v22.entry.median_slow', 3)
    rep(A, 'problem 7: entry severity median, medium [v2.2]', 0.280, 'v22.entry.median_medium', 3)
    rep(A, 'problem 7: entry severity median, fast [v2.2]', 0.190, 'v22.entry.median_fast', 3)

    F = 'figures'
    rep(F, 'Fig 1a PaCO2 rising, % [v2.2]', 100.0, 'v22.dir.paco2_pct_rise', 1)
    rep(F, 'Fig 1a PaCO2 rising, n [v2.2]', 5000, 'v22.dir.paco2_n_rise', 'int')
    rep(F, 'Fig 1a PaCO2 rising, % [v2]', 97.8, 'v2.dir.paco2_pct_rise', 1)
    rep(F, 'Fig 1a PaCO2 rising, n [v2]', 4888, 'v2.dir.paco2_n_rise', 'int')
    rep(F, 'Fig 1a median change [v2.2]', 0.43, 'v22.dir.paco2_median', 2)
    rep(F, 'Fig 1a IQR low [v2.2]', 0.36, 'v22.dir.paco2_q25', 2)
    rep(F, 'Fig 1a IQR high [v2.2]', 0.50, 'v22.dir.paco2_q75', 2)
    rep(F, 'Fig 1a range low [v2.2]', 0.02, 'v22.dir.paco2_min', 2)
    rep(F, 'Fig 1a range high [v2.2]', 1.32, 'v22.dir.paco2_max', 2)
    rep(F, 'Fig 1a median change [v2]', 0.32, 'v2.dir.paco2_median', 2)
    rep(F, 'Fig 1a v1 cohort rising, %', 0.6, 'v1.paco2_pct_rise', 1)
    rep(F, 'Fig 1a v1 cohort rising, n', 25, 'v1.paco2_n_rise', 'int')
    rep(F, 'Fig 1a v1 cohort n', 3957, 'v1.n', 'int')
    rep(F, 'Fig 1a v1 cohort median change', -9.3, 'v1.paco2_median', 1)
    rep(F, 'Fig 1b PaO2 > 700 at first sweep step, % [v2.2]', 0.0, 'v22.sg75_pao2.pct_gt700', 1)
    rep(F, 'Fig 1b PaO2 > 700, n [v2.2]', 0, 'v22.sg75_pao2.n_gt700', 'int')
    rep(F, 'Fig 1b PaO2 > 700, % [v2]', 0.0, 'v2.sg75_pao2.pct_gt700', 1)
    rep(F, 'Fig 1b median [v2.2]', 105.0, 'v22.sg75_pao2.median', 1)
    rep(F, 'Fig 1b IQR low [v2.2]', 87.3, 'v22.sg75_pao2.q25', 1)
    rep(F, 'Fig 1b IQR high [v2.2]', 118.7, 'v22.sg75_pao2.q75', 1)
    rep(F, 'Fig 1b range low [v2.2]', 73.7, 'v22.sg75_pao2.min', 1)
    rep(F, 'Fig 1b range high [v2.2]', 142.8, 'v22.sg75_pao2.max', 1)
    rep(F, 'Fig 1b median [v2]', 85.0, 'v2.sg75_pao2.median', 1)
    rep(F, 'Fig 1b max [v2]', 98.0, 'v2.sg75_pao2.max', 1)
    rep(F, 'Fig 1b v1 cohort > 700, %', 56.6, 'v1.sg75_pct_gt700', 1)
    rep(F, 'Fig 1b v1 cohort > 700, n', 2239, 'v1.sg75_n_gt700', 'int')
    rep(F, 'Fig 1b v1 cohort median', 788.8, 'v1.sg75_median', 1)
    rep(F, 'Fig 1b v1 cohort max', 4433.8, 'v1.sg75_max', 1)
    rep(F, 'Fig 1b caption PO2 of humidified 100% O2 (= manifest membrane_po2_slope)', 713, 'const.pio2_100', 'int')
    rep(F, 'Fig 1c standard files: distinct values per severity, min over severities', 2, 'pilot.standard.min_distinct', 'int')
    rep(F, 'Fig 1c standard files: distinct values per severity, max over severities', 2, 'pilot.standard.max_distinct', 'int')
    rep(F, 'Fig 1c standard files: one value per sex within each severity (max distinct)', 1, 'pilot.standard.max_distinct_within_sex', 'int')
    rep(F, 'Fig 1c standard files: distinct overall', 16, 'pilot.standard.total_distinct', 'int')
    rep(F, 'Fig 1c standard files: n', 200, 'pilot.standard.n', 'int')
    rep(F, 'Fig 1c own profile v2.2 Pilot A: distinct per severity, min', 25, 'pilot.v22.min_distinct', 'int')
    rep(F, 'Fig 1c own profile v2.2 Pilot A: distinct per severity, max', 25, 'pilot.v22.max_distinct', 'int')
    rep(F, 'Fig 1c own profile v2.2 Pilot A: distinct overall', 200, 'pilot.v22.total_distinct', 'int')
    rep(F, 'Fig 1c own profile v2 Pilot A: distinct per severity, min', 25, 'pilot.v2.min_distinct', 'int')
    rep(F, 'Fig 1c problem: standard-file pilot generator', 'c2ecaaf2', 'pilot.standard.generator8', 'str')
    rep(F, 'Fig 1c problem: standard-file pilot patient FiO2 (room air)', 0.21, 'pilot.standard.fio2', 2)
    rep(F, 'Fig 1c problem: standard-file pilot has a gas-off refresh column', False, 'pilot.standard.has_refresh_col', 'bool')
    rep(F, 'Fig 1c problem: v2.2 Pilot A generator', 'cad1829b', 'pilot.v22.generator8', 'str')
    rep(F, 'Fig 1c problem: v2.2 Pilot A FiO2 read back (min)', 0.30, 'pilot.v22.fio2_readback_min', 2)
    rep(F, 'Fig 1c problem: v2.2 Pilot A gas-off refresh, s', 60, 'pilot.v22.refresh_s', 'int')
    rep(F, 'Fig 2 CV AUC at rho 0.04, mean [v2.2]', 0.926, 'v22.e3.0.04.cv_mean', 3)
    rep(F, 'Fig 2 CV AUC at rho 0.04, SD [v2.2]', 0.005, 'v22.e3.0.04.cv_sd', 3)
    rep(F, 'Fig 2 CV AUC at rho 0.04, mean [v2]', 0.923, 'v2.e3.0.04.cv_mean', 3)
    rep(F, 'Fig 2 CV AUC at rho 0.04, SD [v2]', 0.004, 'v2.e3.0.04.cv_sd', 3)
    rep(F, 'Fig 2 CV AUC at rho 0 [v2.2]', 1.000, 'v22.e3.cv_mean_first', 3)
    rep(F, 'Fig 2 CV AUC at rho 0.15 [v2.2]', 0.776, 'v22.e3.cv_mean_last', 3)
    rep(F, 'Fig 2 CV AUC at rho 0 [v2]', 1.000, 'v2.e3.cv_mean_first', 3)
    rep(F, 'Fig 2 CV AUC at rho 0.15 [v2]', 0.771, 'v2.e3.cv_mean_last', 3)
    rep(F, 'Fig 2 AUC vs labels without reserve, min over rho [v2.2]', 0.998, 'v22.e3.vs_clean_min', 3)
    rep(F, 'Fig 2 AUC vs labels without reserve, max over rho [v2.2]', 1.000, 'v22.e3.vs_clean_max', 3)
    rep(F, 'Fig 2 AUC vs labels without reserve at rho 0.04 [v2.2]', 0.999, 'v22.e3.0.04.vs_clean', 3)
    rep(F, 'Fig 2 AUC vs labels without reserve, min [v2]', 0.998, 'v2.e3.vs_clean_min', 3)
    rep(F, 'Fig 2 AUC vs labels without reserve, max [v2]', 1.000, 'v2.e3.vs_clean_max', 3)
    rep(F, 'Fig 2 AUC vs labels without reserve at rho 0.04 [v2]', 0.999, 'v2.e3.0.04.vs_clean', 3)
    rep(F, 'Fig 3 CV AUC lambda 0, rho 0 [v2.2]', 0.9997, 'v22.e4.lam0.rho0.mean', 4)
    rep(F, 'Fig 3 CV AUC lambda 2, rho 0 [v2.2]', 0.9944, 'v22.e4.lam2.rho0.mean', 4)
    rep(F, 'Fig 3 end label lambda 2, rho 0 [v2.2]', 0.994, 'v22.e4.lam2.rho0.mean', 3)
    rep(F, 'Fig 3 CV AUC lambda 0, rho 0.04 [v2.2]', 0.9259, 'v22.e4.lam0.rho0.04.mean', 4)
    rep(F, 'Fig 3 CV AUC lambda 2, rho 0.04 [v2.2]', 0.9194, 'v22.e4.lam2.rho0.04.mean', 4)
    rep(F, 'Fig 3 end label lambda 2, rho 0.04 [v2.2]', 0.919, 'v22.e4.lam2.rho0.04.mean', 3)
    rep(F, 'Fig 3 CV AUC lambda 0, rho 0 [v2]', 0.9998, 'v2.e4.lam0.rho0.mean', 4)
    rep(F, 'Fig 3 CV AUC lambda 2, rho 0 [v2]', 0.9915, 'v2.e4.lam2.rho0.mean', 4)
    rep(F, 'Fig 3 CV AUC lambda 0, rho 0.04 [v2]', 0.9232, 'v2.e4.lam0.rho0.04.mean', 4)
    rep(F, 'Fig 3 CV AUC lambda 2, rho 0.04 [v2]', 0.9139, 'v2.e4.lam2.rho0.04.mean', 4)
    rep(F, 'Fig 3 max SD at rho 0 [v2.2] (error bars invisible)', 0.0006, 'v22.e4.max_sd_rho0', 4)
    rep(F, 'Fig 4 Brier, 3 dp [v2.2]', 0.040, 'v22.e6.brier', 3)
    rep(F, 'Fig 4 Brier, 5 dp [v2.2]', 0.03962, 'v22.e6.brier', 5)
    rep(F, 'Fig 4 held-out n [v2.2]', 1000, 'v22.e6.n_test', 'int')
    rep(F, 'Fig 4 held-out positive rate [v2.2]', 0.779, 'v22.e6.test_positive_rate', 3)
    rep(F, 'Fig 4 AUC, 3 dp [v2.2]', 0.951, 'v22.e6.auc', 3)
    rep(F, 'Fig 4 AUC, 5 dp [v2.2]', 0.95101, 'v22.e6.auc', 5)
    rep(F, 'Fig 4 ECE, 10 quantile bins [v2.2]', 0.0459, 'v22.e6.ece', 4)
    rep(F, 'Fig 4 Brier [v2]', 0.046, 'v2.e6.brier', 3)
    rep(F, 'Fig 4 held-out n [v2]', 1000, 'v2.e6.n_test', 'int')
    rep(F, 'Fig 4 held-out positive rate [v2]', 0.787, 'v2.e6.test_positive_rate', 3)
    rep(F, 'Fig 4 AUC [v2]', 0.938, 'v2.e6.auc', 3)
    rep(F, 'Fig 4 ECE [v2]', 0.0486, 'v2.e6.ece', 4)
    bins = [(0.020, 0.05), (0.150, 0.04), (0.704, 0.86), (0.917, 0.99), (0.949, 0.99), (0.962, 0.95), (0.969, 0.98),
            (0.975, 0.98), (0.981, 0.96), (0.988, 0.99)]
    for i, (mp, ob) in enumerate(bins):
        rep(F, f'Fig 4 bin {i + 1} mean predicted [v2.2]', mp, f'v22.e6.bin{i + 1}.mean_pred', 3)
        rep(F, f'Fig 4 bin {i + 1} observed [v2.2]', ob, f'v22.e6.bin{i + 1}.obs', 2)
    rep(F, 'Fig 4 bins of 100 patients each, min n [v2.2]', 100, 'v22.e6.bin_n_min', 'int')
    rep(F, 'E6 saved e6_headline.json sha256 prefix', 'a925ce9a', 'v22.saved.e6_headline.sha8', 'str')
    rep(F, 'E6 saved e6_coefficients.csv sha256 prefix', 'd301065c', 'v22.saved.e6_coefficients.sha8', 'str')
    rep(F, 'E6 recomputed headline equals saved e6_headline.json', True, 'v22.e6.equals_saved', 'bool')
    rep(F, 'E6 recomputed coefficients equal saved e6_coefficients.csv', True, 'v22.coef.equals_saved', 'bool')
    rep(F, 'problem 4: logistic regression 20-seed held-out mean [v2.2]', 0.927, 'v22.e5.lr.seed_mean', 3)
    rep(F, 'problem 4: logistic regression 20-seed held-out SD [v2.2]', 0.011, 'v22.e5.lr.seed_sd', 3)

    C = 'c2'
    e1v = [('not_ready', 0, 0), ('fdo2', 0, 0), ('first_sweep', 0, 0), ('later_sweep', 0, 0),
           ('offsweep_fail', 1038, 998), ('weans', 3962, 4002)]
    for k, a, b in e1v:
        pair(C, f'e1 {k}, n', a, b, f'e1.{k}', 'int')
    e2v = {'demo': ((0.969, 0.902, 0.005), (0.961, 0.888, 0.006)), 'fs': ((0.999, 0.926, 0.005), (0.999, 0.922, 0.005)),
           'pre': ((1.000, 0.926, 0.005), (1.000, 0.923, 0.005)), 'sw': ((1.000, 0.926, 0.005), (1.000, 0.922, 0.005)),
           'dl': ((0.999, 0.921, 0.006), (0.999, 0.919, 0.006)), 'deployed': ((1.000, 0.926, 0.005), (1.000, 0.923, 0.004))}
    for k, (a, b) in e2v.items():
        for i, nm in enumerate(('rho0', 'rho004_mean', 'rho004_sd')):
            pair(C, f'e2 {k} {nm}', a[i], b[i], f'e2.{k}.{nm}', 3)
    e3v = {0.0: ((1.000, 0.000, 1.000), (1.000, 0.000, 1.000)), 0.02: ((0.961, 0.004, 0.999), (0.959, 0.004, 0.999)),
           0.04: ((0.926, 0.005, 0.999), (0.923, 0.004, 0.999)), 0.05: ((0.910, 0.005, 0.999), (0.906, 0.005, 0.999)),
           0.08: ((0.865, 0.007, 0.999), (0.861, 0.007, 0.998)), 0.10: ((0.838, 0.009, 0.999), (0.833, 0.008, 0.998)),
           0.15: ((0.776, 0.007, 0.998), (0.771, 0.007, 0.998))}
    for rho, (a, b) in e3v.items():
        for i, nm in enumerate(('cv_mean', 'cv_sd', 'vs_clean')):
            pair(C, f'e3 rho {rho:g} {nm}', a[i], b[i], f'e3.{rho:g}.{nm}', 3)
    e4v = {0.0: ((0.9997, 0.9259), (0.9998, 0.9232)), 0.25: ((0.9995, 0.9253), (0.9991, 0.9212)),
           0.5: ((0.9991, 0.9244), (0.9985, 0.9207)), 1.0: ((0.9978, 0.9222), (0.9969, 0.9191)),
           1.5: ((0.9962, 0.9207), (0.9945, 0.9167)), 2.0: ((0.9944, 0.9194), (0.9915, 0.9139))}
    for lam, (a, b) in e4v.items():
        pair(C, f'e4 lambda {lam:g} rho 0 mean', a[0], b[0], f'e4.lam{lam:g}.rho0.mean', 4)
        pair(C, f'e4 lambda {lam:g} rho 0.04 mean', a[1], b[1], f'e4.lam{lam:g}.rho0.04.mean', 4)
    e5v = {'lr': ((0.951, None, 0.927, 0.011), (0.938, None, 0.923, 0.010)),
           'svm': ((0.947, 0.656, 0.930, 0.009), (0.935, 0.633, 0.925, 0.014)),
           'rf': ((0.947, 0.518, 0.930, 0.010), (0.939, 0.923, 0.925, 0.013)),
           'gb': ((0.946, 0.526, 0.927, 0.011), (0.933, 0.382, 0.923, 0.013)),
           'lgbm': ((0.946, 0.496, 0.929, 0.010), (0.927, 0.141, 0.922, 0.012)),
           'et': ((0.946, 0.475, 0.931, 0.011), (0.939, 0.936, 0.924, 0.013)),
           'xgb': ((0.945, 0.487, 0.929, 0.010), (0.938, 0.987, 0.923, 0.014)),
           'knn': ((0.944, 0.231, 0.927, 0.012), (0.923, 0.009, 0.917, 0.013)),
           'gnb': ((0.938, 0.024, 0.920, 0.013), (0.935, 0.538, 0.918, 0.013)),
           'mlp': ((0.928, 0.023, 0.915, 0.010), (0.911, 0.002, 0.913, 0.013))}
    for k, (a, b) in e5v.items():
        for i, nm in enumerate(('auc', 'p', 'seed_mean', 'seed_sd')):
            # v2 seed spreads of the nine non-deployed models are not refitted here (seed 3010 only)
            bb = b[i] if (k == 'lr' or nm in ('auc', 'p')) else None
            pair(C, f'e5 {k} {nm}', a[i], bb, f'e5.{k}.{nm}', 3)
    pair(C, 'e5 majority baseline auc', 0.5, 0.5, 'e5.majority.auc', 3)
    e6v = [('n_train', 4000, 4000, 'int'), ('n_test', 1000, 1000, 'int'), ('test_positive_rate', 0.779, 0.787, 3),
           ('cohort_positive_rate', 0.7924, 0.8004, 4), ('auc', 0.951, 0.938, 3), ('auc_ci95_lo', 0.927, 0.913, 3),
           ('auc_ci95_hi', 0.970, 0.962, 3), ('brier', 0.040, 0.046, 3), ('acc_at_0_5', 0.961, 0.951, 3),
           ('youden_threshold', 0.611, 0.731, 3), ('recall_wean', 0.985, 0.986, 3), ('recall_fail', 0.878, 0.822, 3),
           ('TP', 767, 776, 'int'), ('TN', 194, 175, 'int'), ('FP', 27, 38, 'int'), ('FN', 12, 11, 'int'),
           ('false_go_share_of_true_failures', 0.122, 0.178, 3), ('n_perturbed_in_test', 29, 35, 'int'),
           ('share_of_errors_from_perturbed', 0.718, 0.694, 3), ('error_rate_perturbed', 0.966, 0.971, 3),
           ('error_rate_clean', 0.011, 0.016, 3), ('false_go_from_perturbed', 21, 24, 'int'),
           ('acc_vs_clean_labels', 0.988, 0.984, 3)]
    for k, a, b, pr in e6v:
        pair(C, f'e6 {k}', a, b, f'e6.{k}', pr)
    cv = {'pre_hr': (-1.787, -1.2889), 'sw_hr': (-1.7771, -1.2807), 'sw_pao2': (-1.1389, -0.8086),
          'pre_pao2': (-1.1257, -0.8654), 'd_pao2': (-1.0255, 0.2905), 'sw_spo2': (0.7034, 1.1114),
          'pre_spo2': (0.6824, 0.974), 'ards_severity': (-0.5842, -0.124), 'bsa': (-0.5482, 0.4964),
          'has_copd': (-0.4621, 0.065), 'd_ph': (0.3252, -0.8513), 'd_paco2': (-0.2779, 0.9018),
          'd_spo2': (0.2364, 1.6705)}
    for k, (a, b) in cv.items():
        pair(C, f'e6 standardised coefficient {k}', a, b, f'coef.{k}', 4)
    e7v = {('included', 0.0): ((0.969, 1.000, 0.031), (0.961, 1.000, 0.039)),
           ('included', 0.04): ((0.902, 0.926, 0.024), (0.888, 0.923, 0.035)),
           ('excluded', 0.0): ((0.868, 1.000, 0.131), (0.897, 1.000, 0.103)),
           ('excluded', 0.04): ((0.812, 0.926, 0.114), (0.835, 0.923, 0.088))}
    for (ards, rho), (a, b) in e7v.items():
        for i, nm in enumerate(('demo', 'plus', 'delta')):
            pair(C, f'e7 ARDS {ards} rho {rho:g} {nm}', a[i], b[i], f'e7.{ards}.rho{rho:g}.{nm}', 3)
    e8v = {(0.0, 'fs'): ((1.000, 0.109, 1.000, 0.000), (1.000, 0.790, 1.000, 0.000)),
           (0.0, 'fdo2'): ((1.000, 0.323, 1.000, 0.000), (1.000, 0.284, 1.000, 0.000)),
           (0.0, 'deployed'): ((1.000, None, 1.000, 0.000), (1.000, None, 1.000, 0.000)),
           (0.04, 'fs'): ((0.950, 0.746, 0.928, 0.012), (0.935, 0.260, 0.922, 0.010)),
           (0.04, 'fdo2'): ((0.948, 0.232, 0.928, 0.011), (0.935, 0.307, 0.923, 0.010)),
           (0.04, 'deployed'): ((0.951, None, 0.927, 0.011), (0.938, None, 0.923, 0.010)),
           (0.1, 'fs'): ((0.872, 0.490, 0.840, 0.014), (0.839, 0.692, 0.828, 0.014)),
           (0.1, 'fdo2'): ((0.871, 0.331, 0.840, 0.014), (0.843, 0.261, 0.828, 0.015)),
           (0.1, 'deployed'): ((0.874, None, 0.839, 0.013), (0.837, None, 0.829, 0.013))}
    for (rho, k), (a, b) in e8v.items():
        for i, nm in enumerate(('auc', 'p', 'seed_mean', 'seed_sd')):
            pair(C, f'e8 rho {rho:g} {k} {nm}', a[i], b[i], f'e8.rho{rho:g}.{k}.{nm}', 3)
    pair(C, 'check deployed n features', 29, 29, 'design.n_features', 'int')
    pair(C, 'check deployed design rank (standardised)', 22, 22, 'design.rank', 'int')
    pair(C, 'check exact linear dependencies', 7, 7, 'design.n_dep', 'int')
    pair(C, 'check seed 3010 induced flip rate', 0.0376, 0.0376, 'seeds.s3010_induced', 4)
    pair(C, 'check seed 3010 CV AUC at rho 0.04', 0.9303, 0.9313, 'seeds.s3010_cv', 4)
    pair(C, 'check seed 3010 rank among 20 (1 = highest)', 6, 1, 'seeds.s3010_rank', 'int')
    pair(C, 'check 20-seed CV AUC mean', 0.9263, 0.9231, 'seeds.mean', 4)
    pair(C, 'check 20-seed CV AUC SD', 0.0046, 0.0039, 'seeds.sd', 4)
    pair(C, 'check 20-seed CV AUC min', 0.9183, 0.9165, 'seeds.min', 4)
    pair(C, 'check 20-seed CV AUC max', 0.9347, 0.9313, 'seeds.max', 4)
    pair(C, 'check best seed', 3016, None, 'seeds.best_seed', 'int')
    pair(C, 'check E6 ECE (10 quantile bins)', 0.0459, 0.0486, 'e6.ece', 4)
    uv = {'bf_4_0L_spo2': (0.9931, 0.9856), 'bf_4_0L_pao2': (0.9938, 0.9871), 'bf_4_0L_paco2': (0.8436, 0.9139),
          'bf_4_0L_ph': (0.8437, 0.9139), 'bf_4_0L_map': (0.9330, 0.8422), 'bf_4_0L_hr': (0.9983, 0.9982),
          'bf_4_0L_rr': (0.9632, 0.9890), 'fdo2_21pct_spo2': (0.9985, 0.9996), 'fdo2_21pct_pao2': (0.9987, 0.9997),
          'fdo2_21pct_paco2': (0.8043, 0.8592), 'fdo2_21pct_ph': (0.8043, 0.8592)}
    for k, (a, b) in uv.items():
        pair(C, f'single-variable AUC {k}', a, b, f'uni.{k}', 4)
    rep(C, 'summary: PaO2 after FdO2 wean AUC at 3 dp [v2.2]', 0.999, 'v22.uni.fdo2_21pct_pao2', 3)
    pair(C, 'summary: linearity r (PaO2 after FdO2 wean vs off-sweep PaO2)', 0.9983, 0.9955, 'lin.r', 4)
    pair(C, 'summary: straight-line residual SD', 1.09, 0.87, 'lin.resid_sd', 2)
    pair(C, 'summary: predicted within one residual SD of 70 mmHg, %', 4.1, 4.7, 'lin.pct_within', 1)
    pair(C, 'summary: calibration offset (retire fast - 0.80)', -0.43, -0.235, 'calib.offset', 3)
    pair(C, 'summary: observed success', 0.7924, 0.8004, 'succ.rate', 4)

    # FACTS.md v2.2 bullets (section 2) -- the paper's single source of numbers
    Fv = 'FACTS v2.2'
    rep(Fv, 'success', 0.7924, 'v22.succ.rate', 4)
    rep(Fv, 'successes', 3962, 'v22.succ.n_success', 'int')
    rep(Fv, 'failures', 1038, 'v22.succ.n_fail', 'int')
    for b, v in enumerate((0.779, 0.802, 0.791, 0.788, 0.802)):
        rep(Fv, f'success, block {b + 1} of 1,000', v, f'v22.succ.block{b + 1}', 3)
    rep(Fv, 'success with COPD', 0.551, 'v22.succ.copd', 3)
    rep(Fv, 'success without COPD', 0.890, 'v22.succ.nocopd', 3)
    rep(Fv, 'entry severity min', 0.0725, 'v22.entry.min', 4)
    rep(Fv, 'entry severity q25', 0.179, 'v22.entry.q25', 3)
    rep(Fv, 'entry severity median', 0.2325, 'v22.entry.median', 4)
    rep(Fv, 'entry severity q75', 0.2925, 'v22.entry.q75', 4)
    rep(Fv, 'entry severity max', 0.3985, 'v22.entry.max', 4)
    rep(Fv, 'entry severity share <= 0.20, %', 34.2, 'v22.entry.pct_le_020', 1)
    rep(Fv, 'profiles identical to v2 (rows)', 5000, 'v22.profiles_identical_to_v2', 'int')
    rep(Fv, 'delivered FiO2 read-back min', 0.300000, 'v22.fio2.readback_min', 6)
    rep(Fv, 'delivered FiO2 read-back max', 0.300000, 'v22.fio2.readback_max', 6)
    rep(Fv, 'all completed', 5000, 'v22.phase_completed', 'int')
    rep(Fv, 'every failure is off-sweep PaO2 < 70 (n)', 1038, 'v22.succ.n_fail_offsweep_reason', 'int')
    rep(Fv, 'label == ELSO step-4 rule on the 120-min reading (mismatches)', 0, 'v22.label.n_rule_mismatch', 'int')
    rep(Fv, 'label reading min pH', 7.372, 'v22.label.min_ph', 3)
    rep(Fv, 'label reading max RR', 23.4, 'v22.label.max_rr', 1)
    rep(Fv, 'labels that differ if read at 60 min', 9, 'v22.label.n_diff_60', 'int')
    rep(Fv, '60->120 drift within 2 mmHg of 70, min (120-min reading defines "within")', -0.143, 'v22.label.drift_near120_min', 3)
    rep(Fv, '60->120 drift within 2 mmHg of 70, max', 0.253, 'v22.label.drift_near120_max', 3)
    rep(Fv, '60->120 drift within 2 mmHg of 70, n (check_full detail)', 432, 'v22.label.drift_near120_n', 'int')
    rep(Fv, 'gas-off outlet minus venous PO2, median (per-patient max |gap|)', 0.0057, 'v22.gap4.pp_median', 4)
    rep(Fv, 'gas-off p99', 0.031, 'v22.gap4.pp_p99', 3)
    rep(Fv, 'gas-off max', 0.0519, 'v22.gap4.pp_max', 4)
    rep(Fv, 'patients above 0.05', 3, 'v22.gap4.pp_n_gt_005', 'int')
    for k, v in enumerate((91.8, 93.2, 98.4)):
        rep(Fv, f'off-sweep PaO2 of those patients, sorted #{k + 1} (1 dp)', v, f'v22.gap4.pp_gt005_offsweep_sorted{k}', 1)
    rep(Fv, 'age min', 18, 'v22.pop.age_min', 'int')
    rep(Fv, 'age max', 65, 'v22.pop.age_max', 'int')
    rep(Fv, 'BMI min', 16.0, 'v22.pop.bmi_min', 1)
    rep(Fv, 'BMI max', 30.0, 'v22.pop.bmi_max', 1)
    rep(Fv, 'male %', 50.4, 'v22.pop.male_pct', 1)
    rep(Fv, 'COPD %', 28.7, 'v22.pop.copd_pct', 1)
    rep(Fv, 'fibrosis %', 18.1, 'v22.pop.fib_pct', 1)
    rep(Fv, 'rehearsal (seed 777, n = 200) success', 0.780, 'reh.v22.success', 3)
    rep(Fv, 'Pilot A v2.2: failures', 61, 'pilot.v22.n_fail', 'int')
    rep(Fv, 'Pilot A v2.2: failures with the off-sweep reason', 61, 'pilot.v22.n_fail_offsweep_reason', 'int')
    rep(Fv, 'Pilot A v2.2: completed', 200, 'pilot.v22.n_completed', 'int')
    rep(Fv, 'Pilot A v2.2: FiO2 read back min', 0.300000, 'pilot.v22.fio2_readback_min', 6)
    rep(Fv, 'Pilot A v2.2: min off-sweep pH', 7.371, 'pilot.v22.min_offsweep_ph', 3)
    rep(Fv, 'Pilot A v2.2: max off-sweep RR', 22.6, 'pilot.v22.max_offsweep_rr', 1)
    rep(Fv, 'Pilot A v2.2: success', 0.695, 'pilot.v22.success', 3)
    rep(Fv, 'Pilot A paired with room air: patients higher on FiO2 0.30', 200, 'pair.v21_v22.n_higher', 'int')
    rep(Fv, 'Pilot A paired: median shift', 19.35, 'pair.v21_v22.median', 2)
    rep(Fv, 'Pilot A paired: min shift', 7.09, 'pair.v21_v22.min', 2)
    rep(Fv, 'Pilot A paired: max shift', 45.34, 'pair.v21_v22.max', 2)
    rep(Fv, 'Pilot A paired: fail -> wean', 52, 'pair.v21_v22.fail_to_wean', 'int')
    rep(Fv, 'Pilot A paired: wean -> fail', 0, 'pair.v21_v22.wean_to_fail', 'int')
    sevs = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
    surf = {0: ((131.2, 124.0, 112.6, 101.2, 87.6, 69.5, 69.1, 68.3), (1, 1, 1, 1, 1, 0.438, 0.389, 0)),
            1: ((91.9, 93.5, 90.2, 88.3, 81.6, 64.4, 64.2, 63.8), (1, 1, 1, 1, 1, 0, 0, 0))}
    for cp, (pa, su) in surf.items():
        for sv, a, b in zip(sevs, pa, su):
            rep(Fv, f'Pilot A response surface COPD={cp} severity {sv:g} mean off-sweep PaO2', a, f'pilot.v22.surf.copd{cp}.sev{sv:g}.pao2', 1)
            rep(Fv, f'Pilot A response surface COPD={cp} severity {sv:g} success', b, f'pilot.v22.surf.copd{cp}.sev{sv:g}.succ', 3)
    a2 = {0: (1, 1, 1, 0.929), 1: (1, 1, 0.909, 0.091)}
    for cp, su in a2.items():
        for sv, b in zip((0.26, 0.27, 0.28, 0.29), su):
            rep(Fv, f'Pilot A2 COPD={cp} severity {sv:g} success', b, f'pilot.v22fine.surf.copd{cp}.sev{sv:g}.succ', 3)
    rep(Fv, 'Pilot A2 FiO2 read back min', 0.300000, 'pilot.v22fine.fio2_readback_min', 6)
    rep(Fv, 'Pilot A2 seed', 20261010, 'pilot.v22fine.args_seed', 'int')
    rep(Fv, 'Pilot A2 start', 200, 'pilot.v22fine.args_start', 'int')
    rep(Fv, 'pooled pilots: min success at levels <= 0.27', 1.00, 'pilot.pooled.min_succ_le_027', 2)
    for sv, b in ((0.28, 0.96), (0.29, 0.56), (0.30, 0.28), (0.35, 0.28), (0.40, 0.0)):
        rep(Fv, f'pooled pilots: success at {sv:g}', b, f'pilot.pooled.sev{sv:g}.succ', 2)
    rep(Fv, 'pooled pilots: failures', 73, 'pilot.pooled.n_fail', 'int')
    rep(Fv, 'pooled pilots: failures at 0.28-0.29', 12, 'pilot.pooled.n_fail_028_029', 'int')

    # FACTS.md v2 / v1 values: validation that this script's definitions are the paper's
    Fo = 'FACTS v2 (definition check)'
    rep(Fo, 'section 0 v2 success', 0.800, 'v2.succ.rate', 3)
    rep(Fo, 'section 0 v2 failures', 998, 'v2.succ.n_fail', 'int')
    rep(Fo, 'section 0 v2 pH min "at every step" (13 steps)', 7.387, 'v2.ph13.min', 3)
    rep(Fo, 'section 0 v2 pH max (13 steps)', 7.436, 'v2.ph13.max', 3)
    rep(Fo, 'section 0 v2 RR min (13 steps)', 9.1, 'v2.rr13.min', 1)
    rep(Fo, 'section 0 v2 RR max "at every step" (13 steps)', 24.0, 'v2.rr13.max', 1)
    rep(Fo, 'section 0 v2 RR max incl. baseline and final', 24.0, 'v2.rrall.max', 1)
    rep(Fo, 'section 1 v2 PaCO2 rises, %', 97.8, 'v2.dir.paco2_pct_rise', 1)
    rep(Fo, 'section 1 v2 PaCO2 rises, n', 4888, 'v2.dir.paco2_n_rise', 'int')
    rep(Fo, 'section 1 v2 median change', 0.32, 'v2.dir.paco2_median', 2)
    rep(Fo, 'section 1 v1 PaCO2 falls, %', 99.4, 'v1.paco2_pct_fall', 1)
    rep(Fo, 'section 1 v1 PaCO2 rises, n', 25, 'v1.paco2_n_rise', 'int')
    rep(Fo, 'section 1 v1 median change', -9.3, 'v1.paco2_median', 1)
    rep(Fo, 'section 0 v1 cohort n', 3957, 'v1.n', 'int')
    rep(Fo, 'section 0 v1 excluded during flow ramp', 45, 'v1.n_excl_flow', 'int')
    rep(Fo, 'section 0 v1 excluded at first sweep step', 998, 'v1.n_excl_sweep', 'int')
    rep(Fo, 'section 0 v1 cohort success', 0.910, 'v1.success_cohort', 3)
    rep(Fo, 'section 0 v1 success over all 5,000', 0.720, 'v1.success_all', 3)
    rep(Fo, 'section 2 v1 PaO2 > 700 at first sweep step, %', 56.6, 'v1.sg75_pct_gt700', 1)
    rep(Fo, 'section 2 v1 median', 789, 'v1.sg75_median', 0)
    rep(Fo, 'section 2 v1 max', 4434, 'v1.sg75_max', 0)
    rep(Fo, 'section 2 v2 full-support PaCO2 min', 38.0, 'v2.fs_paco2.min', 1)
    rep(Fo, 'section 2 v2 full-support PaCO2 max', 41.4, 'v2.fs_paco2.max', 1)
    rep(Fo, 'section 2 v2 full-support PaCO2 median', 40.2, 'v2.fs_paco2.median', 1)
    rep(Fo, 'section 2 v2 PaO2 min over protocol steps', 57.6, 'v2.pao2_13.min', 1)
    rep(Fo, 'section 2 v2 PaO2 max over protocol steps', 115.4, 'v2.pao2_13.max', 1)
    rep(Fo, 'section 2 v2 PaO2 min incl. post-decannulation', 53.1, 'v2.pao2_13f.min', 1)
    rep(Fo, 'section 2 v2 "no patient below RR 9.1/min" holds (13 steps)', True, 'v2.claim.no_rr_below_9_1_over_13_steps', 'bool')
    rep(Fo, 'section 2 v2 gas-off gap at 120 min, median', 7.2, 'v2.gap120.median', 1)
    rep(Fo, 'section 2 v2 gas-off gap at 120 min, q25', 6.9, 'v2.gap120.q25', 1)
    rep(Fo, 'section 2 v2 gas-off gap at 120 min, q75', 7.4, 'v2.gap120.q75', 1)
    rep(Fo, 'section 2 v2 gas-off gap positive, n', 5000, 'v2.gap120.n_pos', 'int')
    rep(Fo, 'section 2 v2.1 pilot pair: median shift v2.1 - v2', -5.07, 'pair.v2_v21.median', 2)
    rep(Fo, 'section 2 v2.1 pilot pair: q25', -5.43, 'pair.v2_v21.q25', 2)
    rep(Fo, 'section 2 v2.1 pilot pair: q75', -4.67, 'pair.v2_v21.q75', 2)
    rep(Fo, 'section 2 v2.1 pilot pair: min', -7.37, 'pair.v2_v21.min', 2)
    rep(Fo, 'section 2 v2.1 pilot pair: max', -3.57, 'pair.v2_v21.max', 2)
    rep(Fo, 'section 2 v2.1 pilot pair: wean -> fail', 35, 'pair.v2_v21.wean_to_fail', 'int')
    rep(Fo, 'section 2 v2.1 pilot pair: fail -> wean', 0, 'pair.v2_v21.fail_to_wean', 'int')
    rep(Fo, 'section 2 v2.1 pilot pair: success v2', 0.61, 'pair.v2_v21.success_a', 2)
    rep(Fo, 'section 2 v2.1 pilot pair: success v2.1', 0.435, 'pair.v2_v21.success_b', 3)
    rep(Fo, 'section 3 v2 distinct off-sweep PaO2 (4 dp)', 4951, 'v2.offsweep.n_distinct_4dp', 'int')
    rep(Fo, 'section 3 v2 both COPD and fibrosis', 266, 'v2.copdfib.n_both_pulse', 'int')
    rep(Fo, 'section 3 standard-file pilot: 2 distinct per severity', 2, 'pilot.standard.max_distinct', 'int')
    rep(Fo, 'section 3 Pilot A v2: 25 of 25 distinct', 25, 'pilot.v2.min_distinct', 'int')
    rep(Fo, 'section 3 Pilot A v2 OLS n', 125, 'ols.v2.n', 'int')
    rep(Fo, 'section 3 Pilot A v2 OLS R^2', 0.932, 'ols.v2.r2', 3)
    rep(Fo, 'section 3 Pilot A v2 OLS COPD', -5.0, 'ols.v2.copd', 1)
    rep(Fo, 'section 3 Pilot A v2 OLS fibrosis', -2.7, 'ols.v2.fib', 1)
    rep(Fo, 'section 3 Pilot A v2 OLS BMI', -0.24, 'ols.v2.bmi', 2)
    rep(Fo, 'section 3 Pilot A v2 OLS age', 0.06, 'ols.v2.age', 2)
    rep(Fo, 'section 6 Pilot A v2 OLS residual SD', 2.2, 'ols.v2.resid_sd', 1)
    rep(Fo, 'section 6 Pilot A v2 OLS rule matches labels, %', 93.6, 'ols.v2.rule_acc_pct', 1)
    rep(Fo, 'section 6 v2 rehearsal observed', 0.820, 'reh.v2.success', 3)
    rep(Fo, 'section 6 v2 entry severity min', 0.052, 'v2.entry.min', 3)
    rep(Fo, 'section 6 v2 entry severity max', 0.394, 'v2.entry.max', 3)
    rep(Fo, 'section 6 v2 entry severity median', 0.171, 'v2.entry.median', 3)
    for b, v in enumerate((0.794, 0.811, 0.804, 0.791, 0.802)):
        rep(Fo, f'section 6 v2 success block {b + 1}', v, f'v2.succ.block{b + 1}', 3)
    rep(Fo, 'section 6 v2 male %', 50.4, 'v2.pop.male_pct', 1)
    rep(Fo, 'section 6 v2 COPD %', 28.7, 'v2.pop.copd_pct', 1)
    rep(Fo, 'section 6 v2 fibrosis %', 18.1, 'v2.pop.fib_pct', 1)
    rep(Fo, 'section 7 seed 3010 CV AUC', 0.931, 'v2.seeds.s3010_cv', 3)
    rep(Fo, 'section 7 seed 3010 is the most favourable (rank)', 1, 'v2.seeds.s3010_rank', 'int')
    rep(Fo, 'section 7 20-seed mean', 0.923, 'v2.seeds.mean', 3)
    rep(Fo, 'section 7 20-seed min', 0.917, 'v2.seeds.min', 3)
    rep(Fo, 'section 7 20-seed max', 0.931, 'v2.seeds.max', 3)
    rep(Fo, 'section 7 seed 3010 flip rate', 0.038, 'v2.seeds.s3010_induced', 3)
    for k, v, pr in (('fdo2_21pct_pao2', 0.9997, 4), ('sg_75pct_pao2', 0.9999, 4), ('bf_4_0L_pao2', 0.987, 3),
                     ('bf_4_0L_paco2', 0.914, 3), ('entry_ards_severity', 0.990, 3),
                     ('has_pulmonary_fibrosis', 0.806, 3), ('has_copd', 0.599, 3), ('age', 0.502, 3)):
        rep(Fo, f'section 7 single-variable AUC {k}', v, f'v2.uni.{k}', pr)
    rep(Fo, 'section 7 linearity r', 0.9955, 'v2.lin.r', 4)
    rep(Fo, 'section 7 residual SD', 0.87, 'v2.lin.resid_sd', 2)
    rep(Fo, 'section 7 within one residual SD of 70, %', 4.7, 'v2.lin.pct_within', 1)
    rep(Fo, 'section 7 E6 ECE (3 dp)', 0.049, 'v2.e6.ece', 3)
    rep(Fo, 'section 7 E6 test positive %', 78.7, 'v2.e6.test_positive_pct', 1)
    rep(Fo, 'section 7 E6 perturbed share of test, %', 3.5, 'v2.e6.pct_perturbed_in_test', 1)
    for k, v in (('d_spo2', 1.67), ('pre_hr', -1.29), ('sw_hr', -1.28), ('sw_spo2', 1.11), ('pre_spo2', 0.97),
                 ('d_paco2', 0.90), ('pre_pao2', -0.87), ('d_ph', -0.85), ('sw_pao2', -0.81), ('bsa', 0.50)):
        rep(Fo, f'section 7 coefficient {k}', v, f'v2.coef.{k}', 2)
    rep(Fo, 'section 5 univariate demographics (E2 rho 0)', 0.961, 'v2.e2.demo.rho0', 3)
    rep(Fo, 'section 5 oracle ceiling (E3 rho 0, vs unperturbed)', 1.000, 'v2.e3.0.vs_clean', 3)


def check(rec, reported, prec):
    if rec is None:
        return None
    if prec == 'int':
        return int(round(float(rec))) == int(reported)
    if prec == 'str':
        return str(rec) == str(reported)
    if prec == 'bool':
        return bool(rec) == bool(reported)
    return abs(float(rec) - float(reported)) <= 0.5 * 10 ** (-prec) + 1e-9


def fmt(v, prec):
    if v is None:
        return 'n/a'
    if isinstance(prec, int) and isinstance(v, (int, float, np.floating, np.integer)) and not isinstance(v, bool):
        return f'{float(v):.{prec + 2}f}'
    return str(v)


# ============================================================================ claim table
def build_claims(R):
    """FACTS.md / paper statements written for v2 (or with v2.1 placeholders) and what v2.2 shows.
    Every number in the evidence and in the proposed wording is formatted from R (this script's results)."""
    def f(k, n=3):
        v = R.get(k)
        return 'n/a' if v is None else f'{float(v):.{n}f}'

    def pc(k, n=1):
        v = R.get(k)
        return 'n/a' if v is None else f'{float(v):.{n}f}%'

    def i(k):
        v = R.get(k)
        return 'n/a' if v is None else f'{int(v):,}'

    def sgn(k, n=2):
        v = R.get(k)
        return 'n/a' if v is None else f'{float(v):+.{n}f}'

    C = []

    def add(where, v2_claim, ev, verdict, wording):
        C.append(dict(where=where, v2_claim=v2_claim, v22_evidence=ev, verdict=verdict, proposed_wording=wording))

    add('FACTS.md section 0, last bullet',
        'In v2, pH stays 7.387-7.436 and RR 9.1-24.0 at every step, so only the PaO2 part of the label ever binds.',
        f"v2.2, 13 protocol steps: pH {f('v22.ph13.min')}-{f('v22.ph13.max')} (minimum at {R.get('v22.ph13.min_step')}), "
        f"RR {f('v22.rr13.min', 2)}-{f('v22.rr13.max', 2)}/min; with baseline and final: pH {f('v22.phall.min')}-"
        f"{f('v22.phall.max')}, RR {f('v22.rrall.min', 2)}-{f('v22.rrall.max', 2)}; readings with pH < 7.25 or RR > 28: "
        f"{i('v22.bad.n_readings_all')}; labels that differ from the PaO2/pH/RR rule: {i('v22.label.n_rule_mismatch')}. "
        f"v2 check: over the 13 steps RR is {f('v2.rr13.min', 2)}-{f('v2.rr13.max', 2)}; 24.0 occurs only at the baseline "
        f"({f('v2.rr.baseline_max', 2)}) and final ({f('v2.rr.final_max', 2)}) readings.",
        'Holds for v2.2 (PaO2 is the only criterion that binds); numbers change. The v2 upper RR bound 24.0 is a '
        'baseline/final value, not a protocol-step value.',
        f"In v2.2, pH stays {f('v22.ph13.min')}-{f('v22.ph13.max')} and RR {f('v22.rr13.min', 1)}-{f('v22.rr13.max', 1)}/min "
        f"at every protocol step, so only the PaO2 part of the label ever binds (effectively: off-sweep PaO2 >= 70 mmHg).")

    add('FACTS.md section 0 (dataset bullet); data card',
        'v2: success 0.800 (4,002 / 5,000); all 998 failures are the ELSO off-sweep PaO2 criterion; no patient failed '
        'readiness, the FdO2 wean or any sweep step.',
        f"v2.2: success {f('v22.succ.rate', 4)} ({i('v22.succ.n_success')} / 5,000); failures {i('v22.succ.n_fail')}, of which "
        f"{i('v22.succ.n_fail_offsweep_reason')} carry the off-sweep PaO2 reason; E1 not ready / FdO2 wean / first sweep "
        f"step / later sweep = {i('v22.e1.not_ready')} / {i('v22.e1.fdo2')} / {i('v22.e1.first_sweep')} / "
        f"{i('v22.e1.later_sweep')}; completed {i('v22.phase_completed')}; columns {i('v22.n_columns')}.",
        'Holds for v2.2 with new counts.',
        f"v2.2 dataset: 5,000 patients, {i('v22.n_columns')} columns; success {f('v22.succ.rate', 3)} "
        f"({i('v22.succ.n_success')} / 5,000). All {i('v22.succ.n_fail')} failures are the ELSO off-sweep PaO2 criterion; "
        f"no patient failed readiness, the FdO2 wean or any sweep step.")

    add('FACTS.md section 1 (F1 after); paper 04_failure_modes.tex Table row F1, Fig. 1 caption (a), F1 "Fix and after"',
        'After (v2): PaCO2 rises in 97.8% (4,888 / 5,000) at the first sweep step, median +0.32 mmHg.',
        f"v2.2: PaCO2 rises in {pc('v22.dir.paco2_pct_rise')} ({i('v22.dir.paco2_n_rise')} / 5,000; falls in "
        f"{i('v22.dir.paco2_n_fall')}), median {sgn('v22.dir.paco2_median', 3)} mmHg (IQR {f('v22.dir.paco2_q25')}-"
        f"{f('v22.dir.paco2_q75')}; range {f('v22.dir.paco2_min', 2)}-{f('v22.dir.paco2_max', 2)}); RR rises in "
        f"{i('v22.dir.rr_n_rise')} (median {sgn('v22.dir.rr_median', 3)}/min); pH falls in {i('v22.dir.ph_n_fall')} "
        f"(median {sgn('v22.dir.ph_median', 4)}).",
        'Update: the direction test now passes in every patient (v2: 97.8%).',
        f"After (v2.2): PaCO2 rises at the first sweep step in {pc('v22.dir.paco2_pct_rise')} of patients "
        f"({i('v22.dir.paco2_n_rise')} of 5,000), median {sgn('v22.dir.paco2_median', 2)} mmHg (IQR "
        f"{f('v22.dir.paco2_q25', 2)}-{f('v22.dir.paco2_q75', 2)}); RR rises and pH falls in every patient. "
        f"[paper placeholders: \\TBD{{v2.1 \\% rise}} = {pc('v22.dir.paco2_pct_rise')}, \\TBD{{v2.1 median change}} = "
        f"{sgn('v22.dir.paco2_median', 2)} mmHg]")

    add('FACTS.md section 2 (F2 after); paper Table row F2 and F2 "Fix and after"',
        'After (v2): full-support PaCO2 38.0-41.4 mmHg (median 40.2); PaO2 57.6-115.4 mmHg over all protocol steps '
        '(53.1 including the post-decannulation reading); no patient below RR 9.1/min.',
        f"v2.2: full-support PaCO2 {f('v22.fs_paco2.min', 2)}-{f('v22.fs_paco2.max', 3)} (median {f('v22.fs_paco2.median', 2)}); "
        f"PaO2 over the 13 protocol steps {f('v22.pao2_13.min', 2)} ({R.get('v22.pao2_13.min_step')}) to "
        f"{f('v22.pao2_13.max', 2)} ({R.get('v22.pao2_13.max_step')}); post-decannulation minimum {f('v22.pao2.final_min', 2)}; "
        f"baseline minimum {f('v22.pao2.baseline_min', 2)}; RR minimum {f('v22.rr13.min', 2)}. v2 check: RR minimum "
        f"{f('v2.rr13.min', 2)}, so 'no patient below 9.1' is true only after rounding.",
        'Update. The maximum 41.046 rounds to 41.0 at 1 decimal. The parenthesis changes meaning: in v2.2 the '
        'post-decannulation reading is not lower than the protocol steps; only the baseline is.',
        f"After (v2.2): full-support PaCO2 {f('v22.fs_paco2.min', 1)}-{f('v22.fs_paco2.max', 1)} mmHg (median "
        f"{f('v22.fs_paco2.median', 1)}); PaO2 {f('v22.pao2_13.min', 1)}-{f('v22.pao2_13.max', 1)} mmHg over the 13 protocol "
        f"steps (post-decannulation minimum {f('v22.pao2.final_min', 1)}; only the pre-ECMO baseline is lower, "
        f"{f('v22.pao2.baseline_min', 1)}); minimum RR {f('v22.rr13.min', 1)}/min.")

    add('FACTS.md section 2 (v2.2 "Gas-off fidelity" bullet, set against the v2 7.2 mmHg); section 5 conservation row; '
        'paper Table row "Resid. F2"',
        'v2: prescribed outlet PO2 exceeds venous PO2 by a median 7.2 mmHg (IQR 6.9-7.4) at 120 min, positive in all '
        '5,000. v2.2 bullet: "outlet minus venous PO2 median 0.0057, p99 0.031, max 0.0519 mmHg".',
        f"Same statistic (signed gap at 120 min): v2 median {f('v2.gap120.median')} (IQR {f('v2.gap120.q25')}-"
        f"{f('v2.gap120.q75')}), positive in {i('v2.gap120.n_pos')}; v2.2 median {f('v22.gap120.median', 4)} (IQR "
        f"{f('v22.gap120.q25', 4)} to {f('v22.gap120.q75', 4)}; range {f('v22.gap120.min', 4)} to {f('v22.gap120.max', 4)}), "
        f"positive in {i('v22.gap120.n_pos')} ({pc('v22.gap120.pct_pos')}). Per-patient largest |gap| over the 4 checkpoints: "
        f"v2 median {f('v2.gap4.pp_median')}, max {f('v2.gap4.pp_max')}; v2.2 median {f('v22.gap4.pp_median', 4)}, p99 "
        f"{f('v22.gap4.pp_p99', 3)}, max {f('v22.gap4.pp_max', 4)} (signed {f('v22.gap4.absmax_signed', 4)}, at "
        f"{R.get('v22.gap4.absmax_checkpoint')} min); {i('v22.gap4.pp_n_gt_005')} patients above 0.05, all weaned.",
        'Numbers correct, but the v2.2 bullet uses a different statistic from the v2 one. Compare like with like and '
        'give the v2.2 maximum as an absolute value (it is negative).',
        f"Gas-off fidelity (v2.2): at 120 min the prescribed outlet PO2 minus venous PO2 has median "
        f"{f('v22.gap120.median', 4)} mmHg (IQR {f('v22.gap120.q25', 4)} to {f('v22.gap120.q75', 4)}; v2: "
        f"{f('v2.gap120.median', 1)}, IQR {f('v2.gap120.q25', 1)}-{f('v2.gap120.q75', 1)}) and is positive in "
        f"{pc('v22.gap120.pct_pos')} of patients (v2: all 5,000). Over the four checkpoints the largest absolute gap per "
        f"patient has median {f('v22.gap4.pp_median', 4)}, 99th percentile {f('v22.gap4.pp_p99', 3)} and maximum "
        f"{f('v22.gap4.pp_max', 3)} mmHg (v2: median {f('v2.gap4.pp_median', 1)}, maximum {f('v2.gap4.pp_max', 1)}). "
        f"[paper table: outlet minus venous PO2 median {f('v22.gap120.median', 3)} mmHg at 120 min]")

    add('FACTS.md section 3 ("Full run"); paper Table row F3 and F3 "Fix and after"',
        'Full run: 4,951 of 5,000 distinct off-sweep PaO2 values (4 decimals).',
        f"v2.2: {i('v22.offsweep.n_distinct_4dp')} of 5,000 at 4 decimals (same with text formatting: "
        f"{i('v22.offsweep.n_distinct_4dp_text')}); unrounded {i('v22.offsweep.n_distinct_exact')}; v2 recomputed "
        f"{i('v2.offsweep.n_distinct_4dp')}.",
        'Update.',
        f"Full run (v2.2): {i('v22.offsweep.n_distinct_4dp')} of 5,000 distinct off-sweep PaO2 values at 4 decimals "
        f"(all {i('v22.offsweep.n_distinct_exact')} distinct unrounded).")

    add('FACTS.md section 3 (caveat); paper F3 placeholder \\TBD{count with both COPD and fibrosis}',
        'Caveat: 266 of 5,000 v2 patients have both COPD and fibrosis; for them fibrosis has no effect.',
        f"v2.2: both engine conditions in {i('v22.copdfib.n_both_pulse')} (COPD {i('v22.copdfib.n_copd')}, fibrosis "
        f"{i('v22.copdfib.n_fib')}); engine-condition flags equal the profile flags: {R.get('v22.copdfib.pulse_equals_has')}; "
        f"profiles identical to v2 in {i('v22.profiles_identical_to_v2')} of 5,000 rows.",
        'Holds unchanged (same profiles).',
        f"Caveat: {i('v22.copdfib.n_both_pulse')} of the 5,000 patients (the same profiles in v2 and v2.2) have both COPD "
        f"and fibrosis; for them fibrosis has no effect.")

    add('Paper Fig. 1 caption (c) (04_failure_modes.tex); FACTS.md section 3 Pilot A',
        'Distinct off-sweep PaO2 values among 25 patients at each fixed entry severity, patients built from the two '
        'standard files versus from their own profile (Pilot A runs).',
        f"Standard files (data/pilot_grid.csv, generator {R.get('pilot.standard.generator8')}, patient FiO2 "
        f"{f('pilot.standard.fio2', 2)}, gas-off refresh column present: {R.get('pilot.standard.has_refresh_col')}): "
        f"{i('pilot.standard.min_distinct')}-{i('pilot.standard.max_distinct')} values per severity, at most "
        f"{i('pilot.standard.max_distinct_within_sex')} per sex, {i('pilot.standard.total_distinct')} of 200 overall. "
        f"v2.2 Pilot A (generator {R.get('pilot.v22.generator8')}, FiO2 read back {f('pilot.v22.fio2_readback_min', 2)}, "
        f"refresh {f('pilot.v22.refresh_s', 0)} s): {i('pilot.v22.min_distinct')} of 25 at every severity, "
        f"{i('pilot.v22.total_distinct')} of 200. v2 Pilot A ({R.get('pilot.v2.generator8')}): "
        f"{i('pilot.v2.min_distinct')} of 25.",
        'Numbers hold; the two series come from different generators and gas settings, so the caption must name them.',
        "(c) Distinct off-sweep PaO2 values among 25 patients at each of eight fixed entry severities (0.05-0.40): "
        "patients built from the two standard files (pilot run before the patient-model fix, on room air, generator "
        f"{R.get('pilot.standard.generator8')}) take {i('pilot.standard.max_distinct')} values per severity, one per sex; "
        f"patients built from their own profile (v2.2 Pilot A, FiO2 0.30, generator {R.get('pilot.v22.generator8')}) take "
        f"{i('pilot.v22.min_distinct')} of 25.")

    add('Paper Fig. 1 caption (a) and (b) placeholders (04_failure_modes.tex)',
        'It rose in 0.6% of v1 patients and in \\TBD{v2.1 % rise} ...; 56.6% of v1 patients lie above it, '
        '\\TBD{v2.1 % above 700 mmHg} ...',
        f"v1 cohort (n {i('v1.n')}): PaCO2 rises in {pc('v1.paco2_pct_rise')} ({i('v1.paco2_n_rise')}), median "
        f"{f('v1.paco2_median', 1)}; PaO2 > 700 in {pc('v1.sg75_pct_gt700')} ({i('v1.sg75_n_gt700')}), median "
        f"{f('v1.sg75_median', 1)}, max {f('v1.sg75_max', 1)}. v2.2: rises in {pc('v22.dir.paco2_pct_rise')}; PaO2 > 700 in "
        f"{pc('v22.sg75_pao2.pct_gt700')} ({i('v22.sg75_pao2.n_gt700')}), median {f('v22.sg75_pao2.median', 1)} (IQR "
        f"{f('v22.sg75_pao2.q25', 1)}-{f('v22.sg75_pao2.q75', 1)}), range {f('v22.sg75_pao2.min', 1)}-"
        f"{f('v22.sg75_pao2.max', 1)}. 713 = (760 - 47) x 1.0 = manifest membrane_po2_slope: "
        f"{R.get('const.pio2_equals_manifest_slope')}. Placeholders present: {R.get('paper.tbd_rise_present')}, "
        f"{R.get('paper.tbd_700_present')}.",
        'Fill both placeholders with v2.2 values and rename v2.1 to v2.2.',
        f"It rose in 0.6% of v1 patients and in {pc('v22.dir.paco2_pct_rise')} (5,000 of 5,000) with the corrected "
        f"generator (v2.2). ... 56.6% of v1 patients lie above it and {pc('v22.sg75_pao2.pct_gt700')} with the corrected "
        f"generator (maximum {f('v22.sg75_pao2.max', 1)} mmHg on FiO2 0.30).")

    add('FACTS.md section 5 checklist, v2 result column',
        'v2: rises in 97.8% | PaO2 53.1-115.4 mmHg | full-support PaCO2 38.0-41.4 | outlet - venous PO2 = 7.2 mmHg '
        '(residual) | 25 of 25 | demographics 0.961; entry severity 0.990; fibrosis 0.806 | oracle 1.000 | room air '
        'recorded | 0 errors in 5,000',
        f"v2.2: {pc('v22.dir.paco2_pct_rise')} | PaO2 {f('v22.pao2_13f.min', 1)}-{f('v22.pao2_13f.max', 1)} "
        f"(13 steps and post-decannulation; baseline {f('v22.pao2.baseline_min', 1)}) | {f('v22.fs_paco2.min', 1)}-"
        f"{f('v22.fs_paco2.max', 1)} | median {f('v22.gap120.median', 4)} at 120 min, largest |gap| {f('v22.gap4.pp_max', 4)} | "
        f"v2.2 Pilot A {i('pilot.v22.min_distinct')} of 25 | demographics {f('v22.e2.demo.rho0')}; entry severity "
        f"{f('v22.uni.entry_ards_severity')}; COPD {f('v22.uni.has_copd')}; fibrosis {f('v22.uni.has_pulmonary_fibrosis')} | "
        f"CV AUC {f('v22.e3.0.vs_clean', 4)} | FiO2 read back {f('v22.fio2.readback_min', 6)}-{f('v22.fio2.readback_max', 6)} | "
        f"manifest errors {R.get('v22.manifest.errors')}",
        'Add (or substitute) a v2.2 column with these values.',
        f"v2.2 result: rises in {pc('v22.dir.paco2_pct_rise')} | {f('v22.pao2_13f.min', 1)}-{f('v22.pao2_13.max', 1)} mmHg | "
        f"{f('v22.fs_paco2.min', 1)}-{f('v22.fs_paco2.max', 1)} mmHg | outlet - venous PO2 median "
        f"{f('v22.gap120.median', 3)} mmHg (largest {f('v22.gap4.pp_max', 3)}) | 25 of 25 | demographics "
        f"{f('v22.e2.demo.rho0')}; entry severity {f('v22.uni.entry_ards_severity')}; COPD {f('v22.uni.has_copd')}; "
        f"fibrosis {f('v22.uni.has_pulmonary_fibrosis')} | {f('v22.e3.0.vs_clean')} | FiO2 0.30 delivered and read back in "
        f"all 5,000; real 2 h | 0 errors in 5,000")

    add('FACTS.md section 6 (provenance and population, v2 values)',
        'Population ...; entry severity 0.052-0.394 (median 0.171). Success by consecutive blocks of 1,000 patients: '
        '0.794, 0.811, 0.804, 0.791, 0.802.',
        f"v2.2: entry severity {f('v22.entry.min', 4)}-{f('v22.entry.max', 4)} (median {f('v22.entry.median', 4)}, IQR "
        f"{f('v22.entry.q25', 3)}-{f('v22.entry.q75', 4)}; {pc('v22.entry.pct_le_020')} <= 0.20); blocks "
        f"{', '.join(f('v22.succ.block%d' % b) for b in range(1, 6))}; age {f('v22.pop.age_min', 0)}-{f('v22.pop.age_max', 0)}, "
        f"BMI {f('v22.pop.bmi_min', 1)}-{f('v22.pop.bmi_max', 1)}, male {pc('v22.pop.male_pct')}, COPD "
        f"{pc('v22.pop.copd_pct')}, fibrosis {pc('v22.pop.fib_pct')}; calibration offset {f('v22.calib.offset', 2)} "
        f"(v2 {f('v2.calib.offset', 3)}).",
        'Section 6 still carries v2 values; replace them with the v2.2 values (section 2 already lists them correctly).',
        f"v2.2: entry severity {f('v22.entry.min', 4)}-{f('v22.entry.max', 4)} (median {f('v22.entry.median', 4)}, IQR "
        f"{f('v22.entry.q25', 3)}-{f('v22.entry.q75', 4)}; {pc('v22.entry.pct_le_020')} at or below 0.20); success by "
        f"consecutive blocks of 1,000 patients {', '.join(f('v22.succ.block%d' % b) for b in range(1, 6))}; population "
        f"unchanged (age 18-65, BMI 16.0-30.0, male {pc('v22.pop.male_pct')}, COPD {pc('v22.pop.copd_pct')}, fibrosis "
        f"{pc('v22.pop.fib_pct')}).")

    add('FACTS.md section 7 setup (seed 3010)',
        'Seed 3010 is the most favourable of the 20 (CV AUC 0.931 vs 20-seed mean 0.923, range 0.917-0.931; its flip '
        'rate is 0.038 vs nominal 0.04).',
        f"v2.2: seed 3010 CV AUC {f('v22.seeds.s3010_cv', 4)}, rank {R.get('v22.seeds.s3010_rank')} of 20; 20-seed mean "
        f"{f('v22.seeds.mean', 4)} (SD {f('v22.seeds.sd', 4)}), range {f('v22.seeds.min', 4)}-{f('v22.seeds.max', 4)} "
        f"(best seed {R.get('v22.seeds.best_seed')}); flip rate {f('v22.seeds.s3010_induced', 4)}. Held-out (E6/E8): seed "
        f"3010 AUC {f('v22.e6.auc')}, 20-seed held-out mean {f('v22.e5.lr.seed_mean')} +/- {f('v22.e5.lr.seed_sd')}. "
        f"v2 check: rank {R.get('v2.seeds.s3010_rank')}, minimum {f('v2.seeds.min', 5)} (0.916 at 3 dp, not 0.917).",
        'No longer holds: in v2.2 seed 3010 is mid-pack in CV but still favourable on the held-out split. '
        '(The v2 range should read 0.916-0.931.)',
        f"Seed 3010 ranks {R.get('v22.seeds.s3010_rank')}th of the 20 realisations in v2.2 (CV AUC "
        f"{f('v22.seeds.s3010_cv')} vs 20-seed mean {f('v22.seeds.mean')} +/- {f('v22.seeds.sd')}, range "
        f"{f('v22.seeds.min')}-{f('v22.seeds.max')}; its flip rate is {f('v22.seeds.s3010_induced')} vs nominal 0.04). "
        f"Lead with 20-seed values; on the held-out split seed 3010 gives AUC {f('v22.e6.auc')} against a 20-seed mean "
        f"of {f('v22.e5.lr.seed_mean')} +/- {f('v22.e5.lr.seed_sd')}, so state that held-out values are one favourable "
        f"realisation.")

    add('FACTS.md section 7 (oracle single variables); section 5 univariate row',
        'PaO2 after the FdO2 wean AUC 1.000 (0.9997); PaO2 at the first sweep step 1.000 (0.9999); full-support PaO2 '
        '0.987; full-support PaCO2 0.914; entry severity 0.990; fibrosis 0.806; COPD 0.599; age 0.502.',
        f"v2.2 (direction-free AUC vs unperturbed label, n 5,000): {f('v22.uni.fdo2_21pct_pao2', 4)}; "
        f"{f('v22.uni.sg_75pct_pao2', 4)}; {f('v22.uni.bf_4_0L_pao2', 4)}; {f('v22.uni.bf_4_0L_paco2', 4)}; "
        f"{f('v22.uni.entry_ards_severity', 4)}; fibrosis {f('v22.uni.has_pulmonary_fibrosis', 4)}; COPD "
        f"{f('v22.uni.has_copd', 4)}; age {f('v22.uni.age', 4)}. Same code on v2 reproduces every v2 value.",
        'Update: no single variable reaches 1.000 at 3 decimals; COPD now separates better than fibrosis; '
        'full-support PaO2 rises and full-support PaCO2 falls.',
        f"Single variables (v2.2): PaO2 after the FdO2 wean AUC {f('v22.uni.fdo2_21pct_pao2')} "
        f"({f('v22.uni.fdo2_21pct_pao2', 4)}); PaO2 at the first sweep step {f('v22.uni.sg_75pct_pao2')} "
        f"({f('v22.uni.sg_75pct_pao2', 4)}); full-support PaO2 {f('v22.uni.bf_4_0L_pao2')}; full-support PaCO2 "
        f"{f('v22.uni.bf_4_0L_paco2')}; entry severity (hidden in practice) {f('v22.uni.entry_ards_severity')}; COPD "
        f"{f('v22.uni.has_copd')}; fibrosis {f('v22.uni.has_pulmonary_fibrosis')}; age {f('v22.uni.age')}.")

    add('FACTS.md section 7 (linearity)',
        'PaO2 after the FdO2 wean vs the label-defining off-sweep PaO2: r = 0.9955, straight-line residual SD 0.87 mmHg; '
        'only 4.7% of patients are predicted within one residual SD of 70 mmHg.',
        f"v2.2: r {f('v22.lin.r', 4)}, residual SD {f('v22.lin.resid_sd', 3)} mmHg (slope {f('v22.lin.slope', 3)}), "
        f"within one SD of 70: {pc('v22.lin.pct_within', 2)}. v2 recomputed: {f('v2.lin.r', 4)}, {f('v2.lin.resid_sd', 3)}, "
        f"{pc('v2.lin.pct_within', 2)}.",
        'Update (conclusion unchanged).',
        f"PaO2 after the FdO2 wean vs the label-defining off-sweep PaO2 (v2.2): r = {f('v22.lin.r', 4)}, straight-line "
        f"residual SD {f('v22.lin.resid_sd', 2)} mmHg; only {pc('v22.lin.pct_within')} of patients are predicted within "
        f"one residual SD of 70 mmHg.")

    def e2s(t):
        return '; '.join(f"{nm} {f(f'{t}.e2.{k}.rho0')} / {f(f'{t}.e2.{k}.rho004_mean')} +/- {f(f'{t}.e2.{k}.rho004_sd')}"
                         for k, nm in (('demo', 'demographics'), ('fs', 'full-support vitals'),
                                       ('pre', 'after FdO2 wean'), ('sw', 'first sweep step values'),
                                       ('dl', 'sweep deltas only'), ('deployed', 'deployed 29 features')))
    add('FACTS.md section 7 (E2)',
        'demographics 0.961 / 0.888 +/- 0.006; full-support vitals 0.999 / 0.922 +/- 0.005; after FdO2 wean 1.000 / '
        '0.923 +/- 0.005; first sweep step values 1.000 / 0.922 +/- 0.005; sweep deltas only 0.999 / 0.919 +/- 0.006; '
        'deployed 29 features 1.000 / 0.923 +/- 0.004.',
        f"v2.2 (CV AUC rho 0 / rho 0.04 20-seed mean +/- SD): {e2s('v22')}.",
        'Update; the conclusion (full-support vitals already carry the signal) still holds.',
        f"E2 (v2.2; CV AUC, rho = 0 / rho = 0.04 as 20-seed mean +/- SD): {e2s('v22')}.")

    def e8s(t, rho):
        return ', '.join(f"{nm} {f(f'{t}.e8.rho{rho}.{k}.auc')} ({f(f'{t}.e8.rho{rho}.{k}.seed_mean')} +/- "
                         f"{f(f'{t}.e8.rho{rho}.{k}.seed_sd')})"
                         for k, nm in (('fs', 'full support only'), ('fdo2', 'FdO2 wean'), ('deployed', 'first sweep step (deployed)')))
    add('FACTS.md section 7 (E8 boundary placement)',
        'rho 0.04: full support only 0.935 (0.922 +/- 0.010), FdO2 wean 0.935 (0.923 +/- 0.010), first sweep step '
        '0.938 (0.923 +/- 0.010); DeLong p 0.26 and 0.31. rho 0.10: 0.839 / 0.843 / 0.837 (p 0.69, 0.26). Where the '
        'trial is cut does not matter, and observing full support is already enough.',
        f"v2.2 rho 0.04: {e8s('v22', '0.04')}; DeLong p vs deployed {f('v22.e8.rho0.04.fs.p', 2)} and "
        f"{f('v22.e8.rho0.04.fdo2.p', 2)}. rho 0.10: {f('v22.e8.rho0.1.fs.auc')} / {f('v22.e8.rho0.1.fdo2.auc')} / "
        f"{f('v22.e8.rho0.1.deployed.auc')} (p {f('v22.e8.rho0.1.fs.p', 2)}, {f('v22.e8.rho0.1.fdo2.p', 2)}). rho 0: "
        f"{f('v22.e8.rho0.fs.auc')} / {f('v22.e8.rho0.fdo2.auc')} / {f('v22.e8.rho0.deployed.auc')} (p "
        f"{f('v22.e8.rho0.fs.p', 2)}, {f('v22.e8.rho0.fdo2.p', 2)}).",
        'Update numbers; the conclusion holds.',
        f"E8 (v2.2; held-out, seed 3010; 20-seed mean +/- SD): rho 0: all {f('v22.e8.rho0.deployed.auc')}. rho 0.04: "
        f"{e8s('v22', '0.04')}; DeLong p vs deployed {f('v22.e8.rho0.04.fs.p', 2)} and {f('v22.e8.rho0.04.fdo2.p', 2)}. "
        f"rho 0.10: {f('v22.e8.rho0.1.fs.auc')} / {f('v22.e8.rho0.1.fdo2.auc')} / {f('v22.e8.rho0.1.deployed.auc')} (p "
        f"{f('v22.e8.rho0.1.fs.p', 2)}, {f('v22.e8.rho0.1.fdo2.p', 2)}). Where the trial is cut does not matter, and "
        f"observing full support is already enough.")

    lams = ('0', '0.25', '0.5', '1', '1.5', '2')
    add('FACTS.md section 7 (E4 measurement noise); Fig. 3',
        'rho 0: 1.000 -> 0.992 at lambda = 2 (0.9998, 0.9991, 0.9985, 0.9969, 0.9945, 0.9915). rho 0.04: 0.923 -> 0.914 '
        '(0.9232, 0.9212, 0.9207, 0.9191, 0.9167, 0.9139).',
        f"v2.2 rho 0: {', '.join(f(f'v22.e4.lam{l}.rho0.mean', 4) for l in lams)}; rho 0.04: "
        f"{', '.join(f(f'v22.e4.lam{l}.rho0.04.mean', 4) for l in lams)}; largest SD at rho 0 {f('v22.e4.max_sd_rho0', 4)}.",
        'Update numbers; conclusion (graceful degradation) holds.',
        f"Result (v2.2, CV AUC): rho 0: {f('v22.e4.lam0.rho0.mean')} -> {f('v22.e4.lam2.rho0.mean')} at lambda = 2 "
        f"({', '.join(f(f'v22.e4.lam{l}.rho0.mean', 4) for l in lams)} for lambda 0, 0.25, 0.5, 1, 1.5, 2). rho 0.04: "
        f"{f('v22.e4.lam0.rho0.04.mean')} -> {f('v22.e4.lam2.rho0.04.mean')} "
        f"({', '.join(f(f'v22.e4.lam{l}.rho0.04.mean', 4) for l in lams)}).")

    rhos = (('0', '0'), ('0.02', '0.02'), ('0.04', '0.04'), ('0.05', '0.05'), ('0.08', '0.08'), ('0.1', '0.10'), ('0.15', '0.15'))
    e3txt = '; '.join(f"{lab}: {f(f'v22.e3.{k}.cv_mean')} +/- {f(f'v22.e3.{k}.cv_sd')} [{f(f'v22.e3.{k}.vs_clean')}]"
                      for k, lab in rhos)
    add('FACTS.md section 7 (E3 reserve band); Fig. 2',
        'rho 0: 1.000 [1.000]; 0.02: 0.959 +/- 0.004 [0.999]; 0.04: 0.923 +/- 0.004 [0.999]; 0.05: 0.906 +/- 0.005 '
        '[0.999]; 0.08: 0.861 +/- 0.007 [0.998]; 0.10: 0.833 +/- 0.008 [0.998]; 0.15: 0.771 +/- 0.007 [0.998].',
        f"v2.2: {e3txt}.",
        'Update numbers.',
        f"E3 reserve band (v2.2; CV AUC, 20-seed mean +/- SD; AUC vs unperturbed labels in brackets): rho {e3txt}.")

    add('FACTS.md section 7 (E6 headline); Fig. 4',
        'E6 headline (held-out, seed 3010, n = 1,000, 78.7% positive): AUC 0.938 (95% CI 0.913-0.962, 2,000 bootstrap '
        'resamples), Brier 0.046, accuracy 0.951 (Youden 0.731); recall wean 0.986, fail 0.822; TP 776, TN 175, FP 38, '
        'FN 11. ECE 0.049.',
        f"v2.2: n {i('v22.e6.n_test')}, positive {pc('v22.e6.test_positive_pct')}; AUC {f('v22.e6.auc', 5)} (CI "
        f"{f('v22.e6.auc_ci95_lo', 4)}-{f('v22.e6.auc_ci95_hi', 4)} with bootstrap seed 0; bootstrap seeds 1-10 give "
        f"{f('v22.e6.ci_lo_other_boot_seeds_min')}-{f('v22.e6.ci_lo_other_boot_seeds_max')} to "
        f"{f('v22.e6.ci_hi_other_boot_seeds_min')}-{f('v22.e6.ci_hi_other_boot_seeds_max')}); Brier {f('v22.e6.brier', 5)}; "
        f"accuracy {f('v22.e6.acc_at_0_5')}; Youden {f('v22.e6.youden_threshold', 4)}; recall wean "
        f"{f('v22.e6.recall_wean', 4)}, fail {f('v22.e6.recall_fail', 4)}; TP {i('v22.e6.TP')}, TN {i('v22.e6.TN')}, FP "
        f"{i('v22.e6.FP')}, FN {i('v22.e6.FN')}; ECE {f('v22.e6.ece', 4)}.",
        'Update. The third decimal of the CI depends on the bootstrap seed (Monte Carlo error about 0.001-0.002).',
        f"E6 headline (v2.2; held-out, seed 3010, n = 1,000, {pc('v22.e6.test_positive_pct')} positive): AUC "
        f"{f('v22.e6.auc')} (95% CI {f('v22.e6.auc_ci95_lo')}-{f('v22.e6.auc_ci95_hi')}, 2,000 bootstrap resamples), "
        f"Brier {f('v22.e6.brier')}, accuracy {f('v22.e6.acc_at_0_5')} at threshold 0.5 (Youden threshold "
        f"{f('v22.e6.youden_threshold')}); recall wean {f('v22.e6.recall_wean')}, fail {f('v22.e6.recall_fail')}; TP "
        f"{i('v22.e6.TP')}, TN {i('v22.e6.TN')}, FP {i('v22.e6.FP')}, FN {i('v22.e6.FN')}. Expected calibration error "
        f"(10 quantile bins) {f('v22.e6.ece')}.")

    add('FACTS.md section 7 (E6 error structure)',
        'Reserve-perturbed patients are 3.5% of the test set (35 / 1,000) but 69.4% of errors; error rate 97.1% among '
        'perturbed vs 1.6% among unperturbed; false GO 38 = 17.8% of true failures, 24 of them perturbed; accuracy '
        'against unperturbed labels 0.984.',
        f"v2.2: perturbed {i('v22.e6.n_perturbed_in_test')} / 1,000; errors {i('v22.e6.n_errors')}; share from perturbed "
        f"{f('v22.e6.share_of_errors_from_perturbed', 4)}; error rate {f('v22.e6.error_rate_perturbed', 4)} vs "
        f"{f('v22.e6.error_rate_clean', 4)}; false GO {i('v22.e6.FP')} = {f('v22.e6.false_go_share_of_true_failures', 4)} of "
        f"true failures, {i('v22.e6.false_go_from_perturbed')} perturbed; accuracy vs unperturbed "
        f"{f('v22.e6.acc_vs_clean_labels', 4)}.",
        'Update numbers; the pattern (errors concentrate in perturbed patients) holds.',
        f"Error structure (v2.2): reserve-perturbed patients are {pc('v22.e6.pct_perturbed_in_test')} of the test set "
        f"({i('v22.e6.n_perturbed_in_test')} / 1,000) but {100 * R.get('v22.e6.share_of_errors_from_perturbed', 0):.1f}% "
        f"of errors; error rate {100 * R.get('v22.e6.error_rate_perturbed', 0):.1f}% among perturbed vs "
        f"{100 * R.get('v22.e6.error_rate_clean', 0):.1f}% among unperturbed; false GO (predicted wean, failed) "
        f"{i('v22.e6.FP')} = {100 * R.get('v22.e6.false_go_share_of_true_failures', 0):.1f}% of true failures, "
        f"{i('v22.e6.false_go_from_perturbed')} of them perturbed; accuracy against unperturbed labels "
        f"{f('v22.e6.acc_vs_clean_labels')}.")

    order5 = sorted([k for k in ('lr', 'svm', 'rf', 'gb', 'lgbm', 'et', 'xgb', 'knn', 'gnb', 'mlp')],
                    key=lambda k: -R.get(f'v22.e5.{k}.auc', 0))
    nm5 = {'lr': 'logistic regression', 'svm': 'SVM-RBF', 'rf': 'random forest', 'gb': 'gradient boosting',
           'lgbm': 'LightGBM', 'et': 'ExtraTrees', 'xgb': 'XGBoost', 'knn': 'k-NN (k = 25)', 'gnb': 'Gaussian NB',
           'mlp': 'MLP 64-32-16'}

    def e5one(k):
        p = '' if k == 'lr' else f"{f(f'v22.e5.{k}.p', 3)}; "
        return f"{nm5[k]} {f(f'v22.e5.{k}.auc')} ({p}{f(f'v22.e5.{k}.seed_mean')} +/- {f(f'v22.e5.{k}.seed_sd')})"
    sig = [nm5[k] for k in order5 if k != 'lr' and R.get(f'v22.e5.{k}.p', 1) < 0.05]
    nsig = [nm5[k] for k in order5 if k != 'lr' and R.get(f'v22.e5.{k}.p', 1) >= 0.05]
    sds = [R.get(f'v22.e5.{k}.seed_sd') for k in order5 if R.get(f'v22.e5.{k}.seed_sd') is not None]
    best_mean = max(order5, key=lambda k: R.get(f'v22.e5.{k}.seed_mean') or 0)
    verdict5 = ('Interpretation changes: Gaussian NB and the MLP are now the significantly worse models; k-NN no longer '
                f"is. Logistic regression has the highest seed-3010 held-out AUC, but on 20-seed means it "
                f"({f('v22.e5.lr.seed_mean')}) trails {nm5[best_mean]} ({f(f'v22.e5.{best_mean}.seed_mean')}), so say "
                f"'ties', not 'best'.")
    add('FACTS.md section 7 (E5 model class)',
        'ExtraTrees 0.939 (0.94; 0.924 +/- 0.013); ... k-NN (k = 25) 0.923 (0.009; ...); MLP 0.911 (0.002; ...). '
        'Interpretation: logistic regression ties the tree ensembles and SVM; k-NN and the MLP are significantly worse; '
        'the seed-to-seed SD (0.010-0.014) is as large as the spread among the top models.',
        f"v2.2 (held-out AUC seed 3010; own paired DeLong p vs logistic regression; 20-seed mean +/- SD): "
        f"{'; '.join(e5one(k) for k in order5)}; majority {f('v22.e5.majority.auc')}. p < 0.05: {', '.join(sig) or 'none'}.",
        verdict5,
        f"E5 (v2.2): {'; '.join(e5one(k) for k in order5)}; majority {f('v22.e5.majority.auc')}. Interpretation: "
        f"logistic regression ties the tree ensembles, SVM and {', '.join(x for x in nsig if x.startswith('k-NN')) or 'k-NN'}; "
        f"{' and '.join(sig)} are significantly worse; the seed-to-seed SD "
        f"({min(sds):.3f}-{max(sds):.3f}) is as large as the spread among the top models." if sds else 'n/a')

    add('FACTS.md section 7 (E7 ablation)',
        'ARDS class included: rho 0: 0.961 -> 1.000 (+0.039); rho 0.04: 0.888 -> 0.923 (+0.035). ARDS class excluded: '
        'rho 0: 0.897 -> 1.000 (+0.103); rho 0.04: 0.835 -> 0.923 (+0.088).',
        f"v2.2: included rho 0 {f('v22.e7.included.rho0.demo')} -> {f('v22.e7.included.rho0.plus')} "
        f"({sgn('v22.e7.included.rho0.delta', 3)}); rho 0.04 {f('v22.e7.included.rho0.04.demo')} -> "
        f"{f('v22.e7.included.rho0.04.plus')} ({sgn('v22.e7.included.rho0.04.delta', 3)}); excluded rho 0 "
        f"{f('v22.e7.excluded.rho0.demo')} -> {f('v22.e7.excluded.rho0.plus')} ({sgn('v22.e7.excluded.rho0.delta', 3)}); "
        f"rho 0.04 {f('v22.e7.excluded.rho0.04.demo')} -> {f('v22.e7.excluded.rho0.04.plus')} "
        f"({sgn('v22.e7.excluded.rho0.04.delta', 3)}).",
        'Update numbers; demographics are still strong by construction (0.969 at rho 0).',
        f"E7 (v2.2): ARDS class included: rho 0: {f('v22.e7.included.rho0.demo')} -> {f('v22.e7.included.rho0.plus')} "
        f"({sgn('v22.e7.included.rho0.delta', 3)}); rho 0.04: {f('v22.e7.included.rho0.04.demo')} -> "
        f"{f('v22.e7.included.rho0.04.plus')} ({sgn('v22.e7.included.rho0.04.delta', 3)}). ARDS class excluded: rho 0: "
        f"{f('v22.e7.excluded.rho0.demo')} -> {f('v22.e7.excluded.rho0.plus')} ({sgn('v22.e7.excluded.rho0.delta', 3)}); "
        f"rho 0.04: {f('v22.e7.excluded.rho0.04.demo')} -> {f('v22.e7.excluded.rho0.04.plus')} "
        f"({sgn('v22.e7.excluded.rho0.04.delta', 3)}).")

    lab = {'pre_hr': 'HR before the step', 'sw_hr': 'HR at the step', 'sw_pao2': 'PaO2 at the step',
           'pre_pao2': 'PaO2 before', 'd_pao2': 'delta PaO2', 'sw_spo2': 'SpO2 at the step', 'pre_spo2': 'SpO2 before',
           'ards_severity': 'ARDS class', 'bsa': 'BSA', 'has_copd': 'COPD', 'd_spo2': 'delta SpO2',
           'd_paco2': 'delta PaCO2', 'd_ph': 'delta pH', 'age': 'age', 'd_hr': 'delta HR'}
    top = (R.get('v22.coef.top10') or '').split(',')
    top2 = (R.get('v2.coef.top10') or '').split(',')
    top_ev = ', '.join(k + ' ' + sgn('v22.coef.' + k, 4) for k in top)
    top_word = ', '.join(lab.get(k, k) + ' ' + sgn('v22.coef.' + k, 2) for k in top)
    add('FACTS.md section 7 (deployed coefficients)',
        'delta SpO2 +1.67, HR before the step -1.29, HR at the step -1.28, SpO2 at the step +1.11, SpO2 before +0.97, '
        'delta PaCO2 +0.90, PaO2 before -0.87, delta pH -0.85, PaO2 at the step -0.81, BSA +0.50.',
        f"v2.2 top 10 by |coef|: {top_ev}; shared with the v2 top 10: "
        f"{len(set(top) & set(top2))}; rank of delta SpO2 in v2.2: {R.get('v22.coef.rank_d_spo2')} of 29; BSA "
        f"{sgn('v2.coef.bsa', 4)} -> {sgn('v22.coef.bsa', 4)}; design rank {R.get('v22.design.rank')} of 29 "
        f"({R.get('v22.design.n_dep')} exact linear dependencies).",
        'Update: the ranking changes (delta SpO2 drops out of the top 10) and BSA flips sign; with 7 exact dependencies '
        'the individual coefficients are not identifiable.',
        f"Deployed coefficients (v2.2, standardised, top): {top_word}. "
        f"(Correlated features, and the deltas are exact differences of other features; do not over-interpret signs.)")

    add('data/DATASET_OF_RECORD.md v2 verification sentence (if reused for v2.2)',
        'PaO2 57.6-115.4 over the protocol steps (lower values occur only at the pre-ECMO baseline and the '
        'post-decannulation reading).',
        f"v2.2: protocol-step minimum {f('v22.pao2_13.min', 2)} at {R.get('v22.pao2_13.min_step')}; post-decannulation "
        f"minimum {f('v22.pao2.final_min', 2)}; baseline minimum {f('v22.pao2.baseline_min', 2)}. v2: step minimum "
        f"{f('v2.pao2_13.min', 2)}, final {f('v2.pao2.final_min', 2)}, baseline {f('v2.pao2.baseline_min', 2)}.",
        'Does not carry over: in v2.2 only the baseline is lower than the protocol steps.',
        f"PaO2 {f('v22.pao2_13.min', 1)}-{f('v22.pao2_13.max', 1)} mmHg over the protocol steps (only the pre-ECMO "
        f"baseline is lower, minimum {f('v22.pao2.baseline_min', 1)}).")

    add('Paper Fig. 4 (reliability) caption',
        'v2: single favourable realisation (seed 3010 most favourable of the 20).',
        f"v2.2 bins (mean predicted, observed): " + ', '.join(
            f"({f(f'v22.e6.bin{b}.mean_pred')}, {f(f'v22.e6.bin{b}.obs', 2)})" for b in range(1, 11)) +
        f"; ECE {f('v22.e6.ece', 4)}; Brier {f('v22.e6.brier', 4)}; held-out AUC {f('v22.e6.auc')} vs 20-seed held-out "
        f"mean {f('v22.e5.lr.seed_mean')} +/- {f('v22.e5.lr.seed_sd')}.",
        'State that the panel is one realisation above the 20-seed mean, and avoid "well calibrated": bins 2 and 3 '
        'are off by about 0.11 and 0.16.',
        f"Reliability of the deployed model on one held-out realisation (reserve seed 3010; AUC {f('v22.e6.auc')}, above "
        f"the 20-seed held-out mean of {f('v22.e5.lr.seed_mean')} +/- {f('v22.e5.lr.seed_sd')}); 10 quantile bins of 100 "
        f"patients; Brier {f('v22.e6.brier')}, ECE {f('v22.e6.ece')}. The second and third bins are miscalibrated "
        f"(predicted {f('v22.e6.bin2.mean_pred', 2)} and {f('v22.e6.bin3.mean_pred', 2)}, observed "
        f"{f('v22.e6.bin2.obs', 2)} and {f('v22.e6.bin3.obs', 2)}).")

    add('Paper F3 "Fix and after" (Pilot A OLS), if the pilot sentence is moved to v2.2',
        'In Pilot A v2 (run with the v2 generator) ... (OLS, severities 0.15-0.35, n = 125, R^2 = 0.932) COPD lowers '
        'off-sweep PaO2 by 5.0 mmHg and fibrosis by 2.7 mmHg.',
        f"Recomputed v2 pilot: R^2 {f('ols.v2.r2')}, COPD {f('ols.v2.copd', 2)}, fibrosis {f('ols.v2.fib', 2)}, BMI "
        f"{f('ols.v2.bmi', 3)}, age {f('ols.v2.age', 3)}, residual SD {f('ols.v2.resid_sd', 2)}. Same OLS on v2.2 Pilot A "
        f"(n {i('ols.v22.n')}): R^2 {f('ols.v22.r2')}, COPD {f('ols.v22.copd', 2)}, fibrosis {f('ols.v22.fib', 2)}, BMI "
        f"{f('ols.v22.bmi', 3)}, age {f('ols.v22.age', 3)}, residual SD {f('ols.v22.resid_sd', 2)}.",
        'The v2 sentence is correct as a v2 statement. On v2.2 the effects are about twice as large but the linear '
        'model fits worse (residual SD 4.9 vs 2.2 mmHg, plateau above 0.30); label any quoted pilot effect with its generator.',
        f"In Pilot A v2.2 (same seeds and severities, FiO2 0.30) all 25 patients per severity are distinct; within a "
        f"severity (OLS, severities 0.15-0.35, n = 125, R^2 = {f('ols.v22.r2')}, residual SD {f('ols.v22.resid_sd', 1)} "
        f"mmHg) COPD lowers off-sweep PaO2 by {abs(R.get('ols.v22.copd', 0)):.1f} mmHg and fibrosis by "
        f"{abs(R.get('ols.v22.fib', 0)):.1f} mmHg (v2 pilot: {abs(R.get('ols.v2.copd', 0)):.1f} and "
        f"{abs(R.get('ols.v2.fib', 0)):.1f}).")

    add('F1 "after" text / E2-E7 interpretation (recovery class)',
        'v2: success by recovery class slow / medium / fast 0.249 / 0.844 / 1.000 (not stated in FACTS; c1 value).',
        f"v2.2: success {f('v22.succ.slow', 4)} / {f('v22.succ.medium', 4)} / {f('v22.succ.fast', 4)} (n "
        f"{i('v22.succ.n_slow')} / {i('v22.succ.n_medium')} / {i('v22.succ.n_fast')}); entry severity median "
        f"{f('v22.entry.median_slow')} / {f('v22.entry.median_medium')} / {f('v22.entry.median_fast')}; with COPD "
        f"{f('v22.succ.copd', 4)} (n {i('v22.succ.n_copd')}), without {f('v22.succ.nocopd', 4)} (n {i('v22.succ.n_nocopd')}).",
        'Informational: the class-to-label gradient changed shape (slow rises, medium falls); entry severity still '
        'depends on the class by construction.',
        f"In v2.2 entry severity still depends on the recovery class by construction (median {f('v22.entry.median_slow')} / "
        f"{f('v22.entry.median_medium')} / {f('v22.entry.median_fast')} for slow / medium / fast), and success is "
        f"{f('v22.succ.slow')} / {f('v22.succ.medium')} / {f('v22.succ.fast')}; with COPD {f('v22.succ.copd')}, without "
        f"{f('v22.succ.nocopd')}.")
    return C


def jdefault(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def main():
    if '--claims-only' in sys.argv:
        J = json.load(open(OUT))
        J['claims'] = build_claims(J['recomputed'])
        json.dump(J, open(OUT, 'w'), indent=1, default=jdefault)
        for c in J['claims']:
            print(json.dumps(c, ensure_ascii=True))
        print(f'claims rebuilt: {len(J["claims"])} -> {OUT}')
        return

    log('snapshot before')
    before = snapshot()
    env = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
               sklearn=sklearn.__version__, machine=platform.machine(), system=platform.system())
    try:
        import lightgbm
        import xgboost
        env.update(lightgbm=lightgbm.__version__, xgboost=xgboost.__version__)
    except Exception as ex:  # pragma: no cover
        env['import_error'] = repr(ex)

    # provenance
    for tag in ('v22', 'v2'):
        man = json.load(open(MANIFEST[tag]))
        h = before[os.path.relpath(DATA[tag], ROOT)][0]
        put(tag, 'prov.sha8', h[:8])
        put(tag, 'prov.sha_match', h == man['output_sha256'])
        put(tag, 'prov.sha256', h)
        retire = man['entry_retire']
        offs = [retire['fast'] - 0.80, retire['medium'] - 0.55, retire['slow'] - 0.25]   # default spacing 0.80/0.55/0.25
        put(tag, 'calib.offset', float(np.mean(offs)))
        put(tag, 'calib.offset_spread', float(max(offs) - min(offs)))
        put(tag, 'manifest.membrane_po2_slope', man.get('membrane_po2_slope'))
        put(tag, 'manifest.errors', man.get('errors'))
    R['const.pio2_100'] = (760 - 47) * 1.0
    R['const.pio2_equals_manifest_slope'] = R['const.pio2_100'] == R['v22.manifest.membrane_po2_slope']

    log('load v2.2 and v2 CSVs')
    raw = {tag: pd.read_csv(DATA[tag]) for tag in ('v22', 'v2')}
    for tag in ('v22', 'v2'):
        d = facts(raw[tag], tag)
        single_variable_aucs(d, tag)
        linearity(d, tag)
    same_profiles(raw['v22'], raw['v2'])
    log('v1 cohort')
    v1_cohort()
    log('pilots')
    pilots_all()

    # paper caption placeholders (read only)
    txt = open(SECTION_F).read()
    R['paper.tbd_rise_present'] = r'\TBD{v2.1 \% rise}' in txt
    R['paper.tbd_700_present'] = r'\TBD{v2.1 \% above 700\,mmHg}' in txt

    res = {}
    for tag in ('v22', 'v2'):
        res[tag] = run_models(tag, raw[tag], spread=(tag == 'v22' and not SKIP_E5_SPREAD))
        R[f'{tag}.e4.max_sd_rho0'] = max(R[f'{tag}.e4.lam{lam:g}.rho0.sd'] for lam in LAMS)
        R[f'{tag}.e6.test_positive_pct'] = 100 * R[f'{tag}.e6.test_positive_rate']
        R[f'{tag}.e6.bin_n_min'] = min(R[f'{tag}.e6.bin{i}.n'] for i in range(1, 11))
        compare_saved(tag, res[tag])

    log('compare with reported values')
    reported_values()
    rows = []
    for e in REPORTED:
        rec = R.get(e['key'])
        rows.append({**e, 'recomputed': rec, 'match': check(rec, e['reported'], e['prec'])})

    after = snapshot()
    unchanged = before == after
    claims = build_claims(R)
    out = dict(script=os.path.relpath(__file__, ROOT), environment=env, skip_e5_spread=SKIP_E5_SPREAD,
               inputs_unchanged=unchanged, snapshot_before=before,
               changed_files=[k for k in after if before.get(k) != after.get(k)],
               comparisons=rows, saved_output_comparisons=SAVED_CMP, recomputed=R, claims=claims,
               runtime_s=round(time.time() - T0, 1))
    json.dump(out, open(OUT, 'w'), indent=1, default=jdefault)

    # ---------------------------------------------------------------- report
    print('\n=== reported vs recomputed (tolerance: half a unit of the reported precision) ===')
    for r in rows:
        st = {True: 'ok  ', False: 'FAIL', None: 'n/a '}[r['match']]
        print(f'{st} {r["agent"]:<28s} {r["item"]:<92s} reported {str(r["reported"]):>12s}   '
              f'recomputed {fmt(r["recomputed"], r["prec"])}')
    print('\n=== summary by source ===')
    for ag in dict.fromkeys(r['agent'] for r in rows):
        sub = [r for r in rows if r['agent'] == ag]
        print(f'{ag:<30s} checked {sum(r["match"] is not None for r in sub):4d}   match '
              f'{sum(r["match"] is True for r in sub):4d}   MISMATCH {sum(r["match"] is False for r in sub):3d}   '
              f'not recomputed {sum(r["match"] is None for r in sub):3d}')
    print('\n=== saved experiment outputs reproduced from the raw CSVs ===')
    for tag in ('v22', 'v2'):
        sub = [s for s in SAVED_CMP if s['dataset'] == tag]
        print(f'{tag}: {sum(s["match"] for s in sub)} of {len(sub)} saved cells reproduced')
        for s in sub:
            if not s['match']:
                print(f'   MISMATCH {s["what"]}: saved {s["saved"]} recomputed {s["recomputed"]}')
    print('\n=== mismatches ===')
    for r in rows:
        if r['match'] is False:
            print(f'{r["agent"]} | {r["item"]} | reported {r["reported"]} | recomputed {fmt(r["recomputed"], r["prec"])}')
    print(f'\ninputs and saved outputs unchanged by this run: {unchanged}')
    print(f'written {OUT}   runtime {time.time() - T0:.1f} s')


if __name__ == '__main__':
    main()
