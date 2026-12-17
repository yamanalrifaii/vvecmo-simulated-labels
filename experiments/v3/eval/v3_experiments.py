#!/usr/bin/env python3
"""
Paper 1's model-based evaluation repeated on the v3 datasets (Pulse 4.4.0 ECMO device; spontaneous and ventilated arms).
Plan and every v3-specific choice, fixed before the first fit: experiments/v3/eval/EVAL_PLAN.md.

Paper 1's code is imported, not copied:
  experiments/v2_experiments.py                    E2-E8, figures, models, seeds, splits, error model
  experiments/v2/evidence/v22_claim_diff.py        noise sweep by feature block (e4_rec), best_threshold, uni
  experiments/v2/evidence/v22_reserve_variants.py  boundary_probs, summarise
Only load(), E1 and the label-defining quantities are rebuilt for v3.

Parts (--part, default core):
  core       E1 (v3 failure budget), E2, E3, E4, E7, E8, E6, figures, c2_v3.json (single variables, one-cut-off rule,
             construction, label-noise asymmetry, first-step change vs error), noise_by_block.csv
  reserve    reserve mechanisms NCAR / NAR / NNAR with the sustained-margin oracle -> reserve_v3.json
  e5         model comparison (10 models, DeLong, 20-seed spread) -> e5_model_comparison.csv
  transport  E9: the deployed model across v2.2, v3 spontaneous and v3 ventilated -> transport/e9_transport.{csv,json}
Usage (repo root):
  backend/.venv/bin/python -I experiments/v3/eval/v3_experiments.py --arm spontaneous [--reading med|last]
      [--part core|reserve|e5|transport] [--exclude-prechallenge]
Outputs: experiments/v3/eval/<arm>_<reading>[_noprefail]/ (transport: experiments/v3/eval/transport/).
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict, train_test_split

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments'), os.path.join(ROOT, 'experiments', 'v2', 'evidence')]
import v2_experiments as ve            # noqa: E402  Paper 1's evaluation
import v22_claim_diff as cd            # noqa: E402  Paper 1's extra analyses (definitions only)
import v22_reserve_variants as rv      # noqa: E402  Paper 1's reserve mechanisms (definitions only)

DATA = {'spontaneous': 'data/v3/vv_ecmo_v3_spont_5000', 'ventilated': 'data/v3/vv_ecmo_v3_vent_5000',
        'ventilated_pct': 'data/v3/vv_ecmo_v3_ventpct_5000',   # added 2026-11-03: pressure set per patient (6 mL/kg PBW)
        'ventilated_pctbmr': 'data/v3/vv_ecmo_v3_ventpctbmr_5000'}   # added 2026-11-08: run C, metabolic rate from PBW
TS = {'spontaneous': 'data/v3/from_box/full_spont_2026-10-26/x/data/v3/vv_ecmo_v3_spont_5000_ts',
      'ventilated': 'data/v3/from_box/full_vent_2026-10-28/x/data/v3/vv_ecmo_v3_vent_5000_ts',
      'ventilated_pct': 'data/v3/from_box/full_ventpct_2026-11-03/x/data/v3/vv_ecmo_v3_ventpct_5000_ts',
      'ventilated_pctbmr': 'data/v3/from_box/full_ventpctbmr_2026-11-08/x/data/v3/vv_ecmo_v3_ventpctbmr_5000_ts'}
TS_ARM = {'ventilated_pct': 'ventilated', 'ventilated_pctbmr': 'ventilated'}             # time-series files are named by the generator's arm
V22 = 'data/vv_ecmo_pulse_v22_5000.csv'
LABEL = 'label_elso_sustained'
ARDS = {'mild': 0, 'moderate': 1, 'severe': 2}
# lambda-1 error SD at each ELSO threshold (Paper 1's sigma_1: PaO2 max(15, 15%)/1.96 at 70; pH 0.04/1.96; RR 3.15/1.96)
SIG_AT_THR = {'pao2': max(15.0, 0.15 * 70) / 1.96, 'ph': 0.04 / 1.96, 'rr': (3.88 + 2.42) / 2 / 1.96}
SUSTAIN_N = 3
NNAR_MMHG = [1.0, 2.0, 5.0, 10.0]                       # Paper 1's scales, converted to PaO2 error SDs
STAGES = {'fs': 'fs', 'pre': 'fdo2_21', 'sw': 'sg_3'}


def P(rel):
    return os.path.join(ROOT, rel)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def nat(o):
    return rv.nat(o)


# --------------------------------------------------------------------------- data
def load(arm, reading, exclude_prechallenge=False):
    """v3 rows as Paper 1's feature frame: same column names, so v2_experiments' E2-E8 run unchanged."""
    stem = P(DATA[arm])
    man = json.load(open(stem + '.manifest.json'))
    assert sha256(stem + '.csv') == man['output_sha256'], 'CSV does not match its manifest'
    d = pd.read_csv(stem + '.csv', low_memory=False).sort_values('patient_id').reset_index(drop=True)
    if exclude_prechallenge:
        pre = (d.fail_readiness_med | d.fail_fdo2_wean_med | d.fail_sweep_wean_med).astype(bool)
        d = d[~pre].reset_index(drop=True)
    suf = '_med' if reading == 'med' else ''
    X = pd.DataFrame(index=d.index)
    X['age'] = d.age.astype(float)
    X['sex'] = d.sex.astype(float)
    X['bsa'] = d.bsa.astype(float)
    X['ards_severity'] = d.ards_class.map(ARDS).astype(float)          # Berlin class (0/1/2), Paper 1's name
    X['etiology'] = d.etiology.map(ve.ETI).astype(float)
    X['has_copd'] = d.has_copd.astype(float)
    X['has_pulmonary_fibrosis'] = d.has_pulmonary_fibrosis.astype(float)
    X['days_on_ecmo'] = d.days_on_ecmo.astype(float)
    for v in ve.VIT:
        scale = 100.0 if v == 'spo2' else 1.0                           # v3 stores SpO2 as a fraction
        for stage, step in STAGES.items():
            X[f'{stage}_{v}'] = d[f'{step}_{v}{suf}'].astype(float) * scale
        X[f'd_{v}'] = X[f'sw_{v}'] - X[f'pre_{v}']
        X[f'df_{v}'] = X[f'pre_{v}'] - X[f'fs_{v}']
    y = d[LABEL].astype(int).values
    assert not X.isna().any().any(), 'missing values in features'
    return d, X, y, man


def load_v22():
    ve.CSV = P(V22)
    d, X, y = ve.load()
    return d, X, y


# --------------------------------------------------------------------------- E1 (v3)
def e1_v3(d, out):
    """First stage whose median-rule check fails (the protocol kept running); then the challenge outcome."""
    sw1 = (d.sg_3_ph_med < 7.25) | (d.sg_3_rr_med > 28)
    later = (d.sg_2_ph_med < 7.25) | (d.sg_2_rr_med > 28) | (d.sg_1_ph_med < 7.25) | (d.sg_1_rr_med > 28)
    stage = np.select([d.fail_readiness_med == 1, d.fail_fdo2_wean_med == 1, sw1, later],
                      ['Not ready (ELSO Table 5)', 'Fails the FdO2 wean', 'Fails at the first sweep step (4->3 L/min)',
                       'Fails later in the sweep wean'], default='Reaches the off-sweep challenge without a failed check')
    served = {'Not ready (ELSO Table 5)': 'observed', 'Fails the FdO2 wean': 'observed',
              'Fails at the first sweep step (4->3 L/min)': 'observed', 'Fails later in the sweep wean': 'predicted',
              'Reaches the off-sweep challenge without a failed check': 'predicted'}
    rows = []
    for s in served:
        m = stage == s
        rows.append(dict(stage=s, n=int(m.sum()), served_as=served[s],
                         challenge_wean=int((d[LABEL][m] == 1).sum()), challenge_fail=int((d[LABEL][m] == 0).sum())))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, 'e1_failure_budget.csv'), index=False)
    return t


# --------------------------------------------------------------------------- label-defining quantities
def sustained_margin(arm, ids):
    """Per patient: closest approach of any SUSTAIN_N-sample run to each ELSO threshold over the challenge, in lambda-1
    error SDs (>= 0 means no sustained failure), and the smallest of the three. From the stored 30-s time series."""
    rows = {}
    for pid in ids:
        path = os.path.join(P(TS[arm]), f'{pid}_{TS_ARM.get(arm, arm)}.csv.gz')
        ts = pd.read_csv(gzip.open(path))
        off = ts[ts.label == 'off']
        w = lambda s, f: getattr(s.rolling(SUSTAIN_N), f)().dropna()
        m = {'pao2': (w(off.pao2, 'max').min() - 70.0) / SIG_AT_THR['pao2'],
             'ph': (w(off.ph, 'max').min() - 7.25) / SIG_AT_THR['ph'],
             'rr': (28.0 - w(off.rr, 'min').max()) / SIG_AT_THR['rr']}
        rows[pid] = dict(**{f'margin_{k}': v for k, v in m.items()}, margin=min(m.values()),
                         binding=min(m, key=m.get), n_off=len(off))
    return pd.DataFrame.from_dict(rows, orient='index')


def end_label_flip_rate(d, lam):
    """Expected share of end labels (125-min single reading, v2.2 rule) changed by independent errors on PaO2, pH, RR."""
    pao2, ph, rr = d.off_125min_pao2.values, d.off_125min_ph.values, d.off_125min_rr.values
    sp = lam * np.maximum(15.0, 0.15 * pao2) / 1.96
    p_ok = (stats.norm.cdf((pao2 - 70) / sp) * stats.norm.cdf((ph - 7.25) / (lam * 0.04 / 1.96)) *
            stats.norm.cdf((28 - rr) / (lam * SIG_AT_THR['rr'])))
    y = d.label_elso_end.values
    return float(np.mean(np.where(y == 1, 1 - p_ok, p_ok)))


# --------------------------------------------------------------------------- core
def c2_extras(arm, d, X, y, out, with_margin=True):
    r = {}
    # single variables (oriented AUC), the 21 observed readings, the 7 deltas and the hidden / profile variables
    obs = [f'{s}_{v}' for s in ('fs', 'pre', 'sw') for v in ve.VIT] + ve.DL
    for c in obs:
        r[f'uni_auc.{c}'] = cd.uni(y, X[c])[0]
    for c, src in (('entry_severity', d.entry_severity), ('has_copd', d.has_copd),
                   ('has_pulmonary_fibrosis', d.has_pulmonary_fibrosis), ('age', d.age)):
        r[f'uni_auc.{c}'] = cd.uni(y, src)[0]
    best = max(obs, key=lambda c: r[f'uni_auc.{c}'])
    r['best_single_observed_reading'] = best
    # one cut-off on a single reading, in sample and 5-fold CV (Paper 1: PaO2 after the FdO2 wean, 98.4% CV)
    for c in sorted({best, 'pre_pao2', 'sw_pao2', 'sw_paco2', 'sw_ph', 'fs_pao2', 'fs_ph', 'fs_paco2'}):
        x = X[c].values.astype(float)
        sgn = 1.0 if roc_auc_score(y, x) >= 0.5 else -1.0           # orient so that higher = wean
        xo = sgn * x
        acc, thr = cd.best_threshold(xo, y)
        hit = np.zeros(len(y), bool)
        for a_, b_ in StratifiedKFold(5, shuffle=True, random_state=42).split(xo, y):
            _, t = cd.best_threshold(xo[a_], y[a_])
            hit[b_] = (xo[b_] >= t).astype(int) == y[b_]
        r[f'cut.{c}'] = dict(direction='higher weans' if sgn > 0 else 'lower weans', acc_in_sample=acc,
                             threshold=sgn * thr, acc_cv5=float(hit.mean()), n_errors_cv5=int((~hit).sum()))
    # construction: demographics predict the hidden entry severity (CV R^2), HR as an engine readout of injury
    es = d.entry_severity.values.astype(float)
    kf = KFold(5, shuffle=True, random_state=42)

    def cv_r2(model, cols):
        pr = cross_val_predict(model, X[cols], es, cv=kf)
        return float(1 - ((es - pr) ** 2).sum() / ((es - es.mean()) ** 2).sum())
    r['entry_severity_cv_r2.demographics8_linear'] = cv_r2(LinearRegression(), ve.DEMO)
    r['entry_severity_cv_r2.demographics8_gbr'] = cv_r2(GradientBoostingRegressor(random_state=0), ve.DEMO)
    for c in ('fs_hr', 'fs_pao2', 'fs_paco2', 'fs_rr', 'pre_pao2', 'sw_paco2', 'sw_rr'):
        r[f'spearman.{c}_vs_entry_severity'] = float(stats.spearmanr(X[c], es).correlation)
    for lab in (0, 1):
        for c in ('fs_hr', 'fs_rr', 'sw_paco2', 'sw_rr'):
            r[f'{c}.label{lab}.median'] = float(np.median(X[c].values[y == lab]))
    # label-noise asymmetry (end reading) and the first-step change against the lambda-1 error
    for lam in (0.25, 0.5, 1.0, 2.0):
        r[f'expected_end_label_flip_rate_lambda_{lam:g}'] = end_label_flip_rate(d, lam)
    s1 = np.maximum(5.0, 0.08 * X.pre_paco2.values) / 1.96
    r['paco2_first_step_change.median_mmHg'] = float(np.median(X.d_paco2))
    r['paco2_first_step_change.median_over_sigma1'] = float(np.median(X.d_paco2.values / s1))
    r['ph_first_step_change.median'] = float(np.median(X.d_ph))
    r['ph_first_step_change.median_over_sigma1'] = float(np.median(X.d_ph.values / (0.04 / 1.96)))
    r['rr_first_step_change.median'] = float(np.median(X.d_rr))
    r['rr_first_step_change.median_over_sigma1'] = float(np.median(X.d_rr.values / SIG_AT_THR['rr']))
    if with_margin:
        mg = sustained_margin(arm, d.patient_id).loc[d.patient_id]
        z = mg.margin.values
        r['margin.reproduces_label'] = bool((((z >= 0).astype(int)) == y).all())
        r['margin.n_disagree'] = int((((z >= 0).astype(int)) != y).sum())
        r['margin.oracle_clean_auc'] = float(roc_auc_score(y, z))
        r['margin.binding_counts'] = mg.binding.value_counts().to_dict()
        for wv in (0.1, 0.25, 0.5, 1.0):
            r[f'margin.n_within_{wv:g}_sd'] = int((np.abs(z) <= wv).sum())
        mg.to_csv(os.path.join(out, 'sustained_margin.csv'))
    json.dump(nat(r), open(os.path.join(out, 'c2_v3.json'), 'w'), indent=1)
    return r


def core(arm, d, X, y, out):
    t0 = time.time()
    print('\nE1 failure budget (v3)\n', e1_v3(d, out).to_string(index=False), flush=True)
    print('\nE2 where the signal lives\n', ve.e2(X, y).to_string(index=False), flush=True)
    t3 = ve.e3(X, y)
    print('\nE3 reserve band\n', t3.to_string(index=False), flush=True)
    t4 = ve.e4(X, y)
    print('\nE4 noise sweep\n', t4.to_string(index=False), flush=True)
    print('\nE7 ablation\n', ve.e7(X, y).to_string(index=False), flush=True)
    print('\nE8 boundary placement\n', ve.e8(X, y).to_string(index=False), flush=True)
    h, coef, p, yt = ve.e6(X, y, d)
    print('\nE6 headline\n', json.dumps(h, indent=1), flush=True)
    print('\nE6 top-10 standardized coefficients\n', coef.head(10).round(3).to_string(), flush=True)
    ve.figures(t3, t4, p, yt)
    # perfect-ranker (a + b)/2 at each rho for this success rate (Paper 1, FACTS section 7)
    pr = {str(rho): cd.flip_ceiling(float(y.mean()), rho) for rho in ve.RHOS}
    json.dump(nat(pr), open(os.path.join(out, 'perfect_ranker.json'), 'w'), indent=1)
    nb = pd.DataFrame(cd.e4_rec(X, y))
    nb.to_csv(os.path.join(out, 'noise_by_block.csv'), index=False)
    print('\nNoise by feature block (rho 0)\n', nb[nb.rho == 0].pivot(index='lam', columns='set', values='cv_auc_mean')
          .round(4).to_string(), flush=True)
    # margins for the full arm only, not the subset without pre-challenge failures (was len(d) == 4973, which run C's
    # 4,971 rows would fail; the same choice for every earlier arm)
    r = c2_extras(arm, d, X, y, out, with_margin=not out.endswith('_noprefail'))
    print('\nC2 extras\n', json.dumps({k: v for k, v in nat(r).items() if not k.startswith('uni_auc')}, indent=1))
    top = sorted(((k[8:], v) for k, v in r.items() if k.startswith('uni_auc.')), key=lambda kv: -kv[1])[:8]
    print('top single variables', [(k, round(v, 4)) for k, v in top])
    print(f'core done in {time.time() - t0:.0f} s', flush=True)


# --------------------------------------------------------------------------- reserve mechanisms
def reserve(arm, d, X, y, out):
    t0 = time.time()
    mg = pd.read_csv(os.path.join(out, 'sustained_margin.csv'), index_col=0).loc[d.patient_id]
    z = mg.margin.values.astype(float)
    assert (((z >= 0).astype(int)) == y).all(), 'margin does not reproduce the label'
    N, nw, nf = len(y), int(y.sum()), int((1 - y).sum())
    mechs = {}
    for r_ in rv.RHO_EQ:
        t = r_ * N
        mechs[('NCAR', r_)] = (np.full(N, r_), {})
        mechs[('NAR wean->fail', r_)] = (np.where(y == 1, t / nw, 0.0), {})
        mechs[('NAR fail->wean', r_)] = (np.where(y == 0, t / nf, 0.0), {})
        for s in NNAR_MMHG:
            # rv.boundary_probs measures distance from 70; pass the margin shifted by 70 so it measures |z|
            p, A = rv.boundary_probs(z + 70.0, s / SIG_AT_THR['pao2'], t)
            mechs[(f'NNAR boundary s={s:g} mmHg-equivalent', r_)] = (p, dict(A=A, s_in_sd=s / SIG_AT_THR['pao2']))
    res = {}
    for (name, r_), (p, info) in mechs.items():
        info['max_flip_probability'] = float(p.max())
        if name.startswith('NAR') and p.max() >= 1.0:
            # class-dependent flips need more flips than the class holds (v3 spontaneous has 278 failures): every label
            # of that class flips, one class is left, AUC is undefined. Recorded, not run.
            res[f'{name} | rho_eq {r_:g}'] = dict(mechanism=name, rho_eq=r_, info=info, infeasible=True)
            print(f'{name:40s} rho {r_:4.2f} infeasible: flip probability {p.max():.2f} in its class', flush=True)
            continue
        rows = []
        for seed in ve.SEEDS:
            f = np.random.default_rng(seed).random(N) < p
            yn = y.copy()
            yn[f] = 1 - yn[f]
            a = float((y[yn == 1] == 1).mean())
            b = float((y[yn == 0] == 0).mean())
            oof = cross_val_predict(ve.lr(), X[ve.DEPLOYED], yn, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                                    method='predict_proba')[:, 1]
            auc_n, auc_c, orc = roc_auc_score(yn, oof), roc_auc_score(y, oof), roc_auc_score(yn, z)
            rows.append(dict(seed=seed, n_flips=int(f.sum()), wean_to_fail=int((f & (y == 1)).sum()),
                             fail_to_wean=int((f & (y == 0)).sum()), perfect_ranker_blind=(a + b) / 2,
                             oracle_margin_auc=float(orc), model_cv_auc_flipped=float(auc_n),
                             model_cv_auc_clean=float(auc_c),
                             affine_residual=float(auc_n - (0.5 + (a + b - 1) * (auc_c - 0.5))),
                             model_minus_blind=float(auc_n - (a + b) / 2), model_minus_oracle=float(auc_n - orc),
                             flips_within_quarter_sd=int((f & (np.abs(z) <= 0.25)).sum())))
        sm = rv.summarise(rows)
        res[f'{name} | rho_eq {r_:g}'] = dict(mechanism=name, rho_eq=r_, info=info, summary=sm, per_seed=rows)
        print(f"{name:40s} rho {r_:4.2f} flips {sm['n_flips']['mean']:6.1f} | model {sm['model_cv_auc_flipped']['mean']:.4f}"
              f" +/- {sm['model_cv_auc_flipped']['sd']:.4f} | (a+b)/2 {sm['perfect_ranker_blind']['mean']:.4f}"
              f" | oracle {sm['oracle_margin_auc']['mean']:.4f} | model-oracle {sm['model_minus_oracle']['mean']:+.4f}"
              f" | clean {sm['model_cv_auc_clean']['mean']:.4f}", flush=True)
    e3 = pd.read_csv(os.path.join(out, 'e3_reserve_band.csv')).set_index('rho')
    chk = {str(r_): dict(this=res[f'NCAR | rho_eq {r_:g}']['summary']['model_cv_auc_flipped']['mean'],
                         e3=float(e3.loc[r_, 'cv_auc_mean'])) for r_ in rv.RHO_EQ}
    json.dump(nat(dict(arm=arm, n=N, results=res, e3_consistency=chk, runtime_s=time.time() - t0)),
              open(os.path.join(out, 'reserve_v3.json'), 'w'), indent=1)
    print('E3 consistency', chk)


# --------------------------------------------------------------------------- E9 transport
def transport(reading):
    out = os.path.join(HERE, 'transport' + ('' if reading == 'med' else f'_{reading}'))
    os.makedirs(out, exist_ok=True)
    sets = {}
    d22, X22, y22 = load_v22()
    sets['v2.2'] = (X22.set_index(d22.patient_id), pd.Series(y22, index=d22.patient_id))
    for arm, nm in (('spontaneous', 'v3 spontaneous'), ('ventilated', 'v3 ventilated'),
                    ('ventilated_pct', 'v3 ventilated, per-patient pressure')):
        d, X, y, _ = load(arm, reading)
        sets[nm] = (X.set_index(d.patient_id), pd.Series(y, index=d.patient_id))
    ids = sorted(set.intersection(*(set(s[1].index) for s in sets.values())))
    # the split is stratified on the first three datasets' labels only, so adding a dataset leaves it unchanged
    strat = sum((2 ** k) * sets[n][1].loc[ids].values for k, n in enumerate(list(sets)[:3]))
    tr, te = train_test_split(np.array(ids), test_size=0.2, random_state=42, stratify=strat)
    rows = []
    for src, (Xs, ys) in sets.items():
        m = ve.lr().fit(Xs.loc[tr, ve.DEPLOYED], ys.loc[tr])
        for tgt, (Xt, yt) in sets.items():
            p = m.predict_proba(Xt.loc[te, ve.DEPLOYED])[:, 1]
            yy = yt.loc[te].values
            pred = (p >= 0.5).astype(int)
            rows.append(dict(train=src, test=tgt, n_train=len(tr), n_test=len(te), auc=roc_auc_score(yy, p),
                             acc_at_0_5=float((pred == yy).mean()), brier=brier_score_loss(yy, p),
                             recall_fail=float((pred[yy == 0] == 0).mean()), recall_wean=float((pred[yy == 1] == 1).mean()),
                             mean_predicted=float(p.mean()), observed_success=float(yy.mean())))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(out, 'e9_transport.csv'), index=False)
    json.dump(nat(dict(reading=reading, n_shared=len(ids), n_train=len(tr), n_test=len(te), rows=rows,
                       note='v2.2 features are single readings; v3 features follow --reading')),
              open(os.path.join(out, 'e9_transport.json'), 'w'), indent=1)
    print(t.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=list(DATA), default='spontaneous')
    ap.add_argument('--reading', choices=['med', 'last'], default='med')
    ap.add_argument('--part', choices=['core', 'reserve', 'e5', 'transport'], default='core')
    ap.add_argument('--exclude-prechallenge', action='store_true')
    a = ap.parse_args()
    if a.part == 'transport':
        transport(a.reading)
        return
    out = os.path.join(HERE, f"{a.arm}_{a.reading}{'_noprefail' if a.exclude_prechallenge else ''}")
    os.makedirs(out, exist_ok=True)
    ve.OUT = out
    d, X, y, man = load(a.arm, a.reading, a.exclude_prechallenge)
    print(f'arm {a.arm}  reading {a.reading}  n {len(y)}  success {y.mean():.4f}  features {len(ve.DEPLOYED)}  '
          f'csv sha256 {man["output_sha256"][:12]}  out {out}', flush=True)
    if a.part == 'core':
        core(a.arm, d, X, y, out)
    elif a.part == 'reserve':
        reserve(a.arm, d, X, y, out)
    else:
        print('\nE5 model comparison\n', ve.e5(X, y).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
