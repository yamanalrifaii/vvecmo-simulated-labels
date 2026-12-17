#!/usr/bin/env python3
"""
v2.2 claim diff: the numbers behind every qualitative claim of paper/methods/FACTS.md section 7 (C2, written for v2)
and of the draft sections 04_failure_modes, 05_checklist, 06_generator and 08_limitations, re-checked on the v2.2
dataset of record (data/vv_ecmo_pulse_v22_5000.csv).

Output: experiments/v2/evidence/v22_claim_diff.json (stdout saved as v22_claim_diff.stdout).
Run:    backend/.venv/bin/python -B experiments/v2/evidence/v22_claim_diff.py | tee experiments/v2/evidence/v22_claim_diff.stdout

Read-only with respect to the project. It reads data/*.csv (v1, v2, v2.2 and the pilots), experiments/v2/*,
experiments/v22/* and experiments/v2/evidence/*.json, and writes only v22_claim_diff.json. No Pulse, no simulation.
It imports experiments/v2_experiments.py for the shared definitions (load, perturb, lr, cv_auc, add_noise, delong_p,
split, models, feature lists, seeds) and experiments/review_response.py for the v1 modelling cohort. It never calls
v2_experiments' e1..e8 (they write files) and points that module's OUT at a temporary directory as a second guard.
Hashes of every saved input are recorded before and after the run.

Sections
  P    provenance: sha256 of each dataset and pilot vs its manifest; saved inputs hashed before and after
  R    E2-E8 recomputed on v2.2 with the same seeds, splits and models (E5 also on v2), compared with the saved files
  N1   perfect-ranker ceiling under independent label flips (analytic and exact per seed), v2 and v2.2
  N2   seed 3010 among the 20 reserve seeds: CV rank, held-out rank, flipped labels in the held-out set
  N3   E5 in every seed: paired DeLong p vs logistic regression, paired AUC differences; Holm at seed 3010
  N4   noise sweep without the noise-free demographics, and for single feature blocks
  N5   construction: entry severity from demographics (CV R^2), Berlin-class and recovery-class AUCs, success by class
  N6   single variables (25 univariate AUCs), PaO2 link, one-variable threshold rule
  N7   labels near the 70 mmHg threshold; flips implied by the E4 PaO2 error model applied to the label reading
  N8   v2 vs v2.2 labels on the same patients; held-out set overlap
  N9   fibrosis effect with and without COPD on the full data (OLS, spline in entry severity)
  N10  Pilot A within-severity OLS (specification of f3_analysis.py), v2 and v2.2; COPD gap per severity
  N11  actuator dose-response: FdO2 wean -> PaO2, sweep wean -> PaCO2, per patient
  N12  v2 patients whose PaCO2 fell at the first sweep step
  N13  E6 coefficient stability v2 -> v2.2; design rank
  N14  C1 after-values recomputed (for the mismatch checks)
  M    values reported to this step (C1 after, figures, C2) vs the values recomputed here
"""
import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import SplineTransformer, StandardScaler

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
import v2_experiments as ve  # noqa: E402  shared definitions; its e1..e8 are never called (they write files)
import review_response as rr  # noqa: E402  v1 modelling cohort
GUARD_DIR = tempfile.mkdtemp(prefix='v22_claim_diff_guard_')
ve.OUT = GUARD_DIR

SCRIPT = 'experiments/v2/evidence/v22_claim_diff.py'
OUT_JSON = 'experiments/v2/evidence/v22_claim_diff.json'
DATA = {'v2': 'data/vv_ecmo_pulse_v2_5000.csv', 'v22': 'data/vv_ecmo_pulse_v22_5000.csv'}
RESDIR = {'v2': 'experiments/v2', 'v22': 'experiments/v22'}
PILOTS = {'pilot_A_v22': 'data/pilot_grid_v22.csv', 'pilot_A2_v22': 'data/pilot_fine_v22.csv',
          'pilot_A_v2': 'data/pilot_grid_v2.csv', 'pilot_standard_files': 'data/pilot_grid.csv',
          'pilot_A_v21_room_air': 'data/pilot_grid_v21.csv'}
LR = 'Logistic reg. (deployed)'
PROTOCOL13 = ['bf_4_0L', 'fdo2_80pct', 'fdo2_60pct', 'fdo2_40pct', 'fdo2_21pct', 'sg_75pct', 'sg_50pct',
              'sg_25pct', 'sg_0pct', 'trial_15min', 'trial_30min', 'trial_60min', 'trial_120min']
TRIAL = ['trial_15min', 'trial_30min', 'trial_60min', 'trial_120min']
FDO2_STEPS = ['bf_4_0L', 'fdo2_80pct', 'fdo2_60pct', 'fdo2_40pct', 'fdo2_21pct']      # FdO2 1.0 .. 0.21, sweep 4
SWEEP_STEPS = ['fdo2_21pct', 'sg_75pct', 'sg_50pct', 'sg_25pct', 'sg_0pct']          # sweep 4, 3, 2, 1, 0 L/min
E2_SETS = [('Demographics only', ve.DEMO),
           ('Full-support vitals (flow 4.0, sweep 4 L/min, FdO2 1.0)', ve.FS),
           ('After FdO2 wean to 0.21 (full sweep)', ve.PRE),
           ('Values at first sweep step (3 L/min)', ve.SW),
           ('Sweep-step response deltas only', ve.DL),
           ('Deployed set (29)', ve.DEPLOYED)]
E8_VARIANTS = {'full support only': ve.DEMO + ve.FS,
               'FdO2 wean (no sweep information)': ve.DEMO + ve.FS + ve.PRE + ve.DF,
               'first sweep step (deployed boundary)': ve.DEPLOYED}
E8_REF = 'first sweep step (deployed boundary)'
CLASS = {0: 'slow', 1: 'medium', 2: 'fast'}
BERLIN = {0: 'mild', 1: 'moderate', 2: 'severe'}


def P(rel):
    return os.path.join(ROOT, rel)


def sha(rel):
    h = hashlib.sha256()
    with open(P(rel), 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def nat(o):
    if isinstance(o, dict):
        return {str(k): nat(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [nat(v) for v in o]
    if isinstance(o, np.ndarray):
        return nat(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    return o


def q(x, nd):
    """Round for display (keeps None)."""
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_, str)):
        return x
    return int(round(float(x))) if nd == 0 else round(float(x), nd)


def uni(y, x):
    a = roc_auc_score(y, np.asarray(x, float))
    return max(a, 1 - a), a


def rank_desc(values, v):
    """1 = highest."""
    return int(1 + sum(a > v + 1e-12 for a in values))


def load(key):
    ve.CSV = P(DATA[key])
    d, X, y = ve.load()
    d['bmi'] = d.weight / (d.height / 100.0) ** 2
    return d, X, y


def cvp(X, y, cols, seed=42):
    return cross_val_predict(ve.lr(), X[cols], y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                             method='predict_proba')[:, 1]


# =========================================================================================== P provenance
WATCH = (['data/vv_ecmo_pulse_v2_5000.csv', 'data/vv_ecmo_pulse_v22_5000.csv', 'data/vv_ecmo_pulse_5000.csv']
         + list(PILOTS.values())
         + [f'experiments/v2/{f}' for f in ('e1_failure_budget.csv', 'e2_signal_location.csv', 'e3_reserve_band.csv',
                                           'e4_noise_sweep.csv', 'e5_model_comparison.csv', 'e6_coefficients.csv',
                                           'e6_headline.json', 'e7_ablation.csv', 'e8_boundary.csv')]
         + [f'experiments/v22/{f}' for f in ('e1_failure_budget.csv', 'e2_signal_location.csv', 'e3_reserve_band.csv',
                                            'e4_noise_sweep.csv', 'e5_model_comparison.csv', 'e6_coefficients.csv',
                                            'e6_headline.json', 'e7_ablation.csv', 'e8_boundary.csv', 'run.log')]
         + ['experiments/v2/evidence/' + f for f in (
             'check_full_vv_ecmo_pulse_v22_5000.json', 'check_full_rehearsal_v22.json', 'v22_replay_check.json',
             'calibration_pilot_v22_grid_fine_stratified_fibxsev.json', 'c2_evidence.json', 'c2_evidence_v22.json',
             'v22_after_facts.json', 'f3_results.json', 'figures/fig_failures_before_after_v22_numbers.json',
             'figures/fig_model_panels_v22_numbers.json', 'figures/fig_model_panels_numbers.json',
             'figures/fig_reliability_bins_v22.csv', 'f2_gasoff_fix_check.json')]
         + ['paper/methods/FACTS.md'] + [f'paper/methods/sections/{f}' for f in (
             '04_failure_modes.tex', '05_checklist.tex', '06_generator.tex', '08_limitations.tex')]
         + ['experiments/v2_experiments.py', 'experiments/review_response.py'])


def snapshot():
    out = {}
    for rel in WATCH:
        st = os.stat(P(rel))
        out[rel] = dict(sha256=sha(rel), size=st.st_size, mtime_ns=st.st_mtime_ns)
    return out


def provenance():
    pr = {}
    for k, rel in list(DATA.items()) + list(PILOTS.items()):
        man = json.load(open(P(rel.replace('.csv', '.manifest.json'))))
        s = sha(rel)
        pr[k] = dict(path=rel, sha256=s, manifest_output_sha256=man.get('output_sha256'),
                     matches_manifest=s == man.get('output_sha256'), generator_sha256=man.get('generator_sha256'),
                     driver_sha256=man.get('driver_sha256'), patients_written=man.get('patients_written'),
                     errors=man.get('errors'), workers=man.get('workers'), wall_s=man.get('wall_s'),
                     elso_effective_patient_fio2=(man.get('elso_effective') or {}).get('patient_fio2'),
                     entry_retire=man.get('entry_retire'), pulse=man.get('pulse'), seed_rule=man.get('seed_rule'),
                     started=man.get('started'), finished=man.get('finished'), resumed=man.get('resumed'))
    pr['v1'] = dict(path='data/vv_ecmo_pulse_5000.csv', sha256=sha('data/vv_ecmo_pulse_5000.csv'),
                    note='no manifest exists for v1')
    return pr


# =========================================================================================== saved results
def read_saved(key):
    base = RESDIR[key]
    s = {}
    for f in ('e1_failure_budget', 'e2_signal_location', 'e3_reserve_band', 'e4_noise_sweep', 'e5_model_comparison',
              'e7_ablation', 'e8_boundary'):
        s[f] = pd.read_csv(P(f'{base}/{f}.csv'))
    s['e6_headline'] = json.load(open(P(f'{base}/e6_headline.json')))
    s['e6_coefficients'] = pd.read_csv(P(f'{base}/e6_coefficients.csv'), index_col=0)['std_coef']
    return s


# =========================================================================================== R recomputation
def e2_rec(X, y):
    rows = []
    for name, cols in E2_SETS:
        r0 = ve.cv_auc(X, y, cols)
        r4 = [ve.cv_auc(X, ve.perturb(y, 0.04, s)[0], cols) for s in ve.SEEDS]
        rows.append(dict(feature_set=name, n_features=len(cols), auc_rho0=r0, auc_rho004_mean=float(np.mean(r4)),
                         auc_rho004_sd=float(np.std(r4, ddof=1)), auc_rho004_by_seed=dict(zip(ve.SEEDS, r4))))
    return rows


def e3_rec(X, y):
    out = {}
    for rho in ve.RHOS:
        seeds = ve.SEEDS if rho > 0 else [ve.SEEDS[0]]
        cv, induced, oracle = {}, {}, {}
        for s in seeds:
            yp, f = ve.perturb(y, rho, s)
            cv[s] = ve.cv_auc(X, yp, ve.DEPLOYED)
            induced[s] = float(f.mean())
            oracle[s] = roc_auc_score(yp, y) if rho > 0 else 1.0   # perfect ranker: the clean label as the score
        yp, _ = ve.perturb(y, rho, ve.DEPLOYED_SEED)
        p = cvp(X, yp, ve.DEPLOYED)
        v = np.array(list(cv.values()))
        out[rho] = dict(cv_by_seed=cv, induced_by_seed=induced, oracle_by_seed=oracle,
                        cv_auc_mean=float(v.mean()), cv_auc_sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                        induced_rate=float(np.mean(list(induced.values()))),
                        auc_vs_clean_labels=roc_auc_score(y, p),
                        oracle_mean=float(np.mean(list(oracle.values()))))
    return out


NOISE_SETS = {'deployed (29)': ve.DEPLOYED,
              'deployed without demographics (PRE + SW + deltas, 21)': ve.PRE + ve.SW + ve.DL,
              'after FdO2 wean only (PRE, 7)': ve.PRE,
              'full-support vitals only (FS, 7)': ve.FS,
              'sweep-step deltas only (7)': ve.DL}


def e4_rec(X, y):
    """E4 (deployed, all lambdas) plus the same sweep for the other feature blocks (N4)."""
    vals = {(sn, lam, rho): [] for sn in NOISE_SETS for lam in ve.LAMBDAS for rho in (0.0, 0.04)}
    for lam in ve.LAMBDAS:
        for rep in range(5):
            Z = ve.add_noise(X, lam, seed=100 + rep)
            for rho in (0.0, 0.04):
                yp = ve.perturb(y, rho, ve.SEEDS[rep])[0]
                for sn, cols in NOISE_SETS.items():
                    vals[(sn, lam, rho)].append(ve.cv_auc(Z, yp, cols))
    rows = [dict(set=sn, lam=lam, rho=rho, cv_auc_mean=float(np.mean(v)), cv_auc_sd=float(np.std(v, ddof=1)))
            for (sn, lam, rho), v in vals.items()]
    return rows


def e5_rec(X, y):
    tr, te = ve.split(y)
    Xv = X[ve.DEPLOYED]
    preds = {}
    for s in ve.SEEDS:
        ys, _ = ve.perturb(y, 0.04, s)
        preds[s] = {}
        for n, m in ve.models().items():
            m.fit(Xv.iloc[tr], ys[tr])
            preds[s][n] = m.predict_proba(Xv.iloc[te])[:, 1]
    return tr, te, preds


def e5_tables(y, tr, te, preds):
    names = list(preds[ve.SEEDS[0]].keys())
    yp3010 = ve.perturb(y, 0.04, ve.DEPLOYED_SEED)[0]
    p3 = preds[ve.DEPLOYED_SEED]
    at3010, per_seed = {}, {}
    for n in names:
        at3010[n] = dict(auc=roc_auc_score(yp3010[te], p3[n]),
                         delong_p_vs_lr=None if n == LR else ve.delong_p(p3[LR], p3[n], yp3010[te])[2],
                         brier=brier_score_loss(yp3010[te], p3[n]), acc=float(((p3[n] >= .5) == yp3010[te]).mean()))
        aucs, diffs, ps = [], [], []
        for s in ve.SEEDS:
            ys = ve.perturb(y, 0.04, s)[0]
            a = roc_auc_score(ys[te], preds[s][n])
            a_lr = roc_auc_score(ys[te], preds[s][LR])
            aucs.append(a)
            diffs.append(a - a_lr)
            ps.append(np.nan if n == LR else ve.delong_p(preds[s][LR], preds[s][n], ys[te])[2])
        aucs, diffs, ps = np.array(aucs), np.array(diffs), np.array(ps)
        per_seed[n] = dict(
            seed_mean=float(aucs.mean()), seed_sd=float(aucs.std(ddof=1)), seed_min=float(aucs.min()),
            seed_max=float(aucs.max()), auc_by_seed=dict(zip(ve.SEEDS, aucs)),
            paired_diff_vs_lr_mean=float(diffs.mean()), paired_diff_vs_lr_sd=float(diffs.std(ddof=1)),
            paired_diff_vs_lr_min=float(diffs.min()), paired_diff_vs_lr_max=float(diffs.max()),
            n_seeds_above_lr=int((diffs > 0).sum()), n_seeds_below_lr=int((diffs < 0).sum()),
            paired_t_p_over_seeds=None if n == LR else float(stats.ttest_1samp(diffs, 0.0).pvalue),
            delong_p_by_seed=None if n == LR else dict(zip(ve.SEEDS, ps)),
            n_seeds_delong_p_lt_0_05=None if n == LR else int((ps < 0.05).sum()),
            n_seeds_signif_worse_than_lr=None if n == LR else int(((ps < 0.05) & (diffs < 0)).sum()),
            n_seeds_signif_better_than_lr=None if n == LR else int(((ps < 0.05) & (diffs > 0)).sum()),
            median_delong_p=None if n == LR else float(np.median(ps)))
    lr_rank = []
    for s_ in ve.SEEDS:
        ys = ve.perturb(y, 0.04, s_)[0]
        a_all = {n: roc_auc_score(ys[te], preds[s_][n]) for n in names}
        lr_rank.append(rank_desc(list(a_all.values()), a_all[LR]))
    per_seed[LR]['rank_among_10_by_seed'] = dict(zip(ve.SEEDS, lr_rank))
    per_seed[LR]['rank_among_10_median'] = float(np.median(lr_rank))
    per_seed[LR]['n_seeds_rank1'] = int(sum(r_ == 1 for r_ in lr_rank))
    per_seed[LR]['n_seeds_rank_le_3'] = int(sum(r_ <= 3 for r_ in lr_rank))
    means = {n: per_seed[n]['seed_mean'] for n in names}
    per_seed[LR]['rank_of_20seed_mean_among_10'] = rank_desc(list(means.values()), means[LR])
    top8 = [n for n in names if n not in ('Gaussian naive Bayes', 'MLP (64-32-16)')]
    per_seed['_summary'] = dict(
        top8=top8, spread_of_20seed_means_top8=float(max(means[n] for n in top8) - min(means[n] for n in top8)),
        min_20seed_mean_top8=float(min(means[n] for n in top8)), max_20seed_mean_top8=float(max(means[n] for n in top8)),
        seed_sd_min=float(min(per_seed[n]['seed_sd'] for n in names)), seed_sd_max=float(max(per_seed[n]['seed_sd'] for n in names)),
        paired_diff_sd_min=float(min(per_seed[n]['paired_diff_vs_lr_sd'] for n in names if n != LR)),
        paired_diff_sd_max=float(max(per_seed[n]['paired_diff_vs_lr_sd'] for n in names if n != LR)),
        heldout_3010_auc_range_top8=[float(min(at3010[n]['auc'] for n in top8)), float(max(at3010[n]['auc'] for n in top8))],
        brier_3010_by_model={n: float(at3010[n]['brier']) for n in names})
    others = [n for n in names if n != LR]
    pv = np.array([at3010[n]['delong_p_vs_lr'] for n in others])
    o = np.argsort(pv)
    holm = np.empty(len(pv))
    run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, pv[j] * (len(pv) - i)))
        holm[j] = run
    for n, h in zip(others, holm):
        at3010[n]['holm_p_9_comparisons'] = float(h)
        at3010[n]['bonferroni_p_9_comparisons'] = float(min(1.0, at3010[n]['delong_p_vs_lr'] * len(pv)))
    return at3010, per_seed


def e6_rec(X, y):
    """Same computation as v2_experiments.e6 (no file written), plus the quantile-bin ECE of the figure script."""
    tr, te = ve.split(y)
    yp, flip = ve.perturb(y, 0.04, ve.DEPLOYED_SEED)
    m = ve.lr().fit(X[ve.DEPLOYED].iloc[tr], yp[tr])
    p = m.predict_proba(X[ve.DEPLOYED].iloc[te])[:, 1]
    yt = yp[te]
    rng = np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        b = rng.integers(0, len(te), len(te))
        if yt[b].min() != yt[b].max():
            boots.append(roc_auc_score(yt[b], p[b]))
    fpr, tpr, thr = roc_curve(yt, p)
    youden = float(thr[np.argmax(tpr - fpr)])
    tn, fp, fn, tp = confusion_matrix(yt, p >= 0.5).ravel()
    pred = (p >= 0.5).astype(int)
    err = pred != yt
    fl = flip[te]
    h = dict(rho=0.04, reserve_seed=ve.DEPLOYED_SEED, n_train=len(tr), n_test=len(te),
             test_positive_rate=float(yt.mean()), cohort_positive_rate=float(y.mean()),
             auc=roc_auc_score(yt, p), auc_ci95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
             brier=brier_score_loss(yt, p), acc_at_0_5=float((pred == yt).mean()), youden_threshold=youden,
             recall_wean=tp / (tp + fn), recall_fail=tn / (tn + fp), TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn),
             false_go_share_of_true_failures=fp / (fp + tn), n_perturbed_in_test=int(fl.sum()),
             share_of_errors_from_perturbed=float((err & fl).sum() / max(err.sum(), 1)),
             error_rate_perturbed=float(err[fl].mean()), error_rate_clean=float(err[~fl].mean()),
             false_go_from_perturbed=int(((pred == 1) & (yt == 0) & fl).sum()),
             acc_vs_clean_labels=float((pred == y[te]).mean()),
             n_errors=int(err.sum()), n_errors_perturbed=int((err & fl).sum()), n_errors_clean=int((err & ~fl).sum()),
             n_clean_in_test=int((~fl).sum()), false_go_clean=int(((pred == 1) & (yt == 0) & ~fl).sum()),
             n_observed_failures_in_test=int((yt == 0).sum()), n_clean_failures_in_test=int((y[te] == 0).sum()),
             false_go_vs_clean_labels=int(((pred == 1) & (y[te] == 0)).sum()),
             false_go_share_of_clean_failures=float(((pred == 1) & (y[te] == 0)).sum() / max((y[te] == 0).sum(), 1)),
             false_stop_vs_clean_labels=int(((pred == 0) & (y[te] == 1)).sum()))
    coef = pd.Series(m[-1].coef_[0], index=ve.DEPLOYED)
    qb = pd.qcut(p, 10, duplicates='drop')
    cal = (pd.DataFrame({'p': p, 'y': yt}).groupby(qb, observed=True)
           .agg(mean_pred=('p', 'mean'), obs_freq=('y', 'mean'), n=('y', 'size')).reset_index(drop=True))
    h['ece_quantile10'] = float((cal.n * (cal.mean_pred - cal.obs_freq).abs()).sum() / cal.n.sum())
    h['reliability_bins'] = cal.round(4).to_dict(orient='records')
    # ideal (Bayes) probabilities under independent flips: P(observed wean | clean label)
    ideal = np.where(y[te] == 1, 1 - 0.04, 0.04)
    h['brier_bayes_ideal_given_clean_label'] = brier_score_loss(yt, ideal)
    h['auc_oracle_clean_label_on_test'] = roc_auc_score(yt, y[te])
    return h, coef, p, te


def e7_rec(X, y):
    rows = []
    for ards, demo in (('included', ve.DEMO), ('excluded', ve.DEMO_NO_ARDS)):
        for rho in (0.0, 0.04):
            seeds = ve.SEEDS if rho > 0 else [None]
            a, b = [], []
            for s in seeds:
                yy = y if s is None else ve.perturb(y, rho, s)[0]
                a.append(ve.cv_auc(X, yy, demo))
                b.append(ve.cv_auc(X, yy, demo + ve.PRE + ve.SW + ve.DL))
            rows.append(dict(ards_descriptor=ards, rho=rho, demographics_only=float(np.mean(a)),
                             plus_trial_response=float(np.mean(b)), delta=float(np.mean(b) - np.mean(a))))
    return rows


def e8_rec(X, y):
    tr, te = ve.split(y)
    rows, per_seed = [], {}
    for rho in (0.0, 0.04, 0.10):
        yp, _ = ve.perturb(y, rho, ve.DEPLOYED_SEED)
        Pd = {n: ve.lr().fit(X[c].iloc[tr], yp[tr]).predict_proba(X[c].iloc[te])[:, 1] for n, c in E8_VARIANTS.items()}
        seedm = {n: [] for n in E8_VARIANTS}
        for s in (ve.SEEDS if rho > 0 else [None]):
            ys = y if s is None else ve.perturb(y, rho, s)[0]
            for n, c in E8_VARIANTS.items():
                seedm[n].append(roc_auc_score(ys[te], ve.lr().fit(X[c].iloc[tr], ys[tr]).predict_proba(X[c].iloc[te])[:, 1]))
        for n in E8_VARIANTS:
            pv = None if n == E8_REF else ve.delong_p(Pd[n], Pd[E8_REF], yp[te])[2]
            rows.append(dict(rho=rho, boundary=n, held_out_auc=roc_auc_score(yp[te], Pd[n]), delong_p_vs_deployed=pv,
                             seed_mean=float(np.mean(seedm[n])),
                             seed_sd=float(np.std(seedm[n], ddof=1)) if len(seedm[n]) > 1 else 0.0))
        diffs = {n: (np.array(seedm[n]) - np.array(seedm[E8_REF])) for n in E8_VARIANTS if n != E8_REF}
        per_seed[rho] = {n: dict(paired_diff_mean=float(v.mean()), paired_diff_min=float(v.min()),
                                 paired_diff_max=float(v.max()), n_seeds_ge_deployed=int((v >= 0).sum()),
                                 n_seeds=len(v)) for n, v in diffs.items()}
    return rows, per_seed


# =========================================================================================== N analyses
def flip_ceiling(prev, rho):
    """Expected AUC of a perfect ranker (and the affine factor k) when labels flip independently with prob. rho."""
    if rho == 0:
        return dict(a=1.0, b=1.0, k=1.0, auc_perfect_ranker=1.0)
    a = prev * (1 - rho) / (prev * (1 - rho) + (1 - prev) * rho)          # share of observed weans that are true weans
    b = (1 - prev) * (1 - rho) / ((1 - prev) * (1 - rho) + prev * rho)    # share of observed fails that are true fails
    return dict(a=a, b=b, k=a * b - (1 - a) * (1 - b), auc_perfect_ranker=(a + b) / 2)


def construction(d, X, y):
    es = d.entry_ards_severity.values.astype(float)
    r = {}
    kf = KFold(5, shuffle=True, random_state=42)

    def cv_r2(model, cols):
        pr = cross_val_predict(model, X[cols], es, cv=kf)
        return float(1 - ((es - pr) ** 2).sum() / ((es - es.mean()) ** 2).sum())
    r['entry_severity_cv_r2.demographics8_linear'] = cv_r2(LinearRegression(), ve.DEMO)
    r['entry_severity_cv_r2.demographics8_gbr'] = cv_r2(GradientBoostingRegressor(random_state=0), ve.DEMO)
    r['entry_severity_cv_r2.berlin_class_only_gbr'] = cv_r2(GradientBoostingRegressor(random_state=0), ['ards_severity'])
    r['entry_severity_cv_r2.demographics7_no_berlin_gbr'] = cv_r2(GradientBoostingRegressor(random_state=0), ve.DEMO_NO_ARDS)
    for c, nm in (('ards_severity', 'berlin_class'), ('recovery_rate', 'recovery_class_hidden'),
                  ('initial_ards_severity', 'initial_severity_hidden'), ('entry_ards_severity', 'entry_severity_hidden'),
                  ('pulse_copd_condition', 'copd'), ('pulse_fibrosis_condition', 'fibrosis')):
        r[f'uni_auc.{nm}'] = uni(y, d[c])[0]
    r['spearman.berlin_class_vs_entry_severity'] = float(stats.spearmanr(d.ards_severity, es).correlation)
    r['spearman.recovery_class_vs_entry_severity'] = float(stats.spearmanr(d.recovery_rate, es).correlation)
    for k, nm in CLASS.items():
        m = (d.recovery_rate == k).values
        r[f'class.{nm}.n'] = int(m.sum())
        r[f'class.{nm}.success'] = float(y[m].mean())
        r[f'class.{nm}.entry_severity_median'] = float(np.median(es[m]))
        r[f'class.{nm}.entry_severity_min'] = float(es[m].min())
        r[f'class.{nm}.entry_severity_max'] = float(es[m].max())
        r[f'class.{nm}.entry_over_initial_median'] = float(np.median(es[m] / d.initial_ards_severity.values[m]))
        r[f'class.{nm}.share_entry_eq_initial_3dp'] = float(np.mean(np.abs(es[m] - d.initial_ards_severity.values[m]) < 0.0015))
    for k, nm in BERLIN.items():
        m = (d.ards_severity == k).values
        r[f'berlin.{nm}.n'] = int(m.sum())
        r[f'berlin.{nm}.success'] = float(y[m].mean())
        r[f'berlin.{nm}.entry_severity_median'] = float(np.median(es[m]))
    for c, nm in (('pulse_copd_condition', 'copd'), ('pulse_fibrosis_condition', 'fibrosis')):
        r[f'success.{nm}1'] = float(y[(d[c] == 1).values].mean())
        r[f'success.{nm}0'] = float(y[(d[c] == 0).values].mean())
    return r


def best_threshold(x, y):
    o = np.argsort(x, kind='mergesort')
    xs, ys = x[o], y[o]
    n, npos = len(y), ys.sum()
    cpos = np.concatenate([[0], np.cumsum(ys)])
    cneg = np.concatenate([[0], np.cumsum(1 - ys)])
    acc = (npos - cpos + cneg) / n          # predict wean for x >= cut i
    valid = np.ones(n + 1, bool)
    valid[1:n] = xs[1:] != xs[:-1]
    i = int(np.argmax(np.where(valid, acc, -1)))
    thr = -np.inf if i == 0 else (np.inf if i == n else (xs[i - 1] + xs[i]) / 2)
    return float(acc[i]), float(thr)


def single_variables(d, y):
    r = {}
    cols = [f'{s}_{v}' for s in ('bf_4_0L', 'fdo2_21pct', 'sg_75pct') for v in ve.VIT] + \
           ['entry_ards_severity', 'pulse_copd_condition', 'pulse_fibrosis_condition', 'age']
    for c in cols:
        r[f'uni_auc.{c}'] = uni(y, d[c])[0]
    z = d.trial_120min_pao2.values.astype(float)
    for k, col in (('pao2_link', 'fdo2_21pct_pao2'), ('pao2_link_fs', 'bf_4_0L_pao2'), ('pao2_link_sw', 'sg_75pct_pao2')):
        x = d[col].values.astype(float)
        b1, b0 = np.polyfit(x, z, 1)
        res = z - (b0 + b1 * x)
        sd = np.sqrt((res ** 2).sum() / (len(z) - 2))
        pred = b0 + b1 * x
        r[f'{k}.pearson_r'] = float(np.corrcoef(x, z)[0, 1])
        r[f'{k}.resid_sd_mmHg'] = float(sd)
        r[f'{k}.frac_pred_within_1sd_of_70'] = float(np.mean(np.abs(pred - 70) <= sd))
        r[f'{k}.n_pred_within_1sd_of_70'] = int(np.sum(np.abs(pred - 70) <= sd))
        r[f'{k}.threshold_for_70'] = float((70 - b0) / b1)
        acc, thr = best_threshold(x, y)
        r[f'{k}.best_threshold_rule.acc_in_sample'] = acc
        r[f'{k}.best_threshold_rule.threshold'] = thr
        # 5-fold CV of the one-parameter rule
        skf = StratifiedKFold(5, shuffle=True, random_state=42)
        hit = np.zeros(len(y), bool)
        for a_, b_ in skf.split(x, y):
            _, t = best_threshold(x[a_], y[a_])
            hit[b_] = (x[b_] >= t).astype(int) == y[b_]
        r[f'{k}.best_threshold_rule.acc_cv5'] = float(hit.mean())
        r[f'{k}.best_threshold_rule.n_errors_cv5'] = int((~hit).sum())
    # full-support HR by outcome (engine coupling)
    for lab in (0, 1):
        h = d.bf_4_0L_hr.values[y == lab]
        r[f'fs_hr.label{lab}.median'] = float(np.median(h))
        r[f'fs_hr.label{lab}.q25'] = float(np.quantile(h, .25))
        r[f'fs_hr.label{lab}.q75'] = float(np.quantile(h, .75))
    r['fs_hr.min'] = float(d.bf_4_0L_hr.min())
    r['fs_hr.max'] = float(d.bf_4_0L_hr.max())
    r['spearman.fs_hr_vs_entry_severity'] = float(stats.spearmanr(d.bf_4_0L_hr, d.entry_ards_severity).correlation)
    return r


def near_threshold(d):
    z = d.trial_120min_pao2.values.astype(float)
    r = {}
    for w in (0.01, 0.1, 0.5, 1.0, 2.0, 5.0):
        r[f'share_within_{w:g}_mmHg_of_70'] = float(np.mean(np.abs(z - 70) <= w))
        r[f'n_within_{w:g}_mmHg_of_70'] = int(np.sum(np.abs(z - 70) <= w))
    for lam in (0.25, 0.5, 1.0, 2.0):
        sig = lam * np.maximum(15.0, 0.15 * z) / 1.96          # E4 PaO2 error model applied to the label reading
        r[f'expected_label_flip_rate_lambda_{lam:g}'] = float(np.mean(stats.norm.cdf(-np.abs(z - 70) / sig)))
    r['sigma1_pao2_at_70_mmHg'] = 15.0 / 1.96
    # first-sweep-step PaCO2 change relative to the E4 PaCO2 error (lambda = 1)
    dl = (d.sg_75pct_paco2 - d.fdo2_21pct_paco2).values
    s1 = np.maximum(5.0, 0.08 * d.fdo2_21pct_paco2.values) / 1.96
    r['paco2_first_step_change_median_over_sigma1'] = float(np.median(dl / s1))
    r['paco2_noise_sigma1_median'] = float(np.median(s1))
    return r


def ols(Xm, yv):
    beta, *_ = np.linalg.lstsq(Xm, yv, rcond=None)
    res = yv - Xm @ beta
    n = Xm.shape[0]
    rank = np.linalg.matrix_rank(Xm)
    s2 = res @ res / (n - rank)
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(Xm.T @ Xm)))
    r2 = 1 - (res @ res) / ((yv - yv.mean()) @ (yv - yv.mean()))
    return beta, se, float(np.sqrt(s2)), float(r2), int(n), int(rank)


def fibrosis_effect(d):
    """Fibrosis coefficient on off-sweep PaO2 within each COPD stratum. Fibrosis forces the slow recovery class, so
    within COPD it is confounded with class (all COPD + fibrosis patients are slow; most COPD-only patients are medium).
    Variants: (a) spline in mean entry severity; (b) separate splines in left and right entry severity (the engine
    receives both); (c) as (b), slow-class patients only."""
    z = d.trial_120min_pao2.values.astype(float)
    es = d.entry_ards_severity.values.astype(float).reshape(-1, 1)
    L = d.entry_ards_severity_left.values.astype(float).reshape(-1, 1)
    Rt = d.entry_ards_severity_right.values.astype(float).reshape(-1, 1)
    r = {}
    for copd in (0, 1):
        for variant in ('mean_spline', 'left_right_splines', 'left_right_splines_slow_class_only'):
            m = (d.pulse_copd_condition == copd).values
            if variant.endswith('slow_class_only'):
                m = m & (d.recovery_rate == 0).values
            nk = 10 if variant == 'mean_spline' else 6
            if variant == 'mean_spline':
                B = SplineTransformer(n_knots=nk, degree=3, include_bias=True).fit(es[m]).transform(es[m])
            else:
                B = np.column_stack([SplineTransformer(n_knots=nk, degree=3, include_bias=True).fit(L[m]).transform(L[m]),
                                     SplineTransformer(n_knots=nk, degree=3, include_bias=False).fit(Rt[m]).transform(Rt[m])])
            fib = d.pulse_fibrosis_condition.values[m].astype(float)
            Xm = np.column_stack([B, d.sex.values[m].astype(float), d.age.values[m].astype(float),
                                  d.bmi.values[m].astype(float), fib])
            beta, se, sd, r2, n, rank = ols(Xm, z[m])
            r[f'copd{copd}.{variant}'] = dict(
                n=n, n_fibrosis=int(fib.sum()), n_no_fibrosis=int(n - fib.sum()), fibrosis_coef_mmHg=float(beta[-1]),
                fibrosis_se=float(se[-1]), fibrosis_ci95=[float(beta[-1] - 1.96 * se[-1]), float(beta[-1] + 1.96 * se[-1])],
                resid_sd_mmHg=sd, r2=r2, design_rank=rank, n_columns=Xm.shape[1])
    cls = pd.crosstab([d.pulse_copd_condition, d.pulse_fibrosis_condition], d.recovery_rate.map(CLASS))
    r['class_by_copd_fibrosis'] = {f'copd={a}|fib={b}': {c: int(cls.loc[(a, b), c]) if c in cls.columns else 0
                                                         for c in ('slow', 'medium', 'fast')} for a, b in cls.index}
    return r


def pilot_ols(rel):
    pb = pd.read_csv(P(rel))
    sel = pb[np.isclose(pb.entry_severity_override.values[:, None], [0.15, 0.20, 0.25, 0.30, 0.35]).any(1)].copy()
    sel['bmi'] = sel.weight / (sel.height / 100.0) ** 2
    reg = ['entry_severity_override', 'sex', 'age', 'bmi', 'pulse_copd_condition', 'pulse_fibrosis_condition']
    Xo = np.column_stack([np.ones(len(sel))] + [sel[c].astype(float).values for c in reg])
    beta, se, sd, r2, n, _ = ols(Xo, sel.trial_120min_pao2.values.astype(float))
    out = dict(n_ols=n, r2=r2, resid_sd_mmHg=sd,
               coef={nm: dict(beta=float(b), se=float(s)) for nm, b, s in zip(['intercept'] + reg, beta, se)})
    # per severity (all 8 grid levels): mean off-sweep PaO2 and success, COPD vs no COPD; fibrosis among non-COPD
    per = {}
    for sv, g in pb.groupby(pb.entry_severity_override.round(2)):
        c1, c0 = g[g.pulse_copd_condition == 1], g[g.pulse_copd_condition == 0]
        f1 = c0[c0.pulse_fibrosis_condition == 1]
        f0 = c0[c0.pulse_fibrosis_condition == 0]
        per[f'{sv:.2f}'] = dict(n=len(g), success_all=float(g.weaning_success.mean()), n_copd=len(c1), n_no_copd=len(c0),
                                pao2_copd=float(c1.trial_120min_pao2.mean()) if len(c1) else None,
                                pao2_no_copd=float(c0.trial_120min_pao2.mean()) if len(c0) else None,
                                copd_minus_no_copd=float(c1.trial_120min_pao2.mean() - c0.trial_120min_pao2.mean())
                                if len(c1) and len(c0) else None,
                                success_copd=float(c1.weaning_success.mean()) if len(c1) else None,
                                success_no_copd=float(c0.weaning_success.mean()) if len(c0) else None,
                                no_copd_fib_minus_nofib=float(f1.trial_120min_pao2.mean() - f0.trial_120min_pao2.mean())
                                if len(f1) and len(f0) else None, n_no_copd_fib=len(f1))
    out['per_severity'] = per
    out['success'] = float(pb.weaning_success.mean())
    out['n_pilot'] = int(len(pb))
    return out


def pilot_distinct(rel):
    d = pd.read_csv(P(rel))
    g = d.groupby(d.entry_ards_severity.round(3))
    per = g.trial_120min_pao2.apply(lambda s: int(s.round(4).nunique()))
    return dict(per_severity={f'{k:g}': int(v) for k, v in per.items()},
                n_per_severity={f'{k:g}': int(v) for k, v in g.size().items()},
                total_distinct=int(d.trial_120min_pao2.round(4).nunique()), n=int(len(d)),
                patient_fio2=sorted(set(float(v) for v in d.patient_fio2.unique())) if 'patient_fio2' in d else None,
                readback=(sorted(set(float(v) for v in d.ambient_o2_fraction_readback.unique()))
                          if 'ambient_o2_fraction_readback' in d else 'column absent'))


def dose_response(d):
    pa = d[[f'{s}_pao2' for s in FDO2_STEPS]].values.astype(float)
    pc = d[[f'{s}_paco2' for s in SWEEP_STEPS]].values.astype(float)
    rrv = d[[f'{s}_rr' for s in SWEEP_STEPS]].values.astype(float)
    dpa, dpc, drr = np.diff(pa, axis=1), np.diff(pc, axis=1), np.diff(rrv, axis=1)
    return dict(
        fdo2_wean_pao2_strictly_falls_every_step_share=float((dpa < 0).all(1).mean()),
        fdo2_wean_pao2_falls_share_by_step=dict(zip(FDO2_STEPS[1:], (dpa < 0).mean(axis=0))),
        fdo2_wean_pao2_median_by_step=dict(zip(FDO2_STEPS, np.median(pa, axis=0))),
        sweep_wean_paco2_strictly_rises_every_step_share=float((dpc > 0).all(1).mean()),
        sweep_wean_paco2_rises_share_by_step=dict(zip(SWEEP_STEPS[1:], (dpc > 0).mean(axis=0))),
        sweep_wean_paco2_min_increment_by_step=dict(zip(SWEEP_STEPS[1:], dpc.min(axis=0))),
        sweep_wean_paco2_median_by_step=dict(zip(SWEEP_STEPS, np.median(pc, axis=0))),
        sweep_wean_paco2_median_step_increments=dict(zip(SWEEP_STEPS[1:], np.median(dpc, axis=0))),
        sweep_wean_paco2_total_rise_median=float(np.median(pc[:, -1] - pc[:, 0])),
        sweep_wean_paco2_total_rise_positive_share=float((pc[:, -1] - pc[:, 0] > 0).mean()),
        sweep_wean_on_sweep_paco2_rises_4_to_1_share=float((pc[:, 3] - pc[:, 0] > 0).mean()),
        sweep_wean_rr_strictly_rises_every_step_share=float((drr > 0).all(1).mean()),
        sweep_wean_paco2_min_step_increment=float(dpc.min()))


def v2_fallers(d2, d22):
    dl = (d2.sg_75pct_paco2 - d2.fdo2_21pct_paco2).values
    fall = dl < 0
    r = dict(n_fall=int(fall.sum()))
    for nm, c in (('pre_pao2', 'fdo2_21pct_pao2'), ('pre_spo2', 'fdo2_21pct_spo2'), ('entry_severity', 'entry_ards_severity'),
                  ('pre_rr', 'fdo2_21pct_rr'), ('offsweep_pao2', 'trial_120min_pao2')):
        r[f'{nm}.median_fallers'] = float(np.median(d2[c].values[fall]))
        r[f'{nm}.median_others'] = float(np.median(d2[c].values[~fall]))
    r['rr_change.median_fallers'] = float(np.median((d2.sg_75pct_rr - d2.fdo2_21pct_rr).values[fall]))
    r['rr_change.median_others'] = float(np.median((d2.sg_75pct_rr - d2.fdo2_21pct_rr).values[~fall]))
    r['success.fallers'] = float(d2.weaning_success.values[fall].mean())
    r['copd_share.fallers'] = float(d2.pulse_copd_condition.values[fall].mean())
    r['max_pre_pao2_among_fallers'] = float(d2.fdo2_21pct_pao2.values[fall].max())
    r['share_fallers_among_pre_pao2_below_70'] = float(fall[d2.fdo2_21pct_pao2.values < 70].mean()) \
        if (d2.fdo2_21pct_pao2.values < 70).any() else None
    r['n_pre_pao2_below_70'] = int((d2.fdo2_21pct_pao2.values < 70).sum())
    same = d22.set_index('patient_id').loc[d2.patient_id.values[fall]]
    r['v22_same_patients_paco2_change_min'] = float((same.sg_75pct_paco2 - same.fdo2_21pct_paco2).min())
    r['v22_same_patients_pre_pao2_median'] = float(same.fdo2_21pct_pao2.median())
    return r


def pilot_pairs():
    """Paired pilots on the same 200 seeds and fixed severities: v2 vs v2.1 (room air both; only the gas-off refresh
    differs) and v2.1 vs v2.2 (gas-off fix both; FiO2 0.21 vs 0.30)."""
    keys = ['patient_id', 'sex', 'age', 'weight', 'height', 'pulse_copd_condition', 'pulse_fibrosis_condition',
            'entry_severity_override']
    cols = ['fdo2_21pct_paco2', 'sg_75pct_paco2', 'sg_25pct_paco2', 'sg_0pct_paco2', 'trial_120min_paco2',
            'trial_120min_pao2', 'weaning_success']
    P_ = {k: pd.read_csv(P(PILOTS[k]))[keys + cols] for k in ('pilot_A_v2', 'pilot_A_v21_room_air', 'pilot_A_v22')}
    out = {}
    for a_, b_, nm in (('pilot_A_v2', 'pilot_A_v21_room_air', 'v2_vs_v21_gasoff_fix_only'),
                       ('pilot_A_v21_room_air', 'pilot_A_v22', 'v21_vs_v22_fio2_only')):
        m = P_[a_].merge(P_[b_], on=keys, suffixes=('_a', '_b'), validate='one_to_one')
        sh = m.trial_120min_pao2_b - m.trial_120min_pao2_a
        r = dict(n_paired=int(len(m)),
                 offsweep_pao2_shift=dict(median=float(sh.median()), q25=float(sh.quantile(.25)), q75=float(sh.quantile(.75)),
                                          min=float(sh.min()), max=float(sh.max())),
                 success_a=float(m.weaning_success_a.mean()), success_b=float(m.weaning_success_b.mean()),
                 wean_to_fail=int(((m.weaning_success_a == 1) & (m.weaning_success_b == 0)).sum()),
                 fail_to_wean=int(((m.weaning_success_a == 0) & (m.weaning_success_b == 1)).sum()),
                 offsweep_paco2_shift_median=float((m.trial_120min_paco2_b - m.trial_120min_paco2_a).median()))
        for side in ('a', 'b'):
            so = m[f'sg_0pct_paco2_{side}'] - m[f'sg_25pct_paco2_{side}']      # sweep 1 L/min -> off
            fs = m[f'sg_75pct_paco2_{side}'] - m[f'fdo2_21pct_paco2_{side}']   # first sweep step
            r[f'sweep_off_step_paco2_rises_share_{side}'] = float((so > 0).mean())
            r[f'sweep_off_step_paco2_change_median_{side}'] = float(so.median())
            r[f'first_step_paco2_rises_share_{side}'] = float((fs > 0).mean())
        out[nm] = r
    return out


def c1_values(d):
    """C1 'after' values, written independently of v22_after_facts.py (same definitions)."""
    v = {}
    num = lambda c: pd.to_numeric(d[c], errors='coerce').astype(float)   # noqa: E731
    for vit in ('paco2', 'rr', 'ph'):
        dl = num(f'sg_75pct_{vit}') - num(f'fdo2_21pct_{vit}')
        v[f'first_step.{vit}.n_rise'] = int((dl > 0).sum())
        v[f'first_step.{vit}.n_fall'] = int((dl < 0).sum())
        v[f'first_step.{vit}.n_unchanged'] = int((dl == 0).sum())
        v[f'first_step.{vit}.median'] = float(dl.median())
        v[f'first_step.{vit}.q25'] = float(dl.quantile(.25))
        v[f'first_step.{vit}.q75'] = float(dl.quantile(.75))
        v[f'first_step.{vit}.min'] = float(dl.min())
        v[f'first_step.{vit}.max'] = float(dl.max())
    s = num('sg_75pct_pao2')
    v.update({'sg75_pao2.n_gt_700': int((s > 700).sum()), 'sg75_pao2.median': float(s.median()),
              'sg75_pao2.min': float(s.min()), 'sg75_pao2.max': float(s.max()),
              'sg75_pao2.q25': float(s.quantile(.25)), 'sg75_pao2.q75': float(s.quantile(.75))})
    f = num('bf_4_0L_paco2')
    v.update({'fs_paco2.min': float(f.min()), 'fs_paco2.max': float(f.max()), 'fs_paco2.median': float(f.median())})
    p13 = d[[f'{s_}_pao2' for s_ in PROTOCOL13]].astype(float)
    v['pao2_13.min'] = float(p13.min().min())
    v['pao2_13.max'] = float(p13.max().max())
    v['pao2_13.step_of_min'] = p13.min().idxmin().replace('_pao2', '')
    v['pao2_13.step_of_max'] = p13.max().idxmax().replace('_pao2', '')
    v['pao2_13_plus_final.min'] = float(min(v['pao2_13.min'], num('final_pao2').min()))
    v['final_pao2.min'] = float(num('final_pao2').min())
    v['baseline_pao2.min'] = float(num('baseline_pao2').min())
    v['pao2_incl_baseline_final.min'] = float(min(v['pao2_13.min'], v['final_pao2.min'], v['baseline_pao2.min']))
    v['pao2_incl_baseline_final.max'] = float(max(v['pao2_13.max'], num('final_pao2').max(), num('baseline_pao2').max()))
    rr_fs = num('bf_4_0L_rr')
    v.update({'fs_rr.min': float(rr_fs.min()), 'fs_rr.median': float(rr_fs.median()), 'fs_rr.n_lt_2': int((rr_fs < 2).sum())})
    v['pao2_median.bf_4_0L'] = float(num('bf_4_0L_pao2').median())
    v['pao2_median.fdo2_21pct'] = float(num('fdo2_21pct_pao2').median())
    v['fdo2_wean_ratio.median'] = float((num('fdo2_21pct_pao2') / num('bf_4_0L_pao2')).median())
    z = num('trial_120min_pao2')
    v.update({'offsweep.n_distinct_4dp': int(z.round(4).nunique()), 'offsweep.n_distinct_raw': int(z.nunique()),
              'offsweep.min': float(z.min()), 'offsweep.median': float(z.median()), 'offsweep.max': float(z.max())})
    g = num('trial_120min_rx_po2') - num('trial_120min_pvo2')
    v.update({'gap120.median': float(g.median()), 'gap120.q25': float(g.quantile(.25)), 'gap120.q75': float(g.quantile(.75)),
              'gap120.min': float(g.min()), 'gap120.max': float(g.max()), 'gap120.n_positive': int((g > 0).sum())})
    G = pd.concat({t: num(f'{t}_rx_po2') - num(f'{t}_pvo2') for t in TRIAL}, axis=1)
    A = G.abs()
    v['gap4.max_abs'] = float(A.max().max())
    v['gap4.checkpoint_of_max_abs'] = A.max().idxmax()
    i, j = np.unravel_index(np.nanargmax(A.values), A.shape)
    v['gap4.signed_at_max_abs'] = float(G.values[i, j])
    v['gap4.signed_min'] = float(G.min().min())
    v['gap4.signed_max'] = float(G.max().max())
    pm = A.max(axis=1)
    v['gap4.per_patient_max_abs.median'] = float(pm.median())
    v['gap4.per_patient_max_abs.p99'] = float(pm.quantile(.99))
    v['gap4.n_patients_gt_0.05'] = int((pm > 0.05).sum())
    v['gap4.offsweep_pao2_of_patients_gt_0.05'] = sorted(float(x) for x in z[pm > 0.05])
    v['gap4.n_positive_at_all_4'] = int((G > 0).all(axis=1).sum())
    c, fb = d.pulse_copd_condition.astype(int), d.pulse_fibrosis_condition.astype(int)
    v.update({'n_copd': int(c.sum()), 'n_fibrosis': int(fb.sum()), 'n_copd_and_fibrosis': int(((c == 1) & (fb == 1)).sum())})
    ph13 = d[[f'{s_}_ph' for s_ in PROTOCOL13]].astype(float)
    rr13 = d[[f'{s_}_rr' for s_ in PROTOCOL13]].astype(float)
    v.update({'ph_13.min': float(ph13.min().min()), 'ph_13.max': float(ph13.max().max()),
              'ph_13.step_of_min': ph13.min().idxmin().replace('_ph', ''),
              'rr_13.min': float(rr13.min().min()), 'rr_13.max': float(rr13.max().max()),
              'rr_13.step_of_max': rr13.max().idxmax().replace('_rr', ''),
              'n_readings_ph_lt_7.25_13': int((ph13 < 7.25).sum().sum()), 'n_readings_rr_gt_28_13': int((rr13 > 28).sum().sum()),
              'n_patients_ph_lt_7.25_or_rr_gt_28_13': int(((ph13 < 7.25) | (rr13 > 28)).any(axis=1).sum())})
    allph = pd.concat([ph13, num('baseline_ph'), num('final_ph')], axis=1)
    allrr = pd.concat([rr13, num('baseline_rr'), num('final_rr')], axis=1)
    v.update({'ph_incl_baseline_final.min': float(allph.min().min()), 'ph_incl_baseline_final.max': float(allph.max().max()),
              'rr_incl_baseline_final.min': float(allrr.min().min()), 'rr_incl_baseline_final.max': float(allrr.max().max()),
              'rr_13_plus_final.max': float(max(v['rr_13.max'], num('final_rr').max())),
              'n_readings_binding_incl_baseline_final': int(((allph < 7.25) | (allrr > 28)).sum().sum()),
              'ph_margin_above_7.25': float(ph13.min().min() - 7.25), 'rr_margin_below_28': float(28 - rr13.max().max())})
    vit98 = [f'{s_}_{x}' for s_ in PROTOCOL13 + ['final'] for x in ve.VIT]
    V98 = d[vit98].apply(pd.to_numeric, errors='coerce').astype(float)
    v['n_per_step_vital_cols'] = len(vit98)
    v['n_bad_cells_98_vitals'] = int((~np.isfinite(V98.values)).sum())
    v['label_reading.ph_min'] = float(num('trial_120min_ph').min())
    v['label_reading.rr_max'] = float(num('trial_120min_rr').max())
    bf = ['bf_5_0L', 'bf_4_5L', 'bf_4_0L', 'bf_3_5L', 'bf_3_0L', 'bf_2_5L', 'bf_2_0L']
    v['bf_levels_populated'] = [b for b in bf if d[[c_ for c_ in d.columns if c_.startswith(b + '_')]].notna().any().any()]
    v['blood_flow_values'] = sorted(set(float(x) for x in d.blood_flow_L_min.unique()))
    y = d.weaning_success.astype(int)
    v.update({'success': float(y.mean()), 'n_success': int(y.sum()), 'n_fail': int((y == 0).sum()),
              'success_copd': float(y[c == 1].mean()), 'success_no_copd': float(y[c == 0].mean()),
              'n_copd_group': int((c == 1).sum()), 'n_no_copd_group': int((c == 0).sum())})
    for k, nm in CLASS.items():
        m = d.recovery_rate == k
        v[f'success_{nm}'] = float(y[m].mean())
        v[f'n_{nm}'] = int(m.sum())
        v[f'entry_severity_median_{nm}'] = float(d.entry_ards_severity[m].median())
    es = num('entry_ards_severity')
    for qq in (0, .05, .25, .5, .75, .95, 1):
        v[f'entry_severity.q{int(qq * 100):03d}'] = float(es.quantile(qq))
    v['entry_severity.share_le_0.20'] = float((es <= 0.20 + 1e-12).mean())
    fr = d.failure_reason.dropna().astype(str).map(lambda s_: re.sub(r'\d+(\.\d+)?', '#', s_))
    v['failure_reasons'] = fr.value_counts().to_dict()
    v['n_failures_with_reason'] = int(d.failure_reason.notna().sum())
    v['protocol_phase_reached'] = d.protocol_phase_reached.value_counts().to_dict()
    v['success_by_block_1000'] = [float(y.iloc[i:i + 1000].mean()) for i in range(0, len(y), 1000)]
    v['age.min'], v['age.max'] = int(d.age.min()), int(d.age.max())
    v['bmi.min'], v['bmi.max'] = float(d.bmi.min()), float(d.bmi.max())
    v['male_share'] = float(d.sex.astype(float).mean())
    v['copd_share'] = float(c.mean())
    v['fibrosis_share'] = float(fb.mean())
    v['patient_fio2_values'] = sorted(set(float(x) for x in d.patient_fio2.unique()))
    if 'ambient_o2_fraction_readback' in d:
        v['fio2_readback.min'] = float(d.ambient_o2_fraction_readback.min())
        v['fio2_readback.max'] = float(d.ambient_o2_fraction_readback.max())
    v['labels_differ_60_vs_120'] = int(((d.trial_60min_pao2 >= 70) != (d.trial_120min_pao2 >= 70)).sum())
    near = (d.trial_120min_pao2 - 70).abs() <= 2
    s1 = d.trial_120min_pao2 - d.trial_60min_pao2
    v['drift_60_120_within2.n'] = int(near.sum())
    v['drift_60_120_within2.min'] = float(s1[near].min())
    v['drift_60_120_within2.max'] = float(s1[near].max())
    rule = (d.trial_120min_pao2 >= 70) & (d.trial_120min_ph >= 7.25) & (d.trial_120min_rr <= 28)
    v['label_equals_elso_rule_120'] = bool((rule.astype(int) == y).all())
    v['label_equals_pao2_rule_120'] = bool(((d.trial_120min_pao2 >= 70).astype(int) == y).all())
    v['e1.not_ready'] = int((d.protocol_phase_reached == 'not_ready').sum())
    v['e1.fdo2'] = int((d.protocol_phase_reached == 'fdo2').sum())
    v['e1.first_sweep'] = int(((d.protocol_phase_reached == 'sweep_gas') & d.sg_50pct_paco2.isna()).sum())
    v['e1.later_sweep'] = int(((d.protocol_phase_reached == 'sweep_gas') & d.sg_50pct_paco2.notna()).sum())
    v['e1.offsweep_fail'] = int(((d.protocol_phase_reached == 'completed') & (y == 0)).sum())
    v['e1.weans'] = int((y == 1).sum())
    return v


# =========================================================================================== M mismatch checks
CHECKS = []


def chk(group, item, reported, recomputed, nd=None, tol=None, note=''):
    """Compare a reported value with the recomputed one. nd: reported decimals (tolerance half a unit)."""
    if isinstance(reported, (str, bool)) or isinstance(recomputed, (str, bool, list, dict)):
        ok = reported == recomputed
        t = None
    else:
        t = tol if tol is not None else (0.5 * 10 ** (-nd) + 1e-9 if nd is not None else 1e-9)
        ok = recomputed is not None and abs(float(recomputed) - float(reported)) <= t
    CHECKS.append(dict(group=group, item=item, reported=reported,
                       recomputed=recomputed if isinstance(recomputed, (str, bool, list, dict)) or recomputed is None
                       else float(recomputed), tolerance=t, match=bool(ok), note=note))
    return ok


# =========================================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dev', action='store_true', help='development run: 5 seeds; output to --dev-out (not the project)')
    ap.add_argument('--dev-out', default=None, help='output JSON path for --dev runs')
    a = ap.parse_args()
    t0 = time.time()
    if a.dev:
        ve.SEEDS = [3000, 3001, 3002, 3003, 3010]
    if a.dev and not a.dev_out:
        raise SystemExit('--dev needs --dev-out (a path outside the project)')
    out_path = a.dev_out if a.dev else P(OUT_JSON)
    J = dict(script=SCRIPT, output=OUT_JSON if not a.dev else out_path, dev=a.dev,
             started=time.strftime('%Y-%m-%dT%H:%M:%S'), seeds=ve.SEEDS,
             env=dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__,
                      sklearn=__import__('sklearn').__version__))
    before = snapshot()
    J['provenance'] = provenance()
    print('provenance:', {k: v['matches_manifest'] for k, v in J['provenance'].items() if 'matches_manifest' in v})

    D = {k: load(k) for k in DATA}
    S = {k: read_saved(k) for k in DATA}
    d2, X2, y2 = D['v2']
    d22, X22, y22 = D['v22']
    assert (d2.patient_id.values == d22.patient_id.values).all()

    # ------------------------------------------------------------------ R + N1/N2/N3 (heavy part)
    R = {}
    for k in ('v22', 'v2'):
        d, X, y = D[k]
        t = time.time()
        R[k] = {'e3': e3_rec(X, y)}
        print(f'[{k}] E3 recomputed ({time.time() - t:.0f}s)')
        t = time.time()
        tr, te, preds = e5_rec(X, y)
        R[k]['e5_at3010'], R[k]['e5_per_seed'] = e5_tables(y, tr, te, preds)
        R[k]['te'] = te
        R[k]['preds'] = preds
        print(f'[{k}] E5 per seed recomputed ({time.time() - t:.0f}s)')
        h, coef, p6, te6 = e6_rec(X, y)
        R[k]['e6'], R[k]['e6_coef'] = h, coef
    d, X, y = D['v22']
    t = time.time()
    R['v22']['e2'] = e2_rec(X, y)
    R['v22']['e4'] = e4_rec(X, y)
    R['v22']['e7'] = e7_rec(X, y)
    R['v22']['e8'], R['v22']['e8_per_seed'] = e8_rec(X, y)
    print(f'[v22] E2, E4 (+N4), E7, E8 recomputed ({time.time() - t:.0f}s)')

    # ------------------------------------------------------------------ R: compare with the saved v2.2 files
    sv = S['v22']
    e1 = c1_values(d22)
    for nm, key in (('Not ready (ELSO Table 5)', 'e1.not_ready'), ('Decompensates during FdO2 wean', 'e1.fdo2'),
                    ('Decompensates at first sweep step (4->3 L/min)', 'e1.first_sweep'),
                    ('Fails later in the sweep wean', 'e1.later_sweep'),
                    ('Fails the off-sweep challenge (ELSO step 4)', 'e1.offsweep_fail'), ('Weans', 'e1.weans')):
        chk('R: saved experiments/v22 vs recomputed', f'E1 {nm}', int(sv['e1_failure_budget'].set_index('outcome').loc[nm, 'n']), e1[key], 0)
    for row, (nm, _) in zip(R['v22']['e2'], E2_SETS):
        s_ = sv['e2_signal_location'].set_index('feature_set').loc[nm]
        chk('R: saved experiments/v22 vs recomputed', f'E2 {nm} rho0', s_.auc_rho0, row['auc_rho0'], 3)
        chk('R: saved experiments/v22 vs recomputed', f'E2 {nm} rho0.04 mean', s_.auc_rho004_mean, row['auc_rho004_mean'], 3)
        chk('R: saved experiments/v22 vs recomputed', f'E2 {nm} rho0.04 sd', s_.auc_rho004_sd, row['auc_rho004_sd'], 3)
    for _, s_ in sv['e3_reserve_band'].iterrows():
        rr_ = R['v22']['e3'][float(s_.rho)]
        chk('R: saved experiments/v22 vs recomputed', f'E3 rho {s_.rho:g} cv mean', s_.cv_auc_mean, rr_['cv_auc_mean'], 3)
        chk('R: saved experiments/v22 vs recomputed', f'E3 rho {s_.rho:g} cv sd', s_.cv_auc_sd, rr_['cv_auc_sd'], 3)
        chk('R: saved experiments/v22 vs recomputed', f'E3 rho {s_.rho:g} induced', s_.induced_rate, rr_['induced_rate'], 4)
        chk('R: saved experiments/v22 vs recomputed', f'E3 rho {s_.rho:g} vs clean', s_.auc_vs_clean_labels, rr_['auc_vs_clean_labels'], 3)
    e4 = {(r_['set'], r_['lam'], r_['rho']): r_ for r_ in R['v22']['e4']}
    for _, s_ in sv['e4_noise_sweep'].iterrows():
        r_ = e4[('deployed (29)', float(s_.lam), float(s_.rho))]
        chk('R: saved experiments/v22 vs recomputed', f'E4 lam {s_.lam:g} rho {s_.rho:g} mean', s_.cv_auc_mean, r_['cv_auc_mean'], 4)
        chk('R: saved experiments/v22 vs recomputed', f'E4 lam {s_.lam:g} rho {s_.rho:g} sd', s_.cv_auc_sd, r_['cv_auc_sd'], 4)
    for k in ('v22', 'v2'):
        for _, s_ in S[k]['e5_model_comparison'].iterrows():
            if s_.model == 'Majority baseline':
                continue
            at, ps = R[k]['e5_at3010'][s_.model], R[k]['e5_per_seed'][s_.model]
            g = f'R: saved {RESDIR[k]} vs recomputed'
            chk(g, f'E5 {s_.model} auc', s_.auc, at['auc'], 3)
            if s_.model != LR:
                chk(g, f'E5 {s_.model} DeLong p', float(s_.delong_p_vs_lr), at['delong_p_vs_lr'], 3)
            chk(g, f'E5 {s_.model} brier', s_.brier, at['brier'], 3)
            chk(g, f'E5 {s_.model} acc', s_.acc, at['acc'], 3)
            chk(g, f'E5 {s_.model} seed mean', float(s_.seed_mean), ps['seed_mean'], 3)
            chk(g, f'E5 {s_.model} seed sd', float(s_.seed_sd), ps['seed_sd'], 3)
        hs = S[k]['e6_headline']
        h = R[k]['e6']
        g = f'R: saved {RESDIR[k]} vs recomputed'
        for f_, nd in (('test_positive_rate', 4), ('cohort_positive_rate', 4), ('auc', 3), ('brier', 3), ('acc_at_0_5', 3),
                       ('youden_threshold', 3), ('recall_wean', 3), ('recall_fail', 3), ('TP', 0), ('TN', 0), ('FP', 0),
                       ('FN', 0), ('false_go_share_of_true_failures', 3), ('n_perturbed_in_test', 0),
                       ('share_of_errors_from_perturbed', 3), ('error_rate_perturbed', 3), ('error_rate_clean', 3),
                       ('false_go_from_perturbed', 0), ('acc_vs_clean_labels', 3)):
            chk(g, f'E6 {f_}', hs[f_], h[f_], nd)
        chk(g, 'E6 auc_ci95 lo', hs['auc_ci95'][0], h['auc_ci95'][0], 3)
        chk(g, 'E6 auc_ci95 hi', hs['auc_ci95'][1], h['auc_ci95'][1], 3)
        cs = S[k]['e6_coefficients']
        chk(g, 'E6 coefficients max |diff| (4 dp)', 0.0, float((R[k]['e6_coef'].reindex(cs.index) - cs).abs().max()), 4)
    for r_ in R['v22']['e7']:
        s_ = sv['e7_ablation'].set_index(['ards_descriptor', 'rho']).loc[(r_['ards_descriptor'], r_['rho'])]
        for f_ in ('demographics_only', 'plus_trial_response', 'delta'):
            chk('R: saved experiments/v22 vs recomputed', f"E7 {r_['ards_descriptor']} rho {r_['rho']:g} {f_}", s_[f_], r_[f_], 3)
    for r_ in R['v22']['e8']:
        s_ = sv['e8_boundary'].set_index(['rho', 'boundary']).loc[(r_['rho'], r_['boundary'])]
        g = 'R: saved experiments/v22 vs recomputed'
        chk(g, f"E8 rho {r_['rho']:g} {r_['boundary']} held-out", s_.held_out_auc, r_['held_out_auc'], 3)
        if r_['delong_p_vs_deployed'] is not None:
            chk(g, f"E8 rho {r_['rho']:g} {r_['boundary']} DeLong p", float(s_.delong_p_vs_deployed), r_['delong_p_vs_deployed'], 3)
        chk(g, f"E8 rho {r_['rho']:g} {r_['boundary']} seed mean", s_.seed_mean, r_['seed_mean'], 3)
        chk(g, f"E8 rho {r_['rho']:g} {r_['boundary']} seed sd", s_.seed_sd, r_['seed_sd'], 3)

    # ------------------------------------------------------------------ N1 perfect-ranker ceiling
    N = {}
    n1 = {}
    for k in ('v2', 'v22'):
        prev = float(D[k][2].mean())
        n1[k] = {'prevalence': prev}
        for rho in ve.RHOS:
            c = flip_ceiling(prev, rho)
            e3r = R[k]['e3'][rho]
            gaps = np.array([e3r['oracle_by_seed'][s] - e3r['cv_by_seed'][s] for s in e3r['cv_by_seed']])
            n1[k][f'rho_{rho:g}'] = dict(
                analytic=c, exact_oracle_mean=e3r['oracle_mean'], model_cv_mean=e3r['cv_auc_mean'],
                model_cv_sd=e3r['cv_auc_sd'], oracle_minus_model_mean=float(gaps.mean()),
                oracle_minus_model_min=float(gaps.min()), oracle_minus_model_max=float(gaps.max()),
                model_auc_vs_clean_seed3010=e3r['auc_vs_clean_labels'],
                predicted_from_clean_auc=0.5 + c['k'] * (e3r['auc_vs_clean_labels'] - 0.5))
        # E2 sets: predicted rho-0.04 AUC from their rho-0 AUC
        c4 = flip_ceiling(prev, 0.04)
        if k == 'v22':
            e2rows = [(r_['feature_set'], r_['auc_rho0'], r_['auc_rho004_mean']) for r_ in R['v22']['e2']]
            e7rows = [(f"E7 {r_['ards_descriptor']} demographics", None, r_['demographics_only'])
                      for r_ in R['v22']['e7'] if r_['rho'] == 0.04]
            e7r0 = {r_['ards_descriptor']: r_['demographics_only'] for r_ in R['v22']['e7'] if r_['rho'] == 0.0}
            e7rows = [(nm, e7r0[nm.split()[1]], v4) for nm, _, v4 in e7rows]
        else:
            t2 = S['v2']['e2_signal_location']
            e2rows = list(zip(t2.feature_set, t2.auc_rho0, t2.auc_rho004_mean))
            t7 = S['v2']['e7_ablation']
            e7rows = [(f'E7 {a_} demographics', float(t7[(t7.ards_descriptor == a_) & (t7.rho == 0.0)].demographics_only.iloc[0]),
                       float(t7[(t7.ards_descriptor == a_) & (t7.rho == 0.04)].demographics_only.iloc[0]))
                      for a_ in ('included', 'excluded')]
        n1[k]['affine_check_rho_0.04'] = [dict(set=nm, auc_rho0=a0, observed_rho004=a4, predicted_rho004=0.5 + c4['k'] * (a0 - 0.5),
                                                observed_minus_predicted=a4 - (0.5 + c4['k'] * (a0 - 0.5)),
                                                share_of_perfect_ranker_auc_above_chance=(a4 - 0.5) / (c4['auc_perfect_ranker'] - 0.5))
                                           for nm, a0, a4 in e2rows + e7rows]
    N['N1_flip_ceiling'] = n1

    # ------------------------------------------------------------------ N2 seed 3010 among the 20 seeds
    n2 = {}
    for k in ('v2', 'v22'):
        d, X, y = D[k]
        te = R[k]['te']
        rows = []
        for s in ve.SEEDS:
            ys, f = ve.perturb(y, 0.04, s)
            rows.append(dict(seed=s, flips_all=int(f.sum()), flips_test=int(f[te].sum()),
                             cv_auc=R[k]['e3'][0.04]['cv_by_seed'][s],
                             heldout_lr_auc=roc_auc_score(ys[te], R[k]['preds'][s][LR]),
                             heldout_oracle_auc=roc_auc_score(ys[te], y[te])))
        t = pd.DataFrame(rows)
        r3 = t[t.seed == ve.DEPLOYED_SEED].iloc[0]
        n2[k] = dict(
            table=t.round(5).to_dict(orient='records'),
            seed3010_cv_auc=float(r3.cv_auc), seed3010_cv_rank=rank_desc(t.cv_auc.values, r3.cv_auc),
            cv_mean=float(t.cv_auc.mean()), cv_min=float(t.cv_auc.min()), cv_max=float(t.cv_auc.max()),
            seed3010_heldout_auc=float(r3.heldout_lr_auc), seed3010_heldout_rank=rank_desc(t.heldout_lr_auc.values, r3.heldout_lr_auc),
            heldout_mean=float(t.heldout_lr_auc.mean()), heldout_sd=float(t.heldout_lr_auc.std(ddof=1)),
            heldout_min=float(t.heldout_lr_auc.min()), heldout_max=float(t.heldout_lr_auc.max()),
            seed3010_heldout_z=float((r3.heldout_lr_auc - t.heldout_lr_auc.mean()) / t.heldout_lr_auc.std(ddof=1)),
            seed3010_flips_test=int(r3.flips_test), flips_test_mean=float(t.flips_test.mean()),
            flips_test_min=int(t.flips_test.min()), flips_test_max=int(t.flips_test.max()),
            seed3010_flips_test_rank_fewest=int(1 + (t.flips_test < r3.flips_test).sum()),
            seed3010_flips_all=int(r3.flips_all), flips_all_mean=float(t.flips_all.mean()),
            spearman_flips_test_vs_heldout_auc=float(stats.spearmanr(t.flips_test, t.heldout_lr_auc).correlation),
            seed3010_heldout_oracle=float(r3.heldout_oracle_auc),
            heldout_lr_minus_oracle_mean=float((t.heldout_lr_auc - t.heldout_oracle_auc).mean()),
            heldout_lr_minus_oracle_min=float((t.heldout_lr_auc - t.heldout_oracle_auc).min()),
            heldout_lr_minus_oracle_max=float((t.heldout_lr_auc - t.heldout_oracle_auc).max()))
    N['N2_seed3010'] = n2

    # ------------------------------------------------------------------ N3 E5 per seed
    N['N3_e5'] = {k: dict(at_seed3010=R[k]['e5_at3010'], per_seed=R[k]['e5_per_seed']) for k in ('v2', 'v22')}

    # ------------------------------------------------------------------ N4 noise without demographics
    N['N4_noise'] = R['v22']['e4']

    # ------------------------------------------------------------------ N5-N13
    N['N5_construction'] = {k: construction(*D[k]) for k in ('v2', 'v22')}
    N['N6_single_variables'] = {k: single_variables(D[k][0], D[k][2]) for k in ('v2', 'v22')}
    N['N7_near_threshold'] = {k: near_threshold(D[k][0]) for k in ('v2', 'v22')}
    m = pd.DataFrame({'v2': y2, 'v22': y22, 'cls': d22.recovery_rate.map(CLASS).values,
                      'copd': d22.pulse_copd_condition.values})
    n8 = dict(n_same_label=int((m.v2 == m.v22).sum()), n_wean_to_fail=int(((m.v2 == 1) & (m.v22 == 0)).sum()),
              n_fail_to_wean=int(((m.v2 == 0) & (m.v22 == 1)).sum()))
    n8['share_changed'] = (n8['n_wean_to_fail'] + n8['n_fail_to_wean']) / len(m)
    n8['by_class_copd'] = {f'{c_}|copd={k_}': dict(n=int(len(g)), wean_to_fail=int(((g.v2 == 1) & (g.v22 == 0)).sum()),
                                                  fail_to_wean=int(((g.v2 == 0) & (g.v22 == 1)).sum()),
                                                  success_v2=float(g.v2.mean()), success_v22=float(g.v22.mean()))
                           for (c_, k_), g in m.groupby(['cls', 'copd'])}
    te2, te22 = set(R['v2']['te'].tolist()), set(R['v22']['te'].tolist())
    n8['heldout_overlap_v2_v22'] = len(te2 & te22)
    n8['heldout_flips_seed3010'] = dict(v2=int(N['N2_seed3010']['v2']['seed3010_flips_test']),
                                        v22=int(N['N2_seed3010']['v22']['seed3010_flips_test']))
    n8['flip_mask_identical_v2_v22'] = bool((ve.perturb(y2, .04, 3010)[1] == ve.perturb(y22, .04, 3010)[1]).all())
    N['N8_paired_labels'] = n8
    N['N9_fibrosis_effect'] = {k: fibrosis_effect(D[k][0]) for k in ('v2', 'v22')}
    N['N10_pilot_ols'] = {'pilot_A_v2': pilot_ols(PILOTS['pilot_A_v2']), 'pilot_A_v22': pilot_ols(PILOTS['pilot_A_v22'])}
    N['N10_pilot_distinct'] = {k: pilot_distinct(v) for k, v in PILOTS.items()}
    N['N11_dose_response'] = {k: dose_response(D[k][0]) for k in ('v2', 'v22')}
    N['N12_v2_paco2_fallers'] = v2_fallers(d2, d22)
    N['N15_pilot_pairs'] = pilot_pairs()
    c2s, c22s = S['v2']['e6_coefficients'], S['v22']['e6_coefficients']
    common = c22s.index
    sign_change = [f for f in common if np.sign(c2s[f]) != np.sign(c22s[f])]
    N['N13_coefficients'] = dict(
        n_features=len(common), n_sign_changes=len(sign_change), sign_changes=sign_change,
        top10_v2=list(c2s.abs().sort_values(ascending=False).index[:10]),
        top10_v22=list(c22s.abs().sort_values(ascending=False).index[:10]),
        n_top10_shared=len(set(c2s.abs().sort_values(ascending=False).index[:10]) &
                           set(c22s.abs().sort_values(ascending=False).index[:10])),
        spearman_abs_coef=float(stats.spearmanr(c2s.reindex(common).abs(), c22s.abs()).correlation),
        bsa=dict(v2=float(c2s['bsa']), v22=float(c22s['bsa'])),
        pao2_coefs_v22={f: float(c22s[f]) for f in ('pre_pao2', 'sw_pao2', 'd_pao2')},
        pao2_coefs_v2={f: float(c2s[f]) for f in ('pre_pao2', 'sw_pao2', 'd_pao2')},
        uni_auc_raw_pre_pao2_v22=uni(y22, d22.fdo2_21pct_pao2)[1],
        design_rank={k: int(np.linalg.matrix_rank(StandardScaler().fit_transform(D[k][1][ve.DEPLOYED].values)))
                     for k in ('v2', 'v22')})
    C1 = {k: c1_values(D[k][0]) for k in ('v2', 'v22')}
    N['N14_c1_values'] = C1

    # ------------------------------------------------------------------ reads of other evidence (for M and claims)
    ev = 'experiments/v2/evidence/'
    cal = json.load(open(P(ev + 'calibration_pilot_v22_grid_fine_stratified_fibxsev.json')))
    chf = json.load(open(P(ev + 'check_full_vv_ecmo_pulse_v22_5000.json')))
    rep = json.load(open(P(ev + 'v22_replay_check.json')))
    reh = json.load(open(P(ev + 'check_full_rehearsal_v22.json')))
    fix = json.load(open(P(ev + 'f2_gasoff_fix_check.json')))
    J['read_only_evidence'] = dict(
        calibration=dict(offset=cal['closest_offset'], retire=cal['closest_retire'],
                         expected=cal['at_closest']['stratified']['expected'], rule=cal['at_closest']['stratified']['rule'],
                         expected_copd=cal['at_closest']['stratified']['expected_copd'],
                         expected_no_copd=cal['at_closest']['stratified']['expected_no_copd'],
                         at_default_offset_0_expected=cal['at_default_offset_0']['stratified']['expected'],
                         cv_rule_accuracy=cal['cv_stratified']['all']['rule_accuracy'], n_pilot=cal['n'],
                         rehearsal_expected=cal['at_closest_rehearsal']['stratified']['expected']),
        check_full=dict(all_pass=chf['all_pass'], failed=[k_ for k_, v_ in chf['checks'].items() if not v_['pass']],
                        n_checks=len(chf['checks']), calibration=chf['calibration'], wall_h=chf['wall_h'],
                        workers=chf['workers']),
        rehearsal=dict(success=reh.get('success'), n=reh.get('n')),
        v21_gasoff_fix_check=dict(generator_sha256=fix['generator_sha256'], n_patients=len(fix['patients']),
                                  rx_minus_pvo2_120_range=fix['fixed_rx_minus_pvo2_120_range'],
                                  max_abs_offsweep_pao2_diff_vs_true_gasoff=fix['max_abs_fixed_minus_armB']['fixed_minus_armB_trial_120min_pao2'],
                                  labels_identical=fix['labels_fixed'] == fix['labels_armB']),
        replay=dict(max_abs_diff_all=rep['max_abs_diff_all'], labels_identical=rep['labels_identical'],
                    n_patients=len(rep['patients']),
                    near_threshold={p_['patient_id']: p_['offsweep_pao2_box'] for p_ in rep['patients'].values()},
                    n_numeric_cols=sorted(set(p_['n_numeric_cols'] for p_ in rep['patients'].values()))))

    # ------------------------------------------------------------------ v1 cohort (figure checks)
    v1c, info = rr.cohort()
    a1 = (v1c.sg_75pct_paco2 - v1c.bf_2_0L_paco2).dropna()
    b1 = v1c.sg_75pct_pao2.dropna()
    V1 = dict(n=int(len(v1c)), info=info, n_rise=int((a1 > 0).sum()), frac_rise=float((a1 > 0).mean()),
              median_change=float(a1.median()), n_gt_700=int((b1 > 700).sum()), frac_gt_700=float((b1 > 700).mean()),
              pao2_median=float(b1.median()), pao2_max=float(b1.max()))
    N['v1_cohort_figure_values'] = V1

    # ================================================================== M: reported values vs recomputed
    c, c2v = C1['v22'], C1['v2']
    G1 = 'M: C1 after (v22_after_facts)'
    chk(G1, '1 PaCO2 rises, v2.2 n', 5000, c['first_step.paco2.n_rise'], 0)
    chk(G1, '1 PaCO2 falls, v2.2 n', 0, c['first_step.paco2.n_fall'], 0)
    chk(G1, '1 PaCO2 rises, v2 n', 4888, c2v['first_step.paco2.n_rise'], 0)
    chk(G1, '1 PaCO2 falls, v2 n', 112, c2v['first_step.paco2.n_fall'], 0)
    chk(G1, '1 PaCO2 change median v2.2', 0.430, c['first_step.paco2.median'], 3)
    chk(G1, '1 PaCO2 change q25 v2.2', 0.364, c['first_step.paco2.q25'], 3)
    chk(G1, '1 PaCO2 change q75 v2.2', 0.500, c['first_step.paco2.q75'], 3)
    chk(G1, '1 PaCO2 change median v2', 0.321, c2v['first_step.paco2.median'], 3)
    chk(G1, '1 PaCO2 change q25 v2', 0.183, c2v['first_step.paco2.q25'], 3)
    chk(G1, '1 PaCO2 change q75 v2', 0.434, c2v['first_step.paco2.q75'], 3)
    chk(G1, '1 RR rises v2.2 (n)', 5000, c['first_step.rr.n_rise'], 0)
    chk(G1, '1 RR rises v2 (n)', 5000, c2v['first_step.rr.n_rise'], 0)
    chk(G1, '1 RR change median v2.2', 0.441, c['first_step.rr.median'], 3)
    chk(G1, '1 RR change median v2', 0.487, c2v['first_step.rr.median'], 3)
    chk(G1, '1 pH falls v2.2 (n)', 5000, c['first_step.ph.n_fall'], 0)
    chk(G1, '1 pH falls v2 (share)', 0.978, c2v['first_step.ph.n_fall'] / 5000, 3)
    chk(G1, '1 pH change median v2.2', -0.0042, c['first_step.ph.median'], 4)
    chk(G1, '1 pH change median v2', -0.0032, c2v['first_step.ph.median'], 4)
    chk(G1, '2 sg_75pct PaO2 > 700, v2.2 n', 0, c['sg75_pao2.n_gt_700'], 0)
    chk(G1, '2 sg_75pct PaO2 > 700, v2 n', 0, c2v['sg75_pao2.n_gt_700'], 0)
    chk(G1, '2 sg_75pct PaO2 median v2.2', 105.0, c['sg75_pao2.median'], 1)
    chk(G1, '2 sg_75pct PaO2 max v2.2', 142.8, c['sg75_pao2.max'], 1)
    chk(G1, '2 sg_75pct PaO2 min v2.2', 73.7, c['sg75_pao2.min'], 1)
    chk(G1, '2 sg_75pct PaO2 median v2', 85.0, c2v['sg75_pao2.median'], 1)
    chk(G1, '2 sg_75pct PaO2 max v2', 98.0, c2v['sg75_pao2.max'], 1)
    chk(G1, '2 sg_75pct PaO2 min v2', 64.5, c2v['sg75_pao2.min'], 1)
    chk(G1, '3 FS PaCO2 min v2.2', 38.43, c['fs_paco2.min'], 2)
    chk(G1, '3 FS PaCO2 max v2.2', 41.05, c['fs_paco2.max'], 2)
    chk(G1, '3 FS PaCO2 max v2.2 exact', 41.046, c['fs_paco2.max'], 3)
    chk(G1, '3 FS PaCO2 median v2.2', 39.96, c['fs_paco2.median'], 2)
    chk(G1, '3 FS PaCO2 min v2', 38.03, c2v['fs_paco2.min'], 2)
    chk(G1, '3 FS PaCO2 max v2', 41.40, c2v['fs_paco2.max'], 2)
    chk(G1, '3 FS PaCO2 median v2', 40.18, c2v['fs_paco2.median'], 2)
    chk(G1, '3 PaO2 13-step min v2.2', 59.73, c['pao2_13.min'], 2)
    chk(G1, '3 PaO2 13-step min step v2.2', 'trial_15min', c['pao2_13.step_of_min'])
    chk(G1, '3 PaO2 13-step max v2.2', 167.42, c['pao2_13.max'], 2)
    chk(G1, '3 PaO2 13-step max step v2.2', 'bf_4_0L', c['pao2_13.step_of_max'])
    chk(G1, '3 PaO2 13-step min v2', 57.62, c2v['pao2_13.min'], 2)
    chk(G1, '3 PaO2 13-step min step v2', 'sg_0pct', c2v['pao2_13.step_of_min'])
    chk(G1, '3 PaO2 13-step max v2', 115.44, c2v['pao2_13.max'], 2)
    chk(G1, '3 PaO2 13 steps + final min v2.2', 59.73, c['pao2_13_plus_final.min'], 2)
    chk(G1, '3 final PaO2 min v2.2', 59.82, c['final_pao2.min'], 2)
    chk(G1, '3 PaO2 13 steps + final min v2', 53.09, c2v['pao2_13_plus_final.min'], 2)
    chk(G1, '3 PaO2 incl baseline+final min v2.2', 58.61, c['pao2_incl_baseline_final.min'], 2)
    chk(G1, '3 baseline PaO2 min v2.2', 58.61, c['baseline_pao2.min'], 2)
    chk(G1, '3 PaO2 incl baseline+final max v2.2', 167.42, c['pao2_incl_baseline_final.max'], 2)
    chk(G1, '3 PaO2 incl baseline+final min v2', 52.50, c2v['pao2_incl_baseline_final.min'], 2)
    chk(G1, '3 PaO2 incl baseline+final max v2', 115.44, c2v['pao2_incl_baseline_final.max'], 2)
    chk(G1, '4 distinct off-sweep PaO2 (4 dp) v2.2', 4971, c['offsweep.n_distinct_4dp'], 0)
    chk(G1, '4 distinct off-sweep PaO2 (raw) v2.2', 5000, c['offsweep.n_distinct_raw'], 0)
    chk(G1, '4 distinct off-sweep PaO2 (4 dp) v2', 4951, c2v['offsweep.n_distinct_4dp'], 0)
    chk(G1, '5 gap120 median v2.2', 0.0026, c['gap120.median'], 4)
    chk(G1, '5 gap120 q25 v2.2', -0.0004, c['gap120.q25'], 4)
    chk(G1, '5 gap120 q75 v2.2', 0.0038, c['gap120.q75'], 4)
    chk(G1, '5 gap120 min v2.2', -0.0192, c['gap120.min'], 4)
    chk(G1, '5 gap120 max v2.2', 0.0098, c['gap120.max'], 4)
    chk(G1, '5 gap120 n positive v2.2', 3665, c['gap120.n_positive'], 0)
    chk(G1, '5 gap120 median v2', 7.169, c2v['gap120.median'], 3)
    chk(G1, '5 gap120 q25 v2', 6.877, c2v['gap120.q25'], 3)
    chk(G1, '5 gap120 q75 v2', 7.420, c2v['gap120.q75'], 3)
    chk(G1, '5 gap120 min v2', 6.142, c2v['gap120.min'], 3)
    chk(G1, '5 gap120 max v2', 8.142, c2v['gap120.max'], 3)
    chk(G1, '5 gap120 n positive v2', 5000, c2v['gap120.n_positive'], 0)
    chk(G1, '5 gap4 max |gap| v2.2', 0.0519, c['gap4.max_abs'], 4)
    chk(G1, '5 gap4 checkpoint of max v2.2', 'trial_15min', c['gap4.checkpoint_of_max_abs'])
    chk(G1, '5 gap4 signed value at max v2.2', -0.0519, c['gap4.signed_at_max_abs'], 4)
    chk(G1, '5 gap4 signed max v2.2', 0.0175, c['gap4.signed_max'], 4)
    chk(G1, '5 gap4 per-patient max median v2.2', 0.0057, c['gap4.per_patient_max_abs.median'], 4)
    chk(G1, '5 gap4 per-patient max p99 v2.2', 0.031, c['gap4.per_patient_max_abs.p99'], 3)
    chk(G1, '5 gap4 patients > 0.05 v2.2', 3, c['gap4.n_patients_gt_0.05'], 0)
    chk(G1, '5 off-sweep PaO2 of those 3 patients', [91.75, 93.25, 98.44],
        [round(x, 2) for x in c['gap4.offsweep_pao2_of_patients_gt_0.05']])
    chk(G1, '5 gap4 max |gap| v2', 8.142, c2v['gap4.max_abs'], 3)
    chk(G1, '5 gap4 checkpoint of max v2', 'trial_120min', c2v['gap4.checkpoint_of_max_abs'])
    chk(G1, '5 gap4 per-patient max median v2', 7.176, c2v['gap4.per_patient_max_abs.median'], 3)
    chk(G1, '5 gap4 per-patient max p99 v2', 7.891, c2v['gap4.per_patient_max_abs.p99'], 3)
    chk(G1, '5 gap positive at all 4 checkpoints v2 (n)', 5000, c2v['gap4.n_positive_at_all_4'], 0)
    for kk, lab in (('v2', 'v2'), ('v22', 'v2.2')):
        chk(G1, f'6 COPD and fibrosis {lab}', 266, C1[kk]['n_copd_and_fibrosis'], 0)
        chk(G1, f'6 COPD {lab}', 1435, C1[kk]['n_copd'], 0)
        chk(G1, f'6 fibrosis {lab}', 904, C1[kk]['n_fibrosis'], 0)
    chk(G1, '7 pH 13-step min v2.2', 7.372, c['ph_13.min'], 3)
    chk(G1, '7 pH 13-step max v2.2', 7.431, c['ph_13.max'], 3)
    chk(G1, '7 pH min step v2.2', 'trial_120min', c['ph_13.step_of_min'])
    chk(G1, '7 pH 13-step min v2', 7.387, c2v['ph_13.min'], 3)
    chk(G1, '7 pH 13-step max v2', 7.436, c2v['ph_13.max'], 3)
    chk(G1, '7 RR 13-step min v2.2', 9.55, c['rr_13.min'], 2)
    chk(G1, '7 RR 13-step max v2.2', 23.44, c['rr_13.max'], 2)
    chk(G1, '7 RR incl baseline+final max v2.2', 23.44, c['rr_incl_baseline_final.max'], 2)
    chk(G1, '7 RR incl baseline+final min v2.2', 9.55, c['rr_incl_baseline_final.min'], 2)
    chk(G1, '7 RR 13-step min v2', 9.06, c2v['rr_13.min'], 2)
    chk(G1, '7 RR 13-step max v2', 22.56, c2v['rr_13.max'], 2)
    chk(G1, '7 RR 13-step max step v2', 'trial_120min', c2v['rr_13.step_of_max'])
    chk(G1, '7 RR incl baseline+final max v2', 24.0, c2v['rr_incl_baseline_final.max'], 2)
    for kk, lab in (('v2', 'v2'), ('v22', 'v2.2')):
        chk(G1, f'7 readings pH<7.25 {lab}', 0, C1[kk]['n_readings_ph_lt_7.25_13'], 0)
        chk(G1, f'7 readings RR>28 {lab}', 0, C1[kk]['n_readings_rr_gt_28_13'], 0)
        chk(G1, f'7 binding readings incl baseline+final {lab}', 0, C1[kk]['n_readings_binding_incl_baseline_final'], 0)
    chk(G1, '7 label reading pH min v2.2', 7.372, c['label_reading.ph_min'], 3)
    chk(G1, '7 label reading RR max v2.2', 23.44, c['label_reading.rr_max'], 2)
    chk(G1, '7 label reading pH min v2', 7.387, c2v['label_reading.ph_min'], 3)
    chk(G1, '7 label reading RR max v2', 22.56, c2v['label_reading.rr_max'], 2)
    for kk, lab in (('v2', 'v2'), ('v22', 'v2.2')):
        chk(G1, f'8 populated bf levels {lab}', ['bf_4_0L'], C1[kk]['bf_levels_populated'])
        chk(G1, f'8 blood flow values {lab}', [4.0], C1[kk]['blood_flow_values'])
    chk(G1, '9 success v2.2', 0.7924, c['success'], 4)
    chk(G1, '9 n success v2.2', 3962, c['n_success'], 0)
    chk(G1, '9 success v2', 0.8004, c2v['success'], 4)
    chk(G1, '9 n success v2', 4002, c2v['n_success'], 0)
    chk(G1, '9 success COPD v2.2', 0.5505, c['success_copd'], 4)
    chk(G1, '9 success no COPD v2.2', 0.8898, c['success_no_copd'], 4)
    chk(G1, '9 success COPD v2', 0.6899, c2v['success_copd'], 4)
    chk(G1, '9 success no COPD v2', 0.8449, c2v['success_no_copd'], 4)
    chk(G1, '9 n COPD group', 1435, c['n_copd_group'], 0)
    chk(G1, '9 n no-COPD group', 3565, c['n_no_copd_group'], 0)
    for nm, r22, r2_, n_ in (('slow', 0.4848, 0.2490, 988), ('medium', 0.6768, 0.8436, 1637), ('fast', 1.000, 1.000, 2375)):
        chk(G1, f'9 success {nm} v2.2', r22, c[f'success_{nm}'], 4 if nm != 'fast' else 3)
        chk(G1, f'9 success {nm} v2', r2_, c2v[f'success_{nm}'], 4 if nm != 'fast' else 3)
        chk(G1, f'9 n {nm}', n_, c[f'n_{nm}'], 0)
    for qq, r22, r2_, nd in (('000', 0.0725, 0.052, 4), ('005', 0.116, 0.080, 3), ('025', 0.179, 0.1285, 4),
                             ('050', 0.2325, 0.171, 4), ('075', 0.2925, 0.2435, 4), ('095', 0.3625, 0.3505, 4),
                             ('100', 0.3985, 0.3935, 4)):
        chk(G1, f'9 entry severity q{qq} v2.2', r22, c[f'entry_severity.q{qq}'], nd)
        chk(G1, f'9 entry severity q{qq} v2', r2_, c2v[f'entry_severity.q{qq}'], nd)
    chk(G1, '9 entry severity share <= 0.20 v2.2 (%)', 34.2, 100 * c['entry_severity.share_le_0.20'], 1)
    chk(G1, '9 entry severity share <= 0.20 v2 (%)', 62.8, 100 * c2v['entry_severity.share_le_0.20'], 1)
    chk(G1, '9 failures v2.2', 1038, c['n_fail'], 0)
    chk(G1, '9 failures v2', 998, c2v['n_fail'], 0)
    chk(G1, '9 failure reasons v2.2', {'Off-sweep PaO# # < # mmHg [ELSO T#]': 1038}, c['failure_reasons'])
    chk(G1, '9 failure reasons v2', {'Off-sweep PaO# # < # mmHg [ELSO T#]': 998}, c2v['failure_reasons'])
    chk(G1, 'extra FS RR min v2.2', 9.55, c['fs_rr.min'], 2)
    chk(G1, 'extra FS RR median v2.2', 13.45, c['fs_rr.median'], 2)
    chk(G1, 'extra FS RR min v2', 9.06, c2v['fs_rr.min'], 2)
    chk(G1, 'extra FS RR median v2', 11.81, c2v['fs_rr.median'], 2)
    chk(G1, 'extra apnoea v2.2', 0, c['fs_rr.n_lt_2'], 0)
    chk(G1, 'extra PaO2 median full support v2.2', 126.2, c['pao2_median.bf_4_0L'], 1)
    chk(G1, 'extra PaO2 median after FdO2 wean v2.2', 103.1, c['pao2_median.fdo2_21pct'], 1)
    chk(G1, 'extra FdO2 wean ratio median v2.2', 0.823, c['fdo2_wean_ratio.median'], 3)
    chk(G1, 'extra PaO2 median full support v2', 98.0, c2v['pao2_median.bf_4_0L'], 1)
    chk(G1, 'extra PaO2 median after FdO2 wean v2', 82.9, c2v['pao2_median.fdo2_21pct'], 1)
    chk(G1, 'extra FdO2 wean ratio median v2', 0.845, c2v['fdo2_wean_ratio.median'], 3)
    for nm, r22, r2_ in (('min', 59.86, 57.69), ('median', 89.33, 80.72), ('max', 131.26, 94.85)):
        chk(G1, f'extra off-sweep PaO2 {nm} v2.2', r22, c[f'offsweep.{nm}'], 2)
        chk(G1, f'extra off-sweep PaO2 {nm} v2', r2_, c2v[f'offsweep.{nm}'], 2)
    chk(G1, 'problems: entry severity median slow v2.2', 0.305, c['entry_severity_median_slow'], 3)
    chk(G1, 'problems: entry severity median medium v2.2', 0.280, c['entry_severity_median_medium'], 3)
    chk(G1, 'problems: entry severity median fast v2.2', 0.190, c['entry_severity_median_fast'], 3)
    chk(G1, 'provenance v2.2 sha256 matches manifest', True, J['provenance']['v22']['matches_manifest'])
    chk(G1, 'provenance v2 sha256 matches manifest', True, J['provenance']['v2']['matches_manifest'])
    # FACTS v2.2 dataset-of-record values
    G0 = 'M: FACTS section 2 v2.2 dataset of record'
    chk(G0, 'success by block of 1,000', [0.779, 0.802, 0.791, 0.788, 0.802], [round(x, 3) for x in c['success_by_block_1000']])
    chk(G0, 'labels differ at 60 vs 120 min', 9, c['labels_differ_60_vs_120'], 0)
    chk(G0, 'patients within 2 mmHg of 70 (drift check n)', 432, c['drift_60_120_within2.n'], 0)
    chk(G0, 'drift 60->120 within 2 mmHg min', -0.143, c['drift_60_120_within2.min'], 3)
    chk(G0, 'drift 60->120 within 2 mmHg max', 0.253, c['drift_60_120_within2.max'], 3)
    chk(G0, 'label == ELSO rule at 120 min', True, c['label_equals_elso_rule_120'])
    chk(G0, '0 missing / non-finite cells in the 98 per-step vital columns', 0, c['n_bad_cells_98_vitals'], 0)
    chk(G0, 'number of per-step vital columns', 98, c['n_per_step_vital_cols'], 0)
    chk(G0, 'manifest errors', 0, J['provenance']['v22']['errors'], 0)
    chk(G0, 'manifest workers', 73, J['provenance']['v22']['workers'], 0)
    chk(G0, 'manifest wall time (h)', 19.8, J['provenance']['v22']['wall_s'] / 3600, 1)
    chk(G0, 'delivered FiO2 read-back min', 0.3, c['fio2_readback.min'], tol=1e-6)
    chk(G0, 'delivered FiO2 read-back max', 0.3, c['fio2_readback.max'], tol=1e-6)
    chk(G0, 'patient_fio2 column', [0.3], c['patient_fio2_values'])
    chk(G0, 'male share', 0.504, c['male_share'], 3)
    chk(G0, 'COPD share', 0.287, c['copd_share'], 3)
    chk(G0, 'fibrosis share', 0.181, c['fibrosis_share'], 3)
    chk(G0, 'age range', [18, 65], [c['age.min'], c['age.max']])
    chk(G0, 'BMI min', 16.0, c['bmi.min'], 1)
    chk(G0, 'BMI max', 30.0, c['bmi.max'], 1)
    chk(G0, 'replay max abs diff (read from v22_replay_check.json)', 2.5e-7, rep['max_abs_diff_all'], tol=0.05e-7)
    chk(G0, 'replay labels identical', True, rep['labels_identical'])
    chk(G0, 'calibration offset (read)', -0.43, cal['closest_offset'], 2)
    chk(G0, 'calibration expected success (read)', 0.789, cal['at_closest']['stratified']['expected'], 3)
    chk(G0, 'calibration patient agreement (read)', 0.968, chf['calibration']['patient_agreement'], 3)
    pp = N['N15_pilot_pairs']
    chk(G0, 'pilot pair v2 -> v2.1 off-sweep PaO2 shift median', -5.07, pp['v2_vs_v21_gasoff_fix_only']['offsweep_pao2_shift']['median'], 2)
    chk(G0, 'pilot pair v2 -> v2.1 flips wean -> fail', 35, pp['v2_vs_v21_gasoff_fix_only']['wean_to_fail'], 0)
    chk(G0, 'pilot pair v2 -> v2.1 flips fail -> wean', 0, pp['v2_vs_v21_gasoff_fix_only']['fail_to_wean'], 0)
    chk(G0, 'pilot pair v2.1 -> v2.2 off-sweep PaO2 shift median', 19.35, pp['v21_vs_v22_fio2_only']['offsweep_pao2_shift']['median'], 2)
    chk(G0, 'pilot pair v2.1 -> v2.2 shift min', 7.09, pp['v21_vs_v22_fio2_only']['offsweep_pao2_shift']['min'], 2)
    chk(G0, 'pilot pair v2.1 -> v2.2 shift max', 45.34, pp['v21_vs_v22_fio2_only']['offsweep_pao2_shift']['max'], 2)
    chk(G0, 'pilot pair v2.1 -> v2.2 flips fail -> wean', 52, pp['v21_vs_v22_fio2_only']['fail_to_wean'], 0)
    chk(G0, 'pilot pair v2.1 -> v2.2 flips wean -> fail', 0, pp['v21_vs_v22_fio2_only']['wean_to_fail'], 0)
    chk(G0, 'Pilot A v2.2 success', 0.695, N['N10_pilot_ols']['pilot_A_v22']['success'], 3)
    # figures
    GF = 'M: figures (fig_*_v22_numbers)'
    chk(GF, 'Fig 1a v2.2 range min', 0.02, c['first_step.paco2.min'], 2)
    chk(GF, 'Fig 1a v2.2 range max', 1.32, c['first_step.paco2.max'], 2)
    chk(GF, 'Fig 1a v1 n rising', 25, V1['n_rise'], 0)
    chk(GF, 'Fig 1a v1 cohort n', 3957, V1['n'], 0)
    chk(GF, 'Fig 1a v1 % rising', 0.6, 100 * V1['frac_rise'], 1)
    chk(GF, 'Fig 1a v1 median change', -9.3, V1['median_change'], 1)
    chk(GF, 'Fig 1b v2.2 IQR lo', 87.3, c['sg75_pao2.q25'], 1)
    chk(GF, 'Fig 1b v2.2 IQR hi', 118.7, c['sg75_pao2.q75'], 1)
    chk(GF, 'Fig 1b v1 n > 700', 2239, V1['n_gt_700'], 0)
    chk(GF, 'Fig 1b v1 % > 700', 56.6, 100 * V1['frac_gt_700'], 1)
    chk(GF, 'Fig 1b v1 median', 788.8, V1['pao2_median'], 1)
    chk(GF, 'Fig 1b v1 max', 4433.8, V1['pao2_max'], 1)
    pdst = N['N10_pilot_distinct']
    chk(GF, 'Fig 1c standard files distinct per severity', {k_: 2 for k_ in ('0.05', '0.1', '0.15', '0.2', '0.25', '0.3', '0.35', '0.4')},
        pdst['pilot_standard_files']['per_severity'])
    chk(GF, 'Fig 1c standard files total distinct', 16, pdst['pilot_standard_files']['total_distinct'], 0)
    chk(GF, 'Fig 1c v2.2 Pilot A distinct per severity', {k_: 25 for k_ in ('0.05', '0.1', '0.15', '0.2', '0.25', '0.3', '0.35', '0.4')},
        pdst['pilot_A_v22']['per_severity'])
    chk(GF, 'Fig 1c v2.2 Pilot A total distinct', 200, pdst['pilot_A_v22']['total_distinct'], 0)
    chk(GF, 'Fig 1c v2 Pilot A distinct per severity', {k_: 25 for k_ in ('0.05', '0.1', '0.15', '0.2', '0.25', '0.3', '0.35', '0.4')},
        pdst['pilot_A_v2']['per_severity'])
    chk(GF, 'Fig 1c standard-file pilot patient_fio2', [0.21], pdst['pilot_standard_files']['patient_fio2'])
    chk(GF, 'Fig 1c v2.2 Pilot A FiO2 read-back', [0.3], pdst['pilot_A_v22']['readback'])
    e3v = R['v22']['e3']
    chk(GF, 'Fig 2 CV AUC rho 0.04', 0.926, e3v[0.04]['cv_auc_mean'], 3)
    chk(GF, 'Fig 2 CV AUC SD rho 0.04', 0.005, e3v[0.04]['cv_auc_sd'], 3)
    chk(GF, 'Fig 2 CV AUC rho 0.15', 0.776, e3v[0.15]['cv_auc_mean'], 3)
    chk(GF, 'Fig 2 vs clean min', 0.998, min(v_['auc_vs_clean_labels'] for v_ in e3v.values()), 3)
    chk(GF, 'Fig 2 v2 CV AUC rho 0.04 (recomputed)', 0.923, R['v2']['e3'][0.04]['cv_auc_mean'], 3)
    chk(GF, 'Fig 2 v2 CV AUC SD rho 0.04 (recomputed)', 0.004, R['v2']['e3'][0.04]['cv_auc_sd'], 3)
    chk(GF, 'Fig 2 v2 CV AUC rho 0.15 (recomputed)', 0.771, R['v2']['e3'][0.15]['cv_auc_mean'], 3)
    chk(GF, 'Fig 3 rho0 lam0', 0.9997, e4[('deployed (29)', 0.0, 0.0)]['cv_auc_mean'], 4)
    chk(GF, 'Fig 3 rho0 lam2', 0.9944, e4[('deployed (29)', 2.0, 0.0)]['cv_auc_mean'], 4)
    chk(GF, 'Fig 3 rho0.04 lam0', 0.9259, e4[('deployed (29)', 0.0, 0.04)]['cv_auc_mean'], 4)
    chk(GF, 'Fig 3 rho0.04 lam2', 0.9194, e4[('deployed (29)', 2.0, 0.04)]['cv_auc_mean'], 4)
    h22 = R['v22']['e6']
    chk(GF, 'Fig 4 Brier recomputed', 0.03962, h22['brier'], 5)
    chk(GF, 'Fig 4 AUC recomputed', 0.95101, h22['auc'], 5)
    chk(GF, 'Fig 4 ECE', 0.0459, h22['ece_quantile10'], 4)
    chk(GF, 'Fig 4 test positive rate', 0.779, h22['test_positive_rate'], 3)
    chk(GF, 'Fig 4 v2 ECE (recomputed)', 0.0486, R['v2']['e6']['ece_quantile10'], 4)
    bins_rep = [(0.020, 0.05), (0.150, 0.04), (0.704, 0.86), (0.917, 0.99), (0.949, 0.99), (0.962, 0.95), (0.969, 0.98),
                (0.975, 0.98), (0.981, 0.96), (0.988, 0.99)]
    for i_, (mp, ob) in enumerate(bins_rep):
        chk(GF, f'Fig 4 bin {i_ + 1} mean predicted', mp, h22['reliability_bins'][i_]['mean_pred'], 3)
        chk(GF, f'Fig 4 bin {i_ + 1} observed', ob, h22['reliability_bins'][i_]['obs_freq'], 2)
    chk(GF, 'Fig 4 caption: LR 20-seed held-out mean', 0.927, R['v22']['e5_per_seed'][LR]['seed_mean'], 3)
    chk(GF, 'Fig 4 caption: LR 20-seed held-out SD', 0.011, R['v22']['e5_per_seed'][LR]['seed_sd'], 3)
    # C2 (c2_evidence_v22)
    GC = 'M: C2 (c2_evidence_v22)'
    rep_e1 = [0, 0, 0, 0, 1038, 3962]
    for nm, rv in zip(('e1.not_ready', 'e1.fdo2', 'e1.first_sweep', 'e1.later_sweep', 'e1.offsweep_fail', 'e1.weans'), rep_e1):
        chk(GC, f'E1 {nm}', rv, c[nm], 0)
    rep_e2 = [(0.969, 0.902, 0.005), (0.999, 0.926, 0.005), (1.0, 0.926, 0.005), (1.0, 0.926, 0.005), (0.999, 0.921, 0.006),
              (1.0, 0.926, 0.005)]
    for row, (r0, r4, s4) in zip(R['v22']['e2'], rep_e2):
        chk(GC, f"E2 {row['feature_set']} rho0", r0, row['auc_rho0'], 3)
        chk(GC, f"E2 {row['feature_set']} rho0.04 mean", r4, row['auc_rho004_mean'], 3)
        chk(GC, f"E2 {row['feature_set']} rho0.04 sd", s4, row['auc_rho004_sd'], 3)
    rep_e3 = {0.0: (1.0, 0.0, 1.0), 0.02: (0.961, 0.004, 0.999), 0.04: (0.926, 0.005, 0.999), 0.05: (0.91, 0.005, 0.999),
              0.08: (0.865, 0.007, 0.999), 0.1: (0.838, 0.009, 0.999), 0.15: (0.776, 0.007, 0.998)}
    for rho, (m_, s_, cl) in rep_e3.items():
        chk(GC, f'E3 rho {rho:g} mean', m_, e3v[rho]['cv_auc_mean'], 3)
        chk(GC, f'E3 rho {rho:g} sd', s_, e3v[rho]['cv_auc_sd'], 3)
        chk(GC, f'E3 rho {rho:g} vs clean', cl, e3v[rho]['auc_vs_clean_labels'], 3)
    rep_e4 = {(0.0, 0.0): 0.9997, (0.0, 0.04): 0.9259, (0.25, 0.0): 0.9995, (0.25, 0.04): 0.9253, (0.5, 0.0): 0.9991,
              (0.5, 0.04): 0.9244, (1.0, 0.0): 0.9978, (1.0, 0.04): 0.9222, (1.5, 0.0): 0.9962, (1.5, 0.04): 0.9207,
              (2.0, 0.0): 0.9944, (2.0, 0.04): 0.9194}
    for (lam, rho), v_ in rep_e4.items():
        chk(GC, f'E4 lam {lam:g} rho {rho:g}', v_, e4[('deployed (29)', lam, rho)]['cv_auc_mean'], 4)
    rep_e5 = {LR: (0.951, None, 0.927, 0.011), 'SVM (RBF)': (0.947, 0.656, 0.93, 0.009),
              'Random forest': (0.947, 0.518, 0.93, 0.01), 'Gradient boosting': (0.946, 0.526, 0.927, 0.011),
              'LightGBM': (0.946, 0.496, 0.929, 0.01), 'Extremely randomized trees': (0.946, 0.475, 0.931, 0.011),
              'XGBoost': (0.945, 0.487, 0.929, 0.01), 'k-NN (k=25)': (0.944, 0.231, 0.927, 0.012),
              'Gaussian naive Bayes': (0.938, 0.024, 0.92, 0.013), 'MLP (64-32-16)': (0.928, 0.023, 0.915, 0.01)}
    rep_e5_v2 = {LR: (0.938, None, 0.923, 0.01), 'SVM (RBF)': (0.935, 0.633, 0.925, 0.014),
                 'Random forest': (0.939, 0.923, 0.925, 0.013), 'Gradient boosting': (0.933, 0.382, 0.923, 0.013),
                 'LightGBM': (0.927, 0.141, 0.922, 0.012), 'Extremely randomized trees': (0.939, 0.936, 0.924, 0.013),
                 'XGBoost': (0.938, 0.987, 0.923, 0.014), 'k-NN (k=25)': (0.923, 0.009, 0.917, 0.013),
                 'Gaussian naive Bayes': (0.935, 0.538, 0.918, 0.013), 'MLP (64-32-16)': (0.911, 0.002, 0.913, 0.013)}
    for kk, repd in (('v22', rep_e5), ('v2', rep_e5_v2)):
        for nm, (au, pv, mn, sd) in repd.items():
            at, ps = R[kk]['e5_at3010'][nm], R[kk]['e5_per_seed'][nm]
            chk(GC, f'E5 {NAMEK(kk)} {nm} auc', au, at['auc'], 3)
            if pv is not None:
                chk(GC, f'E5 {NAMEK(kk)} {nm} DeLong p', pv, at['delong_p_vs_lr'], 3)
            chk(GC, f'E5 {NAMEK(kk)} {nm} seed mean', mn, ps['seed_mean'], 3)
            chk(GC, f'E5 {NAMEK(kk)} {nm} seed sd', sd, ps['seed_sd'], 3)
    rep_e6 = dict(n_train=(4000, 0), n_test=(1000, 0), test_positive_rate=(0.779, 3), cohort_positive_rate=(0.7924, 4),
                  auc=(0.951, 3), brier=(0.04, 3), acc_at_0_5=(0.961, 3), youden_threshold=(0.611, 3),
                  recall_wean=(0.985, 3), recall_fail=(0.878, 3), TP=(767, 0), TN=(194, 0), FP=(27, 0), FN=(12, 0),
                  false_go_share_of_true_failures=(0.122, 3), n_perturbed_in_test=(29, 0),
                  share_of_errors_from_perturbed=(0.718, 3), error_rate_perturbed=(0.966, 3),
                  error_rate_clean=(0.011, 3), false_go_from_perturbed=(21, 0), acc_vs_clean_labels=(0.988, 3),
                  ece_quantile10=(0.0459, 4))
    for f_, (rv, nd) in rep_e6.items():
        chk(GC, f'E6 {f_}', rv, h22[f_], nd)
    chk(GC, 'E6 CI lo', 0.927, h22['auc_ci95'][0], 3)
    chk(GC, 'E6 CI hi', 0.970, h22['auc_ci95'][1], 3)
    rep_e6_v2 = dict(auc=(0.938, 3), brier=(0.046, 3), acc_at_0_5=(0.951, 3), recall_fail=(0.822, 3), recall_wean=(0.986, 3),
                     ece_quantile10=(0.0486, 4))
    for f_, (rv, nd) in rep_e6_v2.items():
        chk(GC, f'E6 v2 {f_}', rv, R['v2']['e6'][f_], nd)
    chk(GC, 'E6 v2 CI lo', 0.913, R['v2']['e6']['auc_ci95'][0], 3)
    chk(GC, 'E6 v2 CI hi', 0.962, R['v2']['e6']['auc_ci95'][1], 3)
    rep_coef = dict(pre_hr=-1.787, sw_hr=-1.7771, sw_pao2=-1.1389, pre_pao2=-1.1257, d_pao2=-1.0255, sw_spo2=0.7034,
                    pre_spo2=0.6824, ards_severity=-0.5842, bsa=-0.5482, has_copd=-0.4621, d_ph=0.3252,
                    d_paco2=-0.2779, d_spo2=0.2364)
    for f_, rv in rep_coef.items():
        chk(GC, f'E6 coef {f_}', rv, R['v22']['e6_coef'][f_], 4)
    rep_e7 = {('included', 0.0): (0.969, 1.0, 0.031), ('included', 0.04): (0.902, 0.926, 0.024),
              ('excluded', 0.0): (0.868, 1.0, 0.131), ('excluded', 0.04): (0.812, 0.926, 0.114)}
    for r_ in R['v22']['e7']:
        rv = rep_e7[(r_['ards_descriptor'], r_['rho'])]
        for f_, v_ in zip(('demographics_only', 'plus_trial_response', 'delta'), rv):
            chk(GC, f"E7 {r_['ards_descriptor']} rho {r_['rho']:g} {f_}", v_, r_[f_], 3)
    rep_e8 = {(0.0, 'full support only'): (1.0, 0.109, 1.0, 0.0), (0.0, 'FdO2 wean (no sweep information)'): (1.0, 0.323, 1.0, 0.0),
              (0.0, E8_REF): (1.0, None, 1.0, 0.0), (0.04, 'full support only'): (0.95, 0.746, 0.928, 0.012),
              (0.04, 'FdO2 wean (no sweep information)'): (0.948, 0.232, 0.928, 0.011), (0.04, E8_REF): (0.951, None, 0.927, 0.011),
              (0.1, 'full support only'): (0.872, 0.49, 0.84, 0.014), (0.1, 'FdO2 wean (no sweep information)'): (0.871, 0.331, 0.84, 0.014),
              (0.1, E8_REF): (0.874, None, 0.839, 0.013)}
    for r_ in R['v22']['e8']:
        ho, pv, mn, sd = rep_e8[(r_['rho'], r_['boundary'])]
        chk(GC, f"E8 rho {r_['rho']:g} {r_['boundary']} held-out", ho, r_['held_out_auc'], 3)
        if pv is not None:
            chk(GC, f"E8 rho {r_['rho']:g} {r_['boundary']} DeLong p", pv, r_['delong_p_vs_deployed'], 3)
        chk(GC, f"E8 rho {r_['rho']:g} {r_['boundary']} seed mean", mn, r_['seed_mean'], 3)
        chk(GC, f"E8 rho {r_['rho']:g} {r_['boundary']} seed sd", sd, r_['seed_sd'], 3)
    n2v = N['N2_seed3010']
    chk(GC, 'check deployed design rank', 22, N['N13_coefficients']['design_rank']['v22'], 0)
    chk(GC, 'check exact linear dependencies (29 - rank)', 7, 29 - N['N13_coefficients']['design_rank']['v22'], 0)
    chk(GC, 'check seed 3010 induced rate', 0.0376, e3v[0.04]['induced_by_seed'][3010], 4)
    chk(GC, 'check seed 3010 CV AUC', 0.9303, n2v['v22']['seed3010_cv_auc'], 4)
    chk(GC, 'check seed 3010 CV rank', 6, n2v['v22']['seed3010_cv_rank'], 0)
    chk(GC, 'check 20-seed CV mean', 0.9263, n2v['v22']['cv_mean'], 4)
    chk(GC, 'check 20-seed CV sd', 0.0046, e3v[0.04]['cv_auc_sd'], 4)
    chk(GC, 'check 20-seed CV min', 0.9183, n2v['v22']['cv_min'], 4)
    chk(GC, 'check 20-seed CV max', 0.9347, n2v['v22']['cv_max'], 4)
    best = max(e3v[0.04]['cv_by_seed'], key=e3v[0.04]['cv_by_seed'].get)
    chk(GC, 'check best seed', 3016, best, 0)
    chk(GC, 'check v2 seed 3010 CV AUC', 0.9313, n2v['v2']['seed3010_cv_auc'], 4)
    chk(GC, 'check v2 seed 3010 CV rank', 1, n2v['v2']['seed3010_cv_rank'], 0)
    chk(GC, 'check v2 20-seed CV mean', 0.9231, n2v['v2']['cv_mean'], 4)
    chk(GC, 'check v2 20-seed CV sd', 0.0039, R['v2']['e3'][0.04]['cv_auc_sd'], 4)
    chk(GC, 'check v2 20-seed CV min', 0.9165, n2v['v2']['cv_min'], 4)
    chk(GC, 'check v2 20-seed CV max', 0.9313, n2v['v2']['cv_max'], 4)
    sv22, sv2 = N['N6_single_variables']['v22'], N['N6_single_variables']['v2']
    rep_uni = {'bf_4_0L_spo2': (0.9931, 0.9856), 'bf_4_0L_pao2': (0.9938, 0.9871), 'bf_4_0L_paco2': (0.8436, 0.9139),
               'bf_4_0L_ph': (0.8437, 0.9139), 'bf_4_0L_map': (0.933, 0.8422), 'bf_4_0L_hr': (0.9983, 0.9982),
               'bf_4_0L_rr': (0.9632, 0.989), 'fdo2_21pct_spo2': (0.9985, 0.9996), 'fdo2_21pct_pao2': (0.9987, 0.9997),
               'fdo2_21pct_paco2': (0.8043, 0.8592), 'fdo2_21pct_ph': (0.8043, 0.8592)}
    for col, (a22, a2) in rep_uni.items():
        chk(GC, f'uni AUC {col} v2.2', a22, sv22[f'uni_auc.{col}'], 4)
        chk(GC, f'uni AUC {col} v2', a2, sv2[f'uni_auc.{col}'], 4)
    chk(GC, 'PaO2 link r v2.2', 0.9983, sv22['pao2_link.pearson_r'], 4)
    chk(GC, 'PaO2 link r v2', 0.9955, sv2['pao2_link.pearson_r'], 4)
    chk(GC, 'PaO2 link resid SD v2.2', 1.09, sv22['pao2_link.resid_sd_mmHg'], 2)
    chk(GC, 'PaO2 link resid SD v2', 0.87, sv2['pao2_link.resid_sd_mmHg'], 2)
    chk(GC, 'PaO2 link within 1 SD of 70 v2.2 (%)', 4.1, 100 * sv22['pao2_link.frac_pred_within_1sd_of_70'], 1)
    chk(GC, 'PaO2 link within 1 SD of 70 v2 (%)', 4.7, 100 * sv2['pao2_link.frac_pred_within_1sd_of_70'], 1)
    chk(GC, 'summary: E5 significantly worse at seed 3010 (p<0.05), v2.2',
        ['Gaussian naive Bayes', 'MLP (64-32-16)'],
        sorted(n for n, v_ in R['v22']['e5_at3010'].items() if n != LR and v_['delong_p_vs_lr'] < 0.05 and v_['auc'] < R['v22']['e5_at3010'][LR]['auc']))
    chk(GC, 'summary: BSA changes sign', True, bool(np.sign(c2s['bsa']) != np.sign(c22s['bsa'])))

    # ================================================================== claim evidence (numbers quoted in the diff)
    J['recomputed'] = dict(
        v22=dict(e2=[{k_: v_ for k_, v_ in r_.items() if k_ != 'auc_rho004_by_seed'} for r_ in R['v22']['e2']],
                 e3={f'{k_:g}': {kk: vv for kk, vv in v_.items() if not kk.endswith('_by_seed')} for k_, v_ in R['v22']['e3'].items()},
                 e6=R['v22']['e6'], e6_coef=R['v22']['e6_coef'].to_dict(), e7=R['v22']['e7'], e8=R['v22']['e8'],
                 e8_per_seed={f'{k_:g}': v_ for k_, v_ in R['v22']['e8_per_seed'].items()}),
        v2=dict(e3={f'{k_:g}': {kk: vv for kk, vv in v_.items() if not kk.endswith('_by_seed')} for k_, v_ in R['v2']['e3'].items()},
                e6=R['v2']['e6'], e6_coef=R['v2']['e6_coef'].to_dict()))
    J['N'] = N
    J['checks'] = CHECKS
    J['checks_summary'] = dict(n=len(CHECKS), n_match=sum(x['match'] for x in CHECKS),
                               n_mismatch=sum(not x['match'] for x in CHECKS),
                               by_group={g: dict(n=sum(1 for x in CHECKS if x['group'] == g),
                                                 mismatches=sum(1 for x in CHECKS if x['group'] == g and not x['match']))
                                         for g in dict.fromkeys(x['group'] for x in CHECKS)})
    after = snapshot()
    J['inputs_unchanged'] = dict(all=before == after, changed=[k_ for k_ in before if before[k_] != after[k_]])
    J['inputs_snapshot'] = before
    J['guard_dir_files_written'] = sorted(os.listdir(GUARD_DIR))
    J['runtime_s'] = round(time.time() - t0, 1)
    with open(out_path, 'w') as f:
        json.dump(nat(J), f, indent=1)
    report(J)
    print(f'\nwritten {out_path}  ({J["runtime_s"]} s)')


def NAMEK(k):
    return 'v2.2' if k == 'v22' else 'v2'


def report(J):
    N = J['N']
    print('\n=== M: checks', J['checks_summary']['n'], 'run,', J['checks_summary']['n_mismatch'], 'mismatch(es)')
    for g, v in J['checks_summary']['by_group'].items():
        print(f'  {g}: {v["n"] - v["mismatches"]} / {v["n"]} match')
    for x in J['checks']:
        if not x['match']:
            print('  MISMATCH', x['group'], '|', x['item'], '| reported', x['reported'], '| recomputed', x['recomputed'])
    print('\ninputs unchanged:', J['inputs_unchanged']['all'], J['inputs_unchanged']['changed'],
          '| guard dir files:', J['guard_dir_files_written'])
    print('\n=== N1 perfect-ranker ceiling (independent flips)')
    for k in ('v2', 'v22'):
        n1 = N['N1_flip_ceiling'][k]
        print(f'  [{NAMEK(k)}] prevalence {n1["prevalence"]:.4f}')
        for rho in ve.RHOS:
            r = n1[f'rho_{rho:g}']
            print(f'    rho {rho:<5g} analytic perfect {r["analytic"]["auc_perfect_ranker"]:.4f} k {r["analytic"]["k"]:.4f} | '
                  f'exact oracle {r["exact_oracle_mean"]:.4f} | model CV {r["model_cv_mean"]:.4f} | gap mean '
                  f'{r["oracle_minus_model_mean"]:.4f} [{r["oracle_minus_model_min"]:.4f}, {r["oracle_minus_model_max"]:.4f}] | '
                  f'predicted from clean AUC {r["predicted_from_clean_auc"]:.4f}')
        for a in n1['affine_check_rho_0.04']:
            print(f'    affine rho0.04: {a["set"][:45]:45s} rho0 {a["auc_rho0"]:.4f} observed {a["observed_rho004"]:.4f} '
                  f'predicted {a["predicted_rho004"]:.4f} diff {a["observed_minus_predicted"]:+.4f}')
    print('\n=== N2 seed 3010')
    for k in ('v2', 'v22'):
        n2 = N['N2_seed3010'][k]
        print(f'  [{NAMEK(k)}] ' + ', '.join(f'{kk}={vv:.4f}' if isinstance(vv, float) else f'{kk}={vv}'
                                            for kk, vv in n2.items() if kk != 'table'))
    print('\n=== N3 E5 per seed (vs logistic regression)')
    for k in ('v2', 'v22'):
        print(f'  [{NAMEK(k)}]')
        print('    summary', json.dumps(nat(N['N3_e5'][k]['per_seed']['_summary'])))
        for n, v in N['N3_e5'][k]['per_seed'].items():
            if n == '_summary':
                continue
            a3 = N['N3_e5'][k]['at_seed3010'][n]
            print(f'    {n:28s} 3010 auc {a3["auc"]:.4f} p {a3["delong_p_vs_lr"] if a3["delong_p_vs_lr"] is None else round(a3["delong_p_vs_lr"], 3)} '
                  f'holm {a3.get("holm_p_9_comparisons") if a3.get("holm_p_9_comparisons") is None else round(a3["holm_p_9_comparisons"], 3)} '
                  f'brier {a3["brier"]:.4f} | seeds mean {v["seed_mean"]:.4f} sd {v["seed_sd"]:.4f} | '
                  f'diff vs LR mean {v["paired_diff_vs_lr_mean"]:+.4f} sd {v["paired_diff_vs_lr_sd"]:.4f} '
                  f'[{v["paired_diff_vs_lr_min"]:+.4f},{v["paired_diff_vs_lr_max"]:+.4f}] above LR {v["n_seeds_above_lr"]}/20 '
                  f'p<.05 worse {v["n_seeds_signif_worse_than_lr"]} better {v["n_seeds_signif_better_than_lr"]} '
                  f'median p {v["median_delong_p"] if v["median_delong_p"] is None else round(v["median_delong_p"], 3)} '
                  f'paired-t p {v["paired_t_p_over_seeds"] if v["paired_t_p_over_seeds"] is None else round(v["paired_t_p_over_seeds"], 4)}')
    print('\n=== N4 noise sweep (v2.2)')
    for r in N['N4_noise']:
        if r['lam'] in (0.0, 1.0, 2.0):
            print(f'    {r["set"]:55s} lam {r["lam"]:<4g} rho {r["rho"]:<5g} {r["cv_auc_mean"]:.4f} +/- {r["cv_auc_sd"]:.4f}')
    for sec in ('N5_construction', 'N6_single_variables', 'N7_near_threshold', 'N11_dose_response'):
        print(f'\n=== {sec}')
        a, b = N[sec]['v2'], N[sec]['v22']
        for kk in b:
            print(f'    {kk:60s} v2 {fmt(a.get(kk))} | v2.2 {fmt(b[kk])}')
    print('\n=== N8 paired labels', json.dumps(nat({k: v for k, v in N['N8_paired_labels'].items() if k != 'by_class_copd'})))
    for k, v in N['N8_paired_labels']['by_class_copd'].items():
        print('   ', k, v)
    print('\n=== N9 fibrosis effect (off-sweep PaO2, mmHg)')
    for k in ('v2', 'v22'):
        for s_, v in N['N9_fibrosis_effect'][k].items():
            if s_ == 'class_by_copd_fibrosis':
                print(f'  [{NAMEK(k)}] class by COPD/fibrosis: {v}')
                continue
            print(f'  [{NAMEK(k)}] {s_:42s} n {v["n"]:5d} fib {v["n_fibrosis"]:4d} no-fib {v["n_no_fibrosis"]:4d} '
                  f'coef {v["fibrosis_coef_mmHg"]:+.3f} (SE {v["fibrosis_se"]:.3f}; 95% CI {v["fibrosis_ci95"][0]:+.3f} to '
                  f'{v["fibrosis_ci95"][1]:+.3f}) resid SD {v["resid_sd_mmHg"]:.3f} R2 {v["r2"]:.4f}')
    print('\n=== N10 pilot OLS (severities 0.15-0.35)')
    for k, v in N['N10_pilot_ols'].items():
        print(f'  {k}: n {v["n_ols"]} R2 {v["r2"]:.4f} resid SD {v["resid_sd_mmHg"]:.3f} | ' +
              ', '.join(f'{c}: {cv["beta"]:+.4f} (SE {cv["se"]:.4f})' for c, cv in v['coef'].items()))
        for sv, pv in v['per_severity'].items():
            print(f'     sev {sv}: ' + ', '.join(f'{kk} {fmt(vv)}' for kk, vv in pv.items()))
    print('\n=== N10 pilot distinct', json.dumps(nat(N['N10_pilot_distinct'])))
    print('\n=== N12 v2 PaCO2 fallers', json.dumps(nat(N['N12_v2_paco2_fallers'])))
    print('\n=== N15 pilot pairs', json.dumps(nat(N['N15_pilot_pairs']), indent=1))
    print('\n=== N13 coefficients', json.dumps(nat(N['N13_coefficients'])))
    print('\n=== v1 cohort figure values', json.dumps(nat(N['v1_cohort_figure_values'])))
    print('\n=== E6 recomputed v2.2', json.dumps(nat({k: v for k, v in J['recomputed']['v22']['e6'].items() if k != 'reliability_bins'})))
    print('=== E6 recomputed v2', json.dumps(nat({k: v for k, v in J['recomputed']['v2']['e6'].items() if k != 'reliability_bins'})))
    print('=== E8 per seed v2.2', json.dumps(nat(J['recomputed']['v22']['e8_per_seed'])))
    print('=== read-only evidence', json.dumps(nat(J['read_only_evidence'])))
    print('\n=== C1 values v2.2 (selected)')
    for kk in ('first_step.paco2.median', 'first_step.paco2.q25', 'first_step.paco2.q75', 'fs_paco2.min', 'fs_paco2.max',
               'fs_paco2.median', 'pao2_13.min', 'pao2_13.max', 'offsweep.n_distinct_4dp', 'gap120.median', 'gap120.min',
               'gap120.max', 'gap4.max_abs', 'ph_13.min', 'ph_13.max', 'rr_13.min', 'rr_13.max', 'ph_margin_above_7.25',
               'rr_margin_below_28'):
        print(f'    {kk:40s} v2 {fmt(N["N14_c1_values"]["v2"][kk])} | v2.2 {fmt(N["N14_c1_values"]["v22"][kk])}')


def fmt(v):
    if isinstance(v, float):
        return f'{v:.4f}' if abs(v) < 1000 else f'{v:.1f}'
    if isinstance(v, dict):
        return json.dumps(nat({k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()}))
    return str(v)


if __name__ == '__main__':
    main()
