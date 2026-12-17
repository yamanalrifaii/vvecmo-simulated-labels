#!/usr/bin/env python3
"""
Paper experiments re-run on the v2 dataset of record (data/vv_ecmo_pulse_v2_5000.csv).

Mirrors the analyses of the paper (originally run on v1) under the ELSO protocol:

  E1  failure budget at the observability boundary              -> e1_failure_budget.csv
  E2  where the signal lives (feature sets x reserve)           -> e2_signal_location.csv
  E3  reserve band, rho in {0..0.15} x 20 reserve seeds         -> e3_reserve_band.csv, fig_auc_vs_reserve.png
  E4  measurement-noise sweep, lambda in {0..2}                 -> e4_noise_sweep.csv, fig_auc_vs_lambda.png
  E5  model comparison: paired DeLong + 20-seed spread           -> e5_model_comparison.csv
  E6  deployed-model headline + error analysis + coefficients    -> e6_headline.json, e6_coefficients.csv,
                                                                    fig_reliability.png
  E7  demographics vs trial-response ablation, ARDS descriptor    -> e7_ablation.csv
  E8  boundary placement                                         -> e8_boundary.csv

Observability boundary (ELSO protocol, see data/DATASET_OF_RECORD.md):
  observed  = full support (bf_4_0L), FdO2 wean to 0.21 (fdo2_*), first sweep step 4->3 L/min (sg_75pct)
  predicted = sweep 2, 1, 0 L/min and the 2 h off-sweep challenge (label: ELSO step-4 criteria)
Deployed feature set = demographics (8) + PRE (fdo2_21pct, 7 vitals) + SW (sg_75pct, 7) + deltas SW-PRE (7) = 29.
PaO2 is included (v1 excluded it because v1's oxygenator produced PaO2 in the thousands; v2 does not).

Reserve rho: with probability rho a patient's label is flipped (np.random.default_rng(seed)), seeds
3000-3019; the deployed realization is seed 3010. Held-out split: train_test_split(test_size=0.2,
random_state=42, stratify=<clean labels>), as in the paper.

Measurement-noise model (E4). Zero-mean Gaussian noise added to every observed vital reading
(features only; labels untouched), SD = lambda * sigma_1, where sigma_1 is the published error size
converted to one standard deviation (RMS and SD values used as-is; allowable-error limits and
95% limits of agreement divided by 1.96):
  SpO2   A_RMS <= 4.0%                         ISO 80601-2-61 (RMS)                 sigma_1 = 4.0
  PaO2   +/-15 mmHg or +/-15%, greater         CLIA 2024 PT acceptance limit        sigma_1 = max(15, .15x)/1.96
  PaCO2  +/-5 mmHg or +/-8%, greater           CLIA PT acceptance limit             sigma_1 = max(5, .08x)/1.96
  pH     +/-0.04                               CLIA PT acceptance limit             sigma_1 = 0.04/1.96
  HR     +/-10% or +/-5 bpm, greater           AAMI EC13 heart-rate meter accuracy  sigma_1 = max(5, .10x)/1.96
  MAP    SD <= 8 mmHg                           ISO 81060-2 criterion 1 (non-invasive; conservative) sigma_1 = 8
  RR     LoA -3.88 / +2.42 bpm                 impedance pneumography vs capnography sigma_1 = 3.15/1.96
Run: python experiments/v2_experiments.py   (writes to experiments/v2/)
     python experiments/v2_experiments.py --data data/vv_ecmo_pulse_v22_5000.csv --out experiments/v22
     (v2.2 dataset of record: same analyses, same seeds and splits; outputs kept separate from v2's)
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, '..', 'data', 'vv_ecmo_pulse_v2_5000.csv')
OUT = os.path.join(HERE, 'v2')
os.makedirs(OUT, exist_ok=True)

VIT = ['spo2', 'pao2', 'paco2', 'ph', 'map', 'hr', 'rr']
ETI = {"aspiration": 0, "covid": 1, "pneumonia": 2, "sepsis": 3, "trauma": 4}
SEEDS = list(range(3000, 3020))
DEPLOYED_SEED = 3010
RHOS = [0.0, 0.02, 0.04, 0.05, 0.08, 0.10, 0.15]
LAMBDAS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]


# --------------------------------------------------------------------------- data
def load():
    d = pd.read_csv(CSV).sort_values('patient_id').reset_index(drop=True)
    X = pd.DataFrame(index=d.index)
    X['age'] = d.age.astype(float)
    X['sex'] = d.sex.astype(float)
    X['bsa'] = d.bsa.astype(float)
    X['ards_severity'] = d.ards_severity.astype(float)          # Berlin class (0/1/2)
    X['etiology'] = d.etiology.map(ETI).astype(float)
    X['has_copd'] = d.has_copd.astype(float)
    X['has_pulmonary_fibrosis'] = d.has_pulmonary_fibrosis.astype(float)
    X['days_on_ecmo'] = d.days_on_ecmo.astype(float)
    for v in VIT:
        X[f'fs_{v}'] = d[f'bf_4_0L_{v}'].astype(float)          # full support
        X[f'pre_{v}'] = d[f'fdo2_21pct_{v}'].astype(float)      # FdO2 weaned, full sweep
        X[f'sw_{v}'] = d[f'sg_75pct_{v}'].astype(float)         # first sweep step
        X[f'd_{v}'] = X[f'sw_{v}'] - X[f'pre_{v}']
        X[f'df_{v}'] = X[f'pre_{v}'] - X[f'fs_{v}']             # FdO2-wean response
    y = d.weaning_success.astype(int).values
    assert not X.isna().any().any(), "missing values in features"
    return d, X, y


DEMO = ['age', 'sex', 'bsa', 'ards_severity', 'etiology', 'has_copd', 'has_pulmonary_fibrosis', 'days_on_ecmo']
DEMO_NO_ARDS = [c for c in DEMO if c != 'ards_severity']
FS = [f'fs_{v}' for v in VIT]
PRE = [f'pre_{v}' for v in VIT]
SW = [f'sw_{v}' for v in VIT]
DL = [f'd_{v}' for v in VIT]
DF = [f'df_{v}' for v in VIT]
DEPLOYED = DEMO + PRE + SW + DL


def perturb(y, rho, seed):
    if rho == 0:
        return y.copy(), np.zeros(len(y), bool)
    f = np.random.default_rng(seed).random(len(y)) < rho
    yp = y.copy()
    yp[f] = 1 - yp[f]
    return yp, f


def lr():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))


def cv_auc(X, y, cols, seed=42):
    p = cross_val_predict(lr(), X[cols], y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                          method='predict_proba')[:, 1]
    return roc_auc_score(y, p)


# --------------------------------------------------------------------------- noise
def sigma1(col_vital, x):
    v = col_vital
    if v == 'spo2':
        return np.full_like(x, 4.0)
    if v == 'pao2':
        return np.maximum(15.0, 0.15 * np.abs(x)) / 1.96
    if v == 'paco2':
        return np.maximum(5.0, 0.08 * np.abs(x)) / 1.96
    if v == 'ph':
        return np.full_like(x, 0.04 / 1.96)
    if v == 'hr':
        return np.maximum(5.0, 0.10 * np.abs(x)) / 1.96
    if v == 'map':
        return np.full_like(x, 8.0)
    if v == 'rr':
        return np.full_like(x, (3.88 + 2.42) / 2 / 1.96)
    raise KeyError(v)


def add_noise(X, lam, seed):
    """Noise each observed reading (fs/pre/sw) independently; recompute deltas from noisy readings."""
    if lam == 0:
        return X
    rng = np.random.default_rng(seed)
    Z = X.copy()
    for stage in ('fs', 'pre', 'sw'):
        for v in VIT:
            c = f'{stage}_{v}'
            Z[c] = X[c] + rng.normal(0, 1, len(X)) * lam * sigma1(v, X[c].values)
    for v in VIT:
        Z[f'd_{v}'] = Z[f'sw_{v}'] - Z[f'pre_{v}']
        Z[f'df_{v}'] = Z[f'pre_{v}'] - Z[f'fs_{v}']
    return Z


# --------------------------------------------------------------------------- DeLong (fast, Sun & Xu 2014)
def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1)
        i = j
    T2 = np.empty(N)
    T2[J] = T + 1
    return T2


def delong_p(pa, pb, y):
    order = np.argsort(-y)
    y = y[order]
    P = np.vstack([pa, pb])[:, order]
    m = int(y.sum())
    n = len(y) - m
    tx = np.array([_midrank(P[r, :m]) for r in range(2)])
    ty = np.array([_midrank(P[r, m:]) for r in range(2)])
    tz = np.array([_midrank(P[r]) for r in range(2)])
    aucs = (tz[:, :m].sum(1) - m * (m + 1) / 2) / (m * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var <= 0:
        return aucs[0], aucs[1], 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return aucs[0], aucs[1], float(2 * stats.norm.sf(abs(z)))


def split(y):
    idx = np.arange(len(y))
    return train_test_split(idx, test_size=0.2, random_state=42, stratify=y)


# =========================================================================== experiments
def e1(d):
    ph = d.protocol_phase_reached
    rows = [
        ('Not ready (ELSO Table 5)', int((ph == 'not_ready').sum()), 'observed'),
        ('Decompensates during FdO2 wean', int((ph == 'fdo2').sum()), 'observed'),
        ('Decompensates at first sweep step (4->3 L/min)',
         int(((ph == 'sweep_gas') & d.sg_50pct_paco2.isna()).sum()), 'observed'),
        ('Fails later in the sweep wean', int(((ph == 'sweep_gas') & d.sg_50pct_paco2.notna()).sum()), 'predicted'),
        ('Fails the off-sweep challenge (ELSO step 4)', int(((ph == 'completed') & (d.weaning_success == 0)).sum()), 'predicted'),
        ('Weans', int((d.weaning_success == 1).sum()), 'predicted'),
    ]
    t = pd.DataFrame(rows, columns=['outcome', 'n', 'served_as'])
    t.to_csv(os.path.join(OUT, 'e1_failure_budget.csv'), index=False)
    return t


def e2(X, y):
    sets = [
        ('Demographics only', DEMO),
        ('Full-support vitals (flow 4.0, sweep 4 L/min, FdO2 1.0)', FS),
        ('After FdO2 wean to 0.21 (full sweep)', PRE),
        ('Values at first sweep step (3 L/min)', SW),
        ('Sweep-step response deltas only', DL),
        ('Deployed set (29)', DEPLOYED),
    ]
    rows = []
    for name, cols in sets:
        r0 = cv_auc(X, y, cols)
        r4 = [cv_auc(X, perturb(y, 0.04, s)[0], cols) for s in SEEDS]
        rows.append(dict(feature_set=name, n_features=len(cols), auc_rho0=round(r0, 3),
                         auc_rho004_mean=round(np.mean(r4), 3), auc_rho004_sd=round(np.std(r4, ddof=1), 3)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, 'e2_signal_location.csv'), index=False)
    return t


def e3(X, y):
    rows = []
    for rho in RHOS:
        cv, induced = [], []
        for s in (SEEDS if rho > 0 else [SEEDS[0]]):
            yp, f = perturb(y, rho, s)
            cv.append(cv_auc(X, yp, DEPLOYED))
            induced.append(f.mean())
        yp, _ = perturb(y, rho, DEPLOYED_SEED)
        p = cross_val_predict(lr(), X[DEPLOYED], yp, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                              method='predict_proba')[:, 1]
        rows.append(dict(rho=rho, induced_rate=round(np.mean(induced), 4), cv_auc_mean=round(np.mean(cv), 3),
                         cv_auc_sd=round(np.std(cv, ddof=1), 3) if len(cv) > 1 else 0.0,
                         auc_vs_clean_labels=round(roc_auc_score(y, p), 3)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, 'e3_reserve_band.csv'), index=False)
    return t


def e4(X, y):
    rows = []
    for lam in LAMBDAS:
        for rho in (0.0, 0.04):
            vals = []
            for rep in range(5):
                Z = add_noise(X, lam, seed=100 + rep)
                yp = perturb(y, rho, SEEDS[rep])[0]
                vals.append(cv_auc(Z, yp, DEPLOYED))
            rows.append(dict(lam=lam, rho=rho, cv_auc_mean=round(np.mean(vals), 4), cv_auc_sd=round(np.std(vals, ddof=1), 4)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, 'e4_noise_sweep.csv'), index=False)
    return t


def models():
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier
    return {
        'Logistic reg. (deployed)': lr(),
        'Gradient boosting': GradientBoostingClassifier(random_state=0),
        'k-NN (k=25)': make_pipeline(StandardScaler(), KNeighborsClassifier(25)),
        'Gaussian naive Bayes': GaussianNB(),
        'LightGBM': LGBMClassifier(random_state=0, verbose=-1),
        'SVM (RBF)': make_pipeline(StandardScaler(), SVC(probability=True, random_state=0)),
        'Extremely randomized trees': ExtraTreesClassifier(random_state=0),
        'MLP (64-32-16)': make_pipeline(StandardScaler(), MLPClassifier((64, 32, 16), max_iter=2000, random_state=0)),
        'XGBoost': XGBClassifier(random_state=0, eval_metric='logloss'),
        'Random forest': RandomForestClassifier(random_state=0),
    }


def e5(X, y):
    tr, te = split(y)
    Xv = X[DEPLOYED]
    yp, _ = perturb(y, 0.04, DEPLOYED_SEED)
    preds = {}
    for n, m in models().items():
        m.fit(Xv.iloc[tr], yp[tr])
        preds[n] = m.predict_proba(Xv.iloc[te])[:, 1]
    spread = {n: [] for n in preds}
    for s in SEEDS:
        ys, _ = perturb(y, 0.04, s)
        for n, m in models().items():
            m.fit(Xv.iloc[tr], ys[tr])
            spread[n].append(roc_auc_score(ys[te], m.predict_proba(Xv.iloc[te])[:, 1]))
    base = 'Logistic reg. (deployed)'
    rows = []
    for n, p in preds.items():
        pv = '' if n == base else round(delong_p(preds[base], p, yp[te])[2], 3)
        v = np.array(spread[n])
        rows.append(dict(model=n, auc=round(roc_auc_score(yp[te], p), 3), delong_p_vs_lr=pv,
                         brier=round(brier_score_loss(yp[te], p), 3), acc=round(((p >= .5) == yp[te]).mean(), 3),
                         seed_mean=round(v.mean(), 3), seed_sd=round(v.std(ddof=1), 3)))
    maj = np.full(len(te), yp[tr].mean())
    rows.append(dict(model='Majority baseline', auc=0.5, delong_p_vs_lr='', brier=round(brier_score_loss(yp[te], maj), 3),
                     acc=round(max(yp[te].mean(), 1 - yp[te].mean()), 3), seed_mean='', seed_sd=''))
    t = pd.DataFrame(rows).sort_values('auc', ascending=False, key=lambda s: pd.to_numeric(s, errors='coerce'))
    t.to_csv(os.path.join(OUT, 'e5_model_comparison.csv'), index=False)
    return t


def e6(X, y, d):
    tr, te = split(y)
    yp, flip = perturb(y, 0.04, DEPLOYED_SEED)
    m = lr().fit(X[DEPLOYED].iloc[tr], yp[tr])
    p = m.predict_proba(X[DEPLOYED].iloc[te])[:, 1]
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
    h = dict(rho=0.04, reserve_seed=DEPLOYED_SEED, n_train=len(tr), n_test=len(te),
             test_positive_rate=round(float(yt.mean()), 4), cohort_positive_rate=round(float(y.mean()), 4),
             auc=round(roc_auc_score(yt, p), 3), auc_ci95=[round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)],
             brier=round(brier_score_loss(yt, p), 3), acc_at_0_5=round(float((pred == yt).mean()), 3),
             youden_threshold=round(youden, 3), recall_wean=round(tp / (tp + fn), 3), recall_fail=round(tn / (tn + fp), 3),
             TP=int(tp), TN=int(tn), FP=int(fp), FN=int(fn),
             false_go_share_of_true_failures=round(fp / (fp + tn), 3),
             n_perturbed_in_test=int(fl.sum()), share_of_errors_from_perturbed=round(float((err & fl).sum() / max(err.sum(), 1)), 3),
             error_rate_perturbed=round(float(err[fl].mean()), 3) if fl.any() else None,
             error_rate_clean=round(float(err[~fl].mean()), 3),
             false_go_from_perturbed=int(((pred == 1) & (yt == 0) & fl).sum()),
             acc_vs_clean_labels=round(float((pred == y[te]).mean()), 3))
    json.dump(h, open(os.path.join(OUT, 'e6_headline.json'), 'w'), indent=1)
    coef = pd.Series(m[-1].coef_[0], index=DEPLOYED).sort_values(key=np.abs, ascending=False)
    coef.rename('std_coef').round(4).to_csv(os.path.join(OUT, 'e6_coefficients.csv'))
    return h, coef, p, yt


def e7(X, y):
    rows = []
    for ards, demo in (('included', DEMO), ('excluded', DEMO_NO_ARDS)):
        for rho in (0.0, 0.04):
            seeds = SEEDS if rho > 0 else [None]
            a, b = [], []
            for s in seeds:
                yy = y if s is None else perturb(y, rho, s)[0]
                a.append(cv_auc(X, yy, demo))
                b.append(cv_auc(X, yy, demo + PRE + SW + DL))
            rows.append(dict(ards_descriptor=ards, rho=rho, demographics_only=round(np.mean(a), 3),
                             plus_trial_response=round(np.mean(b), 3), delta=round(np.mean(b) - np.mean(a), 3)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, 'e7_ablation.csv'), index=False)
    return t


def e8(X, y):
    tr, te = split(y)
    variants = {
        'full support only': DEMO + FS,
        'FdO2 wean (no sweep information)': DEMO + FS + PRE + DF,
        'first sweep step (deployed boundary)': DEPLOYED,
    }
    rows = []
    for rho in (0.0, 0.04, 0.10):
        yp, _ = perturb(y, rho, DEPLOYED_SEED)
        P = {}
        for n, cols in variants.items():
            P[n] = lr().fit(X[cols].iloc[tr], yp[tr]).predict_proba(X[cols].iloc[te])[:, 1]
        seedm = {n: [] for n in variants}
        for s in (SEEDS if rho > 0 else [None]):
            ys = y if s is None else perturb(y, rho, s)[0]
            for n, cols in variants.items():
                seedm[n].append(roc_auc_score(ys[te], lr().fit(X[cols].iloc[tr], ys[tr]).predict_proba(X[cols].iloc[te])[:, 1]))
        ref = 'first sweep step (deployed boundary)'
        for n in variants:
            pv = '' if n == ref else round(delong_p(P[n], P[ref], yp[te])[2], 3)
            rows.append(dict(rho=rho, boundary=n, held_out_auc=round(roc_auc_score(yp[te], P[n]), 3), delong_p_vs_deployed=pv,
                             seed_mean=round(np.mean(seedm[n]), 3), seed_sd=round(np.std(seedm[n], ddof=1), 3) if len(seedm[n]) > 1 else 0.0))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(OUT, 'e8_boundary.csv'), index=False)
    return t


def figures(t3, t4, p, yt):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 3.2))
    ax.errorbar(t3.rho, t3.cv_auc_mean, yerr=t3.cv_auc_sd, marker='o', capsize=3, label='vs perturbed labels')
    ax.plot(t3.rho, t3.auc_vs_clean_labels, 's--', label='vs unperturbed labels (seed 3010)')
    ax.axvline(0.04, color='grey', lw=0.8, ls=':')
    ax.set_xlabel('Unobserved-reserve fraction ρ')
    ax.set_ylabel('5-fold CV AUC')
    ax.set_ylim(0.5, 1.01)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_auc_vs_reserve.png'), dpi=200)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for rho, g in t4.groupby('rho'):
        ax.errorbar(g.lam, g.cv_auc_mean, yerr=g.cv_auc_sd, marker='o', capsize=3, label=f'ρ = {rho:g}')
    ax.set_xlabel('Measurement-noise severity λ (multiples of published 1σ error)')
    ax.set_ylabel('5-fold CV AUC')
    ax.set_ylim(0.5, 1.01)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_auc_vs_lambda.png'), dpi=200)
    plt.close(fig)
    q = pd.qcut(p, 10, duplicates='drop')
    cal = pd.DataFrame({'p': p, 'y': yt}).groupby(q).mean()
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.plot([0, 1], [0, 1], ':', color='grey')
    ax.plot(cal.p, cal.y, 'o-')
    ax.set_xlabel('Predicted P(wean)')
    ax.set_ylabel('Observed frequency')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'fig_reliability.png'), dpi=200)
    plt.close(fig)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=CSV, help='dataset CSV (default: the v2 dataset)')
    ap.add_argument('--out', default=OUT, help='output directory (default: experiments/v2)')
    a = ap.parse_args()
    CSV, OUT = os.path.abspath(a.data), os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    print(f'data {CSV}\nout  {OUT}')
    d, X, y = load()
    print(f'cohort n={len(y)}  success rate {y.mean():.3f}  features (deployed) {len(DEPLOYED)}')
    print('\nE1 failure budget\n', e1(d).to_string(index=False))
    print('\nE2 where the signal lives\n', e2(X, y).to_string(index=False))
    t3 = e3(X, y)
    print('\nE3 reserve band\n', t3.to_string(index=False))
    t4 = e4(X, y)
    print('\nE4 noise sweep\n', t4.to_string(index=False))
    print('\nE7 ablation\n', e7(X, y).to_string(index=False))
    print('\nE8 boundary placement\n', e8(X, y).to_string(index=False))
    h, coef, p, yt = e6(X, y, d)
    print('\nE6 headline\n', json.dumps(h, indent=1))
    print('\nE6 top-10 standardized coefficients\n', coef.head(10).round(3).to_string())
    print('\nE5 model comparison\n', e5(X, y).to_string(index=False))
    figures(t3, t4, p, yt)
    print(f'\nwritten to {OUT}')
