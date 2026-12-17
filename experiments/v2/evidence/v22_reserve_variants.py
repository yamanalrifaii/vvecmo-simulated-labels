#!/usr/bin/env python3
"""
v2.2 reserve beyond independent flips: class-dependent (NAR) and boundary-dependent (NNAR) label flips.
Stored data only, no simulation.

The paper's reserve rho flips every label independently with one probability (noise completely at random, NCAR, in
the taxonomy of frenay2014). Under feature-independent noise a perfect ranker of the clean labels scores (a + b)/2 on
the flipped labels, where a and b are the shares of flipped-label positives and negatives whose labels are unflipped,
and any score with clean-label AUC A scores 0.5 + (a + b - 1)(A - 0.5) (menon2015corrupted, Corollary 3; FACTS section
7). This holds for NCAR and for class-dependent noise (NAR). It need not hold when flips depend on the features (NNAR),
for example when they concentrate near the 70 mmHg threshold. This script measures all three at matched expected
numbers of flipped labels.

Mechanisms (each at rho_eq in {0.04, 0.10}: expected flipped labels = rho_eq x 5,000, matching E3's NCAR rho):
  NCAR              p_i = rho_eq                                          (= E3; checked against e3_reserve_band.csv)
  NAR wean->fail    p_i = rho_eq N / n_wean for clean weans, 0 for clean failures
  NAR fail->wean    p_i = rho_eq N / n_fail for clean failures, 0 for clean weans
  NNAR boundary(s)  p_i = min(1, A exp(-|PaO2_i - 70| / s)), PaO2_i = the label reading (125 min after sweep-off),
                    s in {1, 2, 5, 10} mmHg, A solved so that sum p_i = rho_eq N
Flips: default_rng(seed).random(N) < p_i, seeds 3000-3019 (the E3 reserve seeds; common random numbers across
mechanisms). Model: the deployed 29-feature logistic regression, 5-fold stratified CV (random_state 42), pooled
out-of-fold predictions, exactly as E3 (v2_experiments.cv_auc).

Per mechanism, rho_eq and seed:
  n_flips (wean->fail, fail->wean); a, b; feature-blind perfect ranker (a + b)/2
  label-reading oracle: AUC of the label-defining PaO2 against the flipped labels (its clean-label AUC is 1)
  model CV AUC against flipped labels and against clean labels (same out-of-fold predictions)
  affine prediction 0.5 + (a + b - 1)(model clean AUC - 0.5) and the residual (measured - predicted)

Output: experiments/v2/evidence/v22_reserve_variants.json (stdout saved as v22_reserve_variants.stdout).
Run:    backend/.venv/bin/python -B experiments/v2/evidence/v22_reserve_variants.py | tee experiments/v2/evidence/v22_reserve_variants.stdout
Read-only with respect to the project except for the JSON it writes (v2_experiments' OUT is pointed at a temporary
directory; its e1..e8 are never called).
"""
import hashlib
import json
import os
import sys
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
import v2_experiments as ve  # noqa: E402  shared definitions only

ve.OUT = tempfile.mkdtemp(prefix='v22_reserve_variants_guard_')
SCRIPT = 'experiments/v2/evidence/v22_reserve_variants.py'
OUT_JSON = 'experiments/v2/evidence/v22_reserve_variants.json'
CSV = 'data/vv_ecmo_pulse_v22_5000.csv'
MANIFEST = 'data/vv_ecmo_pulse_v22_5000.manifest.json'
E3_FILE = 'experiments/v22/e3_reserve_band.csv'
RHO_EQ = [0.04, 0.10]
SCALES = [1.0, 2.0, 5.0, 10.0]
LABEL_READING = 'trial_120min_pao2'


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
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    return o


def boundary_probs(x, s, target):
    """p_i = min(1, A exp(-|x_i - 70| / s)) with sum p_i = target (bisection on log A)."""
    k = np.exp(-np.abs(x - 70.0) / s)
    lo, hi = -20.0, 40.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if np.minimum(1.0, np.exp(mid) * k).sum() < target:
            lo = mid
        else:
            hi = mid
    A = np.exp((lo + hi) / 2)
    p = np.minimum(1.0, A * k)
    return p, float(A)


def mechanisms(y, x):
    N, nw, nf = len(y), int(y.sum()), int((1 - y).sum())
    out = {}
    for r in RHO_EQ:
        t = r * N
        out[('NCAR', r)] = (np.full(N, r), dict())
        out[('NAR wean->fail', r)] = (np.where(y == 1, t / nw, 0.0), dict(rate_in_class=t / nw))
        out[('NAR fail->wean', r)] = (np.where(y == 0, t / nf, 0.0), dict(rate_in_class=t / nf))
        for s in SCALES:
            p, A = boundary_probs(x, s, t)
            out[(f'NNAR boundary s={s:g} mmHg', r)] = (p, dict(A=A, share_p_eq_1=float((p >= 1 - 1e-12).mean()),
                                                               n_p_eq_1=int((p >= 1 - 1e-12).sum()),
                                                               expected_flips=float(p.sum()),
                                                               share_expected_flips_within_2mmHg=float(
                                                                   p[np.abs(x - 70) <= 2].sum() / p.sum())))
    return out


def one(X, y, x, p, seed):
    f = np.random.default_rng(seed).random(len(y)) < p
    yn = y.copy()
    yn[f] = 1 - yn[f]
    pos, neg = yn == 1, yn == 0
    a = float((y[pos] == 1).mean())
    b = float((y[neg] == 0).mean())
    oof = cross_val_predict(ve.lr(), X[ve.DEPLOYED], yn, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                            method='predict_proba')[:, 1]
    auc_n = roc_auc_score(yn, oof)
    auc_c = roc_auc_score(y, oof)
    pred = 0.5 + (a + b - 1) * (auc_c - 0.5)
    return dict(seed=seed, n_flips=int(f.sum()), wean_to_fail=int((f & (y == 1)).sum()),
                fail_to_wean=int((f & (y == 0)).sum()), a=a, b=b, perfect_ranker_blind=(a + b) / 2,
                oracle_label_reading_auc=float(roc_auc_score(yn, x)), model_cv_auc_flipped=float(auc_n),
                model_cv_auc_clean=float(auc_c), affine_prediction=float(pred), affine_residual=float(auc_n - pred),
                model_minus_blind=float(auc_n - (a + b) / 2),
                model_minus_oracle=float(auc_n - roc_auc_score(yn, x)),
                flips_within_2mmHg=int((f & (np.abs(x - 70) <= 2)).sum()))


def summarise(rows):
    df = pd.DataFrame(rows)
    out = {}
    for c in df.columns:
        if c == 'seed':
            continue
        v = df[c].astype(float)
        out[c] = dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), min=float(v.min()), max=float(v.max()))
    return out


def main():
    t0 = time.time()
    man = json.load(open(P(MANIFEST)))
    assert sha(CSV) == man['output_sha256']
    ve.CSV = P(CSV)
    d, X, y = ve.load()
    x = d[LABEL_READING].values.astype(float)
    assert ((x >= 70).astype(int) == y).all(), 'label != PaO2 >= 70 at the label reading'
    assert roc_auc_score(y, x) == 1.0

    J = dict(script=SCRIPT, dataset=CSV, dataset_sha256=man['output_sha256'], rho_eq=RHO_EQ, scales_mmHg=SCALES,
             seeds=ve.SEEDS, n=len(y), n_wean=int(y.sum()), n_fail=int((1 - y).sum()),
             near_threshold=dict(within_1=int((np.abs(x - 70) <= 1).sum()), within_2=int((np.abs(x - 70) <= 2).sum()),
                                 within_5=int((np.abs(x - 70) <= 5).sum()), within_10=int((np.abs(x - 70) <= 10).sum())))
    res = {}
    for (name, r), (p, info) in mechanisms(y, x).items():
        rows = [one(X, y, x, p, s) for s in ve.SEEDS]
        res[f'{name} | rho_eq {r:g}'] = dict(mechanism=name, rho_eq=r, info=info, summary=summarise(rows), per_seed=rows)
        sm = res[f'{name} | rho_eq {r:g}']['summary']
        print(f"{name:26s} rho_eq {r:4.2f}  flips {sm['n_flips']['mean']:6.1f} (w->f {sm['wean_to_fail']['mean']:6.1f},"
              f" f->w {sm['fail_to_wean']['mean']:6.1f}; within 2 mmHg {sm['flips_within_2mmHg']['mean']:6.1f})"
              f" | model {sm['model_cv_auc_flipped']['mean']:.4f} +/- {sm['model_cv_auc_flipped']['sd']:.4f}"
              f" | (a+b)/2 {sm['perfect_ranker_blind']['mean']:.4f} | oracle {sm['oracle_label_reading_auc']['mean']:.4f}"
              f" | model-(a+b)/2 {sm['model_minus_blind']['mean']:+.4f} [{sm['model_minus_blind']['min']:+.4f},{sm['model_minus_blind']['max']:+.4f}]"
              f" | model-oracle {sm['model_minus_oracle']['mean']:+.4f}"
              f" | clean {sm['model_cv_auc_clean']['mean']:.4f} | affine resid {sm['affine_residual']['mean']:+.4f}"
              f" [{sm['affine_residual']['min']:+.4f},{sm['affine_residual']['max']:+.4f}]", flush=True)
    J['results'] = res

    # consistency with E3 (NCAR is E3's reserve model; same seeds, same CV)
    e3 = pd.read_csv(P(E3_FILE)).set_index('rho')
    chk = {}
    for r in RHO_EQ:
        m = res[f'NCAR | rho_eq {r:g}']['summary']['model_cv_auc_flipped']
        chk[str(r)] = dict(this_mean=m['mean'], this_sd=m['sd'], e3_mean=float(e3.loc[r, 'cv_auc_mean']),
                           e3_sd=float(e3.loc[r, 'cv_auc_sd']),
                           match_3dp=round(m['mean'], 3) == round(float(e3.loc[r, 'cv_auc_mean']), 3))
    J['e3_consistency'] = chk
    J['runtime_s'] = time.time() - t0
    with open(P(OUT_JSON), 'w') as f:
        json.dump(nat(J), f, indent=1)
    print('\nE3 consistency:', json.dumps(nat(chk)))
    print('near threshold:', json.dumps(J['near_threshold']))
    for k, v in res.items():
        if v['info']:
            print(f"  {k}: {json.dumps(nat(v['info']))}")
    print(f'\nwrote {OUT_JSON} ({J["runtime_s"]:.0f} s)')


if __name__ == '__main__':
    main()
