#!/usr/bin/env python3
"""
Training across simulator configurations (PHASE0_REPORT.md, "Training across simulator configurations (domain
randomization)"; rules written before any fit). Five configurations of the same patients, Section VI features
(--reading med; v2.2 single readings), Paper 1's reference model, the Section VI transport split restricted to the
patients present in all five.
  single source  train on one configuration, test on another
  LOCO pooled    train on the four other configurations stacked, test on the held-out one
  family-out     train on one failure-type family stacked, test on each configuration of the other family
Reading: L1 pooled >= mean single + 0.05 in >= 4 of 5 targets and never below the worst single source; L2 pooled <
mean single + 0.05 in >= 4 of 5; L3 otherwise. F1 family-out <= 0.65 in every cross-family target; F2 >= 0.75 in any;
F3 otherwise.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/loco_pooling.py
Output: experiments/v3/eval/loco_pooling/{loco_pooling.json, single_source.csv, pooled.csv} (+ .stdout via tee)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import v3_experiments as V  # noqa: E402  (also imports Paper 1's v2_experiments as V.ve)

ve = V.ve
OUT = os.path.join(HERE, 'loco_pooling')
ARMS = [('spontaneous', 'v3 spontaneous'), ('ventilated', 'v3 ventilated'),
        ('ventilated_pct', 'v3 ventilated, per-patient pressure'),
        ('ventilated_pctbmr', 'v3 ventilated, metabolic rate from PBW')]
FAMILY = {'v2.2': 'spontaneous', 'v3 spontaneous': 'spontaneous', 'v3 ventilated': 'ventilated',
          'v3 ventilated, per-patient pressure': 'ventilated', 'v3 ventilated, metabolic rate from PBW': 'ventilated'}


def scores(model, X, y):
    p = model.predict_proba(X[ve.DEPLOYED])[:, 1]
    pred = (p >= 0.5).astype(int)
    return p, dict(auc=float(roc_auc_score(y, p)), acc_at_0_5=float((pred == y).mean()),
                   brier=float(brier_score_loss(y, p)), mean_predicted=float(p.mean()), observed_success=float(y.mean()))


def main():
    os.makedirs(OUT, exist_ok=True)
    sets = {}
    d22, X22, y22 = V.load_v22()
    sets['v2.2'] = (X22.set_index(d22.patient_id), pd.Series(y22, index=d22.patient_id))
    for arm, nm in ARMS:
        d, X, y, _ = V.load(arm, 'med')
        sets[nm] = (X.set_index(d.patient_id), pd.Series(y, index=d.patient_id))
    names = list(sets)
    # the Section VI split: computed on the four earlier datasets, stratified on the first three labels
    ids4 = sorted(set.intersection(*(set(sets[n][1].index) for n in names[:4])))
    strat = sum((2 ** k) * sets[n][1].loc[ids4].values for k, n in enumerate(names[:3]))
    tr4, te4 = train_test_split(np.array(ids4), test_size=0.2, random_state=42, stratify=strat)
    ids5 = set.intersection(*(set(sets[n][1].index) for n in names))
    tr, te = [i for i in tr4 if i in ids5], [i for i in te4 if i in ids5]

    def fit(srcs):
        X = pd.concat([sets[s][0].loc[tr, ve.DEPLOYED] for s in srcs])
        y = pd.concat([sets[s][1].loc[tr] for s in srcs])
        return ve.lr().fit(X, y)

    single, preds = [], {}
    for s in names:
        m = fit([s])
        for t in names:
            p, r = scores(m, sets[t][0].loc[te], sets[t][1].loc[te].values)
            preds[(s, t)] = p
            single.append(dict(train=s, test=t, **r))
    single = pd.DataFrame(single)

    pooled, readings = [], {}
    for t in names:
        y = sets[t][1].loc[te].values
        others = [s for s in names if s != t]
        loco_p, loco = scores(fit(others), sets[t][0].loc[te], y)
        cross = [s for s in names if FAMILY[s] != FAMILY[t]]
        fam_p, fam = scores(fit(cross), sets[t][0].loc[te], y)
        ss = single[(single.test == t) & (single.train != t)]
        best = ss.loc[ss.auc.idxmax(), 'train']
        _, _, p_best = ve.delong_p(loco_p, preds[(best, t)], y)
        pooled.append(dict(target=t, family=FAMILY[t], n_test=len(y), in_domain_auc=float(single[(single.train == t) & (single.test == t)].auc.iloc[0]),
                           single_mean_auc=float(ss.auc.mean()), single_min_auc=float(ss.auc.min()),
                           single_best_auc=float(ss.auc.max()), single_best_source=best,
                           loco_sources=others, loco=loco, loco_minus_mean=loco['auc'] - float(ss.auc.mean()),
                           loco_vs_best_delong_p=float(p_best), family_out_sources=cross, family_out=fam))
    pt = pd.DataFrame([dict(target=r['target'], in_domain=r['in_domain_auc'], single_mean=r['single_mean_auc'],
                            single_min=r['single_min_auc'], single_best=r['single_best_auc'], loco=r['loco']['auc'],
                            loco_minus_mean=r['loco_minus_mean'], loco_vs_best_p=r['loco_vs_best_delong_p'],
                            family_out=r['family_out']['auc'], loco_mean_pred=r['loco']['mean_predicted'],
                            observed=r['loco']['observed_success']) for r in pooled])
    up = sum(r['loco_minus_mean'] >= 0.05 for r in pooled)
    not_below_worst = all(r['loco']['auc'] >= r['single_min_auc'] for r in pooled)
    if up >= 4 and not_below_worst:
        readings['loco'] = f'L1: pooled >= mean single + 0.05 in {up} of 5 targets, never below the worst source: pooling helps'
    elif len(pooled) - up >= 4:
        readings['loco'] = f'L2: pooled < mean single + 0.05 in {len(pooled) - up} of 5 targets: pooling does not help'
    else:
        readings['loco'] = f'L3: mixed ({up} of 5 targets >= mean single + 0.05)'
    fam_aucs = [r['family_out']['auc'] for r in pooled]
    if all(a <= 0.65 for a in fam_aucs):
        readings['family_out'] = f'F1: family-out pooled AUC <= 0.65 in every target (max {max(fam_aucs):.3f}): pooling supplies no missing mechanism'
    elif any(a >= 0.75 for a in fam_aucs):
        readings['family_out'] = f'F2: family-out pooled AUC >= 0.75 in a target (max {max(fam_aucs):.3f}): the claim is weakened'
    else:
        readings['family_out'] = f'F3: mixed (family-out AUC {min(fam_aucs):.3f}-{max(fam_aucs):.3f})'
    out = dict(patients_all_five=len(ids5), n_train=len(tr), n_test=len(te), readings=readings, pooled=pooled,
               single=single.to_dict(orient='records'))
    single.to_csv(os.path.join(OUT, 'single_source.csv'), index=False)
    pt.to_csv(os.path.join(OUT, 'pooled.csv'), index=False)
    json.dump(V.nat(out), open(os.path.join(OUT, 'loco_pooling.json'), 'w'), indent=1)
    print(f'patients in all five {len(ids5)}, train {len(tr)}, test {len(te)}')
    print(single.pivot(index='train', columns='test', values='auc').round(3).to_string())
    print(pt.round(3).to_string(index=False))
    print(json.dumps(readings, indent=1))


if __name__ == '__main__':
    main()
