#!/usr/bin/env python3
"""
POST HOC (2026-11-30, merged-paper revision): do Pulse 4.3.2 and Pulse 4.4.0 rank the same patients alike?

Run B (Pulse 4.3.2, v3 protocol and sustained label rule) against v3 spontaneous (Pulse 4.4.0 with its membrane
device, same protocol and rule): the only difference is the engine plus its oxygenator. For the patients present in
both (and in v2.2), on the final off-sweep PaO2 (125 min after switch-off, median of the last 5 samples):
  * Spearman correlation between the engines (all patients, and within entry-severity bins of 0.05)
  * overlap of the bottom q of patients: share of the k lowest on one engine that are also among the k lowest on the
    other, for q = run B's failure share and q = 20.8% (v2.2's failure share); chance = q, perfect = 1
  * paired label agreement at matched success rate: v3 relabelled with the cut-off on its final PaO2 that gives run B's
    success rate (moving the cut-off away from 70 mmHg changes the label definition: a rank test, not a label claim)
Reference pairs: v2.2 vs run B (protocol and rule change only) and v2.2 vs v3.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/rank_agreement.py
Output: experiments/v3/eval/rank_agreement.json (+ .stdout via tee)
"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
P = lambda *a: os.path.join(ROOT, *a)

b = pd.read_csv(P('data', 'v3', 'vv_ecmo_v22e_5000.csv'), low_memory=False).set_index('patient_id')
c = pd.read_csv(P('data', 'v3', 'vv_ecmo_v3_spont_5000.csv'), low_memory=False).set_index('patient_id')
a = pd.read_csv(P('data', 'vv_ecmo_pulse_v22_5000.csv'), low_memory=False).set_index('patient_id')
ids = b.index.intersection(c.index).intersection(a.index)
b, c, a = b.loc[ids], c.loc[ids], a.loc[ids]
n = len(ids)
x = {'run B (4.3.2)': b['off_125min_pao2_med'].astype(float),
     'v3 spontaneous (4.4.0)': c['off_125min_pao2_med'].astype(float),
     'v2.2': a['trial_120min_pao2'].astype(float)}
lab = {'run B (4.3.2)': b['label_elso_sustained'].astype(int), 'v3 spontaneous (4.4.0)': c['label_elso_sustained'].astype(int),
       'v2.2': a['weaning_success'].astype(int)}
sev = c['entry_severity'].astype(float)
out = {'n_patients': int(n), 'measure': 'final off-sweep PaO2 (125 min after switch-off; v2.2: its final reading)',
       'success': {k: round(float(v.mean()), 4) for k, v in lab.items()}, 'pairs': {}}
print(f'n = {n}; success rates: {out["success"]}')


def bottom_overlap(u, v, q):
    k = int(round(q * len(u)))
    lu, lv = set(u.nsmallest(k).index), set(v.nsmallest(k).index)
    return k, len(lu & lv) / k


def pair(name1, name2):
    u, v = x[name1], x[name2]
    rho = stats.spearmanr(u, v).correlation
    bins = np.floor(sev / 0.05) * 0.05
    within = {}
    for lo, idx in u.groupby(bins).groups.items():
        if len(idx) >= 50:
            within[f'{lo:.2f}-{lo + 0.05:.2f}'] = {'n': int(len(idx)),
                                                  'spearman': round(float(stats.spearmanr(u.loc[idx], v.loc[idx]).correlation), 3)}
    q_fail = 1 - lab[name1].mean()
    res = {'spearman_all': round(float(rho), 4), 'spearman_within_severity_bins': within,
           'spearman_within_bins_median': round(float(np.median([w['spearman'] for w in within.values()])), 3)}
    for qname, q in (('failure_share_' + name1, q_fail), ('0.208', 0.208)):
        k, ov = bottom_overlap(u, v, q)
        res[f'bottom_overlap_q={qname}'] = {'q': round(float(q), 4), 'k': k, 'overlap': round(ov, 4), 'chance': round(float(q), 4)}
    # matched-rate relabel of name2 at name1's success rate (cut-off on name2's final PaO2)
    k_fail = int((lab[name1] == 0).sum())
    relab = pd.Series(1, index=v.index)
    relab[v.nsmallest(k_fail).index] = 0
    agree = float((relab == lab[name1]).mean())
    cut = float(v.nsmallest(k_fail).max())
    res['matched_rate_relabel'] = {'cutoff_mmHg_on_' + name2: round(cut, 2), 'label_agreement': round(agree, 4),
                                   'labels_differing': int((relab != lab[name1]).sum()),
                                   'observed_labels_differing_at_70_mmHg': int((lab[name2] != lab[name1]).sum())}
    out['pairs'][f'{name1} vs {name2}'] = res
    print(f'\n{name1} vs {name2}: Spearman {rho:.4f} (median within severity bins {res["spearman_within_bins_median"]})')
    for k2, v2 in res.items():
        if k2.startswith('bottom') or k2.startswith('matched'):
            print(f'  {k2}: {v2}')
    print('  within bins:', {k3: w['spearman'] for k3, w in within.items()})


pair('run B (4.3.2)', 'v3 spontaneous (4.4.0)')      # engine only (primary)
pair('v2.2', 'run B (4.3.2)')                          # protocol and rule only (reference)
pair('v2.2', 'v3 spontaneous (4.4.0)')                 # both (reference)
json.dump(out, open(P('experiments', 'v3', 'eval', 'rank_agreement.json'), 'w'), indent=1)
print('\nwritten experiments/v3/eval/rank_agreement.json')
