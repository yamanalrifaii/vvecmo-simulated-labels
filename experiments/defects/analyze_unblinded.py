#!/usr/bin/env python3
"""Unblinded analysis of the defect-injection experiment (2026-12-01), after RESULTS_BLIND.* were hashed and sent.

Joins the blind scores (data/defects/coded/RUNxx.score.json) to the key (key/KEY.json, sha256 44d4971c...) and computes
the four pre-specified outcomes of PLAN.md: detection by strength and type, false alarms on the clean controls, ML
blindness, and which check caught which defect, against the analyst's predictions (PLAN.md, copied below).
Writes experiments/defects/UNBLINDED.{json,md}.
Usage (repo root): python3 experiments/defects/analyze_unblinded.py
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CODED = os.path.join(HERE, '..', '..', 'data', 'defects', 'coded')
key_path = os.path.join(HERE, 'key', 'KEY.json')
assert hashlib.sha256(open(key_path, 'rb').read()).hexdigest() == \
    '44d4971cf8ca47465b2d43b9dd1e205e300922e23c2b63864bc74340d033a620'
K = json.load(open(key_path))['runs']
PRED = {  # PLAN.md, "Predictions (analyst, before the assignment is known)"
    'clean': [], 'H1_strong': ['C9'], 'H1_mild': ['C9 (possibly missed)'], 'H2': ['C1', 'C2'], 'H3': ['C4'],
    'H4_strong': ['C5', 'C6'], 'H4_mild': ['C6'], 'N1': ['C2'], 'N2': ['C2', 'C1 uncertain'], 'N3': ['C8']}
TYPE = {'H1': 'latent healing', 'H2': 'silent actuation', 'H3': 'stale gas-off outlet', 'H4': 'inputs dropped',
        'N1': 'FdO2 sign error', 'N2': 'reading lag', 'N3': 'weight in lb'}


def pred(eid):
    if eid.startswith('clean'):
        return PRED['clean']
    t, _, s = eid.split('_')
    return PRED.get(f'{t}_{s}', PRED.get(t))


rows = []
for run in sorted(K):
    o = json.load(open(os.path.join(CODED, f'{run}.score.json')))
    eid = K[run]['id']
    flags = [n.split()[0] for n, v in o['checks'].items() if v['flag']]
    p = pred(eid)
    p_core = [x.split()[0] for x in p if 'uncertain' not in x]
    rows.append({'run': run, 'entry': eid, 'description': K[run]['description'],
                 'kind': 'clean' if eid.startswith('clean') else ('historical' if eid[0] == 'H' else 'new'),
                 'strength': None if eid.startswith('clean') else eid.split('_')[-1],
                 'flags': flags, 'predicted': p, 'all_predicted_fired': all(x in flags for x in p_core),
                 'extra_flags': [f for f in flags if f not in p_core],
                 'completed': o['n_completed'], 'errors': o['errors_in_manifest'],
                 'success_rate': o['ml'].get('success_rate'), 'cv_auc': o['ml'].get('cv_auc_reference_model'),
                 'cv_auc_demographics': o['ml'].get('cv_auc_demographics'),
                 'stats': {n.split()[0]: v['statistic'] for n, v in o['checks'].items()}})
D = [r for r in rows if r['kind'] != 'clean']
C = [r for r in rows if r['kind'] == 'clean']
det = lambda rs: f"{sum(bool(r['flags']) for r in rs)} of {len(rs)}"
aucs = [r['cv_auc'] for r in D if r['cv_auc'] is not None]
out = {'detection_all': det(D),
       'detection_by_strength': {s: det([r for r in D if r['strength'] == s]) for s in ('strong', 'mild')},
       'detection_by_kind': {k: det([r for r in D if r['kind'] == k]) for k in ('historical', 'new')},
       'false_alarms_clean': {r['entry']: r['flags'] for r in C},
       'ml_flags_in_defect_runs': sum(1 for r in D if r['cv_auc'] is not None and r['cv_auc'] < 0.80),
       'ml_computable_defect_runs': len(aucs), 'cv_auc_range_defect_runs': [min(aucs), max(aucs)],
       'ml_not_computable': [r['entry'] for r in D if r['cv_auc'] is None],
       'clean_cv_auc': {r['entry']: r['cv_auc'] for r in C},
       'all_predicted_checks_fired': sum(r['all_predicted_fired'] for r in D), 'runs': rows}
json.dump(out, open(os.path.join(HERE, 'UNBLINDED.json'), 'w'), indent=1)
with open(os.path.join(HERE, 'UNBLINDED.md'), 'w') as f:
    f.write('# Defect-injection experiment: unblinded results\n\n')
    for k in ('detection_all', 'detection_by_strength', 'detection_by_kind', 'false_alarms_clean',
              'ml_flags_in_defect_runs', 'ml_computable_defect_runs', 'cv_auc_range_defect_runs', 'ml_not_computable',
              'clean_cv_auc', 'all_predicted_checks_fired'):
        f.write(f'- {k}: {out[k]}\n')
    f.write('\n| run | entry | flags | predicted | extra | completed | errors | success | CV AUC |\n|---|---|---|---|---|---|---|---|---|\n')
    for r in rows:
        f.write(f"| {r['run']} | {r['entry']} | {' '.join(r['flags']) or 'none'} | {', '.join(r['predicted']) or 'none'} | "
                f"{' '.join(r['extra_flags']) or ''} | {r['completed']} | {r['errors']} | {r['success_rate']} | {r['cv_auc']} |\n")
print(open(os.path.join(HERE, 'UNBLINDED.md')).read())
