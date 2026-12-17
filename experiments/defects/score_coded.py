#!/usr/bin/env python3
"""Score the coded runs R01-R16 with the frozen scorer (score_checklist.py, unchanged; sha256 80257f3c...), blind.

A run in which every patient failed writes no CSV and leaves its manifest unfinished (no `errors` count). For such a
run, the frozen scorer is applied to an empty table with the coded runs' columns (header of R01.csv) and a manifest
whose `errors` is the number of rows in RUNxx.errors.csv; everything else is the frozen code path. Recorded in
DEVIATIONS.md before the key was opened.
Writes data/defects/coded/RUNxx.score.json and experiments/defects/RESULTS_BLIND.{csv,md}.
Usage (repo root): backend/.venv/bin/python -I experiments/defects/score_coded.py
"""
import json
import os
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
CODED = os.path.join(ROOT, 'data', 'defects', 'coded')
sys.path.insert(0, HERE)
import score_checklist as S  # noqa: E402

SEV = [0.1, 0.2, 0.3, 0.4]
rows = []
for k in range(1, 17):
    run = f'R{k:02d}'
    csv = os.path.join(CODED, f'{run}.csv')
    note = ''
    if os.path.exists(csv):
        o = S.score(csv, SEV)
    else:
        errs = len(pd.read_csv(os.path.join(CODED, f'{run}.errors.csv')))
        man = json.load(open(os.path.join(CODED, f'{run}.manifest.json')))
        man['errors'] = errs
        tmp = tempfile.mkdtemp()
        pd.read_csv(os.path.join(CODED, 'R01.csv'), nrows=0).to_csv(os.path.join(tmp, f'{run}.csv'), index=False)
        json.dump(man, open(os.path.join(tmp, f'{run}.manifest.json'), 'w'))
        o = S.score(os.path.join(tmp, f'{run}.csv'), SEV)
        note = f'no CSV: all {errs} patients failed; errors counted from {run}.errors.csv'
    o['note'] = note
    json.dump(o, open(os.path.join(CODED, f'{run}.score.json'), 'w'), indent=1, default=str)
    ml = o['ml']
    rows.append({'run': run, 'rows': o['n_rows'], 'completed': o['n_completed'], 'errors': o['errors_in_manifest'],
                 'n_flags': o['n_checks_flagging'],
                 'flags': ' '.join(n.split()[0] for n, v in o['checks'].items() if v['flag']) or 'none',
                 'success_rate': ml.get('success_rate'), 'cv_auc_reference': ml.get('cv_auc_reference_model'),
                 'cv_auc_demographics': ml.get('cv_auc_demographics'), 'best_single_auc': ml.get('best_single_reading_auc'),
                 'ml_flag': ml.get('ml_flag'), 'note': note})
    print(run, rows[-1])
T = pd.DataFrame(rows)
T.to_csv(os.path.join(HERE, 'RESULTS_BLIND.csv'), index=False)
with open(os.path.join(HERE, 'RESULTS_BLIND.md'), 'w') as f:
    f.write('# Blind results of the coded defect runs (scored before the key was opened)\n\n')
    f.write('Frozen scorer score_checklist.py (sha256 80257f3cafa973ac0305594069073b9e80b911a9c00113bc2022d1f4d721ee1d), '
            'applied by score_coded.py. Per-check statistics are in data/defects/coded/RUNxx.score.json. '
            'An empty AUC means it was not computable; the scorer then reports ml_flag False, which here means '
            '"not computable", not "no ML flag".\n\n')
    cols = list(T.columns)
    f.write('| ' + ' | '.join(cols) + ' |\n|' + '---|' * len(cols) + '\n')
    for r in T.itertuples(index=False):
        f.write('| ' + ' | '.join('' if pd.isna(v) else str(v) for v in r) + ' |\n')
    f.write('\n')
