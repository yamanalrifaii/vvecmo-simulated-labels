#!/usr/bin/env python3
"""
Within-patient COPD effect on Pulse 4.3.2 and 4.4.0, read with the rules fixed before the runs (PHASE0_REPORT.md, "COPD
direction on Pulse 4.3.2"). Stored outputs only.
Pairs (each on the laptop, so no cross-platform drift enters a difference):
  4.4.0: copd_cf/copd_counterfactual[_sev0.20].csv (flipped) vs data/v3/pilot_grid_v3.csv (spontaneous, laptop pilot)
  4.3.2: copd_cf_v22/copd_counterfactual_v22_sev<s>.csv (flipped) vs copd_cf_v22/originals_v22_sev<s>.csv (laptop)
Effect of adding COPD = value with COPD minus value without, per patient (sign set by the patient's original status).
Quantities: PaO2 at the label reading 125 min after switch-off (4.4.0 off_125min_pao2, 4.3.2 trial_120min_pao2) and
pre-ECMO baseline PaO2; labels (4.4.0 label_elso_sustained, 4.3.2 weaning_success).
Usage (repo root): backend/.venv/bin/python -I experiments/v3/checks/copd_engines_compare.py
Output: experiments/v3/checks/copd_engines_compare.json (+ .stdout via tee)
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
COLS = {'4.4.0': dict(off='off_125min_pao2', base='baseline_pao2', label='label_elso_sustained'),
        '4.3.2': dict(off='trial_120min_pao2', base='baseline_pao2', label='weaning_success')}
N_RULE = 20


def pairs(engine, sev):
    if engine == '4.4.0':
        suffix = '' if sev == 0.40 else f'_sev{sev:.2f}'
        f = pd.read_csv(os.path.join(HERE, 'copd_cf', f'copd_counterfactual{suffix}.csv'))
        o = pd.read_csv(os.path.join(ROOT, 'data', 'v3', 'pilot_grid_v3.csv'), low_memory=False)
        o = o[o.arm == 'spontaneous']
    else:
        f = pd.read_csv(os.path.join(HERE, 'copd_cf_v22', f'copd_counterfactual_v22_sev{sev:.2f}.csv'), low_memory=False)
        o = pd.read_csv(os.path.join(HERE, 'copd_cf_v22', f'originals_v22_sev{sev:.2f}.csv'), low_memory=False)
    f = f.set_index('patient_id')
    o = o.set_index('patient_id').loc[f.index]
    assert (f.has_copd.astype(int) != o.has_copd.astype(int)).all(), 'a row is not flipped'
    return f, o


def summary(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), median=float(np.median(x)), min=float(x.min()), max=float(x.max()),
                n_negative=int((x < 0).sum()), n_positive=int((x > 0).sum()))


def direction(s):
    if s['median'] < 0 and s['n_negative'] >= N_RULE:
        return 'lowers'
    if s['median'] > 0 and s['n_positive'] >= N_RULE:
        return 'raises'
    return 'mixed'


def main():
    out = {}
    for sev in (0.40, 0.20):
        for eng, c in COLS.items():
            try:
                f, o = pairs(eng, sev)
            except FileNotFoundError as e:
                out[f'{eng} | {sev:.2f}'] = dict(missing=str(e))
                continue
            with_copd = o.has_copd.astype(int).values == 1           # original had COPD -> flip removed it
            sign = np.where(with_copd, -1.0, 1.0)
            r = {}
            for q in ('off', 'base'):
                eff = sign * (f[c[q]].astype(float).values - o[c[q]].astype(float).values)
                r[q] = summary(eff)
                r[q]['direction'] = direction(r[q])
            lab_on = np.where(with_copd, o[c['label']], f[c['label']]).astype(int)
            lab_off = np.where(with_copd, f[c['label']], o[c['label']]).astype(int)
            r['labels'] = dict(wean_with_copd=int(lab_on.sum()), wean_without_copd=int(lab_off.sum()),
                               fail_to_wean_by_adding_copd=int(((lab_off == 0) & (lab_on == 1)).sum()),
                               wean_to_fail_by_adding_copd=int(((lab_off == 1) & (lab_on == 0)).sum()))
            r['n_originally_copd'] = int(with_copd.sum())
            out[f'{eng} | {sev:.2f}'] = r
    # pre-specified reading
    reading = {}
    for sev in ('0.40', '0.20'):
        a, b = out.get(f'4.3.2 | {sev}', {}), out.get(f'4.4.0 | {sev}', {})
        if 'off' not in a or 'off' not in b:
            reading[sev] = 'incomplete'
            continue
        d32, d44 = a['off']['direction'], b['off']['direction']
        if d32 == 'mixed' or d44 == 'mixed':
            reading[sev] = f'rule 4: mixed (4.3.2 {d32}, 4.4.0 {d44})'
        elif d32 == d44:
            reading[sev] = f'rule 3: same direction on both engines ({d32}); no engine reversal at this severity'
        else:
            b32, b44 = a['base']['direction'], b['base']['direction']
            where = ('the patient model (opposite signs before ECMO too)' if {b32, b44} == {'lowers', 'raises'} else
                     'the oxygenator or protocol (same or mixed sign before ECMO: 4.3.2 %s, 4.4.0 %s)' % (b32, b44))
            reading[sev] = f'rules 1-2: direction changed between engines (4.3.2 {d32}, 4.4.0 {d44}); located in {where}'
    out['reading'] = reading
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, 'copd_engines_compare.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
