"""Residual F2 measured on 200 paired patients: Pilot A run with the v2 generator (data/pilot_grid_v2.csv) and with the
v2.1 generator (data/pilot_grid_v21.csv). Same seeds (20261010 + i), same fixed entry-severity grid, same patients;
the only change between the generators is the gas-off outlet refresh (60 s). Output: f2_pilot_pair_v2_v21.json."""
import json, os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
a = pd.read_csv(os.path.join(REPO, 'data', 'pilot_grid_v2.csv')).copy()
b = pd.read_csv(os.path.join(REPO, 'data', 'pilot_grid_v21.csv')).copy()
keys = ['patient_id', 'sex', 'age', 'weight', 'height', 'pulse_copd_condition', 'pulse_fibrosis_condition', 'entry_severity_override']
m = a[keys + ['trial_120min_pao2', 'weaning_success']].merge(b[keys + ['trial_120min_pao2', 'weaning_success', 'gasoff_refresh_s']],
                                                           on=keys, suffixes=('_v2', '_v21'), validate='one_to_one')
s = m.trial_120min_pao2_v21 - m.trial_120min_pao2_v2
out = {'n_paired': int(len(m)), 'gasoff_refresh_s_v21': sorted(m.gasoff_refresh_s.unique().tolist()),
       'offsweep_pao2_shift_v21_minus_v2': {'median': float(s.median()), 'min': float(s.min()), 'max': float(s.max()),
                                             'q25': float(s.quantile(.25)), 'q75': float(s.quantile(.75))},
       'success_v2': float(m.weaning_success_v2.mean()), 'success_v21': float(m.weaning_success_v21.mean()),
       'flips_wean_to_fail': int(((m.weaning_success_v2 == 1) & (m.weaning_success_v21 == 0)).sum()),
       'flips_fail_to_wean': int(((m.weaning_success_v2 == 0) & (m.weaning_success_v21 == 1)).sum()),
       'shift_median_by_severity': {f'{k:.2f}': float(v) for k, v in s.groupby(m.entry_severity_override).median().items()},
       'success_by_severity_v2': {f'{k:.2f}': float(v) for k, v in m.groupby('entry_severity_override').weaning_success_v2.mean().items()},
       'success_by_severity_v21': {f'{k:.2f}': float(v) for k, v in m.groupby('entry_severity_override').weaning_success_v21.mean().items()}}
json.dump(out, open(os.path.join(HERE, 'f2_pilot_pair_v2_v21.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
