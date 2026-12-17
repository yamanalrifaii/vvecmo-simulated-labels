"""F2 fresh Pulse demonstration: summarise the paired runs that differ ONLY in --ecmo-actuation.

Inputs (written by vastai/generate_parallel_v2.py, see f2_demo_*_actuation.log / .manifest.json):
  f2_demo_v1_actuation.csv, f2_demo_v2_actuation.csv
Outputs:
  f2_demo_summary.csv   tidy per-patient x actuation table (one row per patient x mode x step)
  f2_demo_wide.csv      per-patient x mode, one column per step x vital
  f2_demo.json          summary contrasts (i)-(iv) + manifests
NOTE: with --trial-off 3,6,10,15 the generator stores the 1st..4th checkpoints in the columns
trial_15min, trial_30min, trial_60min, trial_120min. So 'trial_120min' holds the 15-min value.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _clean(o):
    """NaN -> None so the JSON is strict."""
    import math
    if isinstance(o, float) and math.isnan(o):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o

HERE = Path(__file__).resolve().parent
RUNS = {'v1': HERE / 'f2_demo_v1_actuation.csv', 'v2': HERE / 'f2_demo_v2_actuation.csv'}
VITALS = ['paco2', 'pao2', 'ph', 'hr', 'rr', 'spo2']
STEPS = ['bf_5_0L', 'bf_4_5L', 'bf_4_0L', 'bf_3_5L', 'bf_3_0L', 'bf_2_5L', 'bf_2_0L',
         'sg_75pct', 'sg_50pct', 'sg_25pct', 'sg_0pct',
         'fdo2_90pct', 'fdo2_80pct', 'fdo2_70pct', 'fdo2_60pct', 'fdo2_50pct', 'fdo2_40pct',
         'fdo2_30pct', 'fdo2_21pct',
         'trial_15min', 'trial_30min', 'trial_60min', 'trial_120min', 'final']
TRIAL_LABEL = {'trial_15min': 'checkpoint 1 (3 min)', 'trial_30min': 'checkpoint 2 (6 min)',
               'trial_60min': 'checkpoint 3 (10 min)', 'trial_120min': 'checkpoint 4 (15 min)'}


def r(x, n=2):
    return None if x is None or pd.isna(x) else round(float(x), n)


tidy, wide, man = [], [], {}
for mode, path in RUNS.items():
    df = pd.read_csv(path, low_memory=False)
    mp = Path(str(path).replace('.csv', '.manifest.json'))
    man[mode] = json.loads(mp.read_text()) if mp.exists() else None
    assert (df['ecmo_actuation'] == mode).all(), mode
    for _, row in df.sort_values('entry_ards_severity').iterrows():
        w = dict(actuation=mode, patient_id=row['patient_id'], sex=int(row['sex']),
                 entry_severity=r(row['entry_ards_severity'], 3),
                 trial_checkpoints_min=row['trial_checkpoints_min'],
                 weaning_success=int(row['weaning_success']),
                 protocol_phase_reached=row['protocol_phase_reached'],
                 failure_reason=row['failure_reason'] if isinstance(row['failure_reason'], str) else '')
        for s in STEPS:
            vals = {v: r(row.get(f'{s}_{v}'), 3) for v in VITALS}
            for g in ('art_o2_conc', 'art_co2_conc', 'ven_o2_conc', 'ven_co2_conc', 'rx_po2', 'rx_pco2'):
                if f'{s}_{g}' in row:
                    vals[g] = r(row.get(f'{s}_{g}'), 6)
            if all(vals[v] is None for v in VITALS):
                continue
            tidy.append(dict(actuation=mode, patient_id=w['patient_id'], entry_severity=w['entry_severity'],
                             step=s, stored_column_meaning=TRIAL_LABEL.get(s, s), **vals,
                             weaning_success=w['weaning_success']))
            for v, x in vals.items():
                w[f'{s}_{v}'] = x
        # last trial checkpoint actually reached
        last = [s for s in ('trial_15min', 'trial_30min', 'trial_60min', 'trial_120min')
                if w.get(f'{s}_pao2') is not None]
        w['last_trial_col'] = last[-1] if last else None
        wide.append(w)

tidy = pd.DataFrame(tidy)
wide = pd.DataFrame(wide)
tidy.to_csv(HERE / 'f2_demo_summary.csv', index=False)
wide.to_csv(HERE / 'f2_demo_wide.csv', index=False)

# ---- contrasts ----
def g(w, s, v):
    return w.get(f'{s}_{v}')


def d(a, b):
    return None if a is None or b is None else round(b - a, 2)


contr = []
for _, w in wide.iterrows():
    w = w.to_dict()
    w = {k: (None if (isinstance(v, float) and np.isnan(v)) else v) for k, v in w.items()}
    lt = w['last_trial_col']
    c = dict(actuation=w['actuation'], entry_severity=w['entry_severity'], patient_id=w['patient_id'],
             outcome=w['weaning_success'], phase_reached=w['protocol_phase_reached'],
             failure_reason=w['failure_reason'])
    for v in ('paco2', 'pao2', 'ph', 'hr', 'rr'):
        for s in ('bf_5_0L', 'bf_2_0L', 'sg_75pct', 'sg_0pct', 'fdo2_21pct'):
            c[f'{s}_{v}'] = g(w, s, v)
        c[f'last_trial_{v}'] = g(w, lt, v) if lt else None
    c['last_trial_column'] = lt
    c['last_trial_meaning'] = TRIAL_LABEL.get(lt) if lt else None
    c['i_ramp_dpaco2'] = d(g(w, 'bf_5_0L', 'paco2'), g(w, 'bf_2_0L', 'paco2'))
    c['i_ramp_dpao2'] = d(g(w, 'bf_5_0L', 'pao2'), g(w, 'bf_2_0L', 'pao2'))
    c['i_ramp_dph'] = d(g(w, 'bf_5_0L', 'ph'), g(w, 'bf_2_0L', 'ph'))
    bfs = [s for s in STEPS[:7] if g(w, s, 'paco2') is not None]
    c['i_ramp_last_bf_step'] = bfs[-1] if bfs else None
    c['i_ramp_to_last_bf_dpaco2'] = d(g(w, 'bf_5_0L', 'paco2'), g(w, bfs[-1], 'paco2')) if bfs else None
    c['i_ramp_to_last_bf_dpao2'] = d(g(w, 'bf_5_0L', 'pao2'), g(w, bfs[-1], 'pao2')) if bfs else None
    c['i_ramp_to_last_bf_dhr'] = d(g(w, 'bf_5_0L', 'hr'), g(w, bfs[-1], 'hr')) if bfs else None
    c['ii_sweep1_dpaco2'] = d(g(w, 'bf_2_0L', 'paco2'), g(w, 'sg_75pct', 'paco2'))
    c['ii_sweep1_dpao2'] = d(g(w, 'bf_2_0L', 'pao2'), g(w, 'sg_75pct', 'pao2'))
    c['iii_pre_trial_pao2_fdo2_21'] = g(w, 'fdo2_21pct', 'pao2')
    c['iii_trial_last_pao2'] = g(w, lt, 'pao2') if lt else None
    c['iii_trial_minus_pre_pao2'] = d(c['iii_pre_trial_pao2_fdo2_21'], c['iii_trial_last_pao2'])
    c['iii_trial_minus_sg0_pao2'] = d(g(w, 'sg_0pct', 'pao2'), c['iii_trial_last_pao2'])
    c['iv_full_support_paco2_bf_5_0L'] = g(w, 'bf_5_0L', 'paco2')
    c['iv_full_support_rr_bf_5_0L'] = g(w, 'bf_5_0L', 'rr')
    on_ecmo = [s for s in STEPS[:19] if g(w, s, 'rr') is not None]
    c['iv_n_on_circuit_steps'] = len(on_ecmo)
    c['iv_n_steps_apnoea_rr_lt2'] = sum(g(w, s, 'rr') < 2 for s in on_ecmo)
    c['iv_max_paco2_on_circuit'] = max((g(w, s, 'paco2') for s in on_ecmo), default=None)
    contr.append(c)
contr = pd.DataFrame(contr).sort_values(['entry_severity', 'actuation'])
contr.to_csv(HERE / 'f2_demo_contrasts.csv', index=False)

out = {'manifests': man,
       'run_errors': {m: (man[m] or {}).get('errors') for m in man},
       'trial_column_note': ('With --trial-off 3,6,10,15 the generator writes checkpoints 1-4 '
                             '(3, 6, 10, 15 min) into trial_15min, trial_30min, trial_60min, '
                             'trial_120min: the 15-min value is stored under trial_120min.'),
       'contrasts': contr.to_dict('records')}
(HERE / 'f2_demo.json').write_text(json.dumps(_clean(out), indent=2, default=str))
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 80)
show = ['actuation', 'entry_severity', 'outcome', 'phase_reached',
        'bf_5_0L_paco2', 'bf_2_0L_paco2', 'sg_75pct_paco2', 'sg_0pct_paco2', 'last_trial_paco2',
        'bf_5_0L_pao2', 'bf_2_0L_pao2', 'sg_75pct_pao2', 'sg_0pct_pao2', 'fdo2_21pct_pao2', 'last_trial_pao2']
print(contr[show].to_string(index=False))
show2 = ['actuation', 'entry_severity', 'bf_5_0L_ph', 'bf_2_0L_ph', 'sg_75pct_ph', 'sg_0pct_ph', 'last_trial_ph',
         'bf_5_0L_hr', 'bf_2_0L_hr', 'sg_75pct_hr', 'sg_0pct_hr', 'last_trial_hr',
         'bf_5_0L_rr', 'bf_2_0L_rr', 'sg_75pct_rr', 'sg_0pct_rr', 'last_trial_rr', 'last_trial_column']
print(contr[show2].to_string(index=False))
show3 = ['actuation', 'entry_severity', 'i_ramp_last_bf_step', 'i_ramp_to_last_bf_dpaco2', 'i_ramp_to_last_bf_dpao2', 'i_ramp_to_last_bf_dhr', 'i_ramp_dpaco2', 'i_ramp_dpao2', 'i_ramp_dph', 'ii_sweep1_dpaco2',
         'ii_sweep1_dpao2', 'iii_pre_trial_pao2_fdo2_21', 'iii_trial_last_pao2', 'iii_trial_minus_pre_pao2',
         'iii_trial_minus_sg0_pao2', 'iv_full_support_paco2_bf_5_0L', 'iv_full_support_rr_bf_5_0L',
         'iv_n_on_circuit_steps', 'iv_n_steps_apnoea_rr_lt2', 'iv_max_paco2_on_circuit', 'failure_reason']
print(contr[show3].to_string(index=False))
print('errors:', out['run_errors'])
