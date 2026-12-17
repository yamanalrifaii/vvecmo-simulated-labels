"""F2 (silently wrong device model): dataset evidence.

v1 (data/vv_ecmo_pulse_5000.csv): supraphysiological PaO2 at the first sweep step, P/F against an
undelivered FiO2, PaO2 over the (inert) flow ramp, FdO2-phase PaO2 (per-step-ratio defect test).
v2 (data/vv_ecmo_pulse_v2_5000.csv): the engine's own dissolved-gas content at full support versus
the concentrations v1 prescribed; v2 PaO2 / PaCO2 / apnoea ranges.

Writes f2_datasets.json and f2_v1_step_pao2.csv next to this script.
"""
import os
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')))
HERE = Path(__file__).resolve().parent
V1 = ROOT / 'data/vv_ecmo_pulse_5000.csv'
V2 = ROOT / 'data/vv_ecmo_pulse_v2_5000.csv'

# v1 prescribed values, as read from the v1 code (see f2_code_evidence.json)
code = json.loads((HERE / 'f2_code_evidence.json').read_text())
V1_O2_FULL = code['a_O2_CONCENTRATION_MAP']['values_mg_per_mL']['1.0']
V1_CO2_FULL = code['a_CO2_CONCENTRATION_MAP']['values_mg_per_mL']['1.0']
V1_O2_OFF = code['a_O2_CONCENTRATION_MAP']['values_mg_per_mL']['0.0']
V1_CO2_OFF = code['a_CO2_CONCENTRATION_MAP']['values_mg_per_mL']['0.0']


def r(x, n=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


out = {}

# ------------------------------- v1 ---------------------------------------
v1 = pd.read_csv(V1, low_memory=False)
o = {'n_rows': int(len(v1)), 'n_cols': int(v1.shape[1])}

p = v1['sg_75pct_pao2'].dropna()
o['sg75_pao2_n'] = int(len(p))
o['sg75_pao2_frac_gt700'] = r((p > 700).mean(), 4)
o['sg75_pao2_median'] = r(p.median(), 1)
o['sg75_pao2_max'] = r(p.max(), 1)
o['sg75_pao2_min'] = r(p.min(), 1)
pf = v1['sg_75pct_pf_ratio'].dropna()
o['sg75_pf_n'] = int(len(pf))
o['sg75_pf_frac_gt600'] = r((pf > 600).mean(), 4)
o['sg75_pf_median'] = r(pf.median(), 1)
# implied FiO2 used for P/F on ECMO (should be 0.5 = simulator.fio2, never delivered)
both = v1[['sg_75pct_pao2', 'sg_75pct_pf_ratio']].dropna()
both = both[both['sg_75pct_pf_ratio'] > 0]
o['sg75_implied_fio2_median'] = r((both['sg_75pct_pao2'] / both['sg_75pct_pf_ratio']).median(), 4)
bp = v1[['baseline_pao2', 'baseline_pf_ratio']].dropna() if 'baseline_pao2' in v1 else None
if bp is not None and len(bp):
    bp = bp[bp['baseline_pf_ratio'] > 0]
    o['baseline_implied_fio2_median'] = r((bp['baseline_pao2'] / bp['baseline_pf_ratio']).median(), 4)

bf_steps = ['bf_5_0L', 'bf_4_5L', 'bf_4_0L', 'bf_3_5L', 'bf_3_0L', 'bf_2_5L', 'bf_2_0L']
sg_steps = ['sg_75pct', 'sg_50pct', 'sg_25pct', 'sg_0pct']
fd_steps = ['fdo2_90pct', 'fdo2_80pct', 'fdo2_70pct', 'fdo2_60pct', 'fdo2_50pct',
            'fdo2_40pct', 'fdo2_30pct', 'fdo2_21pct']
tr_steps = ['trial_15min', 'trial_30min', 'trial_60min', 'trial_120min']
rows = []
for s in bf_steps + sg_steps + fd_steps + tr_steps + ['final']:
    c = f'{s}_pao2'
    if c not in v1:
        continue
    x = v1[c].dropna()
    pc = v1.get(f'{s}_paco2', pd.Series(dtype=float)).dropna()
    rows.append(dict(step=s, n=len(x), pao2_median=r(x.median(), 1), pao2_min=r(x.min(), 1),
                     pao2_max=r(x.max(), 1), pao2_frac_gt700=r((x > 700).mean(), 4),
                     paco2_median=r(pc.median(), 1) if len(pc) else None))
steps = pd.DataFrame(rows)
steps.to_csv(HERE / 'f2_v1_step_pao2.csv', index=False)

pooled = pd.concat([v1[f'{s}_pao2'] for s in bf_steps]).dropna()
o['bf_pooled_pao2_n'] = int(len(pooled))
o['bf_pooled_pao2_median'] = r(pooled.median(), 1)
o['bf_pooled_pao2_max'] = r(pooled.max(), 1)
o['bf_pooled_pao2_min'] = r(pooled.min(), 1)
o['bf_pooled_pao2_p99'] = r(pooled.quantile(0.99), 1)
o['bf_per_step'] = steps[steps.step.str.startswith('bf_')].to_dict('records')
# within-patient change over the ramp: bf_5_0L -> bf_2_0L (patients completing the ramp)
d = v1[['bf_5_0L_pao2', 'bf_2_0L_pao2', 'bf_5_0L_paco2', 'bf_2_0L_paco2']].dropna()
o['ramp_n'] = int(len(d))
o['ramp_dpao2_median'] = r((d['bf_2_0L_pao2'] - d['bf_5_0L_pao2']).median(), 2)
o['ramp_dpaco2_median'] = r((d['bf_2_0L_paco2'] - d['bf_5_0L_paco2']).median(), 2)
# jump at first sweep step bf_2_0L -> sg_75pct
d = v1[['bf_2_0L_pao2', 'sg_75pct_pao2', 'bf_2_0L_paco2', 'sg_75pct_paco2']].dropna()
o['sweep1_n'] = int(len(d))
o['sweep1_dpao2_median'] = r((d['sg_75pct_pao2'] - d['bf_2_0L_pao2']).median(), 1)
o['sweep1_dpaco2_median'] = r((d['sg_75pct_paco2'] - d['bf_2_0L_paco2']).median(), 2)
o['sweep1_frac_paco2_falls'] = r((d['sg_75pct_paco2'] < d['bf_2_0L_paco2']).mean(), 4)
# PaCO2 across sweep withdrawal sg_75pct -> sg_0pct
d = v1[['sg_75pct_paco2', 'sg_0pct_paco2']].dropna()
o['sweepwd_n'] = int(len(d))
o['sweepwd_frac_paco2_falls'] = r((d['sg_0pct_paco2'] < d['sg_75pct_paco2']).mean(), 4)
o['sweepwd_dpaco2_median'] = r((d['sg_0pct_paco2'] - d['sg_75pct_paco2']).median(), 2)
# 'sweep withdrawal' measured from the last flow step (bf_2_0L, sweep nominally 100%) to sweep off
d = v1[['bf_2_0L_paco2', 'sg_0pct_paco2']].dropna()
o['bf2_to_sg0_n'] = int(len(d))
o['bf2_to_sg0_frac_paco2_falls'] = r((d['sg_0pct_paco2'] < d['bf_2_0L_paco2']).mean(), 4)
o['bf2_to_sg0_dpaco2_median'] = r((d['sg_0pct_paco2'] - d['bf_2_0L_paco2']).median(), 2)
# full support (bf_5_0L) PaCO2 and apnoea in v1
x = v1['bf_5_0L_paco2'].dropna()
o['bf5_paco2_min'], o['bf5_paco2_median'], o['bf5_paco2_max'] = r(x.min(), 1), r(x.median(), 1), r(x.max(), 1)
x = v1['bf_5_0L_rr'].dropna()
o['bf5_rr_n'] = int(len(x)); o['bf5_apnoea_rr_lt2_count'] = int((x < 2).sum()); o['bf5_rr_min'] = r(x.min(), 2)
o['bf5_rr_median'] = r(x.median(), 2)
# FdO2 phase (runs after sweep is off in v1): does PaO2 fall to native-lung values?
d = v1[['sg_0pct_pao2', 'fdo2_90pct_pao2', 'fdo2_21pct_pao2']].dropna()
o['fdo2_n'] = int(len(d))
o['fdo2_90_pao2_median'] = r(d['fdo2_90pct_pao2'].median(), 1)
o['fdo2_21_pao2_median'] = r(d['fdo2_21pct_pao2'].median(), 1)
o['fdo2_21_over_90_pao2_median_ratio'] = r((d['fdo2_21pct_pao2'] / d['fdo2_90pct_pao2']).median(), 3)
o['sg0_pao2_median_fdo2_completers'] = r(d['sg_0pct_pao2'].median(), 1)
# prescribed O2 under the two FdO2 rules, at sweep 0 (base = O2 map[0.0]):
lv = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.21]
o['fdo2_rule_per_step_ratio_o2_at_21pct'] = r(V1_O2_OFF * lv[-1] / lv[-2], 4)
o['fdo2_rule_cumulative_o2_at_21pct'] = r(V1_O2_OFF * lv[-1], 4)
o['fdo2_rule_per_step_ratio_frac_of_base_at_21pct'] = r(lv[-1] / lv[-2], 4)
# trial-off PaO2 (v1 'sweep off'): vs sg_0pct
d = v1[['fdo2_21pct_pao2', 'trial_120min_pao2']].dropna()
o['trial_n'] = int(len(d))
o['trial_last_pao2_median'] = r(d['trial_120min_pao2'].median(), 1)
o['fdo2_21_pao2_median_trial_completers'] = r(d['fdo2_21pct_pao2'].median(), 1)
out['v1'] = o

# ------------------------------- v2 ---------------------------------------
v2 = pd.read_csv(V2, low_memory=False)
w = {'n_rows': int(len(v2)), 'n_cols': int(v2.shape[1])}
for g in ('art_o2_conc', 'art_co2_conc', 'ven_o2_conc', 'ven_co2_conc'):
    x = v2[f'bf_4_0L_{g}'].dropna()
    w[f'bf4_{g}_n'] = int(len(x))
    w[f'bf4_{g}_median'] = r(x.median(), 5)
    w[f'bf4_{g}_min'] = r(x.min(), 5)
    w[f'bf4_{g}_max'] = r(x.max(), 5)
w['v1_prescribed_o2_full'] = V1_O2_FULL
w['v1_prescribed_co2_full'] = V1_CO2_FULL
w['v1_prescribed_o2_off'] = V1_O2_OFF
w['v1_prescribed_co2_off'] = V1_CO2_OFF
w['ratio_v1_o2_full_to_v2_art_o2_median'] = r(V1_O2_FULL / w['bf4_art_o2_conc_median'], 1)
w['ratio_v1_o2_off_to_v2_ven_o2_median'] = r(V1_O2_OFF / w['bf4_ven_o2_conc_median'], 1)
w['ratio_v1_co2_full_to_v2_art_co2_median'] = r(V1_CO2_FULL / w['bf4_art_co2_conc_median'], 3)
w['ratio_v1_co2_off_to_v2_ven_co2_median'] = r(V1_CO2_OFF / w['bf4_ven_co2_conc_median'], 2)
# engine solubility per mmHg at full support: art_o2_conc / PaO2, art_co2_conc / PaCO2
k = v2[['bf_4_0L_art_o2_conc', 'bf_4_0L_pao2', 'bf_4_0L_art_co2_conc', 'bf_4_0L_paco2']].dropna()
w['k_o2_mg_per_mL_per_mmHg_median'] = r((k['bf_4_0L_art_o2_conc'] / k['bf_4_0L_pao2']).median(), 7)
w['k_co2_mg_per_mL_per_mmHg_median'] = r((k['bf_4_0L_art_co2_conc'] / k['bf_4_0L_paco2']).median(), 7)
w['v1_o2_full_implied_po2_mmHg'] = r(V1_O2_FULL / w['k_o2_mg_per_mL_per_mmHg_median'], 0)
w['v1_o2_off_implied_po2_mmHg'] = r(V1_O2_OFF / w['k_o2_mg_per_mL_per_mmHg_median'], 0)
w['v1_co2_full_implied_pco2_mmHg'] = r(V1_CO2_FULL / w['k_co2_mg_per_mL_per_mmHg_median'], 1)
w['v1_co2_off_implied_pco2_mmHg'] = r(V1_CO2_OFF / w['k_co2_mg_per_mL_per_mmHg_median'], 1)

pao2_cols = [c for c in v2.columns if c.endswith('_pao2') and not c.endswith('delta_pao2')
             and not c.startswith(('baseline_', 'pre_')) and '_delta' not in c]
allp = pd.concat([v2[c] for c in pao2_cols]).dropna()
w['pao2_cols_used'] = pao2_cols
w['pao2_all_steps_min'] = r(allp.min(), 1)
w['pao2_all_steps_max'] = r(allp.max(), 1)
allb = pd.concat([allp, v2['baseline_pao2'].dropna()])
w['pao2_all_steps_incl_baseline_min'] = r(allb.min(), 1)
w['pao2_all_steps_incl_baseline_max'] = r(allb.max(), 1)
w['pao2_columns_nonnull'] = [c for c in pao2_cols if v2[c].notna().any()]
pc = v2['bf_4_0L_paco2'].dropna()
w['bf4_paco2_min'] = r(pc.min(), 1)
w['bf4_paco2_max'] = r(pc.max(), 1)
w['bf4_paco2_median'] = r(pc.median(), 1)
rr = v2['bf_4_0L_rr'].dropna()
w['bf4_rr_n'] = int(len(rr))
w['bf4_apnoea_rr_lt2_count'] = int((rr < 2).sum())
w['bf4_rr_min'] = r(rr.min(), 2)
out['v2'] = w

(HERE / 'f2_datasets.json').write_text(json.dumps(out, indent=2))
print(json.dumps({k: v for k, v in o.items() if k != 'bf_per_step'}, indent=1))
print(steps.to_string(index=False))
print(json.dumps({k: v for k, v in w.items() if k != 'pao2_cols_used'}, indent=1))
print('pao2 cols:', pao2_cols)
