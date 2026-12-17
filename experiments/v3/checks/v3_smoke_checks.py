#!/usr/bin/env python3
"""
Physiological checks of the v3 smoke run before the pilot (stored data only; no simulation). The methods paper says that
moving to Pulse 4.4.0's ECMO device model means repeating every check; this script runs them on the 16 smoke rows.

  C1 direction       PaCO2 rises at each sweep decrement (step medians), RR rises and pH falls at sweep off
  C2 dose-response   FdO2 steps lower PaO2 and membrane O2 transfer; sweep steps lower membrane CO2 transfer
  C3 ranges          vitals over the protocol before the first sustained failure (runaway after failure excluded)
  C4 conservation    gas off: outlet = inlet gas (PO2, PCO2, SO2) and membrane transfer ~ 0, at each off-sweep reading
  C5 arm difference  why the sweep-off PaCO2 rise is larger in the ventilated arm: membrane CO2 removal withdrawn at
                     switch-off, ventilatory response (delta VE per delta PaCO2), dead space
  C6 oscillation     in PC-AC sweep steps: do RR spikes follow PaCO2 (chemical drive) or not (controller artifact)?
  C7 cutoff          ventilated arm: first sustained failure time per criterion and RR cutoff (28 / 30 / 35)
Inputs: data/v3/smoke_v3.csv, data/v3/smoke_v3_ts/. Output: experiments/v3/checks/v3_smoke_checks.json (+ .stdout).
Run: python3 experiments/v3/checks/v3_smoke_checks.py | tee experiments/v3/checks/v3_smoke_checks.stdout
"""
import csv
import gzip
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
CSV = os.path.join(ROOT, 'data', 'v3', 'smoke_v3.csv')
TS = os.path.join(ROOT, 'data', 'v3', 'smoke_v3_ts')
OUT = os.path.join(HERE, 'v3_smoke_checks.json')
STEPS_SWEEP = ['fdo2_21', 'sg_3', 'sg_2', 'sg_1', 'off_5min']
STEPS_FDO2 = ['fs', 'fdo2_80', 'fdo2_60', 'fdo2_40', 'fdo2_21']
VITALS = ['pao2', 'paco2', 'ph', 'rr', 'spo2', 'hr', 'map']


def ts(pid, arm):
    d = pd.DataFrame(list(csv.DictReader(gzip.open(os.path.join(TS, f'{pid}_{arm}.csv.gz'), 'rt'))))
    for c in d.columns:
        if c != 'label':
            d[c] = pd.to_numeric(d[c], errors='coerce')
    return d


def med(g, n=5):
    return g.tail(n).median(numeric_only=True)


def first_run(series_bool, n=3):
    k = 0
    for i, b in enumerate(series_bool):
        k = k + 1 if b else 0
        if k >= n:
            return i - n + 1
    return None


def main():
    rows = pd.read_csv(CSV)
    J = {}
    per = []
    for _, r in rows.iterrows():
        t = ts(r.patient_id, r.arm)
        steps = {lab: med(t[t.label == lab]) for lab in ['baseline'] + STEPS_FDO2 + ['sg_3', 'sg_2', 'sg_1']}
        off = t[t.label == 'off'].reset_index(drop=True)
        t0 = off.t_s.iloc[0] - 30
        off['m'] = (off.t_s - t0) / 60
        steps['off_5min'] = med(off[off.m <= 5])
        # first sustained ELSO failure (pre-failure window for ranges)
        fail = (off.pao2 < 70) | (off.ph < 7.25) | (off.rr > 28)
        i_f = first_run(fail.tolist())
        pre_fail_off = off if i_f is None else off.iloc[:i_f]
        protocol = pd.concat([t[t.label.isin(['baseline'] + STEPS_FDO2 + ['sg_3', 'sg_2', 'sg_1'])], pre_fail_off])
        x = dict(pid=r.patient_id, arm=r.arm, sev=r.entry_severity, copd=int(r.has_copd))
        # C1 direction
        x['paco2_rises_each_sweep_step'] = all(steps[b].paco2 > steps[a].paco2 for a, b in zip(STEPS_SWEEP, STEPS_SWEEP[1:]))
        x['dpaco2_steps'] = [round(float(steps[b].paco2 - steps[a].paco2), 2) for a, b in zip(STEPS_SWEEP, STEPS_SWEEP[1:])]
        x['rr_rises_off'] = bool(steps['off_5min'].rr > steps['sg_1'].rr)
        x['ph_falls_off'] = bool(steps['off_5min'].ph < steps['sg_1'].ph)
        # C2 dose-response
        x['pao2_falls_each_fdo2_step'] = all(steps[b].pao2 < steps[a].pao2 for a, b in zip(STEPS_FDO2, STEPS_FDO2[1:]))
        x['o2_transfer_falls_each_fdo2_step'] = all(steps[b].ecmo_o2_mlmin < steps[a].ecmo_o2_mlmin for a, b in zip(STEPS_FDO2, STEPS_FDO2[1:]))
        sweep_on = ['fdo2_21', 'sg_3', 'sg_2', 'sg_1']
        x['co2_transfer_falls_each_sweep_step'] = all(steps[b].ecmo_co2_mlmin < steps[a].ecmo_co2_mlmin for a, b in zip(sweep_on, sweep_on[1:]))
        x['co2_transfer_by_sweep'] = [round(float(steps[k].ecmo_co2_mlmin), 1) for k in sweep_on]
        # C3 ranges (pre-failure)
        x['ranges'] = {v: [round(float(protocol[v].min()), 3), round(float(protocol[v].max()), 3)] for v in VITALS}
        # C4 conservation at each off reading
        cons = []
        for m in (5, 20, 35, 65, 125):
            o = off.iloc[(off.m - m).abs().argmin()]
            cons.append(dict(m=m, dpo2=float(o.out_po2 - o.in_po2), dpco2=float(o.out_pco2 - o.in_pco2),
                             dso2=float(o.ecmo_out_so2 - o.ecmo_in_so2), o2=float(o.ecmo_o2_mlmin), co2=float(o.ecmo_co2_mlmin),
                             pre_failure=bool(i_f is None or o.name < i_f)))
        x['conservation'] = cons
        # C5 arm difference ingredients
        x['co2_removed_at_switch_off_mlmin'] = float(steps['sg_1'].ecmo_co2_mlmin)
        x['co2_removed_full_support_mlmin'] = float(steps['fs'].ecmo_co2_mlmin)
        x['dpaco2_off_5min'] = float(steps['off_5min'].paco2 - steps['sg_1'].paco2)
        x['dve_off_5min'] = float(steps['off_5min'].ve_lmin - steps['sg_1'].ve_lmin)
        x['ve_sg1'], x['ve_off5'] = float(steps['sg_1'].ve_lmin), float(steps['off_5min'].ve_lmin)
        x['vd_vt_sg1'] = float(steps['sg_1'].vd_vt_clin)
        x['rr_sg1'], x['vt_sg1'] = float(steps['sg_1'].rr), float(steps['sg_1'].vt_ml)
        x['paco2_fdo2_21'] = float(steps['fdo2_21'].paco2)
        # C6 oscillation (sweep steps): RR vs PaCO2
        sw = t[t.label.isin(['fdo2_21', 'sg_3', 'sg_2'])]
        x['osc_rr_sd'] = float(sw.rr.std())
        x['osc_corr_rr_paco2'] = float(np.corrcoef(sw.rr, sw.paco2)[0, 1]) if sw.rr.std() > 0 else None
        x['osc_corr_rr_paco2_lag1'] = float(np.corrcoef(sw.rr.iloc[1:].values, sw.paco2.iloc[:-1].values)[0, 1]) if sw.rr.std() > 0 else None
        x['osc_paco2_when_backup'] = float(sw[sw.rr <= 10.5].paco2.mean()) if (sw.rr <= 10.5).any() else None
        x['osc_paco2_when_spike'] = float(sw[sw.rr > 25].paco2.mean()) if (sw.rr > 25).any() else None
        # C7 per-criterion sustained first failure (min after switch-off)
        crit = {'rr_gt_28': off.rr > 28, 'rr_gt_30': off.rr > 30, 'rr_gt_35': off.rr > 35, 'paco2_gt_60': off.paco2 > 60,
                'ph_lt_7_25': off.ph < 7.25, 'pao2_lt_70': off.pao2 < 70}
        x['sustained_first_failure_min'] = {k: (None if first_run(v.tolist()) is None else float(off.m.iloc[first_run(v.tolist())]))
                                            for k, v in crit.items()}
        per.append(x)
    P = pd.DataFrame(per)
    J['per_patient'] = per
    S = {}
    for arm, g in P.groupby('arm'):
        S[arm] = dict(
            C1=dict(paco2_rises_each_sweep_step=int(g.paco2_rises_each_sweep_step.sum()), n=len(g),
                    rr_rises_off=int(g.rr_rises_off.sum()), ph_falls_off=int(g.ph_falls_off.sum())),
            C2=dict(pao2_falls_each_fdo2_step=int(g.pao2_falls_each_fdo2_step.sum()),
                    o2_transfer_falls_each_fdo2_step=int(g.o2_transfer_falls_each_fdo2_step.sum()),
                    co2_transfer_falls_each_sweep_step=int(g.co2_transfer_falls_each_sweep_step.sum())),
            C3={v: [float(min(rr[v][0] for rr in g.ranges)), float(max(rr[v][1] for rr in g.ranges))] for v in VITALS},
            C4=dict(max_abs_dpo2_pre_failure=float(max(abs(c['dpo2']) for cs in g.conservation for c in cs if c['pre_failure'])),
                    max_abs_dpco2_pre_failure=float(max(abs(c['dpco2']) for cs in g.conservation for c in cs if c['pre_failure'])),
                    max_abs_o2_pre_failure=float(max(abs(c['o2']) for cs in g.conservation for c in cs if c['pre_failure'])),
                    max_abs_co2_pre_failure=float(max(abs(c['co2']) for cs in g.conservation for c in cs if c['pre_failure']))),
            C5=dict(co2_removed_at_switch_off_median=float(g.co2_removed_at_switch_off_mlmin.median()),
                    co2_removed_full_support_median=float(g.co2_removed_full_support_mlmin.median()),
                    dpaco2_off_median=float(g.dpaco2_off_5min.median()), dve_off_median=float(g.dve_off_5min.median()),
                    ve_sg1_median=float(g.ve_sg1.median()), vd_vt_sg1_median=float(g.vd_vt_sg1.median()),
                    rr_sg1_median=float(g.rr_sg1.median()), vt_sg1_median=float(g.vt_sg1.median()),
                    paco2_fdo2_21_median=float(g.paco2_fdo2_21.median()),
                    ventilatory_response_L_min_per_mmHg=float((g.dve_off_5min / g.dpaco2_off_5min).median())),
        )
    J['summary'] = S
    json.dump(J, open(OUT, 'w'), indent=1, default=float)
    for arm, s in S.items():
        print(f'===== {arm}')
        for k, v in s.items():
            print(f'  {k}: {json.dumps(v, default=float)}')
    print('\nper patient (arm, sev, COPD | dPaCO2 per sweep step | CO2 removed at 1 L/min | dPaCO2 / dVE at off | VE, VD/VT at 1 L/min | osc corr RR-PaCO2, PaCO2 backup vs spike | sustained first failure)')
    for x in per:
        sf = {k: v for k, v in x['sustained_first_failure_min'].items() if v is not None}
        print(f"  {x['pid']} {x['arm']:11s} {x['sev']:.2f} {x['copd']} | {x['dpaco2_steps']} | {x['co2_removed_at_switch_off_mlmin']:6.1f} | "
              f"{x['dpaco2_off_5min']:+5.2f} / {x['dve_off_5min']:+5.2f} | {x['ve_sg1']:.2f}, {x['vd_vt_sg1']:.2f} | "
              f"{x['osc_corr_rr_paco2'] if x['osc_corr_rr_paco2'] is None else round(x['osc_corr_rr_paco2'], 2)}, "
              f"{x['osc_paco2_when_backup'] if x['osc_paco2_when_backup'] is None else round(x['osc_paco2_when_backup'], 2)} vs "
              f"{x['osc_paco2_when_spike'] if x['osc_paco2_when_spike'] is None else round(x['osc_paco2_when_spike'], 2)} | {sf}")


if __name__ == '__main__':
    main()
