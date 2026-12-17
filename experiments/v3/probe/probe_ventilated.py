#!/usr/bin/env python3
"""
Phase 1a probe (2026-10-23): ventilated patients on Pulse 4.4.0's ECMO device, ELSO protocol.

User decision after Phase 0: v3 adds mechanical ventilation (to match the ventilated clinical cohorts) and keeps the ELSO
protocol only. This probe asks whether ventilated Pulse patients can fail on CO2, pH, RR or effort when sweep is
withdrawn, which v2.2 (spontaneous, unassisted) never did.

Ventilator (sources in experiments/v2/evidence/refs/src_2026-10-23/; see FACTS section 8):
  CPAP with pressure support 10 cmH2O   Lazzari 2022 Table 1: pressure support median 10 cmH2O in both cohorts
  PEEP 10 cmH2O                         ELSO Table 5 intubated readiness "PEEP <= 10"; Lazzari clinical cohort median 10
  FiO2 0.60                             Lazzari clinical cohort: "ventilator FiO2 was increased to 0.6" for the weaning
                                        test; ECMO-Free Phase 2 raises FiO2 to 0.60; ELSO Table 5 "FiO2 consistently <= 60%"
  slope 0.2 s                           Kitware HowTo_MechanicalVentilator.py (MODELLING CHOICE)
  connected after the 120 s stabilisation, then 600 s settle and 120 s baseline (mirrors v2.2's FiO2 settle)
Oxygenator and protocol: as probe_pulse440.py (Kitware Quadrox PLS settings; ELSO FdO2 wean, sweep 4-3-2-1-0, 125 min).
Effort: each 30-s log window ends with 15 s sampled every 0.1 s; IntrapleuralPressure swing (max - min) stands in for the
oesophageal pressure swing (delta Pes) of Lazzari's effort criterion; AirwayPressure max is the peak pressure.

Patients: the 4 v2.2 replay patients (exact profiles) and 3 StandardMale patients at ARDS severity 0.5 / 0.7 / 0.9
(both lungs), to see whether ventilatory failure appears at all at higher injury (v2.2 capped severity at 0.40).
Run: PYTHONPATH=~/pulse-install-4.4.0/bin:~/pulse-install-4.4.0/python ~/pulse440/venv/bin/python probe_ventilated.py
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_pulse440 as base  # noqa: E402  helpers: import_pulse, load_generator, profile_for, requests, P, CSV

VENT = dict(pressure_support_cmh2o=10.0, peep_cmh2o=10.0, fio2=0.60, slope_s=0.2)
# Modes after the Phase 1a diagnostics (vent_mode_check.py, cpap_cycle_check.py):
#   cpap_default  CPAP/PS with Pulse's default respiratory-model cycling (rapid shallow breathing even when healthy)
#   cpap5         CPAP/PS with expiration cycle flow 5 L/min (MODELLING CHOICE; 10-20 L/min gave apnoea)
#   pcac          pressure control, assisted: peak 20 cmH2O = 10 above PEEP 10 and backup RR 10 (ELSO Table 3, CESAR),
#                 inspiratory period 1.0 s (Kitware HowTo_MechanicalVentilator.py; MODELLING CHOICE)
MODES = ('cpap_default', 'cpap5', 'pcac')
REPLAY = ['VV_3256', 'VV_4217', 'VV_4593', 'VV_1534']
STANDARD = [('STD_M_0.5', 0.5), ('STD_M_0.7', 0.7), ('STD_M_0.9', 0.9)]
LOG_S, DENSE_S, DENSE_DT = 30, 15, 0.1


def extra_requests():
    U = base.U
    phys = base.SEDataRequest.create_physiology_request
    cm = U.PressureUnit.cmH2O
    return [('ppl', phys('IntrapleuralPressure', unit=cm)), ('paw', phys('AirwayPressure', unit=cm)),
            ('tmp', phys('TransMusclePressure', unit=cm)), ('vd_vt_clin', phys('ClinicalPhysiologicDeadSpaceTidalVolumeRatio'))]


def run(spec):
    kind, ident, sev, root, out, mode, ti = spec
    base.import_pulse(root)
    os.chdir(os.path.join(root, 'bin'))
    from pulse.cdm.mechanical_ventilator_actions import SEMechanicalVentilatorContinuousPositiveAirwayPressure as CPAP
    from pulse.cdm.mechanical_ventilator_actions import SEMechanicalVentilatorPressureControl as PCV, \
        eMechanicalVentilator_PressureControlMode as PCMode
    from pulse.cdm.mechanical_ventilator import eSwitch
    U = base.U
    names0, _ = base.requests()
    ex = extra_requests()
    names = names0 + [k for k, _ in ex]
    # same requests as the Phase 0 probe, with the extra respiratory ones appended
    _, drm0 = base.requests()
    drm = base.SEDataRequestManager(list(drm0.get_data_requests()) + [r for _, r in ex])

    eng = base.PulseEngine()
    eng.set_log_filename(os.path.join(out, f"{ident}_{mode}{'' if ti == 1.0 else f'_ti{ti:g}'}_engine.log"))
    eng.log_to_console(False)
    pc = base.SEPatientConfiguration()
    pc.set_data_root_dir(os.path.join(root, 'bin') + '/')
    cond = pc.get_conditions()
    ards = cond.get_acute_respiratory_distress_syndrome()
    if kind == 'replay':
        G = base.load_generator()
        d = pd.read_csv(base.CSV, low_memory=False).set_index('patient_id')
        prof, left, right = base.profile_for(G, ident, d.loc[ident])
        p = pc.get_patient()
        p.set_name(ident)
        p.set_sex(base.eSex.Male if prof.sex == 'male' else base.eSex.Female)
        p.get_age().set_value(prof.age, U.TimeUnit.yr)
        p.get_weight().set_value(prof.weight, U.MassUnit.kg)
        p.get_height().set_value(prof.height, U.LengthUnit.cm)
        if prof.has_copd:
            copd = cond.get_chronic_obstructive_pulmonary_disease()
            copd.get_bronchitis_severity().set_value(0.2)
            copd.get_emphysema_severity(base.eLungCompartment.LeftLung).set_value(0.3)
            copd.get_emphysema_severity(base.eLungCompartment.RightLung).set_value(0.3)
        if prof.has_pulmonary_fibrosis:
            cond.get_pulmonary_fibrosis().get_severity().set_value(0.2)
    else:
        pc.set_patient_file('./patients/StandardMale.json')
        left = right = sev
    ards.get_severity(base.eLungCompartment.LeftLung).set_value(left)
    ards.get_severity(base.eLungCompartment.RightLung).set_value(right)
    t_wall = time.time()
    if not eng.initialize_engine(pc, drm):
        return dict(id=ident, error='initialize_engine failed')

    rows = []

    def pull():
        r = eng.pull_data()
        return {'t_s': float(r[0]), **{k: float(r[i + 1]) for i, k in enumerate(names)}}

    def adv(seconds, label):
        for _ in range(int(round(seconds / LOG_S))):
            if not eng.advance_time_s(LOG_S - DENSE_S):
                raise RuntimeError(f'{ident}: advance failed in {label}')
            dense = []
            for _ in range(int(round(DENSE_S / DENSE_DT))):
                if not eng.advance_time_s(DENSE_DT):
                    raise RuntimeError(f'{ident}: advance failed in {label}')
                dense.append(pull())
            row = dense[-1]
            ppl = np.array([x['ppl'] for x in dense]); paw = np.array([x['paw'] for x in dense])
            row.update(label=label, ppl_swing=float(ppl.max() - ppl.min()), ppl_min=float(ppl.min()), ppl_max=float(ppl.max()),
                       paw_max=float(paw.max()), paw_min=float(paw.min()))
            rows.append(row)

    adv(120, 'stabilize')
    if mode == 'pcac':
        vent = PCV()
        vent.set_connection(eSwitch.On)
        vent.set_mode(PCMode.AssistedControl)
        vent.get_fraction_inspired_oxygen().set_value(VENT['fio2'])
        vent.get_inspiratory_pressure().set_value(VENT['peep_cmh2o'] + 10.0, U.PressureUnit.cmH2O)
        vent.get_positive_end_expired_pressure().set_value(VENT['peep_cmh2o'], U.PressureUnit.cmH2O)
        vent.get_respiration_rate().set_value(10.0, U.FrequencyUnit.Per_min)
        vent.get_inspiratory_period().set_value(ti, U.TimeUnit.s)
        vent.get_slope().set_value(0.1, U.TimeUnit.s)
    else:
        vent = CPAP()
        vent.set_connection(eSwitch.On)
        vent.get_fraction_inspired_oxygen().set_value(VENT['fio2'])
        vent.get_delta_pressure_support().set_value(VENT['pressure_support_cmh2o'], U.PressureUnit.cmH2O)
        vent.get_positive_end_expired_pressure().set_value(VENT['peep_cmh2o'], U.PressureUnit.cmH2O)
        vent.get_slope().set_value(VENT['slope_s'], U.TimeUnit.s)
        if mode == 'cpap5':
            vent.get_expiration_cycle_flow().set_value(5.0, U.VolumePerTimeUnit.L_Per_min)
    if eng.process_actions([vent]) is False:
        raise RuntimeError('ventilator action failed')
    adv(600, 'vent_settle')
    adv(120, 'baseline')

    cfg = base.ECMOCfg(); s = cfg.get_settings()
    s.set_inlet_location(base.eCannula.InferiorVenaCava); s.set_outlet_location(base.eCannula.RightAtrium)
    s.get_pump_flow().set_value(base.P['flow_L_min'], U.VolumePerTimeUnit.L_Per_min)
    s.get_sweep_gas_flow().set_value(base.P['sweep_full_L_min'], U.VolumePerTimeUnit.L_Per_min)
    s.get_fraction_of_inspired_oxygen().set_value(1.0)
    s.get_oxygen_membrane_diffusing_capacity().set_value(0.53, U.VolumePerTimePressureUnit.mL_Per_min_mmHg)
    s.get_carbon_dioxide_membrane_diffusing_capacity().set_value(14.0, U.VolumePerTimePressureUnit.mL_Per_min_mmHg)
    s.get_supply_pressure().set_value(0.0, U.PressureUnit.mmHg)
    s.get_infuser_rate().set_value(0.0, U.VolumePerTimeUnit.mL_Per_s)
    s.get_oxygenator_liquid_volume().set_value(250, U.VolumeUnit.mL)
    eng.process_actions([cfg])
    step_s = base.P['step_min'] * 60
    adv(step_s, 'fs')
    for f in base.P['fdo2_steps']:
        s.get_fraction_of_inspired_oxygen().set_value(f); eng.process_actions([cfg]); adv(step_s, f'fdo2_{int(round(f * 100))}')
    for L in base.P['sweep_steps_L_min']:
        s.get_sweep_gas_flow().set_value(L, U.VolumePerTimeUnit.L_Per_min); eng.process_actions([cfg]); adv(step_s, f'sg_{L:g}')
    s.get_sweep_gas_flow().set_value(0.0, U.VolumePerTimeUnit.L_Per_min); eng.process_actions([cfg])
    adv(base.P['offsweep_readings_min'][-1] * 60, 'off')
    ts = pd.DataFrame(rows)
    ts.insert(0, 'id', ident)
    tag = mode if (mode != 'pcac' or ti == 1.0) else f'{mode}_ti{ti:g}'
    ts.to_csv(os.path.join(out, f'{ident}_{tag}_vent_timeseries.csv'), index=False)
    return dict(id=ident, mode=mode, ti=ti, tag=tag, kind=kind, entry=(left, right), wall_s=time.time() - t_wall)


def criteria(r):
    """Which published-style criteria fail at one reading (True = fails)."""
    return {'pao2_lt_70': r.pao2 < 70, 'ph_lt_7_25': r.ph < 7.25, 'rr_gt_28': r.rr > 28, 'rr_gt_30': r.rr > 30,
            'rr_gt_35': r.rr > 35, 'paco2_gt_60': r.paco2 > 60, 'ph_lt_7_30': r.ph < 7.30, 'spo2_lt_88': r.spo2 < 0.88,
            'effort_ppl_swing_gt_15': r.ppl_swing > 15}


def summarise(ts):
    def last(lab):
        return ts[ts.label == lab].iloc[-1]
    off = ts[ts.label == 'off'].reset_index(drop=True)
    t0 = off.t_s.iloc[0] - LOG_S
    pick = lambda m: off.iloc[(off.t_s - (t0 + m * 60)).abs().argmin()]
    keys = ['baseline', 'fs', 'fdo2_21', 'sg_3', 'sg_1']
    R = {k: last(k) for k in keys}
    R.update({f'off_{m}': pick(m) for m in base.P['offsweep_readings_min']})
    cols = ['pao2', 'paco2', 'ph', 'rr', 'spo2', 'hr', 'map', 'vt_ml', 've_lmin', 'etco2', 'vd_vt_clin', 'ppl_swing', 'paw_max',
            'ecmo_o2_mlmin', 'ecmo_co2_mlmin']
    table = {k: {c: float(v[c]) for c in cols} for k, v in R.items()}
    fails = {k: {c: bool(x) for c, x in criteria(v).items()} for k, v in R.items() if k.startswith('off_')}
    any_off = {c: bool(any(fails[k][c] for k in fails)) for c in next(iter(fails.values()))}
    f = R['off_125']
    labels = dict(elso=int(not (f.pao2 < 70 or f.ph < 7.25 or f.rr > 28)),
                  lazzari=int(not (f.pao2 < 70 or f.ph <= 7.25 or f.rr > 30 or f.paco2 > 60 or f.ppl_swing > 15)))
    return dict(readings=table, fails_at_off_readings=fails, any_off_reading=any_off, labels_125=labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pulse-root', default=os.path.expanduser('~/pulse-install-4.4.0'))
    ap.add_argument('--out', default=os.path.join(HERE, 'out_vent'))
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--mode', choices=MODES, default='cpap_default')
    ap.add_argument('--ti', type=float, default=1.0, help='pcac inspiratory period, s')
    ap.add_argument('--replay-only', action='store_true')
    a = ap.parse_args()
    tag = a.mode if (a.mode != 'pcac' or a.ti == 1.0) else f'{a.mode}_ti{a.ti:g}'
    os.makedirs(a.out, exist_ok=True)
    specs = [('replay', pid, None, a.pulse_root, a.out, a.mode, a.ti) for pid in REPLAY] + \
            ([] if a.replay_only else [('standard', name, sev, a.pulse_root, a.out, a.mode, a.ti) for name, sev in STANDARD])
    mp.set_start_method('spawn', force=True)
    with mp.Pool(a.workers) as pool:
        runs = pool.map(run, specs)
    summary = dict(script='experiments/v3/probe/probe_ventilated.py', mode=a.mode, ti=a.ti, tag=tag, ventilator=VENT, protocol=base.P, runs={})
    for r in runs:
        if 'error' in r:
            summary['runs'][r['id']] = r
            continue
        ts = pd.read_csv(os.path.join(a.out, f"{r['id']}_{tag}_vent_timeseries.csv"))
        summary['runs'][r['id']] = dict(run=r, **summarise(ts))
    json.dump(summary, open(os.path.join(a.out, f'probe_ventilated_summary_{tag}.json'), 'w'), indent=1, default=float)
    for k, v in summary['runs'].items():
        if 'error' in v:
            print(k, v['error']); continue
        R = v['readings']
        print(f"\n=== {k} entry {v['run']['entry']} wall {v['run']['wall_s']:.0f} s | labels ELSO {v['labels_125']['elso']} Lazzari {v['labels_125']['lazzari']}")
        for key in ('baseline', 'fs', 'fdo2_21', 'sg_1', 'off_5', 'off_125'):
            x = R[key]
            print(f"  {key:9s} PaO2 {x['pao2']:6.1f} PaCO2 {x['paco2']:5.1f} pH {x['ph']:.3f} RR {x['rr']:5.1f} SpO2 {x['spo2']:.3f}"
                  f" VT {x['vt_ml']:5.0f} VE {x['ve_lmin']:5.2f} EtCO2 {x['etco2']:5.1f} VdVt {x['vd_vt_clin']:.2f}"
                  f" Ppl swing {x['ppl_swing']:5.1f} Paw max {x['paw_max']:5.1f} ECMO O2/CO2 {x['ecmo_o2_mlmin']:6.1f}/{x['ecmo_co2_mlmin']:6.1f}")
        print('  any off-sweep reading fails:', {c: b for c, b in v['any_off_reading'].items() if b} or 'none')


if __name__ == '__main__':
    main()
