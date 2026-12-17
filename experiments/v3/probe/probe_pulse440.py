#!/usr/bin/env python3
"""
Phase 0 probe for a v3 generator on Pulse 4.4.0's ECMO device model (go / no-go before any port).

Replays the four v2.2 replay patients (FACTS section 2: VV_3256 and VV_4217 closest to 70 mmHg without / with COPD,
VV_4593 highest and VV_1534 lowest entry severity) through the v2.2 ELSO protocol, but with the oxygenator driven by
Pulse 4.4.0's own device (pump flow, sweep gas flow, FdO2) instead of v2.2's prescribed outlet gas (Eq. (1)-(2)).
Everything is logged every LOG_S seconds so settling can be measured within each step.

Questions (Phase 0 of the v3 plan, 2026-10-23):
  Q1 zero sweep: with sweep 0, do membrane O2 and CO2 transfer go to 0 and outlet SO2 equal inlet SO2?
  Q2 direction and size: PaCO2 / RR / pH across the sweep wean; PaO2 across the FdO2 wean; compare with v2.2 rows
  Q3 FdO2 -> PaCO2 cross-effect at full sweep (v2.2: +0.32 mmHg median; Ukita et al.: 2-3 mmHg decrease)
  Q4 settling: drift over the last 60 s of each step and between the 5- and 125-min off-sweep readings
  Q5 labels: ELSO step-4 rule at 125 min after switch-off, against the v2.2 label
  Q6 cost: wall seconds per patient (v2.2 on 4.3.2: ~1,000 s per patient on the cloud box)

Inputs: the frozen v2.2 generator (profiles and entry severities regenerated from the seeds, asserted equal to the
CSV), data/vv_ecmo_pulse_v22_5000.csv, a Pulse 4.4.0 install (--pulse-root).
Outputs (--out): <id>_timeseries.csv per patient, probe_summary.json, probe.log.
Modelling choices are marked MODELLING CHOICE. This probe does not touch the dataset of record or the paper.

Run: <python3.12 with Pulse 4.4.0 bindings> experiments/v3/probe/probe_pulse440.py --pulse-root ~/pulse-install-4.4.0
"""
import argparse
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
CSV = os.path.join(REPO, 'data', 'vv_ecmo_pulse_v22_5000.csv')
GENERATOR = os.path.join(REPO, 'simulations', 'generate_labeled_dataset.v22_cad1829b.py')
PATIENTS = ['VV_3256', 'VV_4217', 'VV_4593', 'VV_1534']
SEED0 = 20261010
RETIRE = {'fast': 0.37, 'medium': 0.12, 'slow': -0.18}          # v2.2 calibration (FACTS section 2)

# v2.2 protocol (ELSO_DEFAULTS as frozen in cad1829b), unchanged except the device
P = dict(patient_fio2=0.30, fio2_settle_s=600, step_min=5.0, flow_L_min=4.0, sweep_full_L_min=4.0,
         fdo2_steps=(0.8, 0.6, 0.4, 0.21), sweep_steps_L_min=(3.0, 2.0, 1.0),
         offsweep_readings_min=(5, 20, 35, 65, 125))
LOG_S = 30


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def load_generator():
    """Import the frozen v2.2 generator only for its profile code (its Pulse 4.3.2 imports fail under 4.4.0)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('gen_v22', GENERATOR)
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    return G


def profile_for(G, pid, row):
    idx = int(pid[3:]) - 1
    random.seed(SEED0 + idx)
    np.random.seed(SEED0 + idx)
    prof = G.generate_patient_profile(pid, pulse_valid=True)
    left, right = G._entry_severity(prof, 'frozen', RETIRE, None)
    chk = dict(age=(prof.age, row.age), weight=(prof.weight, row.weight), height=(prof.height, row.height),
               sex=(1 if prof.sex == 'male' else 0, row.sex), copd=(int(prof.has_copd), row.has_copd),
               fibrosis=(int(prof.has_pulmonary_fibrosis), row.has_pulmonary_fibrosis),
               left=(left, row.entry_ards_severity_left), right=(right, row.entry_ards_severity_right))
    bad = {k: v for k, v in chk.items() if abs(float(v[0]) - float(v[1])) > 1e-9}
    assert not bad, f'{pid}: profile does not reproduce the CSV: {bad}'
    return prof, left, right


# --------------------------------------------------------------------------------------------- engine side
def import_pulse(root):
    # The user's shell exports PYTHONPATH to the 4.3.2 install, and the 4.4.0 'pulse' folder has no __init__.py, so a
    # 4.3.2 regular package would win over the 4.4.0 namespace package: drop every other Pulse install from sys.path.
    root = os.path.realpath(root)
    sys.path[:] = [p for p in sys.path if not ('pulse-install' in p and not os.path.realpath(p or '.').startswith(root))]
    for p in (os.path.join(root, 'bin'), os.path.join(root, 'python')):
        if p not in sys.path:
            sys.path.insert(0, p)
    global PulseEngine, SEPatientConfiguration, eSex, U, SEDataRequest, SEDataRequestManager, eLungCompartment
    global SEChangeEnvironmentalConditions, ECMOCfg, eCannula, PyPulse
    from pulse.engine.PulseEngine import PulseEngine
    from pulse.cdm.patient import SEPatientConfiguration, eSex
    import pulse.cdm.scalars as U
    from pulse.cdm.engine import SEDataRequest, SEDataRequestManager
    from pulse.cdm.physiology import eLungCompartment
    from pulse.cdm.environment_actions import SEChangeEnvironmentalConditions
    from pulse.cdm.extracorporeal_membrane_oxygenation_device_actions import \
        SEExtracorporealMembraneOxygenationDeviceConfiguration as ECMOCfg
    from pulse.cdm.extracorporeal_membrane_oxygenation_device import \
        eExtracorporealMembraneOxygenationDevice_CannulationLocation as eCannula
    import PyPulse
    import pulse.cdm.engine as _e
    assert os.path.realpath(_e.__file__).startswith(root), f'wrong Pulse python package loaded: {_e.__file__}'
    assert os.path.realpath(PyPulse.__file__).startswith(root), f'wrong PyPulse loaded: {PyPulse.__file__}'


def requests():
    phys = SEDataRequest.create_physiology_request
    dev = SEDataRequest.create_extracorporeal_membrane_oxygenation_device_request
    liq = SEDataRequest.create_liquid_compartment_substance_request
    mmHg, Lmin, mLmin = U.PressureUnit.mmHg, U.VolumePerTimeUnit.L_Per_min, U.VolumePerTimeUnit.mL_Per_min
    inp, outp = 'ExtracorporealMembraneOxygenationDeviceInletProbe', 'ExtracorporealMembraneOxygenationDeviceOutletProbe'
    gasc = 'ExtracorporealMembraneOxygenationDeviceOxygenatorGas'
    gas = SEDataRequest.create_gas_compartment_substance_request
    R = [('hr', phys('HeartRate', unit=U.FrequencyUnit.Per_min)),
         ('map', phys('MeanArterialPressure', unit=mmHg)),
         ('sbp', phys('SystolicArterialPressure', unit=mmHg)),
         ('co', phys('CardiacOutput', unit=Lmin)),
         ('spo2', phys('OxygenSaturation')),
         ('pao2', phys('ArterialOxygenPressure', unit=mmHg)),
         ('paco2', phys('ArterialCarbonDioxidePressure', unit=mmHg)),
         ('pvo2', phys('VenousOxygenPressure', unit=mmHg)),
         ('pvco2', phys('VenousCarbonDioxidePressure', unit=mmHg)),
         ('ph', phys('BloodPH')),
         ('rr', phys('RespirationRate', unit=U.FrequencyUnit.Per_min)),
         ('vt_ml', phys('TidalVolume', unit=U.VolumeUnit.mL)),
         ('ve_lmin', phys('TotalPulmonaryVentilation', unit=Lmin)),
         ('etco2', phys('EndTidalCarbonDioxidePressure', unit=mmHg)),
         ('vd_vt', phys('PhysiologicDeadSpaceTidalVolumeRatio')),
         ('pmus_cmh2o', phys('RespiratoryMusclePressure', unit=U.PressureUnit.cmH2O)),
         ('blood_volume_ml', phys('BloodVolume', unit=U.VolumeUnit.mL)),
         ('fio2_readback', SEDataRequest.create_gas_compartment_substance_request('Ambient', 'Oxygen', 'VolumeFraction')),
         ('ecmo_flow_lmin', dev('BloodFlow', unit=Lmin)),
         ('ecmo_sweep_lmin', dev('SweepGasFlow', unit=Lmin)),
         ('ecmo_in_so2', dev('InletOxygenSaturation')),
         ('ecmo_out_so2', dev('OutletOxygenSaturation')),
         ('ecmo_o2_mlmin', dev('MembraneLungOxygenContribution', unit=mLmin)),
         ('ecmo_co2_mlmin', dev('MembraneLungCarbonDioxideContribution', unit=mLmin)),
         ('in_po2', liq(inp, 'Oxygen', 'PartialPressure', unit=mmHg)),
         ('in_pco2', liq(inp, 'CarbonDioxide', 'PartialPressure', unit=mmHg)),
         ('out_po2', liq(outp, 'Oxygen', 'PartialPressure', unit=mmHg)),
         ('out_pco2', liq(outp, 'CarbonDioxide', 'PartialPressure', unit=mmHg)),
         ('gas_po2', gas(gasc, 'Oxygen', 'PartialPressure', unit=mmHg)),
         ('gas_pco2', gas(gasc, 'CarbonDioxide', 'PartialPressure', unit=mmHg)),
         ('gas_volume_ml', SEDataRequest.create_gas_compartment_request(gasc, 'Volume', unit=U.VolumeUnit.mL)),
         ('gas_inflow_lmin', SEDataRequest.create_gas_compartment_request(gasc, 'InFlow', unit=Lmin)),
         ('gas_outflow_lmin', SEDataRequest.create_gas_compartment_request(gasc, 'OutFlow', unit=Lmin))]
    return [k for k, _ in R], SEDataRequestManager([r for _, r in R])


def run_patient(args_tuple):
    pid, root, out, log_s = args_tuple
    import_pulse(root)
    os.chdir(os.path.join(root, 'bin'))
    G = load_generator()
    d = pd.read_csv(CSV, low_memory=False).set_index('patient_id')
    prof, left, right = profile_for(G, pid, d.loc[pid])
    names, drm = requests()
    t_wall = time.time()
    rows, events = [], []

    def must(ok, what):
        if ok is not True:
            raise RuntimeError(f'{pid}: Pulse call failed: {what}')

    eng = PulseEngine()
    eng.set_log_filename(os.path.join(out, f'{pid}_engine.log'))
    eng.log_to_console(False)
    pc = SEPatientConfiguration()
    pc.set_data_root_dir(os.path.join(root, 'bin') + '/')
    p = pc.get_patient()
    p.set_name(pid)
    p.set_sex(eSex.Male if prof.sex == 'male' else eSex.Female)
    p.get_age().set_value(prof.age, U.TimeUnit.yr)
    p.get_weight().set_value(prof.weight, U.MassUnit.kg)
    p.get_height().set_value(prof.height, U.LengthUnit.cm)
    cond = pc.get_conditions()
    ards = cond.get_acute_respiratory_distress_syndrome()
    ards.get_severity(eLungCompartment.LeftLung).set_value(left)
    ards.get_severity(eLungCompartment.RightLung).set_value(right)
    if prof.has_copd:   # v2.2 severities (Kitware 4.3.2 examples; MODELLING CHOICE carried over)
        copd = cond.get_chronic_obstructive_pulmonary_disease()
        copd.get_bronchitis_severity().set_value(0.2)
        copd.get_emphysema_severity(eLungCompartment.LeftLung).set_value(0.3)
        copd.get_emphysema_severity(eLungCompartment.RightLung).set_value(0.3)
    if prof.has_pulmonary_fibrosis:
        cond.get_pulmonary_fibrosis().get_severity().set_value(0.2)
    must(eng.initialize_engine(pc, drm), 'initialize_engine')
    t_init = time.time() - t_wall

    def log(phase, label):
        r = eng.pull_data()
        row = dict(t_s=float(r[0]), phase=phase, label=label)
        row.update({k: float(r[i + 1]) for i, k in enumerate(names)})
        rows.append(row)

    def adv(seconds, phase, label):
        n = int(round(seconds / log_s))
        for _ in range(n):
            must(eng.advance_time_s(log_s), f'advance_time_s during {label}')
            log(phase, label)

    def act(action, what):
        # PulseEngine.process_actions returns None on success and False only if the engine is not ready
        # (4.4.0 python API), so a dropped action is caught by the read-backs checked in analyse().
        if eng.process_actions([action]) is False:
            raise RuntimeError(f'{pid}: Pulse call failed: {what}')
        events.append(dict(t_s=float(eng.pull_data()[0]), action=what))

    # pre-ECMO, as v2.2: 120 s stabilisation, FiO2 0.30 via the ambient gas, 600 s settle, baseline
    adv(120, 'stabilize', 'stabilize')
    env = SEChangeEnvironmentalConditions()
    ec = env.get_environmental_conditions()
    ec.remove_ambient_gasses()
    ec.get_ambient_gas('Nitrogen').get_fraction_amount().set_value(1.0 - P['patient_fio2'] - 4.0e-4)
    ec.get_ambient_gas('Oxygen').get_fraction_amount().set_value(P['patient_fio2'])
    ec.get_ambient_gas('CarbonDioxide').get_fraction_amount().set_value(4.0e-4)
    act(env, 'FiO2 0.30')
    adv(P['fio2_settle_s'], 'fio2_settle', 'fio2_settle')
    adv(120, 'baseline', 'baseline')

    # device: the oxygenator of Kitware's own Schmidt 2013 digital-twin study (REL_4_4_0
    # src/python/pulse/study/ECMO_analysis/SchmidtEtAlDigitalTwins.py lines 99-111, "Quadrox PLS specs"): drain the
    # IVC, return to the RA; diffusing capacities O2 0.53 and CO2 14.0 mL/min/mmHg; oxygenator liquid 250 mL and gas
    # 215 mL; supply pressure 0 mmHg. Pulse's own defaults (5 and 10 mL/s/mmHg) gave circuit PO2 > 5,000 mmHg in the
    # smoke test. No infusion; other circuit volumes and resistances at the engine baselines (MODELLING CHOICE).
    cfg = ECMOCfg()
    s = cfg.get_settings()
    s.set_inlet_location(eCannula.InferiorVenaCava)
    s.set_outlet_location(eCannula.RightAtrium)
    s.get_pump_flow().set_value(P['flow_L_min'], U.VolumePerTimeUnit.L_Per_min)
    s.get_sweep_gas_flow().set_value(P['sweep_full_L_min'], U.VolumePerTimeUnit.L_Per_min)
    s.get_fraction_of_inspired_oxygen().set_value(1.0)
    s.get_oxygen_membrane_diffusing_capacity().set_value(0.53, U.VolumePerTimePressureUnit.mL_Per_min_mmHg)
    s.get_carbon_dioxide_membrane_diffusing_capacity().set_value(14.0, U.VolumePerTimePressureUnit.mL_Per_min_mmHg)
    s.get_supply_pressure().set_value(0.0, U.PressureUnit.mmHg)
    s.get_oxygenator_liquid_volume().set_value(250, U.VolumeUnit.mL)
    s.get_oxygenator_gas_volume().set_value(215, U.VolumeUnit.mL)
    s.get_infuser_rate().set_value(0.0, U.VolumePerTimeUnit.mL_Per_s)
    act(cfg, 'attach: flow 4.0, sweep 4.0, FdO2 1.0')
    step_s = P['step_min'] * 60
    adv(step_s, 'full_support', 'fs')
    for f in P['fdo2_steps']:
        s.get_fraction_of_inspired_oxygen().set_value(f)
        act(cfg, f'FdO2 {f}')
        adv(step_s, 'fdo2', f'fdo2_{int(round(f * 100))}')
    for L in P['sweep_steps_L_min']:
        s.get_sweep_gas_flow().set_value(L, U.VolumePerTimeUnit.L_Per_min)
        act(cfg, f'sweep {L}')
        adv(step_s, 'sweep', f'sg_{L:g}')
    s.get_sweep_gas_flow().set_value(0.0, U.VolumePerTimeUnit.L_Per_min)
    act(cfg, 'sweep 0')
    adv(P['offsweep_readings_min'][-1] * 60, 'off_sweep', 'off')
    wall = time.time() - t_wall
    ts = pd.DataFrame(rows)
    ts.insert(0, 'patient_id', pid)
    ts.to_csv(os.path.join(out, f'{pid}_timeseries.csv'), index=False)
    return dict(patient_id=pid, wall_s=wall, init_s=t_init, events=events, entry=(left, right),
                profile=dict(sex=prof.sex, age=prof.age, weight=prof.weight, height=prof.height,
                             copd=bool(prof.has_copd), fibrosis=bool(prof.has_pulmonary_fibrosis)),
                pulse_version=getattr(PyPulse, '__version__', None))


# --------------------------------------------------------------------------------------------- analysis
def readings(ts):
    """End-of-step readings, labelled like the v2.2 columns, plus off-sweep readings at 5/20/35/65/125 min."""
    out = {}
    for lab, key in [('baseline', 'baseline'), ('fs', 'bf_4_0L'), ('fdo2_80', 'fdo2_80pct'), ('fdo2_60', 'fdo2_60pct'),
                     ('fdo2_40', 'fdo2_40pct'), ('fdo2_21', 'fdo2_21pct'), ('sg_3', 'sg_75pct'), ('sg_2', 'sg_50pct'),
                     ('sg_1', 'sg_25pct')]:
        out[key] = ts[ts.label == lab].iloc[-1]
    off = ts[ts.label == 'off']
    t0 = off.t_s.iloc[0] - LOG_S                                  # switch-off time
    for m, key in zip(P['offsweep_readings_min'], ['sg_0pct', 'trial_15min', 'trial_30min', 'trial_60min', 'trial_120min']):
        out[key] = off.iloc[(off.t_s - (t0 + m * 60)).abs().argmin()]
    return out


def settling(ts, var):
    """Change over the last 60 s of each step (absolute), per step label."""
    res = {}
    for lab, g in ts.groupby('label', sort=False):
        if len(g) < 3:
            continue
        res[lab] = float(g[var].iloc[-1] - g[var].iloc[-1 - int(60 / LOG_S)])
    return res


def analyse(pid, ts, v22):
    R = readings(ts)
    off = ts[ts.label == 'off'].copy()
    t0 = off.t_s.iloc[0] - LOG_S
    off['min_after'] = (off.t_s - t0) / 60
    a = {}
    # Q1 zero sweep
    a['Q1_zero_sweep'] = dict(
        o2_transfer_mlmin={m: float(off.iloc[(off.min_after - m).abs().argmin()].ecmo_o2_mlmin) for m in (0.5, 1, 2, 5, 20, 125)},
        co2_transfer_mlmin={m: float(off.iloc[(off.min_after - m).abs().argmin()].ecmo_co2_mlmin) for m in (0.5, 1, 2, 5, 20, 125)},
        max_abs_o2_after_5min=float(off[off.min_after >= 5].ecmo_o2_mlmin.abs().max()),
        max_abs_co2_after_5min=float(off[off.min_after >= 5].ecmo_co2_mlmin.abs().max()),
        out_minus_in_po2_125=float(R['trial_120min'].out_po2 - R['trial_120min'].in_po2),
        out_minus_in_pco2_125=float(R['trial_120min'].out_pco2 - R['trial_120min'].in_pco2),
        out_minus_in_so2_125=float(R['trial_120min'].ecmo_out_so2 - R['trial_120min'].ecmo_in_so2),
        sweep_readback_125=float(R['trial_120min'].ecmo_sweep_lmin),
        gas_side={m: dict(po2=float(off.iloc[(off.min_after - m).abs().argmin()].gas_po2), pco2=float(off.iloc[(off.min_after - m).abs().argmin()].gas_pco2),
                          volume_ml=float(off.iloc[(off.min_after - m).abs().argmin()].gas_volume_ml), inflow_lmin=float(off.iloc[(off.min_after - m).abs().argmin()].gas_inflow_lmin))
                  for m in (0.5, 5, 125)},
        gas_side_on_sweep=dict(po2=float(R['bf_4_0L'].gas_po2), pco2=float(R['bf_4_0L'].gas_pco2), volume_ml=float(R['bf_4_0L'].gas_volume_ml), inflow_lmin=float(R['bf_4_0L'].gas_inflow_lmin)),
        on_sweep_o2_transfer_full=float(R['bf_4_0L'].ecmo_o2_mlmin), on_sweep_co2_transfer_full=float(R['bf_4_0L'].ecmo_co2_mlmin))
    # Q2 direction and size, Q3 cross-effect, against the same patient in v2.2
    def both(key_a, key_b, var):
        return dict(p440=float(R[key_b][var] - R[key_a][var]), v22=float(v22[f'{key_b}_{var}'] - v22[f'{key_a}_{var}']))
    a['Q2_responses'] = dict(
        first_sweep_step_paco2=both('fdo2_21pct', 'sg_75pct', 'paco2'),
        full_sweep_to_off_paco2_5min=both('fdo2_21pct', 'sg_0pct', 'paco2'),
        full_sweep_to_off_rr_5min=both('fdo2_21pct', 'sg_0pct', 'rr'),
        fdo2_wean_pao2=both('bf_4_0L', 'fdo2_21pct', 'pao2'),
        flow4_full_support_pao2=dict(p440=float(R['bf_4_0L'].pao2), v22=float(v22['bf_4_0L_pao2'])),
        full_support_paco2=dict(p440=float(R['bf_4_0L'].paco2), v22=float(v22['bf_4_0L_paco2'])))
    a['Q3_fdo2_paco2'] = dict(full_to_021=both('bf_4_0L', 'fdo2_21pct', 'paco2'), full_to_040=both('bf_4_0L', 'fdo2_40pct', 'paco2'))
    # Q4 settling
    a['Q4_settling'] = dict(last60s_change={v: settling(ts[ts.label != 'off'], v) for v in ('paco2', 'pao2', 'rr', 'hr')},
                            off_5_to_125={v: float(R['trial_120min'][v] - R['sg_0pct'][v]) for v in ('paco2', 'pao2', 'rr', 'hr', 'ph')})
    # Q5 label
    f = R['trial_120min']
    a['Q5_label'] = dict(p440=dict(pao2=float(f.pao2), ph=float(f.ph), rr=float(f.rr), spo2=float(f.spo2), paco2=float(f.paco2),
                                   label=int(f.pao2 >= 70 and f.ph >= 7.25 and f.rr <= 28)),
                         v22=dict(pao2=float(v22.trial_120min_pao2), label=int(v22.weaning_success)))
    a['extra_outputs'] = {k: dict(full_support=float(R['bf_4_0L'][k]), off_125=float(f[k])) for k in
                          ('etco2', 'vd_vt', 'vt_ml', 've_lmin', 'pmus_cmh2o', 'blood_volume_ml', 'sbp')}
    # read-backs: every actuation must show up in the device's own outputs (strict actuation check)
    targets = [('bf_4_0L', 4.0), ('fdo2_21pct', 4.0), ('sg_75pct', 3.0), ('sg_50pct', 2.0), ('sg_25pct', 1.0),
               ('sg_0pct', 0.0), ('trial_120min', 0.0)]
    a['readback'] = dict(
        sweep={k: dict(target=t, read=float(R[k].ecmo_sweep_lmin)) for k, t in targets},
        flow={k: float(R[k].ecmo_flow_lmin) for k, _ in targets},
        sweep_ok=bool(all(abs(float(R[k].ecmo_sweep_lmin) - t) < 0.01 for k, t in targets)),
        flow_ok=bool(all(abs(float(R[k].ecmo_flow_lmin) - P['flow_L_min']) < 0.05 for k, _ in targets)),
        fio2_ok=bool(abs(float(R['baseline'].fio2_readback) - P['patient_fio2']) < 1e-6))
    a['blood_volume_change_at_attach_ml'] = float(R['bf_4_0L'].blood_volume_ml - R['baseline'].blood_volume_ml)
    a['fio2_readback'] = float(R['baseline'].fio2_readback)
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pulse-root', default=os.path.expanduser('~/pulse-install-4.4.0'))
    ap.add_argument('--patients', default=','.join(PATIENTS))
    ap.add_argument('--out', default=os.path.join(HERE, 'out'))
    ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    pids = a.patients.split(',')
    import multiprocessing as mp
    mp.set_start_method('spawn', force=True)
    with mp.Pool(min(a.workers, len(pids))) as pool:
        runs = pool.map(run_patient, [(pid, a.pulse_root, a.out, LOG_S) for pid in pids])
    d = pd.read_csv(CSV, low_memory=False).set_index('patient_id')
    summary = dict(script='experiments/v3/probe/probe_pulse440.py', protocol=P, log_s=LOG_S,
                   generator_sha256=sha(GENERATOR), csv_sha256=sha(CSV), pulse_root=a.pulse_root,
                   modelling_choices=['oxygenator of Kitware SchmidtEtAlDigitalTwins.py (Quadrox PLS): IVC -> RA, DL O2 0.53 / CO2 14.0 mL/min/mmHg, liquid 250 mL, gas 215 mL, supply pressure 0',
                                      'no infusion', 'other circuit volumes and resistances at engine baselines',
                                      'FdO2 < 1 blends in the ambient CO2 fraction (engine behaviour)'],
                   patients={})
    for r in runs:
        ts = pd.read_csv(os.path.join(a.out, f"{r['patient_id']}_timeseries.csv"))
        summary['patients'][r['patient_id']] = dict(run=r, analysis=analyse(r['patient_id'], ts, d.loc[r['patient_id']]))
    with open(os.path.join(a.out, 'probe_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1, default=float)
    for pid, v in summary['patients'].items():
        an = v['analysis']
        print(f"\n=== {pid} (wall {v['run']['wall_s']:.0f} s, init {v['run']['init_s']:.0f} s, entry {v['run']['entry']})")
        rb = an['readback']
        print(f"  read-backs ok: sweep {rb['sweep_ok']}, flow {rb['flow_ok']}, FiO2 {rb['fio2_ok']}")
        print('  Q1 zero sweep:', json.dumps(an['Q1_zero_sweep'], default=float))
        print('  Q2:', json.dumps(an['Q2_responses'], default=float))
        print('  Q3:', json.dumps(an['Q3_fdo2_paco2'], default=float))
        print('  Q4 off 5->125:', json.dumps(an['Q4_settling']['off_5_to_125'], default=float))
        print('  Q5:', json.dumps(an['Q5_label'], default=float))
        print('  extra:', json.dumps(an['extra_outputs'], default=float))
        print('  blood volume change at attach (mL):', an['blood_volume_change_at_attach_ml'], '; FiO2 read-back', an['fio2_readback'])


if __name__ == '__main__':
    main()
