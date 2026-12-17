#!/usr/bin/env python3
"""
v3 generator: VV-ECMO weaning (ELSO Table 7) on Pulse 4.4.0's ECMO device model, in two arms.

Separate study from the methods paper (which stays on v2.2 / Pulse 4.3.2). Design decided 2026-10-23/24 after the Phase 0
and Phase 1a probes (experiments/v3/probe/PHASE0_REPORT.md):
  * Pulse REL_4_4_0 (commit 5e29e5b1) ECMO device in membrane-diffusion mode, oxygenator of Kitware's own Schmidt 2013
    digital-twin study (Quadrox PLS); the engine's default diffusing capacities give impossible physiology.
  * ELSO protocol only (FdO2 is always 0.21 at sweep switch-off, where the device conserves gas; at FdO2 1.0 it does not).
  * Two arms on the same patients:
      'spontaneous'  unassisted spontaneous breathing on supplemental O2 FiO2 0.30 (as v2.2)
      'ventilated'   pressure control, assisted (PC-AC): the only Pulse 4.4.0 ventilator mode that behaved plausibly
                     (CPAP/pressure support distorts breathing even in a healthy patient; see the report)
  * No early stopping: every patient runs the whole protocol, logged every LOG_S seconds; labels are computed from the
    log under explicit rules (ELSO end-of-challenge, and first failure during the challenge), so the engine's runaway
    after a ventilatory failure cannot leak into a label. Pulse 4.4.0 has no respiratory fatigue model.
Every constant below is either sourced (source in the comment) or marked MODELLING CHOICE.

Patients: profiles and entry severities come from the frozen v2.2 generator (pure-Python profile code, same seed rule),
so v3 rows pair with v2.2 rows on the same seeds. Patient i (0-based) uses random.seed(seed + i), np.random.seed(seed + i).

Columns: <reading>_<variable> for readings baseline, fs (full support), fdo2_80/60/40/21, sg_3/2/1 (sweep L/min),
off_5min, off_20min, off_35min, off_65min, off_125min (minutes after sweep switch-off); first-failure times
ff_<criterion>_min (minutes after switch-off, empty if never); pre-challenge failure flags; label_* columns.
"""
import hashlib
import importlib.util
import os
import random
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GEN_V22 = os.path.join(HERE, 'generate_labeled_dataset.v22_cad1829b.py')

V3_DEFAULTS = {
    # ---- engine
    'pulse_release': 'REL_4_4_0',
    'pulse_commit': '5e29e5b13710a08cec90874be7d36ecb192ebcda',
    # ---- protocol (ELSO Table 7; v2.2 values, see paper/methods/FACTS.md section 6)
    'blood_flow_L_min': 4.0,              # ELSO "preserved higher blood flows"; upper end of Grant 3-4 (MODELLING CHOICE)
    'sweep_full_L_min': 4.0,              # MODELLING CHOICE (as v2.2)
    'fdo2_steps': (0.8, 0.6, 0.4, 0.21),  # ELSO T7 step 1, ~20% decrements
    'sweep_steps_L_min': (3.0, 2.0, 1.0), # ELSO T7 step 2, 1 L/min steps to a goal of 1 L/min
    'step_min': 5.0,                      # full-support and FdO2 steps (MODELLING CHOICE; Collins 2023 weans FdO2 in 5-min steps)
    'sweep_step_min': 10.0,               # sweep steps: Collins 2023 weans sweep in 5-10-min intervals; 10 chosen AFTER the smoke run
                                          # (2026-10-24): at 5 min the spontaneous-arm PaCO2 had not settled and fell at a sweep step in
                                          # 4 of 8 smoke patients; at 10 min it rose at every step in all 4 retested (experiments/v3/checks)
    'offsweep_min': 125,                  # >= ELSO "2-3 hours or longer" lower bound counted from the 5-min reading
    'offsweep_readings_min': (5, 20, 35, 65, 125),
    'log_s': 30,                          # logging interval for every phase (MODELLING CHOICE)
    'sustain_n': 3,                       # a challenge criterion counts after 3 consecutive samples = 1.5 min (MODELLING CHOICE;
                                          # ECMO-Free's 'sustained' is undefined; single 30-s RR samples spike in the PC-AC arm)
    'med_n': 5,                           # step readings also as the median of the last 5 samples = 2.5 min (MODELLING CHOICE)
    # Label rules, versioned. 'v3.1-sustained' = sustain_n / med_n rules above, CHOSEN AFTER THE SMOKE RUN (2026-10-24)
    # because single 30-s RR samples spiked in the PC-AC arm; the single-sample labels are kept beside them.
    'label_rule_version': 'v3.1-sustained',
    'settle_s': 600,                      # settle after the patient's gas / ventilator is set (as v2.2)
    'stabilize_s': 120,
    'baseline_s': 120,
    # ---- oxygenator: Kitware SchmidtEtAlDigitalTwins.py lines 99-111 ("Quadrox PLS specs")
    'ecmo_inlet': 'InferiorVenaCava',
    'ecmo_outlet': 'RightAtrium',
    'dl_o2_mL_min_mmHg': 0.53,
    'dl_co2_mL_min_mmHg': 14.0,
    'oxygenator_liquid_mL': 250,
    'supply_pressure_mmHg': 0.0,
    # OxygenatorGasVolume is NOT set: Pulse 4.4.0 ignores it (stays at the 100 mL baseline; Phase 0 finding 3)
    # ---- arms
    'spontaneous_fio2': 0.30,             # ELSO Table 5 non-intubated example cap (as v2.2)
    'vent_fio2': 0.60,                    # Lazzari 2022 clinical cohort, ECMO-Free Phase 2, ELSO Table 5 ceiling
    'vent_peep_cmH2O': 10.0,              # ELSO Table 5 intubated "PEEP <= 10"; ELSO Table 3 CESAR/EOLIA
    'vent_pip_cmH2O': 20.0,               # 10 above PEEP (ELSO Table 3 CESAR); <= 28 (ELSO Table 6)
    'vent_backup_rr': 10.0,               # ELSO Table 3 CESAR
    'vent_ti_s': 1.0,                     # MODELLING CHOICE (Kitware HowTo); time to failure depends on it, outcome did not
    'vent_slope_s': 0.1,                  # Kitware HowTo_MechanicalVentilator.py (MODELLING CHOICE)
    # Ventilator circuit dead space (added 2026-10-25, after the pilot). None = Pulse's own 50 mL Y-piece + 50 mL
    # connection, as in the pilot. Pulse also keeps the upper airway in the ventilator path, so its default overstates an
    # intubated patient's dead space; sources and the derivation of the base case (10 + 10 mL) are in
    # experiments/v3/evidence/refs/src_2026-10-25/VERIFICATION.md. Set per run (run_v3.py --set), not here.
    'vent_ypiece_mL': None,
    'vent_connection_mL': None,
    # Breath size scaled to body size (added 2026-10-31; design and reading rules in PHASE0_REPORT.md, "Ventilated arm with
    # breath size scaled to body size"). None = pressure control as above. If set: volume control, assisted (VC-AC), tidal
    # volume = this many mL per kg predicted body weight (ARDS Network 2000: 6 mL/kg), same FiO2, PEEP, backup rate and
    # inspiratory time; no high-pressure cycling (MODELLING CHOICE). Set per run (run_v3.py --set), not here.
    'vent_vt_ml_per_kg_pbw': None,
    'vent_vc_flow_L_min': 50.0,           # Kitware HowTo_MechanicalVentilator.py volume-control example (MODELLING CHOICE)
    # Pressure control with the pressure set per patient (added 2026-11-01; PHASE0_REPORT.md, "Ventilated arm, pressure
    # control with the pressure set per patient"). None = one inspiratory pressure for all. If set: during the settle the
    # driving pressure is scaled to reach this many mL tidal volume per kg PBW, then held (MODELLING CHOICES below).
    'vent_pc_vt_ml_per_kg_pbw': None,
    'vent_pc_titrate_at_s': (150, 300, 450),   # seconds into the settle
    'vent_pc_titrate_window_n': 3,             # median tidal volume of the samples before each adjustment
    'vent_pc_dp_bounds_cmH2O': (5.0, 40.0),    # safety bounds on driving pressure, not a clinical cap
    # Basal metabolic rate from predicted body weight (added 2026-11-03; PHASE0_REPORT.md, "Testing the metabolic
    # explanation"). None = Pulse computes it from actual weight. If set: Pulse's own Harris-Benedict formula with PBW in
    # place of actual weight, set before initialisation; the total metabolic rate is logged for read-back.
    'bmr_from_pbw': None,
    # ---- comorbidity severities (as v2.2: Kitware 4.3.2 example scripts, MODELLING CHOICE)
    'copd_bronchitis': 0.2, 'copd_emphysema': 0.3, 'fibrosis': 0.2,
}

READ_VARS = ('pao2', 'paco2', 'ph', 'rr', 'spo2', 'hr', 'map', 'sbp', 'co', 'pvo2', 'pvco2', 'vt_ml', 've_lmin', 'etco2',
             'vd_vt_clin', 'blood_volume_ml', 'fio2_readback', 'ecmo_flow_lmin', 'ecmo_sweep_lmin', 'ecmo_o2_mlmin',
             'ecmo_co2_mlmin', 'ecmo_in_so2', 'ecmo_out_so2', 'in_po2', 'in_pco2', 'out_po2', 'out_pco2', 'gas_po2', 'gas_pco2')

# first-failure criteria evaluated at every log point of the off-sweep challenge (fail = True)
CRITERIA = {
    'pao2_lt_70': lambda r: r['pao2'] < 70,        # ELSO T7 step 4
    'ph_lt_7_25': lambda r: r['ph'] < 7.25,        # v2.2 reading of "acceptable pH" (ELSO T1); Lazzari pH > 7.25
    'rr_gt_28': lambda r: r['rr'] > 28,            # ELSO T5 intubated readiness
    'rr_gt_35': lambda r: r['rr'] > 35,            # ECMO-Free / Gannon 2021
    'paco2_gt_60': lambda r: r['paco2'] > 60,      # Lazzari 2022
    'spo2_lt_88': lambda r: r['spo2'] < 0.88,      # ECMO-Free / Gannon 2021
    'apnoea': lambda r: r['rr'] <= 0,              # Gannon 2021 "lack of spontaneous breathing"
}
ELSO_FAIL = ('pao2_lt_70', 'ph_lt_7_25', 'rr_gt_28')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def load_v22():
    spec = importlib.util.spec_from_file_location('gen_v22', GEN_V22)
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    return G


def pbw_kg(sex, height_cm):
    """Predicted body weight: 50 kg (men) or 45.5 kg (women) + 0.91 kg per cm above 152.4 cm (ARDS Network formula; the
    constants are not in the verified abstract, experiments/v3/evidence/refs/src_2026-10-29/VERIFICATION.md)."""
    return (50.0 if sex == 'male' else 45.5) + 0.91 * (height_cm - 152.4)


def hb_bmr_kcal_day(sex, weight_kg, height_cm, age_yr):
    """Pulse 4.4.0's basal metabolic rate (Harris-Benedict form, SetupPatient.cpp lines 768-772)."""
    if sex == 'male':
        return 88.632 + 13.397 * weight_kg + 4.799 * height_cm - 5.677 * age_yr
    return 447.593 + 9.247 * weight_kg + 3.098 * height_cm - 4.330 * age_yr


def patient_for(G, idx, seed0, severity_override=None, entry_retire=None):
    """Profile and entry severities exactly as the v2.2 generator draws them for patient idx."""
    pid = f'VV_{idx + 1:04d}'
    random.seed(seed0 + idx)
    np.random.seed(seed0 + idx)
    prof = G.generate_patient_profile(pid, pulse_valid=True)
    left, right = G._entry_severity(prof, 'frozen', entry_retire, severity_override)
    return pid, prof, left, right


class Pulse440:
    """Imports Pulse 4.4.0 from its own install, dropping any other Pulse install from sys.path (the user's shell
    exports PYTHONPATH to 4.3.2, whose regular 'pulse' package would shadow 4.4.0's namespace package)."""

    def __init__(self, root):
        root = os.path.realpath(os.path.expanduser(root))
        sys.path[:] = [p for p in sys.path if not ('pulse-install' in p and not os.path.realpath(p or '.').startswith(root))]
        for p in (os.path.join(root, 'bin'), os.path.join(root, 'python')):
            if p not in sys.path:
                sys.path.insert(0, p)
        self.root = root
        import PyPulse
        import pulse.cdm.engine as E
        import pulse.cdm.scalars as U
        from pulse.engine.PulseEngine import PulseEngine
        from pulse.cdm.patient import SEPatientConfiguration, eSex
        from pulse.cdm.physiology import eLungCompartment
        from pulse.cdm.environment_actions import SEChangeEnvironmentalConditions
        from pulse.cdm.extracorporeal_membrane_oxygenation_device_actions import \
            SEExtracorporealMembraneOxygenationDeviceConfiguration
        from pulse.cdm.extracorporeal_membrane_oxygenation_device import \
            eExtracorporealMembraneOxygenationDevice_CannulationLocation
        from pulse.cdm.mechanical_ventilator_actions import SEMechanicalVentilatorPressureControl, \
            eMechanicalVentilator_PressureControlMode, SEMechanicalVentilatorConfiguration, \
            SEMechanicalVentilatorVolumeControl, eMechanicalVentilator_VolumeControlMode
        from pulse.cdm.mechanical_ventilator import eSwitch
        from pulse.cdm.enums import eMergeType
        for mod in (E, PyPulse):
            assert os.path.realpath(mod.__file__).startswith(root), f'wrong Pulse loaded: {mod.__file__}'
        self.PyPulse, self.E, self.U = PyPulse, E, U
        self.PulseEngine, self.SEPatientConfiguration, self.eSex = PulseEngine, SEPatientConfiguration, eSex
        self.eLung, self.EnvChange = eLungCompartment, SEChangeEnvironmentalConditions
        self.ECMOCfg, self.eCannula = SEExtracorporealMembraneOxygenationDeviceConfiguration, \
            eExtracorporealMembraneOxygenationDevice_CannulationLocation
        self.PCV, self.PCMode, self.eSwitch = SEMechanicalVentilatorPressureControl, eMechanicalVentilator_PressureControlMode, eSwitch
        self.VCV, self.VCMode = SEMechanicalVentilatorVolumeControl, eMechanicalVentilator_VolumeControlMode
        self.VentCfg, self.eMergeType = SEMechanicalVentilatorConfiguration, eMergeType

    def requests(self, arm, metabolic=False):
        E, U = self.E, self.U
        R = E.SEDataRequest
        phys, dev = R.create_physiology_request, R.create_extracorporeal_membrane_oxygenation_device_request
        liq, gas = R.create_liquid_compartment_substance_request, R.create_gas_compartment_substance_request
        mmHg, Lmin, mLmin = U.PressureUnit.mmHg, U.VolumePerTimeUnit.L_Per_min, U.VolumePerTimeUnit.mL_Per_min
        inp, outp = 'ExtracorporealMembraneOxygenationDeviceInletProbe', 'ExtracorporealMembraneOxygenationDeviceOutletProbe'
        gasc = 'ExtracorporealMembraneOxygenationDeviceOxygenatorGas'
        fio2_req = (gas('Ambient', 'Oxygen', 'VolumeFraction') if arm == 'spontaneous'
                    else gas('MechanicalVentilatorInspiratoryValve', 'Oxygen', 'VolumeFraction'))
        req = [('hr', phys('HeartRate', unit=U.FrequencyUnit.Per_min)), ('map', phys('MeanArterialPressure', unit=mmHg)),
               ('sbp', phys('SystolicArterialPressure', unit=mmHg)), ('co', phys('CardiacOutput', unit=Lmin)),
               ('spo2', phys('OxygenSaturation')), ('pao2', phys('ArterialOxygenPressure', unit=mmHg)),
               ('paco2', phys('ArterialCarbonDioxidePressure', unit=mmHg)), ('pvo2', phys('VenousOxygenPressure', unit=mmHg)),
               ('pvco2', phys('VenousCarbonDioxidePressure', unit=mmHg)), ('ph', phys('BloodPH')),
               ('rr', phys('RespirationRate', unit=U.FrequencyUnit.Per_min)), ('vt_ml', phys('TidalVolume', unit=U.VolumeUnit.mL)),
               ('ve_lmin', phys('TotalPulmonaryVentilation', unit=Lmin)), ('etco2', phys('EndTidalCarbonDioxidePressure', unit=mmHg)),
               ('vd_vt_clin', phys('ClinicalPhysiologicDeadSpaceTidalVolumeRatio')),
               ('blood_volume_ml', phys('BloodVolume', unit=U.VolumeUnit.mL)), ('fio2_readback', fio2_req),
               ('ecmo_flow_lmin', dev('BloodFlow', unit=Lmin)), ('ecmo_sweep_lmin', dev('SweepGasFlow', unit=Lmin)),
               ('ecmo_in_so2', dev('InletOxygenSaturation')), ('ecmo_out_so2', dev('OutletOxygenSaturation')),
               ('ecmo_o2_mlmin', dev('MembraneLungOxygenContribution', unit=mLmin)),
               ('ecmo_co2_mlmin', dev('MembraneLungCarbonDioxideContribution', unit=mLmin)),
               ('in_po2', liq(inp, 'Oxygen', 'PartialPressure', unit=mmHg)), ('in_pco2', liq(inp, 'CarbonDioxide', 'PartialPressure', unit=mmHg)),
               ('out_po2', liq(outp, 'Oxygen', 'PartialPressure', unit=mmHg)), ('out_pco2', liq(outp, 'CarbonDioxide', 'PartialPressure', unit=mmHg)),
               ('gas_po2', gas(gasc, 'Oxygen', 'PartialPressure', unit=mmHg)), ('gas_pco2', gas(gasc, 'CarbonDioxide', 'PartialPressure', unit=mmHg))]
        assert sorted(k for k, _ in req) == sorted(READ_VARS), 'data requests and READ_VARS differ'
        if arm == 'ventilated':  # circuit volume read-back only; not in READ_VARS, so not in derived columns or time series
            vol = lambda c: R.create_gas_compartment_request(c, 'Volume', unit=U.VolumeUnit.mL)
            req += [('vent_ypiece_ml', vol('MechanicalVentilatorYPiece')),
                    ('vent_connection_ml', vol('MechanicalVentilatorConnection'))]
        if metabolic:  # metabolic-rate read-back for the bmr_from_pbw option only; not in READ_VARS
            req += [('total_metabolic_rate_kcal_day', phys('TotalMetabolicRate', unit=U.PowerUnit.kcal_Per_day))]
        return [k for k, _ in req], E.SEDataRequestManager([r for _, r in req])


MED_VARS = ('pao2', 'paco2', 'ph', 'rr', 'spo2', 'hr', 'map', 'vt_ml', 've_lmin', 'etco2')


def _first_run(rows, fn, n):
    """First time (min after switch-off) at which fn holds for n consecutive samples (start of the run)."""
    k = 0
    for i, r in enumerate(rows):
        k = k + 1 if fn(r) else 0
        if k >= n:
            return rows[i - n + 1]['min_after_off']
    return None


def derive(log, p, fio2_target=None):
    """All derived columns from one patient's protocol log (list of dicts with 't_s', 'label' and READ_VARS).
    Works on a live log or on a saved time series, so labels can be re-derived without re-simulating."""
    p = dict(V3_DEFAULTS, **(p or {}))
    num = lambda r, v: float(r[v])

    def step(label):
        return [r for r in log if r['label'] == label]
    off = step('off')
    t_off0 = num(off[0], 't_s') - p['log_s']                   # sweep switch-off time
    for r in off:
        r['min_after_off'] = (num(r, 't_s') - t_off0) / 60.0

    def off_at(m):
        return min(off, key=lambda r: abs(r['min_after_off'] - m))

    def off_window(m):                                          # the med_n samples ending at the reading for minute m
        i = off.index(off_at(m))
        return off[max(0, i - p['med_n'] + 1):i + 1]
    keys = (['baseline', 'fs'] + [f'fdo2_{int(round(f * 100))}' for f in p['fdo2_steps']] +
            [f'sg_{L:g}' for L in p['sweep_steps_L_min']])
    readings = {k: step(k)[-1] for k in keys}
    windows = {k: step(k)[-p['med_n']:] for k in keys}
    for m in p['offsweep_readings_min']:
        readings[f'off_{m}min'] = off_at(m)
        windows[f'off_{m}min'] = off_window(m)
    off_first, off_last = f"off_{p['offsweep_readings_min'][0]}min", f"off_{p['offsweep_readings_min'][-1]}min"
    out = {}
    for key, r in readings.items():
        for v in READ_VARS:
            out[f'{key}_{v}'] = num(r, v)
        for v in MED_VARS:
            out[f'{key}_{v}_med'] = float(np.median([num(x, v) for x in windows[key]]))
    med = lambda key, v: out[f'{key}_{v}_med']

    # read-backs (strict actuation)
    out['readback_sweep_ok'] = int(all(abs(out[f'{k}_ecmo_sweep_lmin'] - t) < 0.01 for k, t in
                                       [('fs', p['sweep_full_L_min']), ('sg_3', 3.0), ('sg_2', 2.0), ('sg_1', 1.0),
                                        (off_first, 0.0), (off_last, 0.0)]))
    out['readback_flow_ok'] = int(all(abs(out[f'{k}_ecmo_flow_lmin'] - p['blood_flow_L_min']) < 0.05
                                      for k in ('fs', 'sg_1', off_last)))
    out['readback_fio2_ok'] = int(fio2_target is None or abs(out['baseline_fio2_readback'] - fio2_target) < 1e-4)

    # conservation at zero sweep: membrane transfer from min(10 min, half the challenge)
    late_from = min(10.0, p['offsweep_min'] / 2)
    late = [r for r in off if r['min_after_off'] >= late_from]
    out['offsweep_late_from_min'] = late_from
    out['offsweep_max_abs_o2_transfer_late'] = max(abs(num(r, 'ecmo_o2_mlmin')) for r in late)
    out['offsweep_max_abs_co2_transfer_late'] = max(abs(num(r, 'ecmo_co2_mlmin')) for r in late)

    # pre-challenge failures (recorded only; the protocol always continues): last sample and step median
    fdo2_keys = [f'fdo2_{int(round(f * 100))}' for f in p['fdo2_steps']]
    sweep_keys = [f'sg_{L:g}' for L in p['sweep_steps_L_min']]
    for suffix, g in (('', lambda k, v: out[f'{k}_{v}']), ('_med', med)):
        out[f'fail_readiness{suffix}'] = int(g('fs', 'pao2') < 70 or g('fs', 'ph') < 7.25 or g('fs', 'rr') > 28)   # ELSO T5
        out[f'fail_fdo2_wean{suffix}'] = int(any(g(k, 'spo2') <= 0.92 and g(k, 'pao2') < 70 for k in fdo2_keys))  # ELSO T7 1
        out[f'fail_sweep_wean{suffix}'] = int(any(g(k, 'ph') < 7.25 or g(k, 'rr') > 28 for k in sweep_keys))     # ELSO T7 2
    # first failure during the challenge, per criterion: single sample (ff_) and sustained over sustain_n samples (ffs_)
    numrows = [{**{v: num(r, v) for v in READ_VARS}, 'min_after_off': r['min_after_off']} for r in off]
    for name, fn in CRITERIA.items():
        hit = next((r['min_after_off'] for r in numrows if fn(r)), None)
        out[f'ff_{name}_min'] = '' if hit is None else round(hit, 2)
        hit = _first_run(numrows, fn, p['sustain_n'])
        out[f'ffs_{name}_min'] = '' if hit is None else round(hit, 2)
    for tag, pre in (('', 'ff_'), ('_sustained', 'ffs_')):
        times = [out[f'{pre}{c}_min'] for c in ELSO_FAIL if out[f'{pre}{c}_min'] != '']
        out[f'ff_elso{tag}_min'] = '' if not times else min(times)
    end_fail = lambda g: g(off_last, 'pao2') < 70 or g(off_last, 'ph') < 7.25 or g(off_last, 'rr') > 28
    out['label_elso_end'] = int(not end_fail(lambda k, v: out[f'{k}_{v}']))           # v2.2 rule, last sample
    out['label_elso_end_med'] = int(not end_fail(med))                                 # v2.2 rule, median of the window
    out['label_elso_continuous'] = int(out['ff_elso_min'] == '')                       # never fails, single samples
    out['label_elso_sustained'] = int(out['ff_elso_sustained_min'] == '')              # never fails for sustain_n samples
    out['label_elso_full_protocol'] = int(out['label_elso_continuous'] and not out['fail_readiness'] and
                                          not out['fail_fdo2_wean'] and not out['fail_sweep_wean'])
    out['label_elso_full_protocol_sustained'] = int(out['label_elso_sustained'] and not out['fail_readiness_med'] and
                                                    not out['fail_fdo2_wean_med'] and not out['fail_sweep_wean_med'])
    # engine sanity flags (runaway after failure; never used as labels)
    out['flag_apnoea_any'] = int(any(num(r, 'rr') <= 0 for r in log if r['label'] != 'stabilize'))
    out['flag_paco2_gt_100_any'] = int(any(num(r, 'paco2') > 100 for r in log))
    out['label_rule_version'] = p['label_rule_version']
    return out


def simulate_patient(idx, seed0, arm, pulse_root, severity_override=None, entry_retire=None, params=None,
                     log_path=None, ts_path=None):
    """Run one patient through the ELSO protocol in one arm. Returns a flat row dict; raises on any engine failure."""
    assert arm in ('spontaneous', 'ventilated')
    p = dict(V3_DEFAULTS, **(params or {}))
    # absolute paths before the chdir into Pulse's bin folder below
    log_path = os.path.abspath(log_path) if log_path else None
    ts_path = os.path.abspath(ts_path) if ts_path else None
    P = Pulse440(pulse_root)
    U = P.U
    os.chdir(os.path.join(P.root, 'bin'))
    G = load_v22()
    pid, prof, left, right = patient_for(G, idx, seed0, severity_override, entry_retire)
    names, drm = P.requests(arm, metabolic=p['bmr_from_pbw'] is not None)
    t_wall = time.time()

    eng = P.PulseEngine()
    if log_path:
        eng.set_log_filename(log_path)
    eng.log_to_console(False)
    pc = P.SEPatientConfiguration()
    pc.set_data_root_dir(os.path.join(P.root, 'bin') + '/')
    pt = pc.get_patient()
    pt.set_name(pid)
    pt.set_sex(P.eSex.Male if prof.sex == 'male' else P.eSex.Female)
    pt.get_age().set_value(prof.age, U.TimeUnit.yr)
    pt.get_weight().set_value(prof.weight, U.MassUnit.kg)
    pt.get_height().set_value(prof.height, U.LengthUnit.cm)
    cond = pc.get_conditions()
    ards = cond.get_acute_respiratory_distress_syndrome()
    ards.get_severity(P.eLung.LeftLung).set_value(left)
    ards.get_severity(P.eLung.RightLung).set_value(right)
    if prof.has_copd:
        copd = cond.get_chronic_obstructive_pulmonary_disease()
        copd.get_bronchitis_severity().set_value(p['copd_bronchitis'])
        copd.get_emphysema_severity(P.eLung.LeftLung).set_value(p['copd_emphysema'])
        copd.get_emphysema_severity(P.eLung.RightLung).set_value(p['copd_emphysema'])
    if prof.has_pulmonary_fibrosis:
        cond.get_pulmonary_fibrosis().get_severity().set_value(p['fibrosis'])
    bmr_set = None
    if p['bmr_from_pbw'] is not None:
        bmr_set = hb_bmr_kcal_day(prof.sex, pbw_kg(prof.sex, prof.height), prof.height, prof.age)
        pt.get_basal_metabolic_rate().set_value(bmr_set, U.PowerUnit.kcal_Per_day)
    if not eng.initialize_engine(pc, drm):
        raise RuntimeError(f'{pid}: initialize_engine failed')

    log = []

    def adv(seconds, label):
        for _ in range(int(round(seconds / p['log_s']))):
            if not eng.advance_time_s(p['log_s']):
                raise RuntimeError(f'{pid}: advance_time_s failed during {label}')
            r = eng.pull_data()
            row = {'t_s': float(r[0]), 'label': label}
            row.update({k: float(r[i + 1]) for i, k in enumerate(names)})
            log.append(row)

    def act(action, what):
        # process_actions returns None on success in the 4.4.0 python API; effects are verified by read-back below
        if eng.process_actions([action]) is False:
            raise RuntimeError(f'{pid}: action failed: {what}')

    def pc_ac(pip):
        v = P.PCV()
        v.set_connection(P.eSwitch.On)
        v.set_mode(P.PCMode.AssistedControl)
        v.get_fraction_inspired_oxygen().set_value(p['vent_fio2'])
        v.get_inspiratory_pressure().set_value(pip, U.PressureUnit.cmH2O)
        v.get_positive_end_expired_pressure().set_value(p['vent_peep_cmH2O'], U.PressureUnit.cmH2O)
        v.get_respiration_rate().set_value(p['vent_backup_rr'], U.FrequencyUnit.Per_min)
        v.get_inspiratory_period().set_value(p['vent_ti_s'], U.TimeUnit.s)
        v.get_slope().set_value(p['vent_slope_s'], U.TimeUnit.s)
        act(v, 'ventilator PC-AC')

    def circuit():
        c = P.VentCfg()
        c.set_merge_type(P.eMergeType.Append)
        st = c.get_settings()
        if p['vent_ypiece_mL'] is not None:
            st.get_y_piece_volume().set_value(p['vent_ypiece_mL'], U.VolumeUnit.mL)
        if p['vent_connection_mL'] is not None:
            st.get_connection_volume().set_value(p['vent_connection_mL'], U.VolumeUnit.mL)
        act(c, 'ventilator circuit volumes')

    assert p['vent_vt_ml_per_kg_pbw'] is None or p['vent_pc_vt_ml_per_kg_pbw'] is None, 'choose one breath-size option'
    adv(p['stabilize_s'], 'stabilize')
    if arm == 'spontaneous':
        env = P.EnvChange()
        ec = env.get_environmental_conditions()
        ec.remove_ambient_gasses()
        ec.get_ambient_gas('Nitrogen').get_fraction_amount().set_value(1.0 - p['spontaneous_fio2'] - 4.0e-4)
        ec.get_ambient_gas('Oxygen').get_fraction_amount().set_value(p['spontaneous_fio2'])
        ec.get_ambient_gas('CarbonDioxide').get_fraction_amount().set_value(4.0e-4)
        act(env, 'supplemental O2')
        fio2_target = p['spontaneous_fio2']
    elif p['vent_vt_ml_per_kg_pbw'] is None:
        pc_ac(p['vent_pip_cmH2O'])
        fio2_target = p['vent_fio2']
    else:
        vt_target = p['vent_vt_ml_per_kg_pbw'] * pbw_kg(prof.sex, prof.height)
        v = P.VCV()
        v.set_connection(P.eSwitch.On)
        v.set_mode(P.VCMode.AssistedControl)
        v.get_flow().set_value(p['vent_vc_flow_L_min'], U.VolumePerTimeUnit.L_Per_min)
        v.get_fraction_inspired_oxygen().set_value(p['vent_fio2'])
        v.get_inspiratory_period().set_value(p['vent_ti_s'], U.TimeUnit.s)
        v.get_positive_end_expired_pressure().set_value(p['vent_peep_cmH2O'], U.PressureUnit.cmH2O)
        v.get_respiration_rate().set_value(p['vent_backup_rr'], U.FrequencyUnit.Per_min)
        v.get_tidal_volume().set_value(vt_target, U.VolumeUnit.mL)
        act(v, 'ventilator VC-AC')
        fio2_target = p['vent_fio2']
    settled_s = 0
    if arm == 'ventilated' and (p['vent_ypiece_mL'] is not None or p['vent_connection_mL'] is not None):
        # A ventilator configuration sent in the same engine step as the PC-AC action (same call, or a second call with no
        # step between) replaces PC-AC: FiO2 0.21, default circuit (experiments/v3/checks/vent_cfg_probe.py). So it goes
        # after the first logged settle sample, keeping the 30-s time grid; the baseline is 9.5 min later.
        adv(p['log_s'], 'settle')
        settled_s = p['log_s']
        circuit()
    pip_path = []
    if arm == 'ventilated' and p['vent_pc_vt_ml_per_kg_pbw'] is not None:
        # per-patient pressure: scale the driving pressure toward the target tidal volume, then hold it; the circuit
        # configuration is sent again one sample after each change (a mode action may replace it)
        target = p['vent_pc_vt_ml_per_kg_pbw'] * pbw_kg(prof.sex, prof.height)
        peep, (lo, hi) = p['vent_peep_cmH2O'], p['vent_pc_dp_bounds_cmH2O']
        pip = p['vent_pip_cmH2O']
        pip_path.append(pip)
        for t_at in p['vent_pc_titrate_at_s']:
            adv(t_at - settled_s, 'settle')
            settled_s = t_at
            vts = [r['vt_ml'] for r in log if r['label'] == 'settle'][-p['vent_pc_titrate_window_n']:]
            vt = float(np.median(vts))
            if vt > 1.0:              # an all-zero window (no breath detected) leaves the pressure unchanged
                pip = peep + min(hi, max(lo, (pip - peep) * target / vt))
            pc_ac(pip)
            adv(p['log_s'], 'settle')
            settled_s += p['log_s']
            circuit()
            pip_path.append(round(pip, 3))
    adv(p['settle_s'] - settled_s, 'settle')
    adv(p['baseline_s'], 'baseline')

    cfg = P.ECMOCfg()
    s = cfg.get_settings()
    s.set_inlet_location(getattr(P.eCannula, p['ecmo_inlet']))
    s.set_outlet_location(getattr(P.eCannula, p['ecmo_outlet']))
    s.get_pump_flow().set_value(p['blood_flow_L_min'], U.VolumePerTimeUnit.L_Per_min)
    s.get_sweep_gas_flow().set_value(p['sweep_full_L_min'], U.VolumePerTimeUnit.L_Per_min)
    s.get_fraction_of_inspired_oxygen().set_value(1.0)
    s.get_oxygen_membrane_diffusing_capacity().set_value(p['dl_o2_mL_min_mmHg'], U.VolumePerTimePressureUnit.mL_Per_min_mmHg)
    s.get_carbon_dioxide_membrane_diffusing_capacity().set_value(p['dl_co2_mL_min_mmHg'], U.VolumePerTimePressureUnit.mL_Per_min_mmHg)
    s.get_supply_pressure().set_value(p['supply_pressure_mmHg'], U.PressureUnit.mmHg)
    s.get_infuser_rate().set_value(0.0, U.VolumePerTimeUnit.mL_Per_s)
    s.get_oxygenator_liquid_volume().set_value(p['oxygenator_liquid_mL'], U.VolumeUnit.mL)
    act(cfg, 'attach ECMO')
    step_s = p['step_min'] * 60
    adv(step_s, 'fs')
    for f in p['fdo2_steps']:
        s.get_fraction_of_inspired_oxygen().set_value(f)
        act(cfg, f'FdO2 {f}')
        adv(step_s, f'fdo2_{int(round(f * 100))}')
    for L in p['sweep_steps_L_min']:
        s.get_sweep_gas_flow().set_value(L, U.VolumePerTimeUnit.L_Per_min)
        act(cfg, f'sweep {L}')
        adv(p['sweep_step_min'] * 60, f'sg_{L:g}')
    s.get_sweep_gas_flow().set_value(0.0, U.VolumePerTimeUnit.L_Per_min)
    act(cfg, 'sweep 0')
    adv(p['offsweep_min'] * 60, 'off')
    wall = time.time() - t_wall

    # ---------------------------------------------------------------- flatten
    row = dict(patient_id=pid, patient_index=idx, patient_seed=seed0 + idx, arm=arm, sex=1 if prof.sex == 'male' else 0,
               age=prof.age, weight=prof.weight, height=prof.height, bsa=prof.bsa, ards_class=prof.ards_severity,
               etiology=prof.etiology, days_on_ecmo=prof.days_on_ecmo, has_copd=int(prof.has_copd),
               has_pulmonary_fibrosis=int(prof.has_pulmonary_fibrosis), recovery_rate=prof.recovery_rate,
               initial_severity_left=prof.initial_ards_severity_left, initial_severity_right=prof.initial_ards_severity_right,
               entry_severity_left=left, entry_severity_right=right,
               entry_severity=(left + right) / 2, severity_override='' if severity_override is None else severity_override,
               wall_s=round(wall, 1), pulse_version=getattr(P.PyPulse, '__version__', ''))
    row.update(derive(log, p, fio2_target))
    # circuit volumes: same columns in both arms (the driver's CSV header comes from the first row), empty if spontaneous
    row.update(vent_ypiece_ml_readback='', vent_connection_ml_readback='', readback_circuit_ok='')
    if arm == 'ventilated':
        b = [r for r in log if r['label'] == 'baseline'][-1]
        targets = (50.0 if p['vent_ypiece_mL'] is None else p['vent_ypiece_mL'],   # Pulse default 0.05 L each
                   50.0 if p['vent_connection_mL'] is None else p['vent_connection_mL'])
        row.update(vent_ypiece_ml_readback=b['vent_ypiece_ml'], vent_connection_ml_readback=b['vent_connection_ml'],
                   readback_circuit_ok=int(abs(b['vent_ypiece_ml'] - targets[0]) < 0.01 and
                                           abs(b['vent_connection_ml'] - targets[1]) < 0.01))
        if p['vent_pc_vt_ml_per_kg_pbw'] is not None:   # columns only when the option is on
            pbw = pbw_kg(prof.sex, prof.height)
            row.update(vent_mode='pc_ac_titrated', vent_pbw_kg=round(pbw, 3),
                       vent_vt_target_ml=round(p['vent_pc_vt_ml_per_kg_pbw'] * pbw, 3),
                       vent_pip_final_cmH2O=pip_path[-1], vent_pip_path=';'.join(f'{x:g}' for x in pip_path),
                       vent_vt_baseline_ratio=row['baseline_vt_ml_med'] / (p['vent_pc_vt_ml_per_kg_pbw'] * pbw))
        if p['vent_vt_ml_per_kg_pbw'] is not None:   # columns only when the option is on, so default rows are unchanged
            pbw = pbw_kg(prof.sex, prof.height)
            row.update(vent_mode='vc_ac', vent_pbw_kg=round(pbw, 3),
                       vent_vt_target_ml=round(p['vent_vt_ml_per_kg_pbw'] * pbw, 3),
                       vent_vt_baseline_ratio=row['baseline_vt_ml_med'] / (p['vent_vt_ml_per_kg_pbw'] * pbw))
    if bmr_set is not None:   # columns only when the option is on
        b = [r for r in log if r['label'] == 'baseline'][-1]
        row.update(bmr_set_kcal_day=round(bmr_set, 3),
                   bmr_actual_weight_kcal_day=round(hb_bmr_kcal_day(prof.sex, prof.weight, prof.height, prof.age), 3),
                   baseline_total_metabolic_rate_kcal_day=b['total_metabolic_rate_kcal_day'],
                   bmr_readback_ratio=b['total_metabolic_rate_kcal_day'] / bmr_set)
    if not (row['readback_sweep_ok'] and row['readback_flow_ok'] and row['readback_fio2_ok'] and
            row['readback_circuit_ok'] in ('', 1)):
        raise RuntimeError(f"{pid}: read-back mismatch sweep {row['readback_sweep_ok']} flow {row['readback_flow_ok']} "
                           f"FiO2 {row['readback_fio2_ok']} circuit {row['readback_circuit_ok']}")

    if ts_path:
        import csv
        import gzip
        with gzip.open(ts_path, 'wt', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['t_s', 'label', 'min_after_off'] + list(READ_VARS), extrasaction='ignore')
            w.writeheader()
            for r in log:
                w.writerow(r)
    return row
