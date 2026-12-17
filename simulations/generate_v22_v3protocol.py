#!/usr/bin/env python3
"""
Pulse 4.3.2 with the v3 protocol (2026-11-04): separates "engine plus device" from "protocol plus label rule".
Design and pre-specified reading: experiments/v3/probe/PHASE0_REPORT.md, "Reviewer round (2026-11-04)", B.

v2.2 and v3 differ in the engine (4.3.2 -> 4.4.0), the oxygenator (4.3.2 has no membrane device: v2.2 prescribes the
circuit outlet gas), the sweep-step length, the label rule and the logging. This generator keeps v2.2's engine and
oxygenator exactly (the frozen v2.2 generator's PulseSimulator: v2 actuation, membrane PCO2 35 mmHg, PO2 slope 713,
gas-off outlet refresh every 60 s, FiO2 0.30 as ambient gas, profile patients with COPD / fibrosis conditions) and runs
v3's protocol and logging (generate_v3.V3_DEFAULTS: 5-min full-support and FdO2 steps, 10-min sweep steps, 125 min off
sweep, a sample every 30 s, no early stopping). Labels come from generate_v3.derive(), the same code as v3, plus the v2.2
rule computed from the same log (label_v22_rule). Spontaneous arm only (v2.2 had no ventilator arm).

4.3.2 cannot report the membrane transfer, the device's gas compartment or a device sweep read-back; those columns are
empty. The commanded sweep and flow are logged in their place (cmd_), and the prescribed outlet gas and the venous gas it
was computed from are logged as out_/in_ partial pressures. FiO2 is read back from the ambient gas.

v22_schedule = 1 (equivalence gate only): v2.2's 5-min sweep steps and its stabilise-until-stable baseline instead of the
fixed 120-s baseline, so the first pilot patients can be compared with data/pilot_grid_v22.csv.

Run with the Pulse 4.3.2 bindings (anaconda base python), through simulations/run_v22_v3protocol.py.
"""
import csv
import gzip
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generate_v3 as G3  # noqa: E402  (pure Python until a Pulse 4.4.0 engine is requested; none is here)

GEN_V22 = G3.GEN_V22
sha256 = G3.sha256

V3_DEFAULTS = dict(
    G3.V3_DEFAULTS,
    pulse_release='REL_4_3_2',
    pulse_commit='e8a36497b8ba78e788dc201a6baf74e1c297c56f',
    # v2.2's oxygenator (data/vv_ecmo_pulse_v22_5000.manifest.json): v2 actuation, these membrane constants
    membrane_pco2_mmHg=35.0,
    membrane_po2_slope=713.0,
    gasoff_refresh_s=60.0,
    v22_schedule=0,
)
# 4.4.0 device settings that do not exist on 4.3.2 (kept in V3_DEFAULTS only so derive() sees v3's protocol values)
NOT_ON_432 = ('ecmo_inlet', 'ecmo_outlet', 'dl_o2_mL_min_mmHg', 'dl_co2_mL_min_mmHg', 'oxygenator_liquid_mL',
              'supply_pressure_mmHg')
DEVICE_ONLY = ('ecmo_o2_mlmin', 'ecmo_co2_mlmin', 'ecmo_in_so2', 'ecmo_out_so2', 'gas_po2', 'gas_pco2', 'vd_vt_clin')


def simulate_patient(idx, seed0, arm, pulse_root, severity_override=None, entry_retire=None, params=None,
                     log_path=None, ts_path=None):
    """Run one patient through v3's protocol on Pulse 4.3.2 with v2.2's oxygenator. Returns a flat row dict."""
    assert arm == 'spontaneous', 'Pulse 4.3.2 runs: spontaneous arm only'
    p = dict(V3_DEFAULTS, **(params or {}))
    log_path = os.path.abspath(log_path) if log_path else None
    ts_path = os.path.abspath(ts_path) if ts_path else None
    root = os.path.realpath(os.path.expanduser(pulse_root))
    for d in (os.path.join(root, 'python'), os.path.join(root, 'bin')):
        if d not in sys.path:
            sys.path.insert(0, d)
    os.chdir(os.path.join(root, 'bin'))                 # Pulse resolves ./patients etc. relative to cwd
    out_fh = open(log_path, 'w') if log_path else None
    if out_fh:                                          # v2.2's simulator reports its errors on stdout
        sys.stdout = sys.stderr = out_fh
    G = G3.load_v22()
    if not G.PULSE_AVAILABLE:
        raise RuntimeError('Pulse 4.3.2 bindings not importable')
    import pulse.cdm.engine as E
    from pulse.cdm.scalars import FrequencyUnit, PressureUnit, VolumePerTimeUnit, VolumeUnit  # noqa: F401
    # v2.2's module imports pulse.cdm.ecmo, which exists only in 4.3.2, so PULSE_AVAILABLE already rules out 4.4.0; on the
    # box the 4.3.2 package comes from the source tree (paths set inside the v2.2 module), not from pulse_root
    assert 'pulse-install-4.4.0' not in os.path.realpath(E.__file__), f'wrong Pulse loaded: {E.__file__}'
    pid, prof, left, right = G3.patient_for(G, idx, seed0, severity_override, entry_retire)
    t_wall = time.time()

    class Sim(G.PulseSimulator):
        """v2.2's simulator with three read-only data requests appended after v2.2's 28 (indices 28-30)."""
        def _create_data_requests(self):
            mgr = super()._create_data_requests()
            R = E.SEDataRequest
            mgr.get_data_requests().extend([
                R.create_physiology_request('TotalPulmonaryVentilation', unit=VolumePerTimeUnit.L_Per_min),     # 28
                R.create_physiology_request('EndTidalCarbonDioxidePressure', unit=PressureUnit.mmHg),           # 29
                R.create_physiology_request('BloodVolume', unit=VolumeUnit.mL)])                                # 30
            return mgr

    sim = Sim()
    sim.ecmo_actuation = 'v2'
    sim.patient_model = 'profile'
    sim.comorbidity_conditions = True
    sim.MEMBRANE_PCO2_MMHG = p['membrane_pco2_mmHg']
    sim.MEMBRANE_PO2_SLOPE = p['membrane_po2_slope']
    full = p['sweep_full_L_min']

    def must(ok, what):
        if ok is False or ok is None:
            raise RuntimeError(f'{pid}: Pulse actuation failed: {what}')

    log = []

    def sample(label):
        r = sim.engine.pull_data()
        rx = sim._last_prescription or {}
        row = {'t_s': float(r[0]), 'label': label,
               'hr': r[1], 'map': r[2], 'co': r[3], 'spo2': r[4], 'pao2': r[5], 'paco2': r[6], 'pvo2': r[7],
               'pvco2': r[8], 'ph': r[9], 'rr': r[10], 'vt_ml': r[11], 'sbp': r[19], 'fio2_readback': r[27],
               've_lmin': r[28], 'etco2': r[29], 'blood_volume_ml': r[30],
               'ecmo_flow_lmin': sim.current_flow if sim.ecmo_attached else 0.0,
               'ecmo_sweep_lmin': sim.ecmo_settings.sweep_gas_level * full if sim.ecmo_attached else 0.0,
               'in_po2': rx.get('pvo2', np.nan), 'in_pco2': rx.get('pvco2', np.nan),
               'out_po2': rx.get('rx_po2', np.nan), 'out_pco2': rx.get('rx_pco2', np.nan)}
        row.update({k: np.nan for k in DEVICE_ONLY})
        log.append({k: (float(v) if k != 'label' else v) for k, v in row.items()})

    def adv(seconds, label, gas_off=False):
        """Advance in log_s steps, logging each. Gas off: re-match the outlet to the current venous gas before every
        gasoff_refresh_s chunk, exactly as v2.2's _adv_gasoff."""
        n = int(round(seconds / p['log_s']))
        per_refresh = int(round(p['gasoff_refresh_s'] / p['log_s']))
        for i in range(n):
            if gas_off and i % per_refresh == 0:
                must(sim._prescribe_relative(0.0, sim.ecmo_settings.fdo2, sim.current_flow), 'gas-off outlet refresh')
            must(sim.engine.advance_time_s(p['log_s']), f'advance_time_s during {label}')
            sample(label)

    # initialisation includes v2.2's 120-s stabilisation (PulseSimulator.initialize_patient)
    if not sim.initialize_patient(prof, left, right):
        raise RuntimeError(f'{pid}: initialize_engine failed')
    sim.ecmo_settings = G.ECMOProtocolSettings()
    sim.ventilator = G.VentilatorSettings()
    must(sim.set_inspired_o2(p['spontaneous_fio2']), 'supplemental O2')
    adv(p['settle_s'], 'settle')
    if p['v22_schedule']:
        # v2.2: advance_until_stable before the pre-ECMO reading (generate_labeled_dataset._generate_single_example_elso)
        sim.advance_until_stable(max_time_s=120, check_interval_s=10, threshold_pct=2.0, min_stable_checks=2)
        sample('baseline')
    else:
        adv(p['baseline_s'], 'baseline')

    must(sim.attach_ecmo(p['blood_flow_L_min']), 'attach ECMO')
    sim.ecmo_settings.blood_flow = p['blood_flow_L_min']
    sim.ecmo_settings.sweep_gas_level = 1.0
    sim.ecmo_settings.fdo2 = 1.0
    step_s = p['step_min'] * 60
    adv(step_s, 'fs')
    for f in p['fdo2_steps']:
        must(sim.set_fdo2(f), f'FdO2 {f}')
        adv(step_s, f'fdo2_{int(round(f * 100))}')
    sweep_s = (p['step_min'] if p['v22_schedule'] else p['sweep_step_min']) * 60
    for L in p['sweep_steps_L_min']:
        must(sim.set_sweep_gas_level(L / full), f'sweep {L}')
        adv(sweep_s, f'sg_{L:g}')
    must(sim.set_sweep_gas_level(0.0), 'sweep 0')
    adv(p['offsweep_min'] * 60, 'off', gas_off=True)
    wall = time.time() - t_wall

    row = dict(patient_id=pid, patient_index=idx, patient_seed=seed0 + idx, arm=arm, sex=1 if prof.sex == 'male' else 0,
               age=prof.age, weight=prof.weight, height=prof.height, bsa=prof.bsa, ards_class=prof.ards_severity,
               etiology=prof.etiology, days_on_ecmo=prof.days_on_ecmo, has_copd=int(prof.has_copd),
               has_pulmonary_fibrosis=int(prof.has_pulmonary_fibrosis), recovery_rate=prof.recovery_rate,
               initial_severity_left=prof.initial_ards_severity_left, initial_severity_right=prof.initial_ards_severity_right,
               entry_severity_left=left, entry_severity_right=right,
               entry_severity=(left + right) / 2, severity_override='' if severity_override is None else severity_override,
               wall_s=round(wall, 1), pulse_version='4.3.2', v22_schedule=int(p['v22_schedule']))
    d = G3.derive(log, p, p['spontaneous_fio2'])
    # not measurable on 4.3.2 (no membrane device): conservation and device read-backs; the sweep / flow columns hold the
    # commanded values, so their "read-back" would be trivially true
    for k in ('offsweep_max_abs_o2_transfer_late', 'offsweep_max_abs_co2_transfer_late', 'readback_sweep_ok',
              'readback_flow_ok'):
        d[k] = ''
    for k in list(d):
        if any(k.endswith('_' + v) for v in DEVICE_ONLY):
            d[k] = ''
        elif k.endswith(('_ecmo_sweep_lmin', '_ecmo_flow_lmin')):
            d['cmd_' + k] = d.pop(k)
    row.update(d)
    # v2.2's rule on the same log: last off-sweep sample (125 min) and no single-sample pre-challenge failure
    row['label_v22_rule'] = int(row['label_elso_end'] and not row['fail_readiness'] and not row['fail_fdo2_wean'] and
                                not row['fail_sweep_wean'])
    if not row['readback_fio2_ok']:
        raise RuntimeError(f"{pid}: FiO2 read-back {row['baseline_fio2_readback']} != {p['spontaneous_fio2']}")

    if ts_path:
        with gzip.open(ts_path, 'wt', newline='') as f:
            w = csv.DictWriter(f, fieldnames=['t_s', 'label', 'min_after_off'] + list(G3.READ_VARS), extrasaction='ignore')
            w.writeheader()
            for r in log:
                w.writerow(r)
    if out_fh:
        out_fh.flush()
    return row
