#!/usr/bin/env python3
"""Phase 1a diagnostic 2: does explicit breath cycling/triggering fix Pulse 4.4.0's CPAP/pressure-support mode?
StandardMale ARDS 0.0 and 0.3; CPAP PS 10, PEEP 10, FiO2 0.60; default trigger; expiration cycle flow 5/10/20 L/min
(or the default respiratory-model cycling). 600 s after connection. Output cpap_cycle_check.json."""
import json, os, sys, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser('~/pulse-install-4.4.0')
CYCLES = [None, 5.0, 10.0, 20.0]
SEVS = [0.0, 0.3]


def run(job):
    cyc, sev = job
    sys.path.insert(0, HERE)
    import probe_pulse440 as pr
    pr.import_pulse(ROOT); os.chdir(os.path.join(ROOT, 'bin'))
    from pulse.cdm.mechanical_ventilator_actions import SEMechanicalVentilatorContinuousPositiveAirwayPressure as CPAP
    from pulse.cdm.mechanical_ventilator import eSwitch
    U = pr.U
    names, drm = pr.requests()
    eng = pr.PulseEngine(); eng.set_log_filename(os.path.join(HERE, 'out_vent', f'cycle_{cyc}_{sev}.log')); eng.log_to_console(False)
    pc = pr.SEPatientConfiguration(); pc.set_data_root_dir(os.path.join(ROOT, 'bin') + '/')
    pc.set_patient_file('./patients/StandardMale.json')
    if sev > 0:
        a = pc.get_conditions().get_acute_respiratory_distress_syndrome()
        a.get_severity(pr.eLungCompartment.LeftLung).set_value(sev); a.get_severity(pr.eLungCompartment.RightLung).set_value(sev)
    eng.initialize_engine(pc, drm); eng.advance_time_s(120)
    v = CPAP(); v.set_connection(eSwitch.On)
    v.get_fraction_inspired_oxygen().set_value(0.60)
    v.get_delta_pressure_support().set_value(10.0, U.PressureUnit.cmH2O)
    v.get_positive_end_expired_pressure().set_value(10.0, U.PressureUnit.cmH2O)
    v.get_slope().set_value(0.2, U.TimeUnit.s)
    if cyc is not None:
        # trigger flow not set: the 4.4.0 python serializer writes it to a non-existent field (InspirationCycleFlow)
        v.get_expiration_cycle_flow().set_value(cyc, U.VolumePerTimeUnit.L_Per_min)
    eng.process_actions([v]); eng.advance_time_s(600)
    r = eng.pull_data(); d = {k: float(r[i + 1]) for i, k in enumerate(names)}
    return f'cycle={cyc}|sev={sev}', {k: d[k] for k in ('rr', 'vt_ml', 've_lmin', 'paco2', 'pao2', 'ph', 'etco2')}


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    with mp.Pool(4) as p:
        res = dict(p.map(run, [(c, s) for s in SEVS for c in CYCLES]))
    json.dump(res, open(os.path.join(HERE, 'out_vent', 'cpap_cycle_check.json'), 'w'), indent=1)
    for k, x in res.items():
        print(f"{k:22s} RR {x['rr']:5.1f} VT {x['vt_ml']:6.0f} mL VE {x['ve_lmin']:5.2f} PaCO2 {x['paco2']:6.1f} pH {x['ph']:.3f} PaO2 {x['pao2']:6.1f}")
