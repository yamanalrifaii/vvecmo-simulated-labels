#!/usr/bin/env python3
"""Phase 1a diagnostic: is Pulse 4.4.0's CPAP/pressure-support mode itself producing rapid shallow breathing and
hypercapnia? StandardMale, ARDS 0.0 (healthy) and 0.3; no ECMO; 600 s after each set-up. Output vent_mode_check.json."""
import json, os, sys, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser('~/pulse-install-4.4.0')
SETUPS = ['none', 'cpap_ps8_peep5_fio2_021', 'cpap_ps10_peep10_fio2_060', 'pcac_pip20_peep10_rr12_fio2_060']
SEVS = [0.0, 0.3]


def run(job):
    setup, sev = job
    sys.path.insert(0, HERE)
    import probe_pulse440 as pr
    pr.import_pulse(ROOT); os.chdir(os.path.join(ROOT, 'bin'))
    from pulse.cdm.mechanical_ventilator_actions import (SEMechanicalVentilatorContinuousPositiveAirwayPressure as CPAP,
                                                         SEMechanicalVentilatorPressureControl as PC,
                                                         eMechanicalVentilator_PressureControlMode as PCMode)
    from pulse.cdm.mechanical_ventilator import eSwitch
    U = pr.U
    names, drm = pr.requests()
    eng = pr.PulseEngine(); eng.set_log_filename(os.path.join(HERE, 'out_vent', f'mode_{setup}_{sev}.log')); eng.log_to_console(False)
    pc = pr.SEPatientConfiguration(); pc.set_data_root_dir(os.path.join(ROOT, 'bin') + '/')
    pc.set_patient_file('./patients/StandardMale.json')
    if sev > 0:
        a = pc.get_conditions().get_acute_respiratory_distress_syndrome()
        a.get_severity(pr.eLungCompartment.LeftLung).set_value(sev); a.get_severity(pr.eLungCompartment.RightLung).set_value(sev)
    if not eng.initialize_engine(pc, drm):
        return f'{setup}|{sev}', {'error': 'init failed'}
    eng.advance_time_s(120)
    if setup.startswith('cpap'):
        v = CPAP(); v.set_connection(eSwitch.On)
        ps, peep, fio2 = (8.0, 5.0, 0.21) if 'ps8' in setup else (10.0, 10.0, 0.60)
        v.get_fraction_inspired_oxygen().set_value(fio2)
        v.get_delta_pressure_support().set_value(ps, U.PressureUnit.cmH2O)
        v.get_positive_end_expired_pressure().set_value(peep, U.PressureUnit.cmH2O)
        v.get_slope().set_value(0.2, U.TimeUnit.s)
        eng.process_actions([v])
    elif setup.startswith('pcac'):
        v = PC(); v.set_connection(eSwitch.On); v.set_mode(PCMode.AssistedControl)
        v.get_fraction_inspired_oxygen().set_value(0.60)
        v.get_inspiratory_period().set_value(1.0, U.TimeUnit.s)
        v.get_inspiratory_pressure().set_value(20.0, U.PressureUnit.cmH2O)
        v.get_positive_end_expired_pressure().set_value(10.0, U.PressureUnit.cmH2O)
        v.get_respiration_rate().set_value(12.0, U.FrequencyUnit.Per_min)
        v.get_slope().set_value(0.1, U.TimeUnit.s)
        eng.process_actions([v])
    out = {}
    for t in (60, 300, 600):
        eng.advance_time_s(t - (0 if not out else max(int(k) for k in out)))
        r = eng.pull_data(); d = {k: float(r[i + 1]) for i, k in enumerate(names)}
        out[str(t)] = {k: d[k] for k in ('rr', 'vt_ml', 've_lmin', 'paco2', 'pao2', 'ph', 'spo2', 'etco2')}
    return f'{setup}|{sev}', out


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    os.makedirs(os.path.join(HERE, 'out_vent'), exist_ok=True)
    jobs = [(s, v) for v in SEVS for s in SETUPS]
    with mp.Pool(4) as p:
        res = dict(p.map(run, jobs))
    json.dump(res, open(os.path.join(HERE, 'out_vent', 'vent_mode_check.json'), 'w'), indent=1)
    for k, v in res.items():
        if 'error' in v:
            print(k, v); continue
        x = v['600']
        print(f"{k:40s} after 600 s: RR {x['rr']:5.1f} VT {x['vt_ml']:6.0f} mL VE {x['ve_lmin']:5.2f} PaCO2 {x['paco2']:6.1f} pH {x['ph']:.3f} PaO2 {x['pao2']:6.1f} EtCO2 {x['etco2']:5.1f}")
