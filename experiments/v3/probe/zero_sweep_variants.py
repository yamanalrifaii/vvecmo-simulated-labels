#!/usr/bin/env python3
"""Phase 0 follow-up: does Pulse 4.4.0's oxygenator stop exchanging O2 when sweep is set to 0, and does that depend on
the FdO2 and sweep at switch-off? StandardFemale, ARDS 0.3 both lungs, ambient FiO2 0.30, oxygenator of Kitware's
SchmidtEtAlDigitalTwins.py (see probe_pulse440.py). Variants run in parallel; output zero_sweep_variants.json."""
import json, os, sys, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.expanduser('~/pulse-install-4.4.0')
VARIANTS = {'A_fdo2_1.0_sweep_4_to_0': (1.0, 4.0), 'B_fdo2_0.21_sweep_4_to_0': (0.21, 4.0), 'C_fdo2_0.21_sweep_1_to_0': (0.21, 1.0),
            'D_fdo2_1.0_sweep_1_to_0': (1.0, 1.0)}
TIMES = [0.5, 1, 2, 5, 10, 30, 60]


def run(name):
    sys.path.insert(0, HERE)
    import probe_pulse440 as pr
    pr.import_pulse(ROOT)
    os.chdir(os.path.join(ROOT, 'bin'))
    fdo2, sweep = VARIANTS[name]
    U = pr.U
    names, drm = pr.requests()
    eng = pr.PulseEngine(); eng.set_log_filename(os.path.join(HERE, 'out', f'zs_{name}.log')); eng.log_to_console(False)
    pc = pr.SEPatientConfiguration(); pc.set_data_root_dir(os.path.join(ROOT, 'bin') + '/')
    pc.set_patient_file('./patients/StandardFemale.json')
    a = pc.get_conditions().get_acute_respiratory_distress_syndrome()
    a.get_severity(pr.eLungCompartment.LeftLung).set_value(0.3); a.get_severity(pr.eLungCompartment.RightLung).set_value(0.3)
    assert eng.initialize_engine(pc, drm)
    env = pr.SEChangeEnvironmentalConditions(); ec = env.get_environmental_conditions(); ec.remove_ambient_gasses()
    ec.get_ambient_gas('Nitrogen').get_fraction_amount().set_value(1 - 0.30 - 4e-4)
    ec.get_ambient_gas('Oxygen').get_fraction_amount().set_value(0.30)
    ec.get_ambient_gas('CarbonDioxide').get_fraction_amount().set_value(4e-4)
    eng.process_actions([env]); eng.advance_time_s(600)
    cfg = pr.ECMOCfg(); s = cfg.get_settings()
    s.set_inlet_location(pr.eCannula.InferiorVenaCava); s.set_outlet_location(pr.eCannula.RightAtrium)
    s.get_pump_flow().set_value(4.0, U.VolumePerTimeUnit.L_Per_min)
    s.get_sweep_gas_flow().set_value(sweep, U.VolumePerTimeUnit.L_Per_min)
    s.get_fraction_of_inspired_oxygen().set_value(fdo2)
    s.get_oxygen_membrane_diffusing_capacity().set_value(0.53, U.VolumePerTimePressureUnit.mL_Per_min_mmHg)
    s.get_carbon_dioxide_membrane_diffusing_capacity().set_value(14.0, U.VolumePerTimePressureUnit.mL_Per_min_mmHg)
    s.get_supply_pressure().set_value(0.0, U.PressureUnit.mmHg); s.get_infuser_rate().set_value(0.0, U.VolumePerTimeUnit.mL_Per_s)
    s.get_oxygenator_liquid_volume().set_value(250, U.VolumeUnit.mL)
    eng.process_actions([cfg]); eng.advance_time_s(600)

    def snap():
        r = eng.pull_data(); d = {k: float(r[i + 1]) for i, k in enumerate(names)}
        return {k: d[k] for k in ('pao2', 'paco2', 'ecmo_sweep_lmin', 'ecmo_o2_mlmin', 'ecmo_co2_mlmin', 'gas_po2', 'gas_pco2',
                                  'in_po2', 'out_po2', 'in_pco2', 'out_pco2')}
    res = {'on_sweep': snap()}
    s.get_sweep_gas_flow().set_value(0.0, U.VolumePerTimeUnit.L_Per_min); eng.process_actions([cfg])
    t = 0.0
    for m in TIMES:
        eng.advance_time_s((m - t) * 60); t = m
        res[f'off_{m}min'] = snap()
    return name, res


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    with mp.Pool(4) as p:
        out = dict(p.map(run, list(VARIANTS)))
    json.dump(out, open(os.path.join(HERE, 'out', 'zero_sweep_variants.json'), 'w'), indent=1)
    for name, res in out.items():
        print(f'\n{name}')
        for k, v in res.items():
            print(f"  {k:12s} O2 {v['ecmo_o2_mlmin']:9.3f} mL/min  CO2 {v['ecmo_co2_mlmin']:8.3f}  gas PO2 {v['gas_po2']:7.1f}  gas PCO2 {v['gas_pco2']:6.1f}"
                  f"  out-in PO2 {v['out_po2'] - v['in_po2']:8.3f}  PaO2 {v['pao2']:6.1f}  PaCO2 {v['paco2']:5.1f}  sweep {v['ecmo_sweep_lmin']:.2f}")
