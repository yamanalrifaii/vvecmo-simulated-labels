#!/usr/bin/env python3
"""
How to set the ventilator circuit volumes without disturbing the PC-AC settings (2026-10-25). vent_deadspace.py sent a
SEMechanicalVentilatorConfiguration (merge Append, only YPieceVolume / ConnectionVolume) with the PC-AC action, and the
generator's read-back rejected every run: delivered FiO2 no longer matched 0.60. Probe on the StandardMale state (fast):
apply each variant, advance 60 s, read delivered O2 fraction, Y-piece and connection compartment volumes, VT and RR.
Usage (repo root):
  PYTHONPATH=~/pulse-install-4.4.0/bin:~/pulse-install-4.4.0/python ~/pulse440/venv/bin/python experiments/v3/checks/vent_cfg_probe.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'simulations'))
import generate_v3 as G3  # noqa: E402

P = G3.Pulse440(os.path.expanduser('~/pulse-install-4.4.0'))
from pulse.cdm.mechanical_ventilator_actions import SEMechanicalVentilatorConfiguration  # noqa: E402
from pulse.cdm.enums import eMergeType  # noqa: E402

E, U = P.E, P.U
R = E.SEDataRequest
NAMES = ['fio2', 'ypiece_ml', 'connection_ml', 'vt_ml', 'rr', 'paco2']
REQS = [R.create_gas_compartment_substance_request('MechanicalVentilatorInspiratoryValve', 'Oxygen', 'VolumeFraction'),
        R.create_gas_compartment_request('MechanicalVentilatorYPiece', 'Volume', unit=U.VolumeUnit.mL),
        R.create_gas_compartment_request('MechanicalVentilatorConnection', 'Volume', unit=U.VolumeUnit.mL),
        R.create_physiology_request('TidalVolume', unit=U.VolumeUnit.mL),
        R.create_physiology_request('RespirationRate', unit=U.FrequencyUnit.Per_min),
        R.create_physiology_request('ArterialCarbonDioxidePressure', unit=U.PressureUnit.mmHg)]
p = G3.V3_DEFAULTS


def pcac():
    v = P.PCV()
    v.set_connection(P.eSwitch.On)
    v.set_mode(P.PCMode.AssistedControl)
    v.get_fraction_inspired_oxygen().set_value(p['vent_fio2'])
    v.get_inspiratory_pressure().set_value(p['vent_pip_cmH2O'], U.PressureUnit.cmH2O)
    v.get_positive_end_expired_pressure().set_value(p['vent_peep_cmH2O'], U.PressureUnit.cmH2O)
    v.get_respiration_rate().set_value(p['vent_backup_rr'], U.FrequencyUnit.Per_min)
    v.get_inspiratory_period().set_value(p['vent_ti_s'], U.TimeUnit.s)
    v.get_slope().set_value(p['vent_slope_s'], U.TimeUnit.s)
    return v


def volumes(ml, fio2=None):
    c = SEMechanicalVentilatorConfiguration()
    c.set_merge_type(eMergeType.Append)
    s = c.get_settings()
    s.get_y_piece_volume().set_value(ml, U.VolumeUnit.mL)
    s.get_connection_volume().set_value(ml, U.VolumeUnit.mL)
    if fio2 is not None:
        s.get_fraction_inspired_gas('Oxygen').get_fraction_amount().set_value(fio2)
    return c


def run(name, steps):
    eng = P.PulseEngine()
    eng.log_to_console(False)
    eng.set_log_filename(os.path.join(HERE, 'vent_cfg_probe', name + '.log'))
    if not eng.serialize_from_file(os.path.join(P.root, 'bin', 'states', 'StandardMale@0s.json'), E.SEDataRequestManager(REQS)):
        raise RuntimeError('state load failed')
    for s in steps:
        if isinstance(s, (int, float)):
            eng.advance_time_s(s)
        else:
            eng.process_actions(s)
    eng.advance_time_s(60)
    r = eng.pull_data()
    print(f'{name:28s}', '  '.join(f'{k} {float(v):.4g}' for k, v in zip(NAMES, r[1:])), flush=True)


if __name__ == '__main__':
    os.makedirs(os.path.join(HERE, 'vent_cfg_probe'), exist_ok=True)
    os.chdir(os.path.join(P.root, 'bin'))
    run('pc_only', [[pcac()]])
    run('pc+cfg_same_call', [[pcac(), volumes(10)]])
    run('pc_then_cfg_2s', [[pcac()], 2, [volumes(10)]])
    run('pc+cfg_with_fio2_same_call', [[pcac(), volumes(10, fio2=p['vent_fio2'])]])
    run('cfg_then_pc_same_call', [[volumes(10), pcac()]])
    run('pc_then_cfg_no_advance', [[pcac()], [volumes(10)]])
    run('pc_then_cfg_one_step', [[pcac()], 0.02, [volumes(10)]])
