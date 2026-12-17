#!/usr/bin/env python3
"""
Ventilated-arm spiral diagnostic (2026-10-25). In the pilot, 36 of 100 ventilated runs at entry severity <= 0.20 fail,
including non-COPD patients at 0.05, through a slow rise in PaCO2 off sweep followed by a rapid-shallow spiral (RR up to
~50/min, VT down to ~120 mL), apnoea and frozen RR/VT (VV_0073: PHASE0_REPORT.md "Pilot").
Test 1 (default, vent_ti_s 0.8 / 0.6): fixed Ti 1.0 s leaves too little expiratory time at high rates? Refuted: shorter Ti
fails earlier (smaller pressure-controlled VT).
Test 2 (vent_pip 25 / 28): the ventilator circuit adds 100 mL of dead space (Y-piece 0.05 L + connection 0.05 L,
SetupCircuitsAndCompartments.cpp SetupMechanicalVentilator), so PIP 20 / PEEP 10 under-ventilates even healthy lungs
(VV_0073 pre-ECMO PaCO2 45.8 vs 39.3 breathing spontaneously). Higher driving pressure, within ELSO Table 6's total
pressure <= 28 cmH2O, should remove the spiral if this is the cause.
Four non-COPD patients that failed at 0.05 in the pilot; everything else as in the pilot (same generator file, parameter
override only).
Usage (repo root):
  PYTHONPATH=~/pulse-install-4.4.0/bin:~/pulse-install-4.4.0/python ~/pulse440/venv/bin/python \
      experiments/v3/checks/vent_spiral_ti.py [param value,value]      (default: vent_ti_s 0.8,0.6)
"""
import csv
import multiprocessing as mp
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'simulations'))
OUT = os.path.join(HERE, 'vent_spiral')
PULSE_ROOT = os.path.expanduser('~/pulse-install-4.4.0')
SEED = 20261010
PATIENTS = (40, 64, 72, 144)       # VV_0041, VV_0065, VV_0073, VV_0145: no COPD, failed at 0.05 with the pilot settings
KEEP = ('patient_id', 'arm', 'entry_severity', 'has_copd', 'label_elso_end', 'label_elso_sustained',
        'ff_elso_sustained_min', 'ffs_rr_gt_28_min', 'ffs_ph_lt_7_25_min', 'ffs_paco2_gt_60_min', 'flag_apnoea_any',
        'flag_paco2_gt_100_any', 'fail_readiness', 'fail_sweep_wean', 'baseline_paco2', 'baseline_vt_ml',
        'off_5min_paco2', 'off_125min_paco2', 'off_5min_rr', 'off_125min_rr', 'wall_s')
FILES = {'vent_ti_s': 'vent_spiral_ti.csv'}  # Test 1 kept its original file name


def task(job):
    idx, name, value = job
    import generate_v3 as G3
    tag = f'VV_{idx + 1:04d}_{name}{value:g}' if name != 'vent_ti_s' else f'VV_{idx + 1:04d}_ti{value:.1f}'
    try:
        row = G3.simulate_patient(idx, SEED, 'ventilated', PULSE_ROOT, severity_override=0.05,
                                  params={name: value}, log_path=os.path.join(OUT, tag + '.log'),
                                  ts_path=os.path.join(OUT, tag + '.csv.gz'))
        out = {k: row.get(k, '') for k in KEEP}
    except Exception as e:  # recorded, not raised: one failure must not lose the others
        out = {k: '' for k in KEEP}
        out.update(patient_id=f'VV_{idx + 1:04d}', arm='ventilated', wall_s=f'ERROR {e!r}')
    out['param'], out['value'] = name, value
    return out


def main():
    name, values = (sys.argv[1], [float(v) for v in sys.argv[2].split(',')]) if len(sys.argv) > 2 else ('vent_ti_s', [0.8, 0.6])
    os.makedirs(OUT, exist_ok=True)
    jobs = [(i, name, v) for i in PATIENTS for v in values]
    ctx = mp.get_context('spawn')
    with ctx.Pool(len(jobs), maxtasksperchild=1) as pool:
        rows = pool.map(task, jobs)
    path = os.path.join(OUT, FILES.get(name, f'vent_spiral_{name}.csv'))
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=('param', 'value') + KEEP, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r['patient_id'], r['param'], r['value'], 'end', r['label_elso_end'], 'sust', r['label_elso_sustained'],
              'ffs', r['ff_elso_sustained_min'], 'apnoea', r['flag_apnoea_any'], 'readiness_fail', r['fail_readiness'],
              'PaCO2 base/off5/off125', r['baseline_paco2'], r['off_5min_paco2'], r['off_125min_paco2'],
              'VT base', r['baseline_vt_ml'], 'wall', r['wall_s'], flush=True)
    print('wrote', path)


if __name__ == '__main__':
    main()
