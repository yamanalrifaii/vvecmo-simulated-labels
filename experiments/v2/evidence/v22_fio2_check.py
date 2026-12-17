"""Validate the v2.2 supplemental-O2 change (ELSO_DEFAULTS['patient_fio2'] = 0.30) on local Pulse 4.3.2.

  <Pulse-enabled python> experiments/v2/evidence/v22_fio2_check.py

1. Read-back: a StandardMale engine with data requests on the Ambient and Carina O2 volume fractions; the generator's
   own PulseSimulator.set_inspired_o2(0.30) is applied and the fractions are read before and after.
2. Reproduction: 4 Pilot A patients (data/pilot_grid_v21.csv, generated on the vast.ai box) replayed with the new
   generator at patient_fio2 = 0.21 must match the box rows (cross-platform tolerance) with identical labels.
   This is also the v2.1 cross-platform replay.
3. Effect: the same 4 patients at the v2.2 default (0.30).
Pilot settings are replayed exactly: seed 20261010 + index, fixed entry severity = grid[index % 8], frozen injury,
v2 actuation, ELSO protocol, membrane 35 / 713. Output: v22_fio2_check.json / .csv"""
import hashlib, json, os, sys, time, multiprocessing as mp
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
BIN = os.path.join(os.environ.get('PULSE_INSTALL', os.path.expanduser('~/pulse-install')), 'bin')
PATHS = [BIN, os.path.join(os.environ.get('PULSE_INSTALL', os.path.expanduser('~/pulse-install')), 'python'), os.path.join(REPO, 'simulations')]
GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
IDX = [32, 80, 52, 39]          # COPD+fibrosis 0.05, COPD 0.05, no COPD 0.25 (boundary), no COPD 0.40


def _setup():
    for p in PATHS:
        if p not in sys.path: sys.path.insert(0, p)
    os.chdir(BIN)
    import generate_labeled_dataset as G
    G.PulseSimulator.MEMBRANE_PCO2_MMHG = 35.0
    G.PulseSimulator.MEMBRANE_PO2_SLOPE = 713.0
    return G


def worker(task):
    idx, fio2 = task
    import random
    G = _setup()
    random.seed(20261010 + idx); np.random.seed(20261010 + idx)
    t0 = time.time()
    ex = G.generate_single_example(f'VV_{idx + 1:04d}', G.PulseSimulator(), injury_mode='frozen', entry_retire=None,
                                   entry_severity_override=GRID[idx % 8], trial_checkpoints_min=(15, 30, 60, 120),
                                   ecmo_actuation='v2', protocol='elso',
                                   elso_params={} if fio2 is None else {'patient_fio2': fio2})
    row = G.flatten_example_to_row(ex)
    row['wall_s'] = time.time() - t0
    return task, row


def readback():
    G = _setup()
    from pulse.engine.PulseEngine import PulseEngine
    from pulse.cdm.patient import SEPatientConfiguration
    from pulse.cdm.engine import SEDataRequest, SEDataRequestManager
    from pulse.cdm.scalars import PressureUnit
    reqs = [SEDataRequest.create_gas_compartment_substance_request('Ambient', 'Oxygen', 'VolumeFraction'),
            SEDataRequest.create_gas_compartment_substance_request('Carina', 'Oxygen', 'VolumeFraction'),
            SEDataRequest.create_physiology_request('ArterialOxygenPressure', unit=PressureUnit.mmHg)]
    eng = PulseEngine(); eng.log_to_console(False)
    pc = SEPatientConfiguration(); pc.set_data_root_dir(BIN + '/'); pc.set_patient_file('./patients/StandardMale.json')
    assert eng.initialize_engine(pc, SEDataRequestManager(reqs)), 'engine init failed'

    def sample(settle_s, n=40, dt=0.25):
        """Advance settle_s, then sample every dt seconds (same dt in both windows: no aliasing)."""
        eng.advance_time_s(settle_s)
        out = []
        for _ in range(n):
            eng.advance_time_s(dt); r = eng.pull_data(); out.append([float(r[1]), float(r[2]), float(r[3])])
        a = np.array(out)
        return {'ambient_o2_fraction': float(a[-1, 0]), 'carina_o2_fraction_max': float(a[:, 1].max()),
                'carina_o2_fraction_min': float(a[:, 1].min()), 'pao2_end': float(a[-1, 2]),
                'window_s': n * dt, 'dt_s': dt}
    before = sample(60)
    sim = G.PulseSimulator(); sim.engine = eng
    ok = sim.set_inspired_o2(0.30)
    after = sample(600)
    return {'set_inspired_o2_returned': bool(ok), 'simulator_fio2': sim.fio2, 'before_room_air': before,
            'after_fio2_0.30_600s': after}


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    gsha = hashlib.sha256(open(os.path.join(REPO, 'simulations', 'generate_labeled_dataset.py'), 'rb').read()).hexdigest()
    with mp.Pool(1) as pool:
        rb = pool.apply(readback)
    print('readback', json.dumps(rb, indent=1), flush=True)
    tasks = [(i, 0.21) for i in IDX] + [(i, None) for i in IDX]
    with mp.Pool(len(tasks)) as pool:
        res = dict(pool.map(worker, tasks))
    pilot = pd.read_csv(os.path.join(REPO, 'data', 'pilot_grid_v21.csv'))
    pilot['idx'] = pilot.patient_id.str[3:].astype(int) - 1
    pilot = pilot.set_index('idx')
    skip = {'wall_s', 'gen_wall_s', 'patient_seed', 'o2_conc_scale', 'pulse_available', 'entry_severity_override'}
    out = {'generator_sha256': gsha, 'readback': rb, 'patients': {}}
    rows = []
    for i in IDX:
        r21, r30, ref = res[(i, 0.21)], res[(i, None)], pilot.loc[i]
        num = [c for c in r21 if c in ref.index and c not in skip
               and isinstance(r21[c], (int, float, np.floating, np.integer)) and pd.api.types.is_number(ref[c])]
        diffs = {c: abs(float(r21[c]) - float(ref[c])) for c in num if pd.notna(ref[c]) and np.isfinite(float(r21[c]))}
        worst = max(diffs, key=diffs.get)
        p = {'severity': GRID[i % 8], 'copd': int(ref.pulse_copd_condition), 'fibrosis': int(ref.pulse_fibrosis_condition),
             'repro_021_vs_box': {'n_numeric_cols': len(diffs), 'max_abs_diff': diffs[worst], 'argmax': worst,
                                  'n_exact': int(sum(v == 0 for v in diffs.values())),
                                  'label_box': int(ref.weaning_success), 'label_local': int(r21['weaning_success']),
                                  'patient_fio2_local': r21.get('patient_fio2')},
             'fio2_030': {'patient_fio2': r30.get('patient_fio2'), 'label': int(r30['weaning_success']),
                          'failure_reason': r30.get('failure_reason'), 'phase_reached': r30.get('protocol_phase_reached'),
                          'ambient_o2_readback': r30.get('ambient_o2_fraction_readback'),
                          'readback_021_run': r21.get('ambient_o2_fraction_readback'),
                          # steady-state check: v2.1 room air had trial_120 - baseline median +0.57 (range -0.13..+1.40)
                          'trial120_minus_baseline_pao2_030': float(r30['trial_120min_pao2']) - float(r30['baseline_pao2']),
                          'trial120_minus_baseline_pao2_021': float(r21['trial_120min_pao2']) - float(r21['baseline_pao2'])}}
        for c in ('baseline_pao2', 'bf_4_0L_pao2', 'fdo2_21pct_pao2', 'sg_25pct_pao2', 'trial_120min_pao2',
                  'trial_120min_spo2', 'trial_120min_paco2', 'trial_120min_ph', 'trial_120min_rr', 'final_pf_ratio'):
            if c in r21 and c in r30:
                p['fio2_030'][c] = {'fio2_021': float(r21[c]), 'fio2_030': float(r30[c]), 'delta': float(r30[c]) - float(r21[c])}
        out['patients'][str(i)] = p
        rows.append({'idx': i, **{f'f021_{k}': v for k, v in r21.items()}, **{f'f030_{k}': v for k, v in r30.items()}})
    out['all_labels_reproduced'] = all(v['repro_021_vs_box']['label_box'] == v['repro_021_vs_box']['label_local']
                                       for v in out['patients'].values())
    out['max_abs_diff_021_vs_box'] = max(v['repro_021_vs_box']['max_abs_diff'] for v in out['patients'].values())
    pd.DataFrame(rows).to_csv(os.path.join(HERE, 'v22_fio2_check.csv'), index=False)
    json.dump(out, open(os.path.join(HERE, 'v22_fio2_check.json'), 'w'), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))
