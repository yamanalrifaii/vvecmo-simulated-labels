"""Cross-platform replay of the v2.2 dataset of record: 4 patients of data/vv_ecmo_pulse_v22_5000.csv (generated on
Linux x86, vast.ai) replayed on local Pulse 4.3.2 (macOS arm64) with the same generator, seeds and settings
(seed 20261010 + index, retire 0.37 / 0.12 / -0.18, ELSO defaults incl. FiO2 0.30). Patients are chosen
deterministically: the patient closest to the 70 mmHg threshold with and without COPD, the highest and the lowest entry
severity. Output: v22_replay_check.json / .csv.

  <Pulse-enabled python> experiments/v2/evidence/v22_replay_check.py"""
import hashlib, json, os, sys, time, multiprocessing as mp
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
BIN = os.path.join(os.environ.get('PULSE_INSTALL', os.path.expanduser('~/pulse-install')), 'bin')
PATHS = [BIN, os.path.join(os.environ.get('PULSE_INSTALL', os.path.expanduser('~/pulse-install')), 'python'), os.path.join(REPO, 'simulations')]
CSV = os.path.join(REPO, 'data', 'vv_ecmo_pulse_v22_5000.csv')
RETIRE = {'fast': 0.37, 'medium': 0.12, 'slow': -0.18}


def worker(idx):
    import random
    for p in PATHS:
        if p not in sys.path: sys.path.insert(0, p)
    os.chdir(BIN)
    import generate_labeled_dataset as G
    G.PulseSimulator.MEMBRANE_PCO2_MMHG = 35.0
    G.PulseSimulator.MEMBRANE_PO2_SLOPE = 713.0
    random.seed(20261010 + idx); np.random.seed(20261010 + idx)
    t0 = time.time()
    ex = G.generate_single_example(f'VV_{idx + 1:04d}', G.PulseSimulator(), injury_mode='frozen', entry_retire=RETIRE,
                                   entry_severity_override=None, trial_checkpoints_min=(15, 30, 60, 120),
                                   ecmo_actuation='v2', protocol='elso', elso_params={})
    row = G.flatten_example_to_row(ex)
    row['wall_s'] = time.time() - t0
    return idx, row


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    d = pd.read_csv(CSV, low_memory=False)
    d['idx'] = d.patient_id.str[3:].astype(int) - 1
    gap = (d.trial_120min_pao2 - 70).abs()
    pick = [int(d.loc[gap[d.pulse_copd_condition == 0].idxmin(), 'idx']),
            int(d.loc[gap[d.pulse_copd_condition == 1].idxmin(), 'idx']),
            int(d.loc[d.entry_ards_severity.idxmax(), 'idx']),
            int(d.loc[d.entry_ards_severity.idxmin(), 'idx'])]
    pick = list(dict.fromkeys(pick))
    gsha = hashlib.sha256(open(os.path.join(REPO, 'simulations', 'generate_labeled_dataset.py'), 'rb').read()).hexdigest()
    with mp.Pool(len(pick)) as pool:
        res = dict(pool.map(worker, pick))
    ref = d.set_index('idx')
    skip = {'wall_s', 'gen_wall_s', 'patient_seed', 'o2_conc_scale', 'pulse_available', 'entry_severity_override', 'idx'}
    out = {'generator_sha256': gsha, 'patients': {}}
    rows = []
    for i in pick:
        r, b = res[i], ref.loc[i]
        num = [c for c in r if c in b.index and c not in skip and isinstance(r[c], (int, float, np.floating, np.integer))
               and pd.api.types.is_number(b[c]) and pd.notna(b[c]) and np.isfinite(float(r[c]))]
        diffs = {c: abs(float(r[c]) - float(b[c])) for c in num}
        worst = max(diffs, key=diffs.get)
        out['patients'][str(i)] = {'patient_id': b.patient_id, 'copd': int(b.pulse_copd_condition),
                                   'entry_severity': float(b.entry_ards_severity),
                                   'offsweep_pao2_box': float(b.trial_120min_pao2), 'offsweep_pao2_local': float(r['trial_120min_pao2']),
                                   'label_box': int(b.weaning_success), 'label_local': int(r['weaning_success']),
                                   'n_numeric_cols': len(diffs), 'n_exact': int(sum(v == 0 for v in diffs.values())),
                                   'max_abs_diff': diffs[worst], 'argmax': worst,
                                   'readback_local': r.get('ambient_o2_fraction_readback')}
        rows.append({'idx': i, **{f'local_{k}': v for k, v in r.items()}})
    out['max_abs_diff_all'] = max(p['max_abs_diff'] for p in out['patients'].values())
    out['labels_identical'] = all(p['label_box'] == p['label_local'] for p in out['patients'].values())
    pd.DataFrame(rows).to_csv(os.path.join(HERE, 'v22_replay_check.csv'), index=False)
    json.dump(out, open(os.path.join(HERE, 'v22_replay_check.json'), 'w'), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))
