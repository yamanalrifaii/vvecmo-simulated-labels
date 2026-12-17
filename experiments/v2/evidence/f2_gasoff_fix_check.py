"""Validate the v2.1 gas-off fix: replay the 8 patients of f2_gasoff_residual.py with the PATCHED generator
(default gasoff_refresh_s = 60, no proxy) and compare with arm B (proxy-refreshed) of that experiment.
Run with the Pulse-enabled Python. Output: f2_gasoff_fix_check.json / .csv"""
import json, os, sys, time, multiprocessing as mp
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
IDX = [266, 4631, 4402, 1660, 4740, 437, 870, 3676]
COLS = ['sg_0pct_pao2', 'trial_120min_pao2', 'trial_120min_paco2', 'trial_120min_pvo2', 'trial_120min_rx_po2',
        'trial_120min_spo2', 'weaning_success']

def worker(i):
    import random, numpy as np
    for p in [os.path.join(os.environ.get('PULSE_INSTALL', os.path.expanduser('~/pulse-install')), 'bin'), os.path.join(os.environ.get('PULSE_INSTALL', os.path.expanduser('~/pulse-install')), 'python'), os.path.join(REPO, 'simulations')]:
        if p not in sys.path: sys.path.insert(0, p)
    os.chdir(os.path.join(os.environ.get('PULSE_INSTALL', os.path.expanduser('~/pulse-install')), 'bin'))
    import generate_labeled_dataset as G
    G.PulseSimulator.MEMBRANE_PCO2_MMHG = 35.0
    G.PulseSimulator.MEMBRANE_PO2_SLOPE = 713.0
    random.seed(20261010 + i); np.random.seed(20261010 + i)
    t0 = time.time()
    ex = G.generate_single_example(f'VV_{i+1:04d}', G.PulseSimulator(), injury_mode='frozen',
                                   entry_retire={'fast': 0.565, 'medium': 0.315, 'slow': 0.015},
                                   entry_severity_override=None, trial_checkpoints_min=(15, 30, 60, 120),
                                   ecmo_actuation='v2', protocol='elso', elso_params={})
    row = G.flatten_example_to_row(ex)
    row['wall_s'] = time.time() - t0
    return i, row

if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    import hashlib
    gsha = hashlib.sha256(open(os.path.join(REPO, 'simulations', 'generate_labeled_dataset.py'), 'rb').read()).hexdigest()
    with mp.Pool(8) as pool:
        res = dict(pool.map(worker, IDX))
    ref = pd.read_csv(os.path.join(HERE, 'f2_gasoff_residual_patients.csv')).set_index('patient_index')
    rows = []
    for i in IDX:
        r = res[i]; rr = {'patient_index': i, 'patient_id': r['patient_id'], 'gasoff_refresh_s': r.get('gasoff_refresh_s')}
        for c in COLS:
            fixed = r[c]
            b = ref.loc[i, f'B_{c}'] if f'B_{c}' in ref.columns else None
            a = ref.loc[i, f'A_{c}'] if f'A_{c}' in ref.columns else None
            rr[f'fixed_{c}'] = fixed; rr[f'armB_{c}'] = b; rr[f'armA_v2_{c}'] = a
            if b is not None and pd.notna(b): rr[f'fixed_minus_armB_{c}'] = float(fixed) - float(b)
        rr['fixed_rx_minus_pvo2_120'] = r['trial_120min_rx_po2'] - r['trial_120min_pvo2']
        rows.append(rr)
    df = pd.DataFrame(rows); df.to_csv(os.path.join(HERE, 'f2_gasoff_fix_check.csv'), index=False)
    diffs = [c for c in df.columns if c.startswith('fixed_minus_armB_')]
    out = {'generator_sha256': gsha, 'patients': IDX,
           'max_abs_fixed_minus_armB': {c: float(df[c].abs().max()) for c in diffs},
           'fixed_rx_minus_pvo2_120_range': [float(df.fixed_rx_minus_pvo2_120.min()), float(df.fixed_rx_minus_pvo2_120.max())],
           'labels_fixed': df['fixed_weaning_success'].tolist(), 'labels_armB': df['armB_weaning_success'].tolist(),
           'labels_v2': df['armA_v2_weaning_success'].tolist()}
    json.dump(out, open(os.path.join(HERE, 'f2_gasoff_fix_check.json'), 'w'), indent=1)
    print(json.dumps(out, indent=1))
