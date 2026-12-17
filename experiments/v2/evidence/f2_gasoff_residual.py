#!/usr/bin/env python3
"""
F2 evidence: how much does the stale "gas off" prescription of the v2 oxygenator raise
off-sweep PaO2, and how many labels does it change?

In PulseSimulator._prescribe_relative (v2 actuation), sweep 0 prescribes the circuit outlet
O2/CO2 equal to the engine's venous PO2/PCO2 *at the moment sweep is switched off*; the
prescription is never refreshed during the 2 h off-sweep challenge. As venous PO2 falls,
the stale outlet ends up ABOVE venous PO2 (median ~7 mmHg at trial_120min in the v2
dataset), i.e. "gas off" still adds a little oxygen.

Arms (same patients, same seeds, same driver call as vastai/generate_parallel_v2.py):
  A  replay        exact reproduction of the dataset generation call on this machine
                   (also measures cross-platform Pulse reproducibility vs the vast.ai row).
  B  true gas-off  identical, but sim.engine is wrapped in a proxy whose advance_time_s,
                   whenever v2 actuation + ECMO attached + sweep <= 0, advances in chunks
                   of <= 60 s and re-prescribes the outlet from the CURRENT venous blood
                   before each chunk (sim._prescribe_relative(0.0, fdo2, flow)).

Nothing under simulations/, vastai/, backend/, data/ or paper/ is modified; the wrapper is
installed by monkeypatching PulseSimulator.initialize_patient inside the arm-B worker only.

Usage:
    backend/.venv/bin/python experiments/v2/evidence/f2_gasoff_residual.py [--workers 8]
    backend/.venv/bin/python experiments/v2/evidence/f2_gasoff_residual.py --analyze-only
Per-task rows are cached in f2_gasoff_residual_runs/ (a re-run skips finished tasks).
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
SIM_DIR = os.path.join(REPO, 'simulations')
GEN = os.path.join(SIM_DIR, 'generate_labeled_dataset.py')
DATA = os.path.join(REPO, 'data', 'vv_ecmo_pulse_v2_5000.csv')
PULSE_BIN = os.path.join(os.environ.get('PULSE_INSTALL', os.path.expanduser('~/pulse-install')), 'bin')
PULSE_PY = os.path.join(os.environ.get('PULSE_INSTALL', os.path.expanduser('~/pulse-install')), 'python')
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RUN_DIR = os.path.join(OUT_DIR, 'f2_gasoff_residual_runs')
OUT_JSON = os.path.join(OUT_DIR, 'f2_gasoff_residual.json')
OUT_CSV = os.path.join(OUT_DIR, 'f2_gasoff_residual_patients.csv')

SEED = 20261010
EXPECTED_SHA_PREFIX = 'd8492790'
ENTRY_RETIRE = {'fast': 0.565, 'medium': 0.315, 'slow': 0.015}
CHECKPOINTS = (15, 30, 60, 120)
THRESH = 70.0
CHUNK_S = 60.0

# Patient selection: 6 near the threshold (spread 66-74, alternating sex, one slot reserved
# for COPD), plus one clearly above (~85) and one clearly below (~62).
NEAR_TARGETS = [(66.5, 1, None), (68.0, 0, 1), (69.5, 1, None), (70.5, 0, None),
                (72.0, 1, 1), (73.5, 0, None)]   # (target PaO2, sex, required pulse_copd_condition)
FAR_TARGETS = [85.0, 62.0]

KEY_VITALS = ['trial_120min_pao2', 'trial_120min_paco2', 'trial_120min_pvo2', 'trial_120min_ph',
              'trial_120min_spo2', 'trial_120min_hr', 'trial_120min_map', 'trial_120min_rr',
              'trial_120min_rx_po2', 'sg_0pct_pao2', 'sg_0pct_paco2', 'sg_0pct_pvo2',
              'baseline_pao2', 'baseline_paco2', 'bf_4_0L_pao2', 'fdo2_21pct_pao2',
              'sg_25pct_pao2', 'final_pao2', 'entry_ards_severity', 'weaning_success']
# columns the driver adds after flatten_example_to_row, or that are wall-clock/metadata
NON_PHYSIO = {'generation_seed', 'patient_seed', 'entry_severity_override', 'o2_conc_scale',
              'gen_wall_s', 'pulse_available'}


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


# ───────────────────────────── worker (spawned interpreter) ─────────────────────────────
class _GasOffEngineProxy:
    """Forwards everything to the real PulseEngine; advance_time_s refreshes the gas-off
    outlet prescription from the current venous blood every <= CHUNK_S seconds."""

    def __init__(self, engine, sim, chunk_s):
        object.__setattr__(self, '_engine', engine)
        object.__setattr__(self, '_sim', sim)
        object.__setattr__(self, '_chunk_s', float(chunk_s))
        object.__setattr__(self, 'n_refresh', 0)
        object.__setattr__(self, 'refresh_s', 0.0)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_engine'), name)

    def __setattr__(self, name, value):
        if name in ('n_refresh', 'refresh_s'):
            object.__setattr__(self, name, value)
        else:
            setattr(object.__getattribute__(self, '_engine'), name, value)

    def advance_time_s(self, seconds):
        eng = object.__getattribute__(self, '_engine')
        sim = object.__getattribute__(self, '_sim')
        chunk = object.__getattribute__(self, '_chunk_s')
        gas_off = (sim.ecmo_actuation == 'v2' and sim.ecmo_attached
                   and sim.ecmo_settings.sweep_gas_level <= 0)
        if not gas_off:
            return eng.advance_time_s(seconds)
        remaining = float(seconds)
        ok = True
        while remaining > 1e-9:
            dt = min(chunk, remaining)
            sim._prescribe_relative(0.0, sim.ecmo_settings.fdo2, sim.current_flow)
            self.n_refresh += 1
            self.refresh_s += dt
            r = eng.advance_time_s(dt)
            if r is False:
                return False
            ok = ok and (r is not False)
            remaining -= dt
        return ok


def worker(task):
    arm, i = task
    import random
    import numpy as np  # noqa: F811
    for p in (PULSE_BIN, PULSE_PY, SIM_DIR):
        if os.path.exists(p) and p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(PULSE_BIN)          # Pulse resolves ./patients etc. relative to cwd
    import generate_labeled_dataset as G

    G.PulseSimulator.MEMBRANE_PCO2_MMHG = 35.0
    G.PulseSimulator.MEMBRANE_PO2_SLOPE = 713.0

    proxies = []
    if arm == 'B':
        orig_init = G.PulseSimulator.initialize_patient

        def initialize_patient(self, *a, **k):
            ok = orig_init(self, *a, **k)
            if ok and self.engine is not None:
                self.engine = _GasOffEngineProxy(self.engine, self, CHUNK_S)
                proxies.append(self.engine)
            return ok
        G.PulseSimulator.initialize_patient = initialize_patient

    seed = SEED + i
    random.seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    try:
        sim = G.PulseSimulator()
        ex = G.generate_single_example(
            f"VV_{i + 1:04d}", sim, injury_mode='frozen', entry_retire=ENTRY_RETIRE,
            entry_severity_override=None, trial_checkpoints_min=CHECKPOINTS,
            ecmo_actuation='v2', protocol='elso', elso_params={})
        row = G.flatten_example_to_row(ex)
        row['arm'] = arm
        row['patient_index'] = i
        row['wall_s'] = round(time.time() - t0, 1)
        row['n_gasoff_refresh'] = proxies[-1].n_refresh if proxies else 0
        row['gasoff_refresh_s'] = proxies[-1].refresh_s if proxies else 0.0
        row['proxy_installed'] = int(bool(proxies) and isinstance(sim.engine, _GasOffEngineProxy))
        out = os.path.join(RUN_DIR, f'{arm}_{i:04d}.csv')
        pd.DataFrame([row]).to_csv(out + '.tmp', index=False)
        os.replace(out + '.tmp', out)
        return arm, i, row['wall_s'], None
    except Exception as e:  # noqa: BLE001
        return arm, i, round(time.time() - t0, 1), repr(e)


# ───────────────────────────── selection / analysis ─────────────────────────────
def select_patients(df):
    df = df.copy()
    df['i'] = df.patient_id.str[3:].astype(int) - 1
    chosen, why = [], []
    for tgt, sex, copd in NEAR_TARGETS:
        c = df[(df.trial_120min_pao2 >= 66) & (df.trial_120min_pao2 <= 74) & (df.sex == sex)
               & ~df.i.isin(chosen)]
        if copd is not None:
            c = c[c.pulse_copd_condition == copd]
        r = c.iloc[(c.trial_120min_pao2 - tgt).abs().argsort().iloc[0]]
        chosen.append(int(r.i))
        why.append(f'near-threshold target {tgt} sex={sex}' + (f' copd={copd}' if copd is not None else ''))
    for tgt in FAR_TARGETS:
        c = df[~df.i.isin(chosen)]
        r = c.iloc[(c.trial_120min_pao2 - tgt).abs().argsort().iloc[0]]
        chosen.append(int(r.i))
        why.append(f'far target {tgt}')
    return chosen, why


def reproducibility(ref, rep):
    """Max |diff| over every numeric column shared by the vast.ai row and the replay row."""
    cols = [c for c in ref.index if c in rep.index and c not in NON_PHYSIO]
    diffs = {}
    for c in cols:
        a, b = ref[c], rep[c]
        try:
            a, b = float(a), float(b)
        except (TypeError, ValueError):
            continue
        if np.isnan(a) and np.isnan(b):
            diffs[c] = 0.0
        elif np.isnan(a) or np.isnan(b):
            diffs[c] = float('inf')
        else:
            diffs[c] = abs(a - b)
    s = pd.Series(diffs)
    non_numeric_mismatch = [c for c in cols if c not in diffs and str(ref[c]) != str(rep[c])]
    return s, non_numeric_mismatch


def analyze(df, chosen, why):
    rows, repro = [], {}
    ref_all = df.set_index('patient_id')
    all_diffs = []
    for i, w in zip(chosen, why):
        pid = f'VV_{i + 1:04d}'
        ref = ref_all.loc[pid]
        pA = os.path.join(RUN_DIR, f'A_{i:04d}.csv')
        pB = os.path.join(RUN_DIR, f'B_{i:04d}.csv')
        A = pd.read_csv(pA).iloc[0] if os.path.exists(pA) else None
        B = pd.read_csv(pB).iloc[0] if os.path.exists(pB) else None
        r = {'patient_index': i, 'patient_id': pid, 'selection': w, 'sex': int(ref.sex),
             'pulse_copd_condition': int(ref.pulse_copd_condition),
             'entry_ards_severity': float(ref.entry_ards_severity)}
        for col in ('trial_120min_pao2', 'sg_0pct_pao2', 'trial_120min_paco2', 'trial_120min_pvo2',
                    'trial_120min_rx_po2', 'trial_120min_ph', 'trial_120min_spo2'):
            short = col
            r[f'vast_{short}'] = float(ref[col])
            r[f'A_{short}'] = float(A[col]) if A is not None else np.nan
            r[f'B_{short}'] = float(B[col]) if B is not None else np.nan
            r[f'A_minus_vast_{short}'] = r[f'A_{short}'] - r[f'vast_{short}']
            r[f'B_minus_A_{short}'] = r[f'B_{short}'] - r[f'A_{short}']
        for arm, R in (('vast', ref), ('A', A), ('B', B)):
            r[f'{arm}_rx_minus_pvo2_120'] = (float(R['trial_120min_rx_po2']) - float(R['trial_120min_pvo2'])
                                            if R is not None else np.nan)
            r[f'{arm}_label_pao2ge70'] = (int(float(R['trial_120min_pao2']) >= THRESH)
                                          if R is not None else np.nan)
            r[f'{arm}_weaning_success'] = int(R['weaning_success']) if R is not None else np.nan
        r['label_flip_A_to_B'] = (int(r['A_weaning_success'] != r['B_weaning_success'])
                                  if A is not None and B is not None else np.nan)
        r['B_n_gasoff_refresh'] = int(B['n_gasoff_refresh']) if B is not None else np.nan
        r['B_proxy_installed'] = int(B['proxy_installed']) if B is not None else np.nan
        r['A_wall_s'] = float(A['wall_s']) if A is not None else np.nan
        r['B_wall_s'] = float(B['wall_s']) if B is not None else np.nan
        if A is not None:
            s, nn = reproducibility(ref, A)
            all_diffs.append(s.rename(pid))
            r['A_vs_vast_max_absdiff_all_numeric'] = float(s.max())
            r['A_vs_vast_argmax_col'] = str(s.idxmax())
            r['A_vs_vast_n_cols_compared'] = int(len(s))
            r['A_vs_vast_n_cols_exact'] = int((s == 0).sum())
            r['A_vs_vast_failure_reason_equal'] = int(str(ref['failure_reason']) == str(A['failure_reason']))
            repro[pid] = {'max_absdiff': float(s.max()), 'argmax_col': str(s.idxmax()),
                          'n_cols': int(len(s)), 'n_exact': int((s == 0).sum()),
                          'key_vitals_absdiff': {k: float(s[k]) for k in KEY_VITALS if k in s.index},
                          'non_numeric_mismatch': nn}
        rows.append(r)
    per = pd.DataFrame(rows)
    per.to_csv(OUT_CSV, index=False)

    out = {'generator_sha256': sha256(GEN), 'dataset': DATA, 'seed': SEED,
           'entry_retire': ENTRY_RETIRE, 'chunk_s': CHUNK_S, 'threshold_mmHg': THRESH,
           'selected_indices': chosen, 'selection_reasons': why}
    done = per.dropna(subset=['A_trial_120min_pao2', 'B_trial_120min_pao2'])
    out['n_patients_both_arms'] = int(len(done))

    # reproducibility
    if all_diffs:
        D = pd.concat(all_diffs, axis=1)
        mx = D.max(axis=1)
        out['reproducibility_A_vs_vast'] = {
            'max_absdiff_all_numeric_all_patients': float(mx.max()),
            'argmax_col': str(mx.idxmax()),
            'n_cols_compared': int(len(mx)),
            'n_cols_exact_in_all_patients': int((mx == 0).sum()),
            'key_vitals_max_absdiff': {k: float(mx[k]) for k in KEY_VITALS if k in mx.index},
            'top10_cols_max_absdiff': {k: float(v) for k, v in mx.sort_values(ascending=False).head(10).items()},
            'labels_equal_A_vs_vast': int((per.A_weaning_success == per.vast_weaning_success).sum()),
            'per_patient': repro}

    if len(done):
        d = done['B_minus_A_trial_120min_pao2']
        out['delta_trial_120min_pao2_B_minus_A'] = {
            'mean': float(d.mean()), 'median': float(d.median()), 'min': float(d.min()),
            'max': float(d.max()), 'std': float(d.std(ddof=1)) if len(d) > 1 else 0.0,
            'cv': float(d.std(ddof=1) / abs(d.mean())) if len(d) > 1 and d.mean() != 0 else None}
        for col in ('sg_0pct_pao2', 'trial_120min_paco2', 'trial_120min_pvo2', 'trial_120min_spo2',
                    'trial_120min_ph'):
            dd = done[f'B_minus_A_{col}']
            out[f'delta_{col}_B_minus_A'] = {'mean': float(dd.mean()), 'median': float(dd.median()),
                                            'min': float(dd.min()), 'max': float(dd.max())}
        out['rx_minus_pvo2_at_trial_120min'] = {
            arm: {'mean': float(done[f'{arm}_rx_minus_pvo2_120'].mean()),
                  'min': float(done[f'{arm}_rx_minus_pvo2_120'].min()),
                  'max': float(done[f'{arm}_rx_minus_pvo2_120'].max())} for arm in ('vast', 'A', 'B')}
        out['labels'] = {
            'A_success': int(done.A_weaning_success.sum()), 'B_success': int(done.B_weaning_success.sum()),
            'n_flip_A_to_B': int(done.label_flip_A_to_B.sum()),
            'flipped_patients': done.loc[done.label_flip_A_to_B == 1, 'patient_id'].tolist(),
            'weaning_success_equals_pao2ge70_A': int((done.A_weaning_success == done.A_label_pao2ge70).sum()),
            'weaning_success_equals_pao2ge70_B': int((done.B_weaning_success == done.B_label_pao2ge70).sum())}
        # linear relation of delta on A PaO2 (constant shift?)
        if len(done) >= 3:
            b, a = np.polyfit(done.A_trial_120min_pao2, d, 1)
            out['delta_vs_A_pao2_linear_fit'] = {'slope': float(b), 'intercept': float(a)}
        # extrapolation to the 5,000 rows, assuming a constant shift
        med = abs(float(d.median()))
        p = df.trial_120min_pao2
        n_flip = int(((p >= THRESH) & (p < THRESH + med)).sum())
        n_flip_lo = int(((p >= THRESH) & (p < THRESH + abs(float(d.min())))).sum()) if d.min() < 0 else None
        lo, hi = sorted([abs(float(d.min())), abs(float(d.max()))])
        out['extrapolation_5000'] = {
            'assumption': 'constant downward shift of off-sweep PaO2 by |median delta| for every patient '
                          '(equivalent to raising the 70 mmHg threshold); not simulated per patient',
            'abs_median_delta_mmHg': med,
            'n_rows': int(len(df)), 'n_success_v2': int((p >= THRESH).sum()),
            'n_flip_success_to_fail_at_median': n_flip,
            'frac_of_all_rows': n_flip / len(df),
            'success_rate_v2': float((p >= THRESH).mean()),
            'success_rate_after_shift': float((p >= THRESH + med).mean()),
            'n_flip_at_min_abs_delta': int(((p >= THRESH) & (p < THRESH + lo)).sum()),
            'n_flip_at_max_abs_delta': int(((p >= THRESH) & (p < THRESH + hi)).sum()),
            'range_abs_delta_mmHg': [lo, hi],
            'weaning_success_equals_pao2ge70_in_v2': int(((p >= THRESH).astype(int) == df.weaning_success).sum()),
        }
        del n_flip_lo
    with open(OUT_JSON, 'w') as f:
        json.dump(out, f, indent=2, default=float)
    return per, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--analyze-only', action='store_true')
    ap.add_argument('--arms', default='A,B')
    a = ap.parse_args()

    h = sha256(GEN)
    print('generator sha256', h, flush=True)
    if not h.startswith(EXPECTED_SHA_PREFIX):
        sys.exit(f'generator sha256 {h} does not start with {EXPECTED_SHA_PREFIX}: STOP')
    df = pd.read_csv(DATA, low_memory=False)
    chosen, why = select_patients(df)
    ref = df.set_index('patient_id')
    print('selected:', flush=True)
    for i, w in zip(chosen, why):
        r = ref.loc[f'VV_{i + 1:04d}']
        print(f'  i={i:4d} VV_{i + 1:04d} sex={int(r.sex)} copd={int(r.pulse_copd_condition)} '
              f'trial_120min_pao2={r.trial_120min_pao2:.3f}  ({w})', flush=True)
    os.makedirs(RUN_DIR, exist_ok=True)

    if not a.analyze_only:
        arms = a.arms.split(',')
        tasks = [(arm, i) for i in chosen for arm in arms
                 if not os.path.exists(os.path.join(RUN_DIR, f'{arm}_{i:04d}.csv'))]
        print(f'{len(tasks)} tasks to run on {a.workers} workers', flush=True)
        if tasks:
            t0 = time.time()
            ctx = mp.get_context('spawn')
            with ctx.Pool(processes=min(a.workers, 10), maxtasksperchild=1) as pool:
                for k, (arm, i, wall, err) in enumerate(pool.imap_unordered(worker, tasks), 1):
                    print(f'  [{k}/{len(tasks)}] arm {arm} i={i} {wall:.0f}s '
                          f'{"ERROR " + err if err else "ok"}  (elapsed {(time.time()-t0)/60:.1f} min)',
                          flush=True)

    per, out = analyze(df, chosen, why)
    show = ['patient_id', 'sex', 'pulse_copd_condition', 'vast_trial_120min_pao2', 'A_trial_120min_pao2',
            'B_trial_120min_pao2', 'B_minus_A_trial_120min_pao2', 'A_weaning_success', 'B_weaning_success',
            'B_minus_A_sg_0pct_pao2', 'B_minus_A_trial_120min_paco2', 'B_minus_A_trial_120min_pvo2',
            'A_rx_minus_pvo2_120', 'B_rx_minus_pvo2_120']
    with pd.option_context('display.width', 250, 'display.max_columns', 50):
        print(per[[c for c in show if c in per]].to_string(index=False))
    print(json.dumps({k: v for k, v in out.items() if k != 'reproducibility_A_vs_vast'}, indent=2, default=float))
    if 'reproducibility_A_vs_vast' in out:
        rr = {k: v for k, v in out['reproducibility_A_vs_vast'].items() if k != 'per_patient'}
        print(json.dumps(rr, indent=2, default=float))
    print('wrote', OUT_JSON, OUT_CSV)


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
