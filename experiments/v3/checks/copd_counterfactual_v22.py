#!/usr/bin/env python3
"""
COPD counterfactual on Pulse 4.3.2 (2026-10-29). The same within-patient test as copd_counterfactual.py (Pulse 4.4.0),
run with the frozen v2.2 generator and v2.2 Pilot A's settings, so the two engines can be compared on the same patients.
Design and the reading fixed before the run: PHASE0_REPORT.md, "COPD direction on Pulse 4.3.2".
  originals: the 25 Pilot A patients at the given severity, unflipped, run locally (the pairing reference; compared with
         their Pilot A rows as a cross-platform replay). This replaced a 2-patient replay gate that failed on
         cross-platform drift (PHASE0_REPORT.md, 2026-10-29 03:47).
  flips: the same 25 with COPD flipped after the profile draw (only the engine condition changes;
         generate_patient_profile is replaced inside this script only)
Pilot A settings (data/pilot_grid_v22.manifest.json): seed 20261010, frozen injury, severity override, checkpoints
15/30/60/120, v2 actuation (membrane PCO2 35, PO2 slope 713), ELSO protocol, ELSO defaults (FiO2 0.30).
Usage (repo root; Pulse 4.3.2 bindings run in the anaconda base python):
  ~/anaconda3/bin/python experiments/v3/checks/copd_counterfactual_v22.py 0.40 0.20
Outputs in experiments/v3/checks/copd_cf_v22/: replay_<sev>.csv, copd_counterfactual_v22_sev<sev>.csv (full rows), one
log per run.
"""
import csv
import dataclasses
import hashlib
import multiprocessing as mp
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
OUT = os.path.join(HERE, 'copd_cf_v22')
BIN = os.path.expanduser('~/pulse-install/bin')
PATHS = [BIN, os.path.expanduser('~/pulse-install/python'), os.path.join(ROOT, 'simulations')]
GEN = os.path.join(ROOT, 'simulations', 'generate_labeled_dataset.py')
GEN_SHA = 'cad1829ba011dbaf03ecbea1ea212eb141ee3e9f41fccd61c39b62e57464e804'
PILOT = os.path.join(ROOT, 'data', 'pilot_grid_v22.csv')
SEED = 20261010
GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)


def worker(job):
    idx, sev, flip = job
    import random
    import numpy as np
    for p in PATHS:
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(BIN)                                   # Pulse resolves ./patients etc. relative to cwd
    import generate_labeled_dataset as G
    G.PulseSimulator.MEMBRANE_PCO2_MMHG = 35.0
    G.PulseSimulator.MEMBRANE_PO2_SLOPE = 713.0
    # The unpatched function is kept on the module, so a reused worker process can neither flip twice nor run an
    # original with the patch (the first 0.20 run on 4.4.0 did both through pool chunking; PHASE0_REPORT.md 2026-10-29).
    orig = G.__dict__.setdefault('_unpatched_profile', G.generate_patient_profile)
    if flip:
        def flipped(patient_id, pulse_valid=False):
            prof = orig(patient_id, pulse_valid)
            return dataclasses.replace(prof, has_copd=not prof.has_copd)
        G.generate_patient_profile = flipped
    else:
        G.generate_patient_profile = orig
    tag = f"VV_{idx + 1:04d}_{'copdflip' if flip else 'replay'}"
    log = open(os.path.join(OUT, tag + '.log'), 'w')
    sys.stdout = sys.stderr = log
    random.seed(SEED + idx)
    np.random.seed(SEED + idx)
    t0 = time.time()
    try:
        ex = G.generate_single_example(f'VV_{idx + 1:04d}', G.PulseSimulator(), injury_mode='frozen', entry_retire=None,
                                       entry_severity_override=sev, trial_checkpoints_min=(15, 30, 60, 120),
                                       ecmo_actuation='v2', protocol='elso', elso_params={})
        row = G.flatten_example_to_row(ex)
        row['wall_s'] = round(time.time() - t0, 1)
        row['copd_flipped'] = int(flip)
        return row
    except Exception as e:  # recorded, not raised
        return {'patient_id': f'VV_{idx + 1:04d}', 'copd_flipped': int(flip), 'error': repr(e)}
    finally:
        log.flush()


def write(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    import pandas as pd
    sevs = [float(s) for s in sys.argv[1:]] or [0.40]
    os.makedirs(OUT, exist_ok=True)
    sha = hashlib.sha256(open(GEN, 'rb').read()).hexdigest()
    if sha != GEN_SHA:
        sys.exit(f'generator sha256 {sha} is not the v2.2 generator {GEN_SHA}')
    pilot = pd.read_csv(PILOT, low_memory=False)
    pilot['idx'] = pilot.patient_id.str[3:].astype(int) - 1
    ctx = mp.get_context('spawn')
    W = int(os.environ.get('W', 5))
    for sev in sevs:
        pos = GRID.index(sev)
        idxs = list(range(pos, 200, 8))
        grp = pilot[pilot.idx.isin(idxs)].set_index('idx')
        # Design change after the replay gate failed on VV_0040 (PHASE0_REPORT.md, 2026-10-29 03:47): all 25 originals
        # are run locally, each flip is paired with its local original, and originals vs Pilot A is a recorded replay.
        with ctx.Pool(W, maxtasksperchild=1) as pool:
            rows = pool.map(worker, [(i, sev, flip) for flip in (False, True) for i in idxs], chunksize=1)
        for r in rows:                                   # every row must carry the intended COPD status
            if 'error' not in r:
                want = int(grp.loc[int(r['patient_id'][3:]) - 1].has_copd) ^ int(r['copd_flipped'])
                if int(r['has_copd']) != want:
                    sys.exit(f"COPD status wrong for {r['patient_id']} (flipped={r['copd_flipped']})")
        orig = [r for r in rows if not r['copd_flipped']]
        write(os.path.join(OUT, f'originals_v22_sev{sev:.2f}.csv'), orig)
        rep = []
        for r in orig:
            if 'error' in r:
                rep.append(dict(patient_id=r['patient_id'], error=r['error']))
                continue
            b = grp.loc[int(r['patient_id'][3:]) - 1]
            diffs = {c: abs(float(v) - float(b[c])) for c, v in r.items()
                     if c in b.index and c not in ('wall_s', 'gen_wall_s') and isinstance(v, (int, float))
                     and pd.api.types.is_number(b[c]) and pd.notna(b[c]) and pd.notna(v)}
            worst = max(diffs, key=diffs.get)
            rep.append(dict(patient_id=r['patient_id'], label_local=int(r['weaning_success']),
                            label_pilot=int(b.weaning_success), max_abs_diff=diffs[worst], argmax=worst,
                            offsweep_pao2_diff=float(r['trial_120min_pao2']) - float(b.trial_120min_pao2),
                            baseline_pao2_diff=float(r['baseline_pao2']) - float(b.baseline_pao2)))
        write(os.path.join(OUT, f'replay_vs_pilotA_sev{sev:.2f}.csv'), rep)
        ok = [x for x in rep if 'error' not in x]
        print(f'severity {sev:.2f}: originals vs Pilot A: labels identical {sum(x["label_local"] == x["label_pilot"] for x in ok)}'
              f'/{len(ok)}, max abs diff {max(x["max_abs_diff"] for x in ok):.3g}', flush=True)
        path = os.path.join(OUT, f'copd_counterfactual_v22_sev{sev:.2f}.csv')
        write(path, [r for r in rows if r['copd_flipped']])
        print('wrote', path, len(idxs), 'flipped rows,', sum('error' in r for r in rows), 'errors in all runs', flush=True)


if __name__ == '__main__':
    main()
