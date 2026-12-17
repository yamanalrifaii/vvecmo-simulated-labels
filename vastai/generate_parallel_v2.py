#!/usr/bin/env python3
"""
VV-ECMO dataset generation, v2 (publication run).

Same multiprocessing harness as generate_parallel.py, with the fixes needed for a
dataset we intend to publish:

  * --injury-mode frozen   lung injury is set once at trial entry and held fixed for the
                           whole weaning trial (v1 'scheduled' retired injury on every
                           protocol step as a function of a hidden latent, which made every
                           trajectory delta a readout of the label). 'scheduled' reproduces
                           v1 bit-for-bit.
  * --ecmo-actuation v2    v1 never pushed gas concentrations at attachment: the circuit
                           exchanged nothing during the whole flow ramp (vitals flat 5.0 ->
                           2.0 L/min; severity-0.35 patients sat at PaCO2 120, pH 6.98, HR
                           177 "locked") and "sweep 100%" was never applied, so the first
                           sweep step was the oxygenator switching ON, which is why PaCO2
                           FELL across the "manoeuvre" in 99.4% of v1. Pulse's ECMO
                           substance Concentration is DISSOLVED gas (arterial O2 ~0.004
                           mg/mL, CO2 ~0.055 mg/mL at 40 mmHg); v1's fixed maps (O2 0.30,
                           CO2 0.01) were ~80x and ~1/5 of arterial, hence PaO2 in the
                           thousands and PaCO2 12 with apnoea when actually applied. v2
                           prescribes the outlet by PARTIAL PRESSURE and converts with the
                           engine's own solubility read at attach; full support from
                           attach; sweep 0 / trial-off = gas off (outlet = venous).
                           Knobs: --membrane-pco2 (outlet PCO2 at 100% sweep, default 35),
                           --membrane-po2-slope (outlet PO2 = slope*FdO2 - 40, default 713).
  * --trial-off 15,30,60,120   real two-hour trial-off (v1 simulated 3/6/10/15 min but
                           stored them under trial_15min..trial_120min).
  * FdO2 setter bug        already fixed in generate_labeled_dataset.py; a fresh run picks
                           it up (the v1 dataset of record predates the fix). NOTE: with the
                           protocol order flow -> sweep -> FdO2, the FdO2 phase runs after
                           sweep is already 0, so under v2 actuation it is physiologically
                           inert (gas off). Reordering (Grant: FdO2 first) is a protocol
                           decision, not an actuation one; it is NOT made here.
  * provenance             --seed is REQUIRED and written into every row and a sidecar
                           manifest JSON (generator sha256, Pulse version, args, timings).
                           Rows carry per-step venous/arterial dissolved O2/CO2 content and
                           the prescribed outlet PO2/PCO2 (`*_ven_*_conc`, `*_art_*_conc`,
                           `*_rx_po2`, `*_rx_pco2`) so the data card can show the anchors.
  * --gasoff-refresh-s 60  v2.1: while sweep is off the oxygenator outlet is re-matched to the
                           current venous gas every 60 s (v2 matched it once, at switch-off,
                           which left off-sweep PaO2 ~5 mmHg too high). 0 reproduces v2.
  * --patient-fio2 0.30    v2.2: supplemental O2 for the whole protocol (ELSO Table 5's high-flow
                           example caps FiO2 at 0.3), with a 10-min settle before the baseline
                           and a per-patient read-back of the delivered inspired O2. 0.21 (room
                           air) reproduces v2.1. The manifest records the effective ELSO settings.
  * --resume               skip patients already present in --output / its checkpoints.
  * pilot aids             --severity-grid runs patients at fixed entry severities so the
                           first thing you learn is Pulse's response surface.
                           --o2-conc-scale only affects --ecmo-actuation v1 (kept for the
                           paired v1 release experiments).

Usage (vast.ai):
    # pilot A: Pulse response surface, 8 severities x 25 patients = 200
    python3 generate_parallel_v2.py --seed 20261010 --n-samples 200 --workers 32 \
        --injury-mode frozen --trial-off 15,30,60,120 \
        --severity-grid 0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40 \
        --output data/pilot_grid.csv

    # pilot B: O2 prescription (same 200 patients, three scales)
    for sc in 1.0 0.3 0.1; do
      python3 generate_parallel_v2.py --seed 20261010 --n-samples 60 --workers 32 \
          --injury-mode frozen --severity-grid 0.10,0.20,0.30 --o2-conc-scale $sc \
          --output data/pilot_o2_$sc.csv
    done

    # full run (after calibrating --entry-retire from pilot A)
    python3 generate_parallel_v2.py --seed 20261010 --n-samples 5000 --workers 64 \
        --injury-mode frozen --trial-off 15,30,60,120 --entry-retire 0.80,0.55,0.25 \
        --output data/vv_ecmo_pulse_v2_5000.csv --resume
"""
import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from datetime import datetime
from multiprocessing import Pool

import pandas as pd

# Where generate_labeled_dataset.py lives on each machine
GEN_DIRS = ['/root/ecmo-generation',
            os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'simulations')]
PULSE_BINS = ['/root/pulse-build/install/bin', '/Users/yamanalrifai/pulse-install/bin']
PULSE_PY = ['/root/pulse-build/Innerbuild/src/python', '/root/pulse-source/src/python',
            '/Users/yamanalrifai/pulse-install/python']


def _find_generator():
    for d in GEN_DIRS:
        p = os.path.join(d, 'generate_labeled_dataset.py')
        if os.path.exists(p):
            return os.path.abspath(p)
    raise FileNotFoundError('generate_labeled_dataset.py not found in ' + str(GEN_DIRS))


def generate_worker(args):
    """One patient per call. Runs in a fresh 'spawn' interpreter (Pulse is not fork-safe)."""
    import os
    import random
    import sys
    import numpy as np

    (patient_idx, seed, injury_mode, entry_retire, sev_override, trial_ckpts, o2_scale, actuation,
     membrane_pco2, membrane_po2_slope, protocol, elso_params) = args

    for p in PULSE_BINS + PULSE_PY + [os.path.dirname(_find_generator())]:
        if os.path.exists(p) and p not in sys.path:
            sys.path.insert(0, p)
    for b in PULSE_BINS:            # Pulse resolves ./patients etc. relative to cwd
        if os.path.exists(b):
            os.chdir(b)
            break

    import generate_labeled_dataset as G

    if o2_scale != 1.0:             # v1-actuation pilot experiment only: scale the fixed O2 map
        G.ECMOProtocolSettings.O2_CONCENTRATION_MAP = {
            k: v * o2_scale for k, v in G.ECMOProtocolSettings.O2_CONCENTRATION_MAP.items()}
    G.PulseSimulator.MEMBRANE_PCO2_MMHG = membrane_pco2         # v2 membrane calibration knobs
    G.PulseSimulator.MEMBRANE_PO2_SLOPE = membrane_po2_slope

    random.seed(seed)
    np.random.seed(seed)
    t0 = time.time()
    try:
        patient_id = f"VV_{patient_idx + 1:04d}"
        sim = G.PulseSimulator()
        ex = G.generate_single_example(
            patient_id, sim,
            injury_mode=injury_mode, entry_retire=entry_retire,
            entry_severity_override=sev_override, trial_checkpoints_min=trial_ckpts,
            ecmo_actuation=actuation, protocol=protocol, elso_params=elso_params)
        row = G.flatten_example_to_row(ex)
        row['patient_seed'] = seed
        row['entry_severity_override'] = sev_override if sev_override is not None else ''
        row['o2_conc_scale'] = o2_scale
        row['gen_wall_s'] = round(time.time() - t0, 1)
        row['pulse_available'] = int(G.PULSE_AVAILABLE)
        return row, None
    except Exception as e:  # noqa: BLE001
        return None, f"Patient {patient_idx} (seed {seed}) failed: {e!r}"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        h.update(f.read())
    return h.hexdigest()


def _pulse_version():
    """Exact engine build: git commit of the Pulse source (vast.ai) or cmake Pulse_VERSION (local)."""
    import re
    import subprocess
    info = []
    for src in ('/root/pulse-source',):
        if os.path.isdir(os.path.join(src, '.git')):
            try:
                sha = subprocess.run(['git', '-C', src, 'rev-parse', 'HEAD'], capture_output=True,
                                     text=True, timeout=10).stdout.strip()
                tag = subprocess.run(['git', '-C', src, 'describe', '--tags', '--always'],
                                     capture_output=True, text=True, timeout=10).stdout.strip()
                info.append(f'git {tag} {sha}')
            except Exception:  # noqa: BLE001
                pass
    for cm in glob.glob('/root/pulse-build/install/lib/cmake/pulse/*.cmake') + \
              glob.glob('/Users/yamanalrifai/pulse-install/lib/cmake/pulse/*.cmake'):
        try:
            m = re.search(r'set\(Pulse_VERSION\s+([0-9.]+)\)', open(cm).read())
            if m:
                info.append(f'Pulse_VERSION {m.group(1)}')
                break
        except Exception:  # noqa: BLE001
            pass
    try:
        for p in PULSE_BINS + PULSE_PY:
            if os.path.exists(p) and p not in sys.path:
                sys.path.insert(0, p)
        from pulse.engine.PulseEngine import PulseEngine  # noqa: F401
        import pulse
        info.append('python @ ' + os.path.dirname(pulse.__file__))
    except Exception as e:  # noqa: BLE001
        info.append(f'python import failed ({e.__class__.__name__})')
    return ' | '.join(info) if info else 'unknown'


def _already_done(output_path):
    """Patient indices already written to the output or any checkpoint (for --resume)."""
    done = set()
    rows = []
    paths = [output_path] + sorted(glob.glob(output_path.replace('.csv', '_checkpoint_*.csv')))
    for p in paths:
        if os.path.exists(p):
            try:
                df = pd.read_csv(p)
                rows.append(df)
            except Exception:  # noqa: BLE001
                pass
    if rows:
        df = pd.concat(rows, ignore_index=True).drop_duplicates('patient_id')
        done = {int(pid.split('_')[1]) - 1 for pid in df.patient_id}
        return done, df
    return done, None


def main():
    ap = argparse.ArgumentParser(description='VV-ECMO dataset generation v2 (publication run)')
    ap.add_argument('--seed', type=int, required=True, help='Base seed (REQUIRED; patient i uses seed+start+i)')
    ap.add_argument('--n-samples', type=int, default=5000)
    ap.add_argument('--workers', type=int, default=None, help='default: all cores')
    ap.add_argument('--start', type=int, default=0, help='first patient index (split across machines)')
    ap.add_argument('--output', type=str, default='/root/ecmo-generation/data/vv_ecmo_pulse_v2.csv')
    ap.add_argument('--injury-mode', choices=['frozen', 'scheduled'], default='frozen')
    ap.add_argument('--entry-retire', type=str, default=None,
                    help='fast,medium,slow fraction of initial injury retired by trial entry '
                         '(frozen mode). Default from generator: 0.80,0.55,0.25. CALIBRATE WITH PILOT.')
    ap.add_argument('--severity-grid', type=str, default=None,
                    help='comma list of fixed entry severities; patients cycle through them (pilot)')
    ap.add_argument('--trial-off', type=str, default='15,30,60,120',
                    help='trial-off checkpoints in minutes. v1 used 3,6,10,15')
    ap.add_argument('--o2-conc-scale', type=float, default=1.0,
                    help='multiply the circuit O2 prescription map (pilot experiment only)')
    ap.add_argument('--ecmo-actuation', choices=['v2', 'v1'], default='v2',
                    help="v2: oxygenator outlet prescribed by partial pressure in the engine's own "
                         "dissolved-gas units; full support from attach; sweep 0 = gas off. "
                         "v1 reproduces the original fixed-concentration maps (inert flow ramp).")
    ap.add_argument('--protocol', choices=['elso', 'v1'], default='elso',
                    help='elso: ELSO 2021 Table 7 (flow held; FdO2 1.0->0.21; sweep 4->1 L/min; '
                         'off-sweep 2 h; label = ELSO step-4 criteria). v1: original flow ramp '
                         '-> sweep -> FdO2 order. See ELSO_DEFAULTS in the generator for sources.')
    ap.add_argument('--blood-flow', type=float, default=None,
                    help='ELSO: constant blood flow L/min (default 4.0; Grant 3-4 L/min, upper end)')
    ap.add_argument('--sweep-full-L', type=float, default=None,
                    help='ELSO: sweep at full support, L/min (default 4.0; modelling choice, ELSO range 1-9+)')
    ap.add_argument('--step-minutes', type=float, default=None,
                    help='ELSO: physiology minutes per protocol step (default 5; compute budget, not clinical)')
    ap.add_argument('--patient-model', choices=['profile', 'file'], default=None,
                    help="ELSO: 'profile' (default) builds each Pulse patient from its sex/age/weight/"
                         "height; 'file' uses StandardMale/Female.json (v1: 2 physiologies only)")
    ap.add_argument('--gasoff-refresh-s', type=float, default=None,
                    help='ELSO: re-match the gas-off outlet to current venous gas every N s (default 60, '
                         'v2.1). 0 reproduces v2 (matched once at switch-off).')
    ap.add_argument('--patient-fio2', type=float, default=None,
                    help='ELSO: FiO2 delivered to the spontaneously breathing patient (default 0.30, v2.2: the FiO2 '
                         'cap of ELSO Table 5\'s high-flow example, "no more than a moderate amount of supplemental '
                         'O2"; using it for the whole protocol, including the off-sweep ABG, is a modelling choice: '
                         'ELSO Table 7 states no FiO2). 0.21 reproduces v2.1 (v2 also needs --gasoff-refresh-s 0).')
    ap.add_argument('--no-comorbidities', action='store_true',
                    help='ELSO: do not add COPD / pulmonary-fibrosis Pulse conditions')
    ap.add_argument('--membrane-pco2', type=float, default=35.0,
                    help='v2: oxygenator outlet PCO2 (mmHg) at 100%% sweep gas (default 35)')
    ap.add_argument('--membrane-po2-slope', type=float, default=713.0,
                    help='v2: outlet PO2 = slope*FdO2 - 40 mmHg (default 713, alveolar-gas-like)')
    ap.add_argument('--resume', action='store_true', help='skip patients already in output/checkpoints')
    ap.add_argument('--checkpoint-every', type=int, default=50)
    a = ap.parse_args()

    n_workers = a.workers or mp.cpu_count()
    entry_retire = None
    if a.entry_retire:
        f, m, sl = (float(x) for x in a.entry_retire.split(','))
        entry_retire = {'fast': f, 'medium': m, 'slow': sl}
    grid = [float(x) for x in a.severity_grid.split(',')] if a.severity_grid else None
    trial_ckpts = tuple(int(x) for x in a.trial_off.split(','))
    elso_params = {k: v for k, v in (('blood_flow_L_min', a.blood_flow),
                                     ('sweep_full_L_min', a.sweep_full_L),
                                     ('step_minutes', a.step_minutes),
                                     ('patient_model', a.patient_model),
                                     ('patient_fio2', a.patient_fio2),
                                     ('comorbidity_conditions', False if a.no_comorbidities else None),
                                     ('gasoff_refresh_s', (None if a.gasoff_refresh_s == 0 else a.gasoff_refresh_s)
                                      if a.gasoff_refresh_s is not None else '__default__'))
                   if v is not None and v != '__default__'}
    if a.gasoff_refresh_s == 0:
        elso_params['gasoff_refresh_s'] = None
    if a.protocol == 'elso' and (a.injury_mode != 'frozen' or a.ecmo_actuation != 'v2'):
        ap.error('--protocol elso requires --injury-mode frozen --ecmo-actuation v2')

    gen_path = _find_generator()
    os.makedirs(os.path.dirname(a.output) or '.', exist_ok=True)

    # Effective ELSO settings (generator defaults + overrides) go into the manifest, so a default
    # run still records e.g. patient_fio2. Refuse if the generator found cannot deliver that FiO2.
    elso_effective = None
    if a.protocol == 'elso':
        import importlib.machinery, importlib.util
        loader = importlib.machinery.SourceFileLoader('gen_for_manifest', gen_path)
        spec = importlib.util.spec_from_loader('gen_for_manifest', loader)
        G0 = importlib.util.module_from_spec(spec); loader.exec_module(G0)
        elso_effective = {k: (list(v) if isinstance(v, tuple) else v)
                          for k, v in dict(G0.ELSO_DEFAULTS, **elso_params).items()}
        if abs(elso_effective.get('patient_fio2', 0.21) - 0.21) > 1e-9 \
                and not hasattr(G0.PulseSimulator, 'set_inspired_o2'):
            sys.exit(f"REFUSING: patient_fio2={elso_effective['patient_fio2']} but {gen_path} cannot deliver "
                     "supplemental O2 (no PulseSimulator.set_inspired_o2: a v2.1 or older generator).")

    # ── manifest (written before the run so a crash still leaves provenance) ──
    manifest = {
        'dataset': os.path.basename(a.output),
        'generator_file': gen_path,
        'generator_sha256': _sha256(gen_path),
        'driver_sha256': _sha256(os.path.abspath(__file__)),
        'pulse': _pulse_version(),
        'args': vars(a),
        'injury_mode': a.injury_mode,
        'entry_retire': entry_retire or 'DEFAULT_ENTRY_RETIRE (see generator)',
        'severity_grid': grid,
        'trial_checkpoints_min': list(trial_ckpts),
        'o2_conc_scale': a.o2_conc_scale,
        'ecmo_actuation': a.ecmo_actuation,
        'protocol': a.protocol,
        'elso_overrides': elso_params,
        'elso_effective': elso_effective,
        'membrane_pco2_mmHg': a.membrane_pco2,
        'membrane_po2_slope': a.membrane_po2_slope,
        'seed_rule': 'patient i (0-based, global) uses random.seed(seed+i) and np.random.seed(seed+i)',
        'host': os.uname().nodename,
        'cpu_count': mp.cpu_count(),
        'workers': n_workers,
        'started': datetime.now().isoformat(timespec='seconds'),
    }
    man_path = a.output.replace('.csv', '.manifest.json')
    # Everything that changes what a row means. --resume must never mix two of these.
    CONFIG_KEYS = ('generator_sha256', 'injury_mode', 'entry_retire', 'severity_grid',
                   'trial_checkpoints_min', 'o2_conc_scale', 'ecmo_actuation', 'protocol',
                   'elso_overrides', 'elso_effective', 'membrane_pco2_mmHg', 'membrane_po2_slope')
    if a.resume and os.path.exists(man_path):
        with open(man_path) as f:
            old = json.load(f)
        diff = {k: (old.get(k), manifest[k]) for k in CONFIG_KEYS if old.get(k) != manifest[k]}
        if old.get('args', {}).get('seed') != a.seed:
            diff['seed'] = (old.get('args', {}).get('seed'), a.seed)
        if diff:
            sys.exit('REFUSING --resume: this run would mix configurations in one CSV.\n'
                     + '\n'.join(f'  {k}: existing={v[0]!r}  now={v[1]!r}' for k, v in diff.items())
                     + '\nUse a new --output, or re-run with the original settings.')
        manifest['started'] = old.get('started', manifest['started'])
        manifest['resumed'] = old.get('resumed', []) + [datetime.now().isoformat(timespec='seconds')]
    with open(man_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    done, prior = (set(), None)
    if a.resume:
        done, prior = _already_done(a.output)

    todo = [i for i in range(a.start, a.start + a.n_samples) if i not in done]
    args_list = []
    for k, i in enumerate(todo):
        sev = grid[(i - a.start) % len(grid)] if grid else None
        args_list.append((i, a.seed + i, a.injury_mode, entry_retire, sev, trial_ckpts,
                          a.o2_conc_scale, a.ecmo_actuation, a.membrane_pco2, a.membrane_po2_slope,
                          a.protocol, elso_params))

    print('=' * 64)
    print('  VV-ECMO DATA GENERATION v2')
    print('=' * 64)
    for k in ('generator_sha256', 'pulse', 'protocol', 'elso_overrides', 'injury_mode', 'ecmo_actuation', 'membrane_pco2_mmHg',
              'membrane_po2_slope', 'entry_retire', 'severity_grid', 'trial_checkpoints_min',
              'o2_conc_scale', 'workers'):
        print(f'  {k:<22s} {manifest[k]}')
    if elso_effective:
        print(f"  {'patient_fio2':<22s} {elso_effective.get('patient_fio2')}  "
              f"(gas-off refresh {elso_effective.get('gasoff_refresh_s')} s)")
    print(f'  seed                   {a.seed}')
    print(f'  patients               {len(todo)} to run ({len(done)} already done)')
    print(f'  output                 {a.output}')
    print(f'  manifest               {man_path}')
    print('=' * 64, flush=True)

    if not todo:
        print('Nothing to do: every requested patient is already in the output. File left untouched.')
        return
    rows = [] if prior is None else prior.to_dict('records')
    err_path = a.output.replace('.csv', '.errors.csv')
    errors = []
    n_ok = n_err = 0
    t0 = time.time()
    hung = False
    # maxtasksperchild=1: a fresh interpreter + Pulse engine per patient (no state or memory
    # carried between patients). A worker that dies hard (segfault) loses its task and Pool
    # would wait forever, so results are pulled with a timeout; on timeout everything finished
    # so far is checkpointed and the run exits asking for --resume.
    STALL_S = 3600
    pool = Pool(processes=n_workers, maxtasksperchild=1)
    it = pool.imap_unordered(generate_worker, args_list)
    for i in range(1, len(args_list) + 1):
        try:
            row, err = it.next(timeout=STALL_S)
        except mp.TimeoutError:
            hung = True
            print(f'\n  !!! no patient finished in {STALL_S}s: a worker probably crashed hard. '
                  f'Saving progress; re-run the SAME command with --resume. !!!\n', flush=True)
            break
        if True:
            if err:
                n_err += 1
                pid = int(err.split()[1]) if err.startswith('Patient ') else -1
                errors.append({'patient_index': pid, 'patient_id': f'VV_{pid + 1:04d}' if pid >= 0 else '',
                               'patient_seed': a.seed + pid if pid >= 0 else '', 'error': err})
                pd.DataFrame(errors).to_csv(err_path, index=False)
                print(f'  [{i}/{len(todo)}] ERROR {err}', flush=True)
            else:
                n_ok += 1
                rows.append(row)
                tag = 'SUCCESS' if row['weaning_success'] == 1 else f"FAIL ({row['protocol_phase_reached']})"
                print(f"  [{i}/{len(todo)}] {row['patient_id']} entry={row['entry_ards_severity']:.3f} "
                      f"{tag} {row['gen_wall_s']:.0f}s", flush=True)
            if i % a.checkpoint_every == 0:
                el = time.time() - t0
                rate = i / el
                print(f'\n  --- {i}/{len(todo)}  {el/60:.1f} min  {rate*3600:.0f} patients/h  '
                      f'ETA {(len(todo)-i)/rate/60:.0f} min  ok={n_ok} err={n_err} ---\n', flush=True)
                if rows:
                    pd.DataFrame(rows).to_csv(a.output.replace('.csv', f'_checkpoint_{i}.csv'), index=False)
    # errors file always describes THIS invocation: stale errors from an earlier attempt that
    # have since been retried successfully must not survive.
    if not errors and os.path.exists(err_path):
        os.remove(err_path)
    if hung:
        pool.terminate()
        if rows:
            pd.DataFrame(rows).to_csv(a.output.replace('.csv', '_checkpoint_hang.csv'), index=False)
        sys.exit(3)
    pool.close()
    pool.join()

    if rows:
        df = pd.DataFrame(rows)
        if 'generation_seed' in df:
            df['generation_seed'] = a.seed
        else:
            df.insert(0, 'generation_seed', a.seed)
        df = df.sort_values('patient_id', kind='stable').reset_index(drop=True)
        df.to_csv(a.output, index=False)
        el = time.time() - t0
        manifest.update({'finished': datetime.now().isoformat(timespec='seconds'),
                         'wall_s': round(el, 1), 'patients_written': len(df),
                         'errors': n_err, 'errors_file': os.path.basename(err_path) if errors else None,
                         'patients_per_hour': round(n_ok / el * 3600, 1),
                         'mean_wall_s_per_patient': round(float(df['gen_wall_s'].mean()), 1),
                         'output_sha256': _sha256(a.output)})
        with open(man_path, 'w') as f:
            json.dump(manifest, f, indent=2)
        for p in glob.glob(a.output.replace('.csv', '_checkpoint_*.csv')):
            os.remove(p)
        print('\n' + '=' * 64)
        print(f'  DONE  {len(df)} patients  {el/60:.1f} min  '
              f'{manifest["patients_per_hour"]} patients/h  errors={n_err}')
        print(f'  success rate {df.weaning_success.mean():.3f}')
        print(f'  phase reached: {df.protocol_phase_reached.value_counts().to_dict()}')
        if errors:
            print(f'  !!! {n_err} patients errored and are NOT in the CSV; see {err_path}. '
                  f'Re-run the same command with --resume to retry them. !!!')
        print(f'  output   {a.output}\n  manifest {man_path}')
        print('=' * 64)
    else:
        print('No data generated.')
        sys.exit(1)
    if errors:
        sys.exit(2)          # data written, but some patients are missing: needs --resume


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    main()
