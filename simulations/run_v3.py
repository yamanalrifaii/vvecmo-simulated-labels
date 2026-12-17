#!/usr/bin/env python3
"""
Driver for the v3 generator (simulations/generate_v3.py): runs patients in parallel, one fresh process per patient,
in one or both arms, and writes one CSV row per (patient, arm).

  patient i (0-based, global) uses random.seed(seed + i), np.random.seed(seed + i)   (same rule as v2 / v2.2)
  --severity-grid g1,g2,...   fixed entry severity grid[i % len(grid)] (pilot design, as v2.2 Pilot A)
  --entry-retire f,m,s        calibrated entry severity (fast, medium, slow), as v2.2
  --set KEY=VALUE             override a V3_DEFAULTS entry for this run (e.g. ventilator circuit volumes)
Errors go to <out>.errors.csv (never silently dropped); exit code 2 if any patient errored.
A manifest <out>.manifest.json records hashes of the generator, the v2.2 profile code, this driver and the local
Pulse build patch, the Pulse release and version, V3_DEFAULTS and the arguments. --resume refuses on any mismatch.

Run (Pulse 4.4.0 venv):
  PYTHONPATH=~/pulse-install-4.4.0/bin:~/pulse-install-4.4.0/python ~/pulse440/venv/bin/python simulations/run_v3.py \
      --arm both --seed 20261010 --n 24 --severity-grid 0.05,0.10,0.15,0.20,0.25,0.30,0.35,0.40 \
      --out data/v3/pilot_grid_v3.csv --timeseries-dir data/v3/pilot_grid_v3_ts --workers 8
"""
import argparse
import csv
import json
import multiprocessing as mp
import os
import platform
import socket
import sys
import time
import traceback
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generate_v3 as G3  # noqa: E402

LOCAL_PATCH = os.path.expanduser('~/pulse440/local_macos_patch.diff')


def task(job):
    idx, arm, a = job
    pid = f'VV_{idx + 1:04d}'
    sev = a['grid'][(idx - a['start']) % len(a['grid'])] if a['grid'] else None   # as the v2.2 driver
    try:
        row = G3.simulate_patient(
            idx, a['seed'], arm, a['pulse_root'], severity_override=sev, entry_retire=a['retire'],
            params=a['overrides'] or None,
            log_path=os.path.join(a['logs_dir'], f'{pid}_{arm}.log') if a['logs_dir'] else None,
            ts_path=os.path.join(a['ts_dir'], f'{pid}_{arm}.csv.gz') if a['ts_dir'] else None)
        return 'ok', row
    except Exception as e:                                   # noqa: BLE001  recorded, never dropped
        return 'err', dict(patient_id=pid, patient_index=idx, arm=arm, error=repr(e)[:500],
                           traceback=traceback.format_exc()[-2000:])


def config(a):
    return dict(generator_sha256=G3.sha256(os.path.join(HERE, 'generate_v3.py')),
                profile_code_sha256=G3.sha256(G3.GEN_V22),
                driver_sha256=G3.sha256(os.path.abspath(__file__)),
                local_patch_sha256=G3.sha256(LOCAL_PATCH) if os.path.exists(LOCAL_PATCH) else None,
                v3_defaults={k: list(v) if isinstance(v, tuple) else v for k, v in G3.V3_DEFAULTS.items()},
                seed=a.seed, start=a.start, severity_grid=a.grid, entry_retire=a.retire, arms=a.arms,
                overrides=a.overrides)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=('spontaneous', 'ventilated', 'both'), required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--severity-grid', default=None)
    ap.add_argument('--entry-retire', default=None, help='fast,medium,slow retire fractions')
    ap.add_argument('--out', required=True)
    ap.add_argument('--timeseries-dir', default=None)
    ap.add_argument('--logs-dir', default=None)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument('--pulse-root', default=os.path.expanduser('~/pulse-install-4.4.0'))
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                    help='override one V3_DEFAULTS entry for this run (numbers only; recorded in the manifest), '
                         'e.g. --set vent_ypiece_mL=10 --set vent_connection_mL=10')
    a = ap.parse_args()
    if not a.severity_grid and not a.entry_retire:
        sys.exit('need --severity-grid (pilot) or --entry-retire (calibrated run)')
    a.overrides = {}
    for kv in a.set:
        k, _, v = kv.partition('=')
        if k not in G3.V3_DEFAULTS:
            sys.exit(f'--set: unknown V3_DEFAULTS key {k!r}')
        a.overrides[k] = float(v)
    a.grid = [float(x) for x in a.severity_grid.split(',')] if a.severity_grid else None
    a.retire = dict(zip(('fast', 'medium', 'slow'), (float(x) for x in a.entry_retire.split(',')))) if a.entry_retire else None
    a.arms = ['spontaneous', 'ventilated'] if a.arm == 'both' else [a.arm]
    a.out = os.path.abspath(a.out)
    a.timeseries_dir = os.path.abspath(a.timeseries_dir) if a.timeseries_dir else None
    a.logs_dir = os.path.abspath(a.logs_dir) if a.logs_dir else None
    for d in (os.path.dirname(os.path.abspath(a.out)), a.timeseries_dir, a.logs_dir):
        if d:
            os.makedirs(d, exist_ok=True)
    man_path, err_path = a.out.replace('.csv', '') + '.manifest.json', a.out.replace('.csv', '') + '.errors.csv'
    cfg = config(a)

    done = set()
    if os.path.exists(a.out):
        if not a.resume:
            sys.exit(f'{a.out} exists; use --resume or a new --out')
        old = json.load(open(man_path))
        bad = {k: (old['config'].get(k), v) for k, v in cfg.items() if old['config'].get(k) != v}
        if bad:
            sys.exit(f'--resume refused, configuration differs: {sorted(bad)}')
        with open(a.out) as f:
            done = {(r['patient_id'], r['arm']) for r in csv.DictReader(f)}
    jobs = [(i, arm, dict(seed=a.seed, start=a.start, grid=a.grid, retire=a.retire, pulse_root=a.pulse_root,
                          ts_dir=a.timeseries_dir, logs_dir=a.logs_dir, overrides=a.overrides))
            for i in range(a.start, a.start + a.n) for arm in a.arms if (f'VV_{i + 1:04d}', arm) not in done]

    now = datetime.now().isoformat(timespec='seconds')
    if done:                                   # resume: keep the original manifest, append this session
        manifest = json.load(open(man_path))
        manifest.setdefault('sessions', []).append(dict(started=now, rows_already_done=len(done), workers=a.workers))
    else:
        manifest = dict(dataset=os.path.basename(a.out), config=cfg, args=vars(a), host=socket.gethostname(),
                        platform=platform.platform(), cpu_count=os.cpu_count(), workers=a.workers,
                        seed_rule='patient i (0-based, global) uses random.seed(seed+i) and np.random.seed(seed+i)',
                        started=now, sessions=[dict(started=now, rows_already_done=0, workers=a.workers)])
    json.dump(manifest, open(man_path, 'w'), indent=1, default=str)
    print(f'{len(jobs)} jobs ({len(done)} already done), {a.workers} workers', flush=True)

    t0, n_ok, n_err = time.time(), 0, 0
    writer, fh = None, None
    mp.set_start_method('spawn', force=True)
    with mp.Pool(a.workers, maxtasksperchild=1) as pool:
        for status, row in pool.imap_unordered(task, jobs):
            if status == 'ok':
                if writer is None:
                    new = not os.path.exists(a.out)
                    fh = open(a.out, 'a', newline='')
                    writer = csv.DictWriter(fh, fieldnames=list(row))
                    if new:
                        writer.writeheader()
                writer.writerow(row)
                fh.flush()
                n_ok += 1
                print(f"ok  {row['patient_id']} {row['arm']:11s} sev {row['entry_severity']:.3f} "
                      f"ELSO-cont {row['label_elso_continuous']} end {row['label_elso_end']} ff {row['ff_elso_min']} "
                      f"wall {row['wall_s']:.0f}s  [{n_ok + n_err}/{len(jobs)}]", flush=True)
            else:
                new = not os.path.exists(err_path)
                with open(err_path, 'a', newline='') as ef:
                    w = csv.DictWriter(ef, fieldnames=list(row))
                    if new:
                        w.writeheader()
                    w.writerow(row)
                n_err += 1
                print(f"ERR {row['patient_id']} {row['arm']}: {row['error']}", flush=True)
    if fh:
        fh.close()
    manifest['sessions'][-1].update(finished=datetime.now().isoformat(timespec='seconds'), wall_s=round(time.time() - t0, 1),
                                    rows_written=n_ok, errors=n_err)
    manifest.update(finished=datetime.now().isoformat(timespec='seconds'), wall_s=round(time.time() - t0, 1),
                    rows_written=n_ok, errors=n_err, errors_file=err_path if n_err else None,
                    output_sha256=G3.sha256(a.out) if os.path.exists(a.out) else None)
    json.dump(manifest, open(man_path, 'w'), indent=1, default=str)
    print(f'done: {n_ok} rows, {n_err} errors, {time.time() - t0:.0f} s', flush=True)
    sys.exit(2 if n_err else 0)


if __name__ == '__main__':
    main()
