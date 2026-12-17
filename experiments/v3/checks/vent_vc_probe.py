#!/usr/bin/env python3
"""
Step 1 of the size-scaled ventilated arm (PHASE0_REPORT.md, "Ventilated arm with breath size scaled to body size";
rules written before this ran). Two jobs, run together on the laptop:
  probe        volume control, assisted (VC-AC) at 6 mL/kg predicted body weight, circuit 10 + 10 mL, full protocol, on 4
               pilot patients: the smallest and the largest PBW at severity 0.05 and at 0.40. VC-AC is chosen if, in all 4,
               there is no engine error, the FiO2 and circuit read-backs are correct and the baseline tidal volume (median
               of the 5 baseline samples) is within +/-10% of the target.
  equivalence  the changed generator with the option off must reproduce stored laptop rows exactly: 2 ventilated patients
               of the 10 + 10 re-pilot (data/v3/pilot_vent_circ10_v3.csv) and 2 spontaneous of the pilot
               (data/v3/pilot_grid_v3.csv), all numeric columns, max abs difference 0.
Usage (repo root; optional argument 'pc' runs the per-patient pressure design, outputs in vent_pct/):
  PYTHONPATH=~/pulse-install-4.4.0/bin:~/pulse-install-4.4.0/python ~/pulse440/venv/bin/python \
      experiments/v3/checks/vent_vc_probe.py
Outputs in experiments/v3/checks/vent_vc/: probe.csv, equivalence.json, one log and time series per run, summary.json.
"""
import csv
import json
import multiprocessing as mp
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'simulations'))
MODE = sys.argv[1] if len(sys.argv) > 1 else 'vc'   # 'vc' (2026-10-31) or 'pc' (per-patient pressure, 2026-11-01)
OUT = os.path.join(HERE, 'vent_vc' if MODE == 'vc' else 'vent_pct')
PULSE_ROOT = os.path.expanduser('~/pulse-install-4.4.0')
SEED = 20261010
GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)
CIRC = {'vent_ypiece_mL': 10.0, 'vent_connection_mL': 10.0}
VC = dict(CIRC, vent_vt_ml_per_kg_pbw=6.0)
PCT = dict(CIRC, vent_pc_vt_ml_per_kg_pbw=6.0)


def task(job):
    tag, idx, arm, params = job
    import generate_v3 as G3
    sev = GRID[idx % 8]
    try:
        row = G3.simulate_patient(idx, SEED, arm, PULSE_ROOT, severity_override=sev, params=params,
                                  log_path=os.path.join(OUT, tag + '.log'), ts_path=os.path.join(OUT, tag + '.csv.gz'))
        row['job'] = tag
        return row
    except Exception as e:  # recorded, not raised
        return {'job': tag, 'patient_index': idx, 'error': repr(e)}


def pick_probe():
    import pandas as pd
    import generate_v3 as G3
    p = pd.read_csv(os.path.join(ROOT, 'data', 'v3', 'pilot_vent_circ10_v3.csv'), low_memory=False)
    p['pbw'] = [G3.pbw_kg('male' if s == 1 else 'female', h) for s, h in zip(p.sex, p.height)]
    out = []
    for pos in (0, 7):                                   # severity 0.05 and 0.40
        g = p[p.patient_index % 8 == pos]
        out += [int(g.loc[g.pbw.idxmin(), 'patient_index']), int(g.loc[g.pbw.idxmax(), 'patient_index'])]
    return out


def main():
    import pandas as pd
    os.makedirs(OUT, exist_ok=True)
    probe = pick_probe()
    jobs = [(f'VV_{i + 1:04d}_{MODE}', i, 'ventilated', VC if MODE == 'vc' else PCT) for i in probe]
    jobs += [(f'VV_{i + 1:04d}_equiv_vent', i, 'ventilated', CIRC) for i in (0, 1)]
    jobs += [(f'VV_{i + 1:04d}_equiv_spont', i, 'spontaneous', None) for i in (0, 1)]
    with mp.get_context('spawn').Pool(len(jobs), maxtasksperchild=1) as pool:
        rows = pool.map(task, jobs, chunksize=1)
    res = {r['job']: r for r in rows}

    # probe
    prow = [res[j[0]] for j in jobs[:4]]
    keys = []
    for r in prow:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(OUT, 'probe.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(prow)
    checks = []
    for r in prow:
        if 'error' in r:
            checks.append(dict(job=r['job'], error=r['error'], ok=False))
            continue
        c = dict(job=r['job'], severity=GRID[r['patient_index'] % 8], pbw_kg=r['vent_pbw_kg'],
                 vt_target_ml=r['vent_vt_target_ml'], vt_baseline_med_ml=r['baseline_vt_ml_med'],
                 vt_ratio=r['vent_vt_baseline_ratio'], readback_fio2_ok=r['readback_fio2_ok'],
                 readback_circuit_ok=r['readback_circuit_ok'], baseline_paco2=r['baseline_paco2'],
                 baseline_rr=r['baseline_rr'], label_sustained=r['label_elso_sustained'],
                 ff_elso_sustained_min=r['ff_elso_sustained_min'], flag_apnoea_any=r['flag_apnoea_any'],
                 pip_path=r.get('vent_pip_path', ''))
        c['ok'] = bool(r['readback_fio2_ok'] == 1 and r['readback_circuit_ok'] == 1 and abs(c['vt_ratio'] - 1) <= 0.10)
        checks.append(c)

    # equivalence with the option off
    refs = {'ventilated': pd.read_csv(os.path.join(ROOT, 'data', 'v3', 'pilot_vent_circ10_v3.csv'), low_memory=False),
            'spontaneous': pd.read_csv(os.path.join(ROOT, 'data', 'v3', 'pilot_grid_v3.csv'), low_memory=False)}
    refs['spontaneous'] = refs['spontaneous'][refs['spontaneous'].arm == 'spontaneous']
    eq = {}
    for tag, idx, arm, _ in jobs[4:]:
        r = res[tag]
        if 'error' in r:
            eq[tag] = dict(error=r['error'])
            continue
        b = refs[arm].set_index('patient_index').loc[idx]
        diffs, extra = {}, sorted(set(r) - set(b.index) - {'job'})
        for c, v in r.items():
            if c in b.index and c != 'wall_s':
                try:
                    x, y = float(v), float(b[c])
                except (TypeError, ValueError):
                    if str(v) != str(b[c]) and not (str(v) == '' and pd.isna(b[c])):
                        diffs[c] = f'{v!r} vs {b[c]!r}'
                    continue
                if not (x == y or (x != x and y != y)):
                    diffs[c] = abs(x - y)
        eq[tag] = dict(n_compared=len([c for c in r if c in b.index]), n_different=len(diffs),
                       differences=dict(list(diffs.items())[:10]), columns_not_in_reference=extra)
    summary = dict(mode=MODE, probe_patients=probe, probe=checks, probe_pass=all(c['ok'] for c in checks),
                   equivalence=eq, equivalence_exact=all(v.get('n_different', 1) == 0 and not v.get('columns_not_in_reference')
                                                         for v in eq.values()))
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == '__main__':
    main()
