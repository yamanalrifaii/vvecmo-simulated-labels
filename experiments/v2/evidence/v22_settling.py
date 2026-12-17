#!/usr/bin/env python3
"""
v2.2 settling check: are the 5-min readings at steady state? Stored data only, no simulation.

The ELSO path of the frozen generator (simulations/generate_labeled_dataset.v22_cad1829b.py,
_generate_single_example_elso) records one reading per protocol step, 5 min after the setting changes. Only the
off-sweep challenge has repeated readings at an unchanged setting, so it is the one place where the stored data can
show whether a 5-min reading has settled:
  sg_0pct_*        5 min after sweep is switched off      (line: _adv_gasoff(step_s), then the sg_0pct reading)
  trial_15min_*   20 min after switch-off                (checkpoints are counted from the 5-min reading:
  trial_30min_*   35 min                                   prev = 0; _adv_gasoff((m - prev) * 60) for m in
  trial_60min_*   65 min                                   (15, 30, 60, 120))
  trial_120min_* 125 min  (the label reading)
The FdO2 steps and the 1 L/min sweep steps have one reading each, so their settling cannot be tested here.

Sections
  P   provenance: sha256 of the dataset and the frozen generator vs the manifest; the timeline read from the code
  S1  per vital, change from the 5-min sweep-off reading to each later checkpoint, next to the size of the sweep-off
      step itself (5-min reading minus the last on-sweep reading at 1 L/min)
  S2  the full sweep response (full sweep at FdO2 0.21 -> off) measured at 5 min and at 125 min
  S3  labels: the ELSO step-4 rule applied at each off-sweep reading vs the stored label (125 min)

Output: experiments/v2/evidence/v22_settling.json (stdout saved as v22_settling.stdout).
Run:    backend/.venv/bin/python -B experiments/v2/evidence/v22_settling.py | tee experiments/v2/evidence/v22_settling.stdout
Read-only with respect to the project except for the JSON it writes.
"""
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
SCRIPT = 'experiments/v2/evidence/v22_settling.py'
OUT_JSON = 'experiments/v2/evidence/v22_settling.json'
CSV = 'data/vv_ecmo_pulse_v22_5000.csv'
MANIFEST = 'data/vv_ecmo_pulse_v22_5000.manifest.json'
GENERATOR = 'simulations/generate_labeled_dataset.v22_cad1829b.py'

VITALS = ['paco2', 'pao2', 'ph', 'rr', 'hr', 'spo2', 'map']
OFF = [('sg_0pct', 5), ('trial_15min', 20), ('trial_30min', 35), ('trial_60min', 65), ('trial_120min', 125)]
LAST_ON = 'sg_25pct'        # sweep 1 L/min, FdO2 0.21 (last on-sweep reading)
FULL_SWEEP = 'fdo2_21pct'   # sweep 4 L/min, FdO2 0.21 (before the sweep wean)


def P(rel):
    return os.path.join(ROOT, rel)


def sha(rel):
    h = hashlib.sha256()
    with open(P(rel), 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def nat(o):
    if isinstance(o, dict):
        return {str(k): nat(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [nat(v) for v in o]
    if isinstance(o, np.ndarray):
        return nat(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    return o


def desc(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), median=float(np.median(x)), q25=float(np.quantile(x, .25)),
                q75=float(np.quantile(x, .75)), p1=float(np.quantile(x, .01)), p99=float(np.quantile(x, .99)),
                min=float(x.min()), max=float(x.max()), max_abs=float(np.abs(x).max()),
                share_pos=float((x > 0).mean()), share_neg=float((x < 0).mean()))


def provenance():
    man = json.load(open(P(MANIFEST)))
    src = open(P(GENERATOR)).read()
    i = src.index('def _generate_single_example_elso')
    body = src[i:i + 12000]
    checks = {
        'reading_after_switch_off_uses_step': bool(re.search(
            r"set_sweep_gas_level\(0\.0\).*?\n\s*_adv_gasoff\(step_s\).*?sg_0pct", body, re.S)),
        'checkpoints_counted_from_that_reading': bool(re.search(
            r"prev = 0\s*\n\s*for m in checkpoints:\s*\n\s*_adv_gasoff\(\(m - prev\) \* 60\)", body)),
    }
    return dict(
        dataset=CSV, dataset_sha256=sha(CSV), manifest_sha256=man['output_sha256'],
        dataset_matches_manifest=sha(CSV) == man['output_sha256'],
        generator=GENERATOR, generator_sha256=sha(GENERATOR), manifest_generator_sha256=man['generator_sha256'],
        generator_matches_manifest=sha(GENERATOR) == man['generator_sha256'],
        step_minutes=man['elso_effective']['step_minutes'],
        off_sweep_checkpoints_min=man['elso_effective']['off_sweep_checkpoints_min'],
        code_checks=checks,
        minutes_after_switch_off={k: m for k, m in OFF},
    )


def main():
    prov = provenance()
    assert prov['dataset_matches_manifest'] and prov['generator_matches_manifest'], prov
    assert all(prov['code_checks'].values()), prov['code_checks']
    d = pd.read_csv(P(CSV))
    assert len(d) == 5000 and (d.protocol_phase_reached == 'completed').all()

    J = dict(script=SCRIPT, provenance=prov)

    # S1: change after the 5-min reading, against the size of the sweep-off step
    s1 = {}
    for v in VITALS:
        five = d[f'sg_0pct_{v}']
        step = five - d[f'{LAST_ON}_{v}']
        row = dict(step_5min_minus_1Lmin=desc(step))
        for k, m in OFF[1:]:
            row[f'{k}_minus_5min'] = desc(d[f'{k}_{v}'] - five)
        later = d[[f'{k}_{v}' for k, _ in OFF[1:]]].values - five.values[:, None]
        row['max_abs_change_after_5min_any_checkpoint'] = desc(np.abs(later).max(axis=1))
        # drift relative to the step itself, among patients with a step of at least 0.1 units
        big = np.abs(step.values) >= 0.1
        row['ratio_abs_change_125_to_abs_step'] = (
            desc(np.abs(d[f'trial_120min_{v}'].values - five.values)[big] / np.abs(step.values)[big])
            if big.sum() else None)
        row['n_step_ge_0_1'] = int(big.sum())
        s1[v] = row
    J['S1_change_after_5min'] = s1

    # S2: full sweep -> off response at 5 min and at 125 min
    s2 = {}
    for v in ('paco2', 'rr', 'ph', 'pao2', 'hr'):
        a = d[f'sg_0pct_{v}'] - d[f'{FULL_SWEEP}_{v}']
        b = d[f'trial_120min_{v}'] - d[f'{FULL_SWEEP}_{v}']
        s2[v] = dict(at_5min=desc(a), at_125min=desc(b), difference_125_minus_5=desc(b - a))
    s2['medians_by_reading'] = {v: {k: float(d[f'{k}_{v}'].median()) for k in
                                    [FULL_SWEEP, 'sg_75pct', 'sg_50pct', LAST_ON] + [k for k, _ in OFF]}
                                for v in ('paco2', 'rr', 'ph', 'hr')}
    J['S2_full_response_5_vs_125'] = s2

    # S3: labels under the ELSO step-4 rule at each off-sweep reading
    def elso(k):
        return ((d[f'{k}_pao2'] >= 70) & (d[f'{k}_ph'] >= 7.25) & (d[f'{k}_rr'] <= 28)).astype(int)
    y = d.weaning_success.astype(int)
    assert (elso('trial_120min') == y).all(), 'stored label != ELSO rule at 125 min'
    s3 = {}
    for k, m in OFF:
        e = elso(k)
        s3[k] = dict(minutes_after_switch_off=m, success_rate=float(e.mean()),
                     differ_from_label=int((e != y).sum()),
                     wean_at_this_reading_fail_at_125=int(((e == 1) & (y == 0)).sum()),
                     fail_at_this_reading_wean_at_125=int(((e == 0) & (y == 1)).sum()))
    near = (d.trial_120min_pao2 - 70).abs() <= 2
    s3['pao2_change_5_to_125_within_2mmHg_of_70'] = desc((d.trial_120min_pao2 - d.sg_0pct_pao2)[near])
    J['S3_labels_by_reading'] = s3

    with open(P(OUT_JSON), 'w') as f:
        json.dump(nat(J), f, indent=1)

    # ---- stdout summary
    print('provenance:', json.dumps(nat({k: prov[k] for k in ('dataset_matches_manifest', 'generator_matches_manifest',
                                                              'code_checks', 'minutes_after_switch_off')})))
    print('\nS1 change after the 5-min sweep-off reading (median [IQR]; max |change| at any later checkpoint)')
    for v in VITALS:
        r = s1[v]
        st = r['step_5min_minus_1Lmin']
        c = r['trial_120min_minus_5min']
        mx = r['max_abs_change_after_5min_any_checkpoint']
        print(f"  {v:6s} step(1 L/min->off, at 5 min) {st['median']:+.3f} [{st['q25']:+.3f}, {st['q75']:+.3f}]"
              f" | 125 min - 5 min {c['median']:+.3f} [{c['q25']:+.3f}, {c['q75']:+.3f}] range {c['min']:+.3f}..{c['max']:+.3f}"
              f" | max|chg| median {mx['median']:.3f}, p99 {mx['p99']:.3f}, max {mx['max']:.3f}")
        for k, _ in OFF[1:-1]:
            cc = r[f'{k}_minus_5min']
            print(f"           {k:12s} - 5 min: median {cc['median']:+.3f} [{cc['q25']:+.3f}, {cc['q75']:+.3f}]")
    print('\nS2 full sweep (4 L/min, FdO2 0.21) -> off: median [IQR] at 5 min vs at 125 min')
    for v in ('paco2', 'rr', 'ph', 'pao2', 'hr'):
        a, b, df = s2[v]['at_5min'], s2[v]['at_125min'], s2[v]['difference_125_minus_5']
        print(f"  {v:6s} 5 min {a['median']:+.3f} [{a['q25']:+.3f}, {a['q75']:+.3f}]  125 min {b['median']:+.3f}"
              f" [{b['q25']:+.3f}, {b['q75']:+.3f}]  diff median {df['median']:+.3f}, max|diff| {df['max_abs']:.3f};"
              f" rises at 5 min {a['share_pos']:.4f}, at 125 min {b['share_pos']:.4f}")
    print('  medians by reading:', json.dumps(nat(s2['medians_by_reading'])))
    print('\nS3 ELSO step-4 rule at each off-sweep reading vs the stored label (125 min)')
    for k, m in OFF:
        r = s3[k]
        print(f"  {k:12s} ({m:3d} min) success {r['success_rate']:.4f}; differ {r['differ_from_label']}"
              f" (wean here, fail at 125: {r['wean_at_this_reading_fail_at_125']}; fail here, wean at 125:"
              f" {r['fail_at_this_reading_wean_at_125']})")
    nn = s3['pao2_change_5_to_125_within_2mmHg_of_70']
    print(f"  PaO2 125 - 5 min within 2 mmHg of 70 (n={nn['n']}): median {nn['median']:+.3f}, range {nn['min']:+.3f}..{nn['max']:+.3f}")
    print(f'\nwrote {OUT_JSON}')


if __name__ == '__main__':
    main()
