"""Acceptance checks for the v2.2 (FiO2 0.30) Pilot A before anything is calibrated on it.

  python3 experiments/v2/evidence/check_pilot_v22.py --pilot data/pilot_grid_v22.csv \
          --paired data/pilot_grid_v21.csv --generator-sha <v2.2 sha256 prefix>

Criteria come from the adversarial review of the v2.2 change (2026-10-19). Reference values are the v2.1 room-air pilot:
trial_120 - trial_60 PaO2 max 0.43; trial_120 - baseline PaO2 -0.13..+1.40; final - trial_120 PaO2 -0.13..+0.07;
gas-off outlet minus venous PO2 within 0.013 mmHg; min off-sweep pH 7.386; max off-sweep RR 23.1.
Prints PASS/FAIL per check, the response surface by severity and COPD, and a reachability gate for the 79% target.
Output: check_pilot_<name>.json next to this script. Exit code 1 if any check fails."""
import argparse, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ['patient_id', 'sex', 'age', 'weight', 'height', 'pulse_copd_condition', 'pulse_fibrosis_condition',
        'entry_severity_override']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot', required=True); ap.add_argument('--paired', required=True)
    ap.add_argument('--generator-sha', required=True, help='expected v2.2 generator sha256 (prefix ok)')
    ap.add_argument('--fio2', type=float, default=0.30); ap.add_argument('--target', type=float, default=0.79)
    a = ap.parse_args()
    d = pd.read_csv(a.pilot).copy(); v21 = pd.read_csv(a.paired).copy()
    man = json.load(open(a.pilot.replace('.csv', '.manifest.json')))
    checks, info = {}, {}

    def chk(name, ok, detail):
        checks[name] = {'pass': bool(ok), 'detail': detail}
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    print(f'{a.pilot}  n={len(d)}')
    # (1) provenance
    chk('errors == 0', man.get('errors') == 0, f"manifest errors={man.get('errors')}")
    chk('generator sha', str(man.get('generator_sha256', '')).startswith(a.generator_sha),
        f"{str(man.get('generator_sha256'))[:12]} vs expected {a.generator_sha[:12]}")
    eff = man.get('elso_effective') or {}
    chk('manifest effective FiO2', abs(float(eff.get('patient_fio2', -1)) - a.fio2) < 1e-9,
        f"elso_effective.patient_fio2={eff.get('patient_fio2')}")
    chk('patient_fio2 column', bool((np.abs(d.patient_fio2 - a.fio2) < 1e-9).all()), f"unique {sorted(d.patient_fio2.unique())}")
    rb = pd.to_numeric(d['ambient_o2_fraction_readback'], errors='coerce') if 'ambient_o2_fraction_readback' in d \
        else pd.Series(np.nan, index=d.index)
    chk('delivered FiO2 read-back', bool((np.abs(rb - a.fio2) < 1e-6).all()), f"min {rb.min():.6f} max {rb.max():.6f}")
    chk('gas-off refresh 60 s', bool((d.gasoff_refresh_s == 60).all()), f"unique {sorted(d.gasoff_refresh_s.unique())}")
    chk('seed and grid', man.get('args', {}).get('seed') == 20261010 and len(man.get('severity_grid') or []) == 8,
        f"seed {man.get('args', {}).get('seed')} grid {man.get('severity_grid')}")
    # (2) pairing with the room-air pilot (same seeds, same fixed severities)
    m = d.merge(v21, on=KEYS, suffixes=('', '_v21'), validate='one_to_one')
    chk('one-to-one pairing with v2.1', len(m) == len(d) == len(v21), f"{len(m)} paired of {len(d)} / {len(v21)}")
    # (3) delivery
    dp = m.trial_120min_pao2 - m.trial_120min_pao2_v21
    chk('off-sweep PaO2 higher than room air in every pair', bool((dp > 0).all()),
        f"paired delta median {dp.median():.2f}, range {dp.min():.2f}..{dp.max():.2f}")
    ceiling = a.fio2 * 713.0 - m.trial_120min_paco2 / 0.8
    chk('off-sweep PaO2 below the alveolar ceiling', bool((m.trial_120min_pao2 < ceiling).all()),
        f"max PaO2 - ceiling {(m.trial_120min_pao2 - ceiling).max():.1f}")
    chk('full-support PaO2 higher than room air', bool((m.bf_4_0L_pao2 > m.bf_4_0L_pao2_v21).all()),
        f"min delta {(m.bf_4_0L_pao2 - m.bf_4_0L_pao2_v21).min():.2f}")
    # (4) steady state
    s1 = d.trial_120min_pao2 - d.trial_60min_pao2
    chk('trial_120 - trial_60 PaO2 <= 0.5', bool((s1.abs() <= 0.5).all()), f"range {s1.min():.3f}..{s1.max():.3f}")
    # Baseline is read after a 10-min settle at the new FiO2; slow equilibration leaves a small rise over the
    # following ~2.5 h (local v2.2 replay, v22_fio2_check.json: +1.24..+2.23 at FiO2 0.30 vs +0.28..+0.80 on room air).
    s2 = d.trial_120min_pao2 - d.baseline_pao2
    chk('|trial_120 - baseline| PaO2 <= 3 (baseline near steady state)', bool((s2.abs() <= 3.0).all()),
        f"median {s2.median():.2f}, range {s2.min():.2f}..{s2.max():.2f} (v2.1 room air: -0.13..+1.40)")
    # (5) gas-off fidelity
    s3 = d.final_pao2 - d.trial_120min_pao2
    chk('|final - trial_120| PaO2 <= 0.2', bool((s3.abs() <= 0.2).all()), f"range {s3.min():.3f}..{s3.max():.3f}")
    gaps = pd.concat([(d[f'trial_{t}min_rx_po2'] - d[f'trial_{t}min_pvo2']).abs() for t in (15, 30, 60, 120)], axis=1)
    chk('gas-off outlet = venous PO2 (<= 0.02)', bool((gaps.max(axis=1) <= 0.02).all()), f"max {gaps.values.max():.4f}")
    # (6) label mechanics
    chk('all patients complete the protocol', bool((d.protocol_phase_reached == 'completed').all()),
        f"{d.protocol_phase_reached.value_counts().to_dict()}")
    fails = d[d.weaning_success == 0].failure_reason.fillna('')
    chk('every failure is off-sweep PaO2', bool(fails.str.startswith('Off-sweep PaO2').all()),
        f"{len(fails)} failures; other reasons: {sorted(set(fails[~fails.str.startswith('Off-sweep PaO2')]))[:3]}")
    chk('off-sweep pH >= 7.35 and RR <= 25', bool((d.trial_120min_ph >= 7.35).all() and (d.trial_120min_rr <= 25).all()),
        f"min pH {d.trial_120min_ph.min():.3f}, max RR {d.trial_120min_rr.max():.1f}")
    # response surface and reachability gate
    d['sev'] = pd.to_numeric(d.entry_severity_override)
    surf = d.groupby(['sev', 'pulse_copd_condition']).agg(n=('weaning_success', 'size'), success=('weaning_success', 'mean'),
                                                          pao2=('trial_120min_pao2', 'mean')).round(3)
    print('\n  response surface (off-sweep PaO2 mean, success) by severity x COPD:')
    print(surf.unstack(1).to_string())
    hi = d[d.sev >= 0.30 - 1e-9].weaning_success.mean()
    info['success_overall'] = float(d.weaning_success.mean())
    info['success_sev_ge_0.30'] = float(hi)
    info['success_by_severity'] = {f'{k:.2f}': float(v) for k, v in d.groupby('sev').weaning_success.mean().items()}
    info['response_surface'] = {f'{s:.2f}|copd={int(c)}': {k: float(v) for k, v in r.items()} for (s, c), r in surf.iterrows()}
    info['paired_delta_offsweep_pao2'] = {'median': float(dp.median()), 'min': float(dp.min()), 'max': float(dp.max())}
    info['paired_flips'] = {'fail_to_wean': int(((m.weaning_success_v21 == 0) & (m.weaning_success == 1)).sum()),
                            'wean_to_fail': int(((m.weaning_success_v21 == 1) & (m.weaning_success == 0)).sum())}
    print(f"\n  success overall {info['success_overall']:.3f}; at severity >= 0.30: {hi:.3f}")
    print(f"  gate (review): 79% is plausibly reachable without collapsing injury only if success at severity >= 0.30 "
          f"is <= ~0.10 -> {'OPEN' if hi <= 0.10 else 'CLOSED (expect 79% out of reach from above; run calibrate_v21_stratified.py)'}")
    out = {'pilot': a.pilot, 'checks': checks, 'all_pass': all(c['pass'] for c in checks.values()), **info}
    p = os.path.join(HERE, 'check_pilot_' + os.path.splitext(os.path.basename(a.pilot))[0] + '.json')
    json.dump(out, open(p, 'w'), indent=1)
    print(f"\n  all checks pass: {out['all_pass']}   written {p}")
    sys.exit(0 if out['all_pass'] else 1)


if __name__ == '__main__':
    main()
