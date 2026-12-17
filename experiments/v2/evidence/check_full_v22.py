"""Acceptance checks for a v2.2 generated dataset (full run or rehearsal).

  python3 experiments/v2/evidence/check_full_v22.py --data data/vv_ecmo_pulse_v22_5000.csv [--compare-v2 data/vv_ecmo_pulse_v2_5000.csv]
  python3 experiments/v2/evidence/check_full_v22.py --data data/rehearsal_v22.csv

Checks: file hash vs manifest; provenance (generator, Pulse, seed, retire fractions, effective FiO2); completeness (one
row per patient, seeds); exact replay of every patient's profile and entry severity from the generator's own draws;
delivered FiO2 read-back; missing / non-finite values in the 98 per-step vital columns used by the ELSO protocol; label
mechanics; gas-off fidelity; steady state near the threshold; drift across blocks; and the calibration prediction
(population rate and patient by patient, COPD-stratified model with the fibrosis x severity term fitted on both v2.2
pilots). Optional: the same patients' profiles in v2. Output: check_full_<name>.json next to this script."""
import argparse, hashlib, json, math, os, random, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, HERE)
from calibrate_entry_retire import load_gen          # noqa: E402
import calibrate_v21_stratified as C                  # noqa: E402

STEPS = ['bf_4_0L', 'fdo2_80pct', 'fdo2_60pct', 'fdo2_40pct', 'fdo2_21pct', 'sg_75pct', 'sg_50pct', 'sg_25pct',
         'sg_0pct', 'trial_15min', 'trial_30min', 'trial_60min', 'trial_120min', 'final']
VITALS = ['spo2', 'pao2', 'paco2', 'ph', 'map', 'hr', 'rr']
EXPECT = {'generator': 'cad1829b', 'driver': '65fa008c', 'pulse_commit': 'e8a36497', 'fio2': 0.30,
          'retire': {'fast': 0.37, 'medium': 0.12, 'slow': -0.18}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True); ap.add_argument('--compare-v2', default=None)
    a = ap.parse_args()
    d = pd.read_csv(a.data, low_memory=False)
    man = json.load(open(a.data.replace('.csv', '.manifest.json')))
    seed, n = man['args']['seed'], man['args']['n_samples']
    checks, info = {}, {}

    def chk(name, ok, detail):
        checks[name] = {'pass': bool(ok), 'detail': detail}
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    print(f'{a.data}  rows={len(d)}')
    sha = hashlib.sha256(open(a.data, 'rb').read()).hexdigest()
    chk('file sha256 = manifest', sha == man.get('output_sha256'), sha[:16])
    chk('generator / driver', man['generator_sha256'].startswith(EXPECT['generator']) and man['driver_sha256'].startswith(EXPECT['driver']),
        f"{man['generator_sha256'][:8]} / {man['driver_sha256'][:8]}")
    chk('Pulse release', EXPECT['pulse_commit'] in man['pulse'] and 'REL_4_3_2' in man['pulse'], man['pulse'][:40])
    chk('retire fractions', man['entry_retire'] == EXPECT['retire'], str(man['entry_retire']))
    eff = man.get('elso_effective') or {}
    chk('effective FiO2', abs(float(eff.get('patient_fio2', -1)) - EXPECT['fio2']) < 1e-12, f"{eff.get('patient_fio2')}")
    chk('errors == 0', man.get('errors') == 0, f"errors={man.get('errors')}, written={man.get('patients_written')}")
    # completeness
    idx = d.patient_id.str[3:].astype(int) - 1
    chk('one row per patient', idx.is_unique and set(idx) == set(range(man['args']['start'], man['args']['start'] + n)),
        f"{idx.nunique()} unique of {n}")
    chk('patient seeds', bool((d.patient_seed == seed + idx).all()), f'seed {seed} + index')
    # exact replay of profiles and entry severities from the generator's own draws
    G = load_gen()
    rows = []
    for i in sorted(idx):
        random.seed(seed + i); np.random.seed(seed + i)
        p = G.generate_patient_profile(f'VV_{i + 1:04d}', pulse_valid=True)
        z = random.gauss(0, 0.05)
        f = min(0.95, max(0.0, EXPECT['retire'][p.recovery_rate] + z))
        rows.append({'idx': i, 'sex_r': p.sex, 'age_r': p.age, 'weight_r': p.weight, 'height_r': p.height,
                     'copd_r': int(p.has_copd), 'fib_r': int(p.has_pulmonary_fibrosis),
                     'L_r': round(max(0.05, p.initial_ards_severity_left * (1 - f)), 3),
                     'R_r': round(max(0.05, p.initial_ards_severity_right * (1 - f)), 3)})
    r = pd.DataFrame(rows).set_index('idx')
    dd = d.set_index(idx)
    sex_ok = (dd.sex.astype(str).str.lower().map({'male': 'male', 'female': 'female', '1': 'male', '0': 'female'}) == r.sex_r)
    prof_ok = (sex_ok & (dd.age == r.age_r) & np.isclose(dd.weight, r.weight_r) & np.isclose(dd.height, r.height_r)
               & (dd.has_copd.astype(int) == r.copd_r) & (dd.has_pulmonary_fibrosis.astype(int) == r.fib_r))
    sev_ok = np.isclose(dd.entry_ards_severity_left, r.L_r, atol=1e-9) & np.isclose(dd.entry_ards_severity_right, r.R_r, atol=1e-9)
    chk('profiles reproduce from the seeds', bool(prof_ok.all()), f'{int(prof_ok.sum())} of {len(r)}')
    chk('entry severities reproduce from the seeds', bool(sev_ok.all()), f'{int(sev_ok.sum())} of {len(r)}')
    # delivered FiO2
    rb = pd.to_numeric(d.ambient_o2_fraction_readback, errors='coerce')
    chk('delivered FiO2 read-back', bool((np.abs(rb - EXPECT['fio2']) < 1e-6).all()), f'min {rb.min():.6f} max {rb.max():.6f}')
    chk('patient_fio2 / gas-off refresh columns', bool((d.patient_fio2 == 0.3).all() and (d.gasoff_refresh_s == 60).all()),
        f'{sorted(d.patient_fio2.unique())} / {sorted(d.gasoff_refresh_s.unique())}')
    # missing values
    vc = [f'{s}_{v}' for s in STEPS for v in VITALS]
    sub = d[vc].apply(pd.to_numeric, errors='coerce')
    chk(f'no missing / non-finite in the {len(vc)} per-step vitals', bool(np.isfinite(sub.values).all()),
        f'{int((~np.isfinite(sub.values)).sum())} bad cells')
    # label mechanics
    chk('all patients complete the protocol', bool((d.protocol_phase_reached == 'completed').all()),
        str(d.protocol_phase_reached.value_counts().to_dict()))
    fr = d[d.weaning_success == 0].failure_reason.fillna('')
    chk('every failure is off-sweep PaO2 < 70', bool(fr.str.startswith('Off-sweep PaO2').all()), f'{len(fr)} failures')
    rule = (d.trial_120min_pao2 >= 70) & (d.trial_120min_ph >= 7.25) & (d.trial_120min_rr <= 28)
    chk('label == ELSO step-4 rule on the 120-min reading', bool((rule.astype(int) == d.weaning_success).all()),
        f'min pH {d.trial_120min_ph.min():.3f}, max RR {d.trial_120min_rr.max():.1f}')
    # gas-off fidelity and steady state
    gap = pd.concat([(d[f'trial_{t}min_rx_po2'] - d[f'trial_{t}min_pvo2']).abs() for t in (15, 30, 60, 120)], axis=1).max(axis=1)
    chk('gas-off outlet = venous PO2 (<= 0.05 mmHg)', bool((gap <= 0.05).all()), f'max {gap.max():.4f} (v2 defect: 7.2)')
    near = (d.trial_120min_pao2 - 70).abs() <= 2
    s1 = d.trial_120min_pao2 - d.trial_60min_pao2
    flips60 = int(((d.trial_60min_pao2 >= 70) != (d.trial_120min_pao2 >= 70)).sum())
    chk('labels stable between 60 and 120 min', flips60 <= max(1, int(0.002 * len(d))),
        f'{flips60} differ; 60->120 drift within 2 mmHg of 70: {s1[near].min():.3f}..{s1[near].max():.3f} (n={int(near.sum())})')
    # drift
    blocks = d.assign(b=idx // 1000).groupby('b').weaning_success.mean().round(3)
    info['success_by_block_of_1000'] = blocks.tolist()
    # population and outcome
    sev = d.entry_ards_severity
    bmi = d.weight / (d.height / 100) ** 2
    info.update({'n': int(len(d)), 'success': float(d.weaning_success.mean()),
                 'success_copd': float(d[d.pulse_copd_condition == 1].weaning_success.mean()),
                 'success_no_copd': float(d[d.pulse_copd_condition == 0].weaning_success.mean()),
                 'entry_severity': {'min': float(sev.min()), 'q25': float(sev.quantile(.25)), 'median': float(sev.median()),
                                    'q75': float(sev.quantile(.75)), 'max': float(sev.max()), 'share_le_0.20': float((sev <= 0.20 + 1e-9).mean())},
                 'age': [int(d.age.min()), int(d.age.max())], 'bmi': [round(float(bmi.min()), 1), round(float(bmi.max()), 1)],
                 'male_share': float(sex_ok.index.map(lambda i: r.sex_r[i] == 'male').values.mean()),
                 'copd_share': float(d.pulse_copd_condition.mean()), 'fibrosis_share': float(d.pulse_fibrosis_condition.mean()),
                 'wall_h': round(man.get('wall_s', 0) / 3600, 1), 'patients_per_hour': man.get('patients_per_hour'),
                 'workers': man.get('workers'), 'resumed': man.get('resumed')})
    # calibration: population and patient by patient
    cal = json.load(open(os.path.join(HERE, 'calibration_pilot_v22_grid_fine_stratified_fibxsev.json')))
    C.COV = C.COV_SETS['fibxsev']
    pil = pd.concat([pd.read_csv(os.path.join(REPO, 'data', f)) for f in ('pilot_grid_v22.csv', 'pilot_fine_v22.csv')], ignore_index=True).copy()
    pil['sev'] = pd.to_numeric(pil.entry_severity_override); pil['bmi'] = pil.weight / (pil.height / 100) ** 2
    model = C.Stratified().fit(pil)
    dm = d.copy(); dm['bmi'] = bmi
    pred = model.predict(dm, sev.values)
    sd = np.where(dm.pulse_copd_condition.values == 1, cal['cv_stratified']['resid_sd_by_copd']['1'],
                  cal['cv_stratified']['resid_sd_by_copd']['0'])
    expected = float(np.mean(0.5 * (1 + np.vectorize(math.erf)((pred - 70) / sd / math.sqrt(2)))))
    agree = float(((pred >= 70) == (d.weaning_success.values == 1)).mean())
    res = d.trial_120min_pao2.values - pred
    pre = cal['at_closest']['stratified'] if seed == 20261010 else cal['at_closest_rehearsal']['stratified']
    info['calibration'] = {'predicted_before_run': pre['expected'], 'predicted_rule_before_run': pre['rule'],
                           'observed': info['success'], 'model_expected_on_actual_severities': expected,
                           'patient_agreement': agree, 'offsweep_pao2_residual_mean': float(res.mean()),
                           'offsweep_pao2_residual_sd': float(res.std())}
    print(f"\n  success {info['success']:.4f} (predicted {pre['expected']:.4f}); COPD {info['success_copd']:.3f}, no COPD {info['success_no_copd']:.3f}")
    print(f"  model on actual entry severities: expected {expected:.4f}; patient agreement {agree:.3f}; PaO2 residual {res.mean():+.2f} +/- {res.std():.2f}")
    print(f"  entry severity {info['entry_severity']}; success by block {info['success_by_block_of_1000']}")
    print(f"  age {info['age']}, BMI {info['bmi']}, male {info['male_share']:.3f}, COPD {info['copd_share']:.3f}, fibrosis {info['fibrosis_share']:.3f}")
    if a.compare_v2:
        v2 = pd.read_csv(a.compare_v2, usecols=['patient_id', 'sex', 'age', 'weight', 'height', 'has_copd', 'has_pulmonary_fibrosis',
                                                'initial_ards_severity', 'weaning_success'])
        m = d.merge(v2, on='patient_id', suffixes=('', '_v2'))
        same = ((m.sex == m.sex_v2) & (m.age == m.age_v2) & np.isclose(m.weight, m.weight_v2) & np.isclose(m.height, m.height_v2)
                & (m.has_copd == m.has_copd_v2) & (m.has_pulmonary_fibrosis == m.has_pulmonary_fibrosis_v2)
                & np.isclose(m.initial_ards_severity, m.initial_ards_severity_v2))
        chk('same patients as v2 (profiles)', bool(same.all() and len(m) == len(d)), f'{int(same.sum())} of {len(m)} identical')
        info['v2_success_same_patients'] = float(m.weaning_success_v2.mean())
    out = {'data': a.data, 'checks': checks, 'all_pass': all(c['pass'] for c in checks.values()), **info}
    p = os.path.join(HERE, 'check_full_' + os.path.splitext(os.path.basename(a.data))[0] + '.json')
    json.dump(out, open(p, 'w'), indent=1, default=str)
    print(f"\n  all checks pass: {out['all_pass']}   written {p}")
    sys.exit(0 if out['all_pass'] else 1)


if __name__ == '__main__':
    main()
