#!/usr/bin/env python3
"""
v2.2 relabelled with published sweep-off trial failure criteria (sensitivity analysis, stored data only).

The v2.2 label is ELSO step 4 on the reading 125 min after sweep-off (PaO2 >= 70 mmHg, pH >= 7.25, RR <= 28); only
the PaO2 part ever binds (FACTS section 0). This script asks which criteria of three published sweep-off trial
protocols would ever fire on the same stored readings, and how many labels each would change. It is a sensitivity
analysis that borrows the criteria, NOT a replication: the source protocols differ from v2.2 in patients (ventilated),
FiO2, trial length and blood flow (see the source notes in SOURCES).

Readings used (minutes after sweep switch-off; timeline verified in v22_settling.py):
  monitoring (SpO2, RR, HR): sg_0pct (5), trial_15min (20), trial_30min (35), trial_60min (65), trial_120min (125)
  blood gases (PaO2, PaCO2, pH): the same five readings ('any reading') and, where a protocol names gas times, the
      nearest stored readings
HR reference for "sustained HR change": the last on-sweep reading (sg_25pct, sweep 1 L/min) and, as alternatives, the
  full-sweep reading at FdO2 0.21 (fdo2_21pct) and full support (bf_4_0L). "Sustained" is read two ways: beyond the
  limit at every off-sweep reading (strict) or at any one (lenient); neither protocol text defines it further.
Not evaluable in v2.2 (never logged or not modelled): systolic BP, vasopressor dose, signs of respiratory distress,
  oesophageal pressure swing (delta Pes), ventilator changes, airway pressure, "haemodynamic instability" (undefined).

Output: experiments/v2/evidence/v22_relabel_criteria.json (stdout saved as v22_relabel_criteria.stdout).
Run:    backend/.venv/bin/python -B experiments/v2/evidence/v22_relabel_criteria.py | tee experiments/v2/evidence/v22_relabel_criteria.stdout
Read-only with respect to the project except for the JSON it writes.
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
SCRIPT = 'experiments/v2/evidence/v22_relabel_criteria.py'
OUT_JSON = 'experiments/v2/evidence/v22_relabel_criteria.json'
CSV = 'data/vv_ecmo_pulse_v22_5000.csv'
MANIFEST = 'data/vv_ecmo_pulse_v22_5000.manifest.json'

OFF = ['sg_0pct', 'trial_15min', 'trial_30min', 'trial_60min', 'trial_120min']
MIN_AFTER = {'sg_0pct': 5, 'trial_15min': 20, 'trial_30min': 35, 'trial_60min': 65, 'trial_120min': 125}
FINAL = 'trial_120min'
HR_REFS = {'last_on_sweep_1Lmin': 'sg_25pct', 'full_sweep_fdo2_021': 'fdo2_21pct', 'full_support': 'bf_4_0L'}

SOURCES = {
    'ecmo_free_2026': ('ECMO-Free RCT protocol, e-Appendix 1 Sec. 3 (gannon2026ecmofree): trial fails on SpO2 < 88%, '
                       'RR > 35/min, sustained HR increase or decrease > 20%, vasopressor increase > 5 mcg/min '
                       'norepinephrine equivalent, pH < 7.30 on an arterial or venous gas (gases at 30 min and 4 h), '
                       'respiratory distress. Flow 2 L/min for 5 min, then sweep 0 for up to 4 h; FiO2 raised to 0.60.'),
    'gannon_2021': ('Feasibility study (gannon2021): SpO2 < 88%, RR > 35/min, sustained HR change >= 20%, SBP > 180 or '
                    '< 90 mmHg, no spontaneous breathing after 3 min; 30 min off sweep.'),
    'lazzari_2022': ('Lazzari 2022 physiological cohort (lazzari2022): success requires PaO2 >= 70 mmHg, arterial pH > '
                     '7.25, delta Pes <= 15 cmH2O, PaCO2 <= 60 mmHg, RR <= 30/min; ventilated patients.'),
    'worku_2026': ('Worku et al. (worku2026): unsafe sweep gas-off trial on hypoxia (documented or desaturation < 90%), '
                   'hypercapnia > 45 mmHg with a change to ventilation or acidosis (pH < 7.3), change from spontaneous '
                   'to assisted ventilation, increased airway pressure, haemodynamic instability; ventilated patients.'),
}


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


def M(d, v, readings):
    return d[[f'{k}_{v}' for k in readings]].values


def criterion(name, fires, y, note=''):
    """fires: boolean per patient (criterion met = trial failure)."""
    fires = np.asarray(fires, bool)
    return dict(name=name, n_fires=int(fires.sum()), n_fires_among_elso_weans=int((fires & (y == 1)).sum()),
                n_fires_among_elso_fails=int((fires & (y == 0)).sum()), note=note)


def relabel(name, fail, y, parts):
    fail = np.asarray(fail, bool)
    lab = (~fail).astype(int)
    comp = {k: int(np.asarray(v, bool).sum()) for k, v in parts.items()}
    return dict(name=name, success_rate=float(lab.mean()), n_fail=int(fail.sum()),
                differ_from_elso=int((lab != y).sum()), elso_fail_to_wean=int(((y == 0) & (lab == 1)).sum()),
                elso_wean_to_fail=int(((y == 1) & (lab == 0)).sum()), failures_by_criterion=comp)


def main():
    man = json.load(open(P(MANIFEST)))
    assert sha(CSV) == man['output_sha256']
    d = pd.read_csv(P(CSV))
    y = d.weaning_success.astype(int).values
    elso = ((d[f'{FINAL}_pao2'] >= 70) & (d[f'{FINAL}_ph'] >= 7.25) & (d[f'{FINAL}_rr'] <= 28)).astype(int).values
    assert (elso == y).all()
    J = dict(script=SCRIPT, dataset=CSV, dataset_sha256=man['output_sha256'], sources=SOURCES,
             readings_minutes_after_switch_off=MIN_AFTER, final_reading=FINAL)

    spo2, rr, hr = M(d, 'spo2', OFF), M(d, 'rr', OFF), M(d, 'hr', OFF)
    pao2, paco2, ph = M(d, 'pao2', OFF), M(d, 'paco2', OFF), M(d, 'ph', OFF)

    # ---- closest approach of every evaluable quantity to each threshold (over all off-sweep readings)
    hr_rel = {}
    for rk, col in HR_REFS.items():
        ref = d[f'{col}_hr'].values[:, None]
        rel = (hr - ref) / ref
        hr_rel[rk] = dict(max_abs_rel_change_any=float(np.abs(rel).max()),
                          p99_of_patient_max=float(np.quantile(np.abs(rel).max(axis=1), .99)),
                          median_of_patient_max=float(np.median(np.abs(rel).max(axis=1))),
                          n_any_gt_20pct=int((np.abs(rel) > 0.20).any(axis=1).sum()),
                          n_all_gt_20pct=int((np.abs(rel) > 0.20).all(axis=1).sum()),
                          n_any_ge_20pct=int((np.abs(rel) >= 0.20).any(axis=1).sum()),
                          max_rel_increase=float(rel.max()), max_rel_decrease=float(rel.min()))
    extremes = dict(
        spo2_min=float(spo2.min()), spo2_min_among_elso_fails=float(spo2[y == 0].min()),
        spo2_final_among_elso_fails=dict(median=float(np.median(d[f'{FINAL}_spo2'][y == 0])),
                                         min=float(d[f'{FINAL}_spo2'][y == 0].min()),
                                         max=float(d[f'{FINAL}_spo2'][y == 0].max())),
        rr_max=float(rr.max()), rr_min=float(rr.min()), paco2_max=float(paco2.max()),
        paco2_final=dict(median=float(np.median(d[f'{FINAL}_paco2'])), max=float(d[f'{FINAL}_paco2'].max())),
        n_paco2_gt_45_any=int((paco2 > 45).any(axis=1).sum()),
        n_paco2_gt_45_final=int((d[f'{FINAL}_paco2'] > 45).sum()),
        ph_min=float(ph.min()), pao2_min=float(pao2.min()),
        hr_relative_change=hr_rel,
    )
    J['extremes_over_off_sweep_readings'] = extremes

    # ---- individual criteria
    hr_strict = (np.abs((hr - d[f"{HR_REFS['last_on_sweep_1Lmin']}_hr"].values[:, None])
                        / d[f"{HR_REFS['last_on_sweep_1Lmin']}_hr"].values[:, None]) > 0.20).all(axis=1)
    hr_lenient = np.zeros(len(d), bool)
    for col in HR_REFS.values():
        ref = d[f'{col}_hr'].values[:, None]
        hr_lenient |= (np.abs((hr - ref) / ref) > 0.20).any(axis=1)
    gas_times_ef = ['trial_30min', FINAL]            # ECMO-Free gases at 30 min and 4 h -> stored 35 and 125 min
    ph_ef = M(d, 'ph', gas_times_ef)
    C = {
        'spo2_lt_88_any': criterion('SpO2 < 88% at any off-sweep reading', (spo2 < 88).any(axis=1), y,
                                    'ECMO-Free; Gannon 2021'),
        'spo2_lt_90_any': criterion('SpO2 < 90% at any off-sweep reading', (spo2 < 90).any(axis=1), y,
                                    'Worku desaturation'),
        'rr_gt_35_any': criterion('RR > 35/min at any off-sweep reading', (rr > 35).any(axis=1), y,
                                  'ECMO-Free; Gannon 2021'),
        'rr_gt_30_final': criterion('RR > 30/min at the final reading', d[f'{FINAL}_rr'].values > 30, y, 'Lazzari'),
        'rr_gt_30_any': criterion('RR > 30/min at any off-sweep reading', (rr > 30).any(axis=1), y, 'Lazzari (any)'),
        'hr_change_gt_20pct_strict': criterion('HR change > 20% vs 1 L/min reading at every off-sweep reading',
                                               hr_strict, y, 'ECMO-Free "sustained" (strict reading)'),
        'hr_change_gt_20pct_lenient': criterion('HR change > 20% vs any of three references at any off-sweep reading',
                                                hr_lenient, y, 'ECMO-Free / Gannon 2021 (lenient reading)'),
        'ph_lt_7_30_gas_times': criterion('pH < 7.30 at 35 or 125 min', (ph_ef < 7.30).any(axis=1), y,
                                          'ECMO-Free (gases at 30 min and 4 h)'),
        'ph_lt_7_30_any': criterion('pH < 7.30 at any off-sweep reading', (ph < 7.30).any(axis=1), y,
                                    'ECMO-Free (any reading)'),
        'ph_le_7_25_final': criterion('pH <= 7.25 at the final reading', d[f'{FINAL}_ph'].values <= 7.25, y,
                                      'Lazzari requires pH > 7.25'),
        'paco2_gt_60_final': criterion('PaCO2 > 60 mmHg at the final reading', d[f'{FINAL}_paco2'].values > 60, y,
                                       'Lazzari'),
        'paco2_gt_60_any': criterion('PaCO2 > 60 mmHg at any off-sweep reading', (paco2 > 60).any(axis=1), y,
                                     'Lazzari (any)'),
        'pao2_lt_70_final': criterion('PaO2 < 70 mmHg at the final reading', d[f'{FINAL}_pao2'].values < 70, y,
                                      'ELSO and Lazzari'),
        'pao2_lt_70_any': criterion('PaO2 < 70 mmHg at any off-sweep reading', (pao2 < 70).any(axis=1), y,
                                    'ELSO / Lazzari applied at every reading'),
        'hypercapnia_acidosis_any': criterion('PaCO2 > 45 mmHg with pH < 7.3 at the same reading',
                                              ((paco2 > 45) & (ph < 7.3)).any(axis=1), y, 'Worku'),
        'paco2_gt_45_any': criterion('PaCO2 > 45 mmHg at any reading (without the pH or ventilation condition)',
                                     (paco2 > 45).any(axis=1), y, 'Worku hypercapnia, condition dropped (upper bound)'),
    }
    J['criteria'] = C

    # ---- relabelled outcomes (evaluable parts of each protocol)
    ef_parts = {'SpO2 < 88%': (spo2 < 88).any(axis=1), 'RR > 35': (rr > 35).any(axis=1),
                'HR change > 20% (lenient)': hr_lenient, 'pH < 7.30 (35/125 min)': (ph_ef < 7.30).any(axis=1)}
    lz_parts = {'PaO2 < 70': d[f'{FINAL}_pao2'].values < 70, 'pH <= 7.25': d[f'{FINAL}_ph'].values <= 7.25,
                'PaCO2 > 60': d[f'{FINAL}_paco2'].values > 60, 'RR > 30': d[f'{FINAL}_rr'].values > 30}
    wk_parts = {'SpO2 < 90%': (spo2 < 90).any(axis=1),
                'PaCO2 > 45 with pH < 7.3': ((paco2 > 45) & (ph < 7.3)).any(axis=1)}
    R = {
        'elso_v22_label': relabel('ELSO step 4 at 125 min (stored label)', y == 0, y,
                                  {'PaO2 < 70': d[f'{FINAL}_pao2'].values < 70,
                                   'pH < 7.25': d[f'{FINAL}_ph'].values < 7.25, 'RR > 28': d[f'{FINAL}_rr'].values > 28}),
        'ecmo_free_style': relabel('ECMO-Free-style (evaluable criteria)', np.any(list(ef_parts.values()), axis=0), y,
                                   ef_parts),
        'gannon_2021_style': relabel('Gannon 2021-style (evaluable: SpO2, RR, HR; RR 0 = no spontaneous breathing)',
                                     (spo2 < 88).any(axis=1) | (rr > 35).any(axis=1) | hr_lenient
                                     | (rr <= 0).any(axis=1), y,
                                     {'SpO2 < 88%': (spo2 < 88).any(axis=1), 'RR > 35': (rr > 35).any(axis=1),
                                      'HR change > 20% (lenient)': hr_lenient, 'no breathing': (rr <= 0).any(axis=1)}),
        'lazzari_style_final': relabel('Lazzari-style at the final reading (evaluable: PaO2, pH, PaCO2, RR)',
                                       np.any(list(lz_parts.values()), axis=0), y, lz_parts),
        'worku_style': relabel('Worku-style (evaluable: desaturation < 90%, hypercapnia with acidosis)',
                               np.any(list(wk_parts.values()), axis=0), y, wk_parts),
    }
    J['relabelled'] = R
    J['not_evaluable'] = ['systolic BP (Gannon 2021, ECMO-Free safety screen): not logged',
                          'vasopressor requirement (ECMO-Free): no vasopressors in the simulation',
                          'signs of respiratory distress (ECMO-Free): not modelled',
                          'delta Pes <= 15 cmH2O (Lazzari): oesophageal pressure not logged',
                          'change to ventilation / assisted ventilation / airway pressure (Worku): patients are '
                          'unassisted, no ventilator',
                          'haemodynamic instability (Worku): not defined numerically in the source']

    with open(P(OUT_JSON), 'w') as f:
        json.dump(nat(J), f, indent=1)

    print('closest approach over the five off-sweep readings (5-125 min after switch-off):')
    print('  ', json.dumps(nat({k: v for k, v in extremes.items() if k != 'hr_relative_change'})))
    for rk, v in hr_rel.items():
        print(f'   HR vs {rk:22s}: max |rel change| {v["max_abs_rel_change_any"]:.4f} (increase {v["max_rel_increase"]:+.4f},'
              f' decrease {v["max_rel_decrease"]:+.4f}); patients > 20% at any reading {v["n_any_gt_20pct"]}, at all {v["n_all_gt_20pct"]}')
    print('\nindividual criteria (patients in which the criterion fires; of them ELSO weans / ELSO fails):')
    for k, c in C.items():
        print(f'   {c["name"]:78s} {c["n_fires"]:5d}  ({c["n_fires_among_elso_weans"]} / {c["n_fires_among_elso_fails"]})')
    print('\nrelabelled outcomes:')
    for k, r in R.items():
        print(f'   {r["name"]:80s} success {r["success_rate"]:.4f}, fail {r["n_fail"]}, differ from ELSO {r["differ_from_elso"]}'
              f' (fail->wean {r["elso_fail_to_wean"]}, wean->fail {r["elso_wean_to_fail"]}); by criterion {r["failures_by_criterion"]}')
    print(f'\nwrote {OUT_JSON}')


if __name__ == '__main__':
    main()
