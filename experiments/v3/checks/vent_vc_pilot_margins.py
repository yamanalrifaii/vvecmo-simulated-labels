#!/usr/bin/env python3
"""
Checks on the volume-control pilot asked for before the next design (2026-11-01). Stored data only.
  1  tidal volume vs target (6 mL/kg PBW): at baseline (median of 5 samples) and at the end of the challenge (median of the
     last 5 off-sweep samples), as a ratio and in mL/kg PBW
  2  how close patients came to a failure threshold: the sustained margin of each ELSO criterion (closest approach of any
     3-sample run, in lambda-1 error SDs, as in experiments/v3/eval/v3_experiments.py) and single-sample extremes over the
     challenge (lowest pH and PaO2, highest RR and PaCO2)
  3  whether oxygen could fail: lowest PaO2 over the challenge here, in the pressure-control re-pilot (same patients) and
     at the five off-sweep readings of the pressure-control full run
Usage (repo root): backend/.venv/bin/python -I experiments/v3/checks/vent_vc_pilot_margins.py
Output: experiments/v3/checks/vent_vc/pilot_margins.json (+ .stdout via tee)
"""
import glob
import gzip
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
SIG = {'pao2': max(15.0, 0.15 * 70) / 1.96, 'ph': 0.04 / 1.96, 'rr': (3.88 + 2.42) / 2 / 1.96}
SUSTAIN = 3


def challenge(ts_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(ts_dir, '*.csv.gz'))):
        t = pd.read_csv(gzip.open(f))
        off = t[t.label == 'off']
        w = lambda s, fn: getattr(s.rolling(SUSTAIN), fn)().dropna()
        out[os.path.basename(f).split('_')[0] + '_' + os.path.basename(f).split('_')[1]] = dict(
            margin_pao2=(w(off.pao2, 'max').min() - 70) / SIG['pao2'], margin_ph=(w(off.ph, 'max').min() - 7.25) / SIG['ph'],
            margin_rr=(28 - w(off.rr, 'min').max()) / SIG['rr'], min_ph=off.ph.min(), min_pao2=off.pao2.min(),
            max_rr=off.rr.max(), max_paco2=off.paco2.max(), vt_end_med=off.vt_ml.iloc[-5:].median())
    return pd.DataFrame.from_dict(out, orient='index')


def q(s, n=3):
    s = pd.Series(s, dtype=float)
    return dict(min=round(s.min(), n), p05=round(s.quantile(.05), n), median=round(s.median(), n), max=round(s.max(), n))


def main():
    vc = pd.read_csv(os.path.join(ROOT, 'data/v3/pilot_vent_vc6_v3.csv'), low_memory=False).set_index('patient_id')
    m = challenge(os.path.join(ROOT, 'data/v3/pilot_vent_vc6_v3_ts')).loc[vc.index]
    tgt = vc.vent_vt_target_ml.astype(float)
    r = {}
    r['tidal_volume'] = dict(baseline_ratio=q(vc.vent_vt_baseline_ratio), baseline_ml_per_kg_pbw=q(6 * vc.vent_vt_baseline_ratio),
                             end_of_challenge_ratio=q(m.vt_end_med / tgt),
                             end_of_challenge_ml_per_kg_pbw=q(6 * m.vt_end_med / tgt))
    mm = m[['margin_pao2', 'margin_ph', 'margin_rr']].min(axis=1)
    r['margins_sd'] = dict(pao2=q(m.margin_pao2), ph=q(m.margin_ph), rr=q(m.margin_rr), smallest=q(mm),
                           binding=m[['margin_pao2', 'margin_ph', 'margin_rr']].idxmin(axis=1).value_counts().to_dict(),
                           n_within_0_5_sd=int((mm <= 0.5).sum()), n_within_1_sd=int((mm <= 1).sum()),
                           n_within_2_sd=int((mm <= 2).sum()))
    r['single_sample_extremes'] = dict(min_ph=q(m.min_ph), min_pao2=q(m.min_pao2, 1), max_rr=q(m.max_rr, 1),
                                       max_paco2=q(m.max_paco2, 1), n_min_ph_below_7_30=int((m.min_ph < 7.30).sum()),
                                       n_min_ph_below_7_25=int((m.min_ph < 7.25).sum()))
    over = 6 * m.vt_end_med / tgt
    r['tidal_volume']['n_end_of_challenge_above_10pct'] = int((m.vt_end_med / tgt > 1.10).sum())
    r['tidal_volume']['end_above_10pct_patients'] = {k: round(float(v), 2) for k, v in over[m.vt_end_med / tgt > 1.10].items()}
    pc = challenge(os.path.join(ROOT, 'data/v3/pilot_vent_circ10_v3_ts'))
    readings = [f'off_{k}min_pao2' for k in (5, 20, 35, 65, 125)]
    full = pd.read_csv(os.path.join(ROOT, 'data/v3/vv_ecmo_v3_vent_5000.csv'), low_memory=False,
                       usecols=readings + ['label_elso_sustained', 'ffs_pao2_lt_70_min', 'ffs_rr_gt_28_min',
                                           'ff_elso_sustained_min'])
    low = full[full[readings].min(axis=1) < 70]
    r['oxygen'] = dict(vc_pilot_min_pao2_over_challenge=q(m.min_pao2, 1),
                       pc_repilot_min_pao2_over_challenge=q(pc.min_pao2, 1),
                       pc_full_run_min_pao2_at_readings=q(full[readings].min(axis=1), 1),
                       pc_full_run_n_below_70_at_a_reading=int(len(low)),
                       of_them_failed=int((low.label_elso_sustained == 0).sum()),
                       of_them_sustained_pao2_failure_after_first_elso_failure=int(
                           (low.ffs_pao2_lt_70_min.isna() | (low.ffs_pao2_lt_70_min > low.ff_elso_sustained_min)).sum()),
                       of_them_minutes_from_first_failure_to_sustained_pao2_lt_70=q(
                           (low.ffs_pao2_lt_70_min - low.ff_elso_sustained_min).dropna(), 1))
    print(json.dumps(r, indent=1, default=str))
    json.dump(r, open(os.path.join(HERE, 'vent_vc', 'pilot_margins.json'), 'w'), indent=1, default=str)


if __name__ == '__main__':
    main()
