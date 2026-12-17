#!/usr/bin/env python3
"""
Final off-sweep PaO2, v3 spontaneous minus v2.2, by entry severity (same 4,973 patients). Added 2026-10-29: the medians
quoted in FIRST_ANALYSIS.md section A were not in v3_first_analysis.json or its stdout, so they are recomputed here from
stored data and saved. Readings 125 min after switch-off: v3 `off_125min_pao2` (last sample), v2.2 `trial_120min_pao2`.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/analysis/pao2_shift_by_severity.py
Output: experiments/v3/analysis/pao2_shift_by_severity.json
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
BINS = [0.0, 0.20, 0.25, 0.30, 0.35, 0.40]


def main():
    v3 = pd.read_csv(os.path.join(ROOT, 'data/v3/vv_ecmo_v3_spont_5000.csv'),
                     usecols=['patient_id', 'entry_severity', 'off_125min_pao2']).set_index('patient_id')
    v22 = pd.read_csv(os.path.join(ROOT, 'data/vv_ecmo_pulse_v22_5000.csv'),
                      usecols=['patient_id', 'trial_120min_pao2']).set_index('patient_id').loc[v3.index]
    dlt = v3.off_125min_pao2 - v22.trial_120min_pao2
    sev = pd.cut(v3.entry_severity, BINS + [1.0], right=False)
    out = {'n': int(len(dlt)), 'median_all': float(dlt.median()), 'q25_all': float(dlt.quantile(.25)),
           'q75_all': float(dlt.quantile(.75)), 'share_higher_in_v3': float((dlt > 0).mean()),
           'by_entry_severity': {str(k): dict(n=int(g.size), median=float(g.median()), q25=float(g.quantile(.25)),
                                              q75=float(g.quantile(.75))) for k, g in dlt.groupby(sev, observed=True)}}
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, 'pao2_shift_by_severity.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
