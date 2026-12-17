#!/usr/bin/env python3
"""
Qualitative clinical anchor (reviewer point 6, 2026-11-04): during the FdO2 wean at full sweep, Collins et al. 2023
(Intensive Care Med Exp 11:7, Table 2) report that membrane O2 transfer decreases and membrane CO2 clearance is not
affected. This reads the same device quantities in the v3 full runs: membrane O2 and CO2 transfer (last sample of each
step) on full support (FdO2 1.0) and after the FdO2 wean (FdO2 0.21), sweep 4 L/min throughout. Descriptive only.
v2.2 has no membrane device (the outlet gas was prescribed), so it has no such quantity.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/checks/fdo2_device_transfer.py
Output: experiments/v3/checks/fdo2_device_transfer.json (+ .stdout via tee)
"""
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
DATA = {'spontaneous': 'data/v3/vv_ecmo_v3_spont_5000.csv', 'fixed pressure': 'data/v3/vv_ecmo_v3_vent_5000.csv',
        'per-patient pressure': 'data/v3/vv_ecmo_v3_ventpct_5000.csv'}


def q(x):
    return dict(median=float(np.median(x)), q25=float(np.quantile(x, 0.25)), q75=float(np.quantile(x, 0.75)))


def main():
    out = {}
    for name, path in DATA.items():
        d = pd.read_csv(os.path.join(ROOT, path), low_memory=False)
        o2_fs, o2_21 = d.fs_ecmo_o2_mlmin.astype(float), d.fdo2_21_ecmo_o2_mlmin.astype(float)
        co2_fs, co2_21 = d.fs_ecmo_co2_mlmin.astype(float), d.fdo2_21_ecmo_co2_mlmin.astype(float)
        out[name] = dict(n=int(len(d)),
                         o2_full_support=q(o2_fs), o2_after_fdo2_wean=q(o2_21),
                         o2_ratio_after_over_full=q(o2_21 / o2_fs),
                         co2_full_support=q(co2_fs), co2_after_fdo2_wean=q(co2_21),
                         co2_ratio_after_over_full=q(co2_21 / co2_fs),
                         paco2_change_mmHg=q(d.fdo2_21_paco2_med.astype(float) - d.fs_paco2_med.astype(float)),
                         sweep_readback=sorted(set(np.round(d.fs_ecmo_sweep_lmin.astype(float), 3)) |
                                               set(np.round(d.fdo2_21_ecmo_sweep_lmin.astype(float), 3))))
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, 'fdo2_device_transfer.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
