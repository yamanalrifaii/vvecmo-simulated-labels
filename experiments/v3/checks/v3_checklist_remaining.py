#!/usr/bin/env python3
"""
POST HOC (2026-11-30): the generator checks that Table 1 of the merged paper listed as "Not reported" on Pulse 4.4.0,
run on the four full Pulse 4.4.0 datasets (v3 spontaneous, ventilated fixed pressure, pressure per patient, run C).

Distinctness per configuration: do different patients give different trajectories? Counted as distinct full-support
  vital-sign tuples (PaO2, PaCO2, HR, RR, MAP at 4 dp) and distinct final off-sweep PaO2 values (4 dp), as for v2.2.
Bookkeeping audit: was what is recorded delivered? At each of the 14 protocol readings, the engine read-backs of FiO2,
  sweep and blood flow must equal the protocol's settings (FiO2 of the arm; sweep 0 before attachment, 4 L/min through the
  FdO2 wean, 3/2/1 at the sweep steps, 0 off sweep; flow 0 before attachment, else 4.0 L/min); the generator's own
  read-back flags must all be set; and every stored label must equal the label re-derived from the recorded first-failure
  times (weaned = no sustained failure; first sustained failure = earliest of the PaO2, pH and RR criteria).
Latent recovery is a code audit, not computed here: generate_v3.py sets ARDS severity only as an engine condition before
  initialization (lines 361-362), so no hidden variable changes during the protocol.
Usage (repo root): backend/.venv/bin/python -I experiments/v3/checks/v3_checklist_remaining.py | tee .../v3_checklist_remaining.stdout
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
RUNS = {'v3 spontaneous': 'spont', 'v3 ventilated, fixed pressure': 'vent',
        'v3 ventilated, pressure per patient': 'ventpct', 'run C (metabolic rate from PBW)': 'ventpctbmr'}
STAGES = ['baseline', 'fs', 'fdo2_80', 'fdo2_60', 'fdo2_40', 'fdo2_21', 'sg_3', 'sg_2', 'sg_1',
          'off_5min', 'off_20min', 'off_35min', 'off_65min', 'off_125min']
SWEEP = {'baseline': 0, 'sg_3': 3, 'sg_2': 2, 'sg_1': 1}
out = {}
for name, tag in RUNS.items():
    d = pd.read_csv(os.path.join(ROOT, 'data', 'v3', f'vv_ecmo_v3_{tag}_5000.csv'), low_memory=False)
    fio2 = 0.30 if tag == 'spont' else 0.60
    fs = d[['fs_pao2', 'fs_paco2', 'fs_hr', 'fs_rr', 'fs_map']].round(4)
    ok = np.ones(len(d), bool)
    for s in STAGES:
        sw = SWEEP.get(s, 0 if s.startswith('off_') else 4)
        fl = 0.0 if s == 'baseline' else 4.0
        ok &= np.isclose(d[f'{s}_fio2_readback'], fio2, atol=1e-6)
        ok &= np.isclose(d[f'{s}_ecmo_sweep_lmin'], sw, atol=1e-6)
        ok &= np.isclose(d[f'{s}_ecmo_flow_lmin'], fl, atol=1e-6)
    flags = [c for c in ('readback_sweep_ok', 'readback_flow_ok', 'readback_fio2_ok', 'readback_circuit_ok')
             if c in d and d[c].notna().any()]
    ok &= (d[flags] == 1).all(axis=1).values
    first = d[['ffs_pao2_lt_70_min', 'ffs_ph_lt_7_25_min', 'ffs_rr_gt_28_min']].min(axis=1)
    same_first = np.isclose(first.fillna(-1), d['ff_elso_sustained_min'].fillna(-1))
    label_ok = (d['label_elso_sustained'].astype(bool) == first.isna()) & same_first
    out[name] = {'patients': len(d),
                 'distinct_full_support_tuples': int(len(fs.drop_duplicates())),
                 'distinct_final_offsweep_pao2_4dp': int(d['off_125min_pao2'].round(4).nunique()),
                 'patients_all_readbacks_as_recorded': int(ok.sum()), 'readings_per_patient': len(STAGES),
                 'readback_flags_checked': flags,
                 'labels_matching_recorded_failure_times': int(label_ok.sum())}
    print(name, out[name])
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'v3_checklist_remaining.json'), 'w'), indent=1)
