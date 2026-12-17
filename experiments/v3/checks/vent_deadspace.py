#!/usr/bin/env python3
"""
Ventilator circuit dead-space test (2026-10-25). Pulse 4.4.0's ventilator circuit adds a 50 mL Y-piece and a 50 mL
connection (SetupCircuitsAndCompartments.cpp, SetupMechanicalVentilator) and the ventilator attaches at the mouth, so
the upper airway stays in the dead space. At PIP 20 / PEEP 10 the pilot's ventilated patients already get near-protective
tidal volumes (median 6.0-6.7 mL/kg predicted body weight at severities 0.05-0.30) but are hypercapnic before ECMO
(median PaCO2 45-50 mmHg). Both circuit volumes are settings (YPieceVolume, ConnectionVolume; applied in
MechanicalVentilatorModel.cpp, serialised by the Python API), so this asks whether a smaller circuit volume gives normal
CO2 at the pilot's ventilator settings.
Patients: the four non-COPD patients that failed at 0.05 (VV_0041, 0065, 0073, 0145) and the first four non-COPD
ventilated failures at 0.30 in the pilot. Circuit volumes (Y-piece + connection, mL): 10 + 10 and 25 + 25, test values
bracketing the default 50 + 50 (not yet tied to a clinical source). Everything else as in the pilot; the volumes are set
by a ventilator configuration action (merge Append) one engine step after the PC-AC action, through an engine subclass
defined here (the generator file is unchanged). First attempt sent both in one call: the configuration replaced PC-AC and
the generator's FiO2 read-back rejected all 16 runs (vent_cfg_probe.py). Actuation check: the generator's FiO2
read-back must pass, and the time series must match the pilot before the ventilator is connected and differ after.
Usage (repo root):
  PYTHONPATH=~/pulse-install-4.4.0/bin:~/pulse-install-4.4.0/python ~/pulse440/venv/bin/python experiments/v3/checks/vent_deadspace.py
"""
import csv
import multiprocessing as mp
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'simulations'))
OUT = os.path.join(HERE, 'vent_deadspace')
PULSE_ROOT = os.path.expanduser('~/pulse-install-4.4.0')
SEED = 20261010
VOLUMES = ((10.0, 10.0), (25.0, 25.0))
KEEP = ('patient_id', 'entry_severity', 'has_copd', 'label_elso_end', 'label_elso_sustained', 'ff_elso_sustained_min',
        'flag_apnoea_any', 'flag_paco2_gt_100_any', 'fail_readiness', 'baseline_paco2', 'baseline_vt_ml', 'baseline_rr',
        'baseline_ve_lmin', 'baseline_vd_vt_clin', 'off_5min_paco2', 'off_125min_paco2', 'off_125min_rr',
        'off_125min_vt_ml', 'wall_s')


def pick_patients():
    p = pd.read_csv(os.path.join(ROOT, 'data/v3/pilot_grid_v3.csv'))
    v = p[(p.arm == 'ventilated') & (p.has_copd == 0) & (p.label_elso_end == 0)]
    at30 = v[(v.entry_severity - 0.30).abs() < 1e-9].sort_values('patient_index').patient_index.head(4).tolist()
    return [(40, 0.05), (64, 0.05), (72, 0.05), (144, 0.05)] + [(int(i), 0.30) for i in at30]


def task(job):
    idx, sev, (yp_ml, conn_ml) = job
    import generate_v3 as G3
    orig_init = G3.Pulse440.__init__

    def init(self, root):
        orig_init(self, root)
        from pulse.cdm.mechanical_ventilator_actions import SEMechanicalVentilatorConfiguration
        from pulse.cdm.enums import eMergeType
        base, PC, U = self.PulseEngine, self.PCV, self.U

        class Engine(base):
            def process_actions(self, actions):
                r = super().process_actions(actions)
                if any(isinstance(a, PC) for a in actions):
                    # vent_cfg_probe.py: the configuration must follow the PC-AC action after at least one engine step
                    # (0.02 s); sent in the same call, or in a second call without a step, it replaces PC-AC (FiO2 0.21,
                    # default volumes). The extra step shifts later sample times by 0.02 s.
                    cfg = SEMechanicalVentilatorConfiguration()
                    cfg.set_merge_type(eMergeType.Append)
                    st = cfg.get_settings()
                    st.get_y_piece_volume().set_value(yp_ml, U.VolumeUnit.mL)
                    st.get_connection_volume().set_value(conn_ml, U.VolumeUnit.mL)
                    self.advance_time_s(0.02)
                    super().process_actions([cfg])
                return r

        self.PulseEngine = Engine

    G3.Pulse440.__init__ = init
    tag = f'VV_{idx + 1:04d}_sev{sev:.2f}_yp{yp_ml:g}_conn{conn_ml:g}'
    try:
        row = G3.simulate_patient(idx, SEED, 'ventilated', PULSE_ROOT, severity_override=sev,
                                  log_path=os.path.join(OUT, tag + '.log'), ts_path=os.path.join(OUT, tag + '.csv.gz'))
        out = {k: row.get(k, '') for k in KEEP}
    except Exception as e:  # recorded, not raised
        out = {k: '' for k in KEEP}
        out.update(patient_id=f'VV_{idx + 1:04d}', entry_severity=sev, wall_s=f'ERROR {e!r}')
    out['ypiece_ml'], out['connection_ml'] = yp_ml, conn_ml
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(i, s, vol) for i, s in pick_patients() for vol in VOLUMES]
    ctx = mp.get_context('spawn')
    with ctx.Pool(int(os.environ.get('W', 8)), maxtasksperchild=1) as pool:
        rows = pool.map(task, jobs)
    path = os.path.join(OUT, 'vent_deadspace.csv')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=('ypiece_ml', 'connection_ml') + KEEP)
        w.writeheader()
        w.writerows(rows)
    print('wrote', path, len(rows), 'rows', flush=True)


if __name__ == '__main__':
    main()
