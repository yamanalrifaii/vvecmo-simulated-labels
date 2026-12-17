"""Scan: same OLS spec (severity 0.15-0.35, linear severity + sex, age, BMI, COPD, fibrosis) on other PaO2
columns of pilot_grid_v2.csv, to locate where the prompt's 'COPD ~ -3.4, fibrosis ~ -2.2' could come from.
Output: f3_ols_outcome_scan.csv"""
import os
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
pb = pd.read_csv(os.path.join(HERE, '..', '..', '..', 'data', 'pilot_grid_v2.csv'))
pb = pb[np.isclose(pb.entry_severity_override.values[:, None], [0.15, .2, .25, .3, .35]).any(1)].copy()
pb['bmi'] = pb.weight / (pb.height / 100) ** 2
reg = ['entry_severity_override', 'sex', 'age', 'bmi', 'pulse_copd_condition', 'pulse_fibrosis_condition']
rows = []
for y in [c for c in pb.columns if c.endswith('_pao2') and pb[c].notna().all()]:
    X = np.column_stack([np.ones(len(pb))] + [pb[c].astype(float) for c in reg]); yv = pb[y].values
    b, *_ = np.linalg.lstsq(X, yv, rcond=None); r = yv - X @ b
    rows.append(dict(outcome=y, n=len(yv), r2=round(1 - r @ r / ((yv - yv.mean()) @ (yv - yv.mean())), 4),
                     copd=round(b[5], 3), fibrosis=round(b[6], 3), age=round(b[3], 4), bmi=round(b[4], 3)))
t = pd.DataFrame(rows); t.to_csv(os.path.join(HERE, 'f3_ols_outcome_scan.csv'), index=False); print(t.to_string())
