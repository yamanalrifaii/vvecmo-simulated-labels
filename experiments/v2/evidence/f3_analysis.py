"""F3 evidence: patient inputs never reached the Pulse engine in v1 (and do in v2).

Run:  <scratchpad venv>/bin/python experiments/v2/evidence/f3_analysis.py
Outputs (this directory): f3_results.json, f3_pilot_distinct.csv, f3_pilot_v2_distinct.csv,
f3_pilot_v2_pao2_spread.csv, f3_v1_firststep.csv, f3_v2_fullsupport_contrast.csv
Sections:
  A  pilot_grid.csv     (v2 physics, patients from StandardMale/StandardFemale.json)
  B  pilot_grid_v2.csv  (v2 physics, patients built from their own profile)
  C  v1 dataset: first ECMO step bf_5_0L_* as a function of (sex, initial severity) only
     (+ contrast: same test on the v2 dataset's full-support step bf_4_0L_*)
  D  distinct off-sweep / final PaO2 values, v2 vs v1
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
DATA = os.path.join(ROOT, 'data')
OUT = {}

VIT = ['spo2', 'pao2', 'paco2', 'ph', 'map', 'hr', 'rr']
ETI = {"aspiration": 0, "covid": 1, "pneumonia": 2, "sepsis": 3, "trauma": 4}
SEV = {'mild': 0, 'moderate': 1, 'severe': 2}
DEMO = ['age', 'sex', 'bsa', 'ards_severity', 'etiology', 'has_copd', 'has_pulmonary_fibrosis', 'days_on_ecmo']
DISTINCT_COLS = ['bf_4_0L_hr', 'bf_4_0L_paco2', 'bf_4_0L_map', 'fdo2_21pct_pao2', 'fdo2_21pct_rr',
                 'sg_75pct_paco2', 'sg_75pct_rr', 'sg_0pct_pao2', 'trial_120min_pao2', 'trial_120min_hr',
                 'final_pao2']


def featurize_v2(d):
    """Deployed-style feature set of experiments/v2_experiments.py (DEMO + PRE + SW + deltas, 29)."""
    X = pd.DataFrame(index=d.index)
    X['age'] = d.age.astype(float)
    X['sex'] = d.sex.astype(float)
    X['bsa'] = d.bsa.astype(float)
    X['ards_severity'] = pd.to_numeric(d.ards_severity, errors='coerce').fillna(d.ards_severity.map(SEV)).astype(float)
    X['etiology'] = pd.to_numeric(d.etiology, errors='coerce').fillna(d.etiology.map(ETI)).astype(float)
    X['has_copd'] = d.has_copd.astype(float)
    X['has_pulmonary_fibrosis'] = d.has_pulmonary_fibrosis.astype(float)
    X['days_on_ecmo'] = d.days_on_ecmo.astype(float)
    for v in VIT:
        X[f'pre_{v}'] = d[f'fdo2_21pct_{v}'].astype(float)
        X[f'sw_{v}'] = d[f'sg_75pct_{v}'].astype(float)
        X[f'd_{v}'] = X[f'sw_{v}'] - X[f'pre_{v}']
    return X


def cv_auc_lr(X, y, seed=42):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    p = cross_val_predict(m, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method='predict_proba')[:, 1]
    return float(roc_auc_score(y, p))


def distinct_table(d, label):
    rows = []
    for s, g in d.groupby('entry_severity_override'):
        r = dict(dataset=label, entry_severity=round(float(s), 2), n=len(g), n_distinct_sex=int(g.sex.nunique()),
                 success_rate=round(float(g.weaning_success.mean()), 4))
        for c in DISTINCT_COLS:
            r[f'nd_{c}'] = int(g[c].round(4).nunique())
        # distinct full per-step vital vectors (all 98 per-step vital columns, 4 dp)
        vcols = [c for c in d.columns if any(c.startswith(p) for p in ('bf_4_0L_', 'fdo2_', 'sg_', 'trial_'))
                 and c.split('_')[-1] in VIT and d[c].notna().all()]
        r['n_vital_cols_used'] = len(vcols)
        r['nd_full_vital_vector'] = int(g[vcols].round(4).drop_duplicates().shape[0])
        rows.append(r)
    return pd.DataFrame(rows)


# ============================================================ A. pilot_grid.csv (file-based)
pa = pd.read_csv(os.path.join(DATA, 'pilot_grid.csv'))
ta = distinct_table(pa, 'pilot_grid (file-based)')
ta.to_csv(os.path.join(HERE, 'f3_pilot_distinct.csv'), index=False)
nd_cols = [c for c in ta.columns if c.startswith('nd_')]
A = dict(n=len(pa), n_per_severity=ta.n.tolist(),
         severities=ta.entry_severity.tolist(),
         n_distinct_sex_per_severity=ta.n_distinct_sex.tolist(),
         success_rate_per_severity=dict(zip(map(str, ta.entry_severity), ta.success_rate)),
         distinct_counts_per_severity={c: ta[c].tolist() for c in nd_cols},
         all_distinct_counts_equal_n_sex=bool(all((ta[c] == ta.n_distinct_sex).all() for c in nd_cols)),
         pulse_patient_model_column=('pulse_patient_model' in pa.columns))
# within (severity, sex) cell the vitals are identical: max within-cell SD of each column
cell_sd = pa.groupby(['entry_severity_override', 'sex'])[DISTINCT_COLS].std(ddof=0).max()
A['max_within_cell_sd'] = {k: float(v) for k, v in cell_sd.items()}
Xa = featurize_v2(pa)
ya = pa.weaning_success.astype(int).values
A['cv_auc_lr_deployed_rho0'] = round(cv_auc_lr(Xa, ya), 4)
A['n_features_deployed'] = Xa.shape[1]
A['cv_auc_lr_demographics_only'] = round(cv_auc_lr(Xa[DEMO], ya), 4)
A['cv_auc_lr_vitals_only'] = round(cv_auc_lr(Xa.drop(columns=DEMO), ya), 4)
A['n_success'] = int(ya.sum())
OUT['A_pilot_grid_file_based'] = A

# ============================================================ B. pilot_grid_v2.csv (profile-based)
pb = pd.read_csv(os.path.join(DATA, 'pilot_grid_v2.csv'))
tb = distinct_table(pb, 'pilot_grid_v2 (profile-based)')
tb.to_csv(os.path.join(HERE, 'f3_pilot_v2_distinct.csv'), index=False)
B = dict(n=len(pb), severities=tb.entry_severity.tolist(),
         pulse_patient_model_values=pb.pulse_patient_model.value_counts().to_dict(),
         n_copd_condition=int(pb.pulse_copd_condition.sum()), n_fibrosis_condition=int(pb.pulse_fibrosis_condition.sum()),
         success_rate_per_severity=dict(zip(map(str, tb.entry_severity), tb.success_rate)),
         distinct_counts_per_severity={c: tb[c].tolist() for c in nd_cols})
spread = []
for s, g in pb.groupby('entry_severity_override'):
    x = g.trial_120min_pao2
    spread.append(dict(entry_severity=round(float(s), 2), n=len(g), min=round(float(x.min()), 2),
                       median=round(float(x.median()), 2), max=round(float(x.max()), 2),
                       range=round(float(x.max() - x.min()), 2), success_rate=round(float(g.weaning_success.mean()), 4)))
spread = pd.DataFrame(spread)
spread.to_csv(os.path.join(HERE, 'f3_pilot_v2_pao2_spread.csv'), index=False)
B['trial_120min_pao2_spread'] = spread.to_dict(orient='records')
# file-based pilot spread for the same column, for contrast
B['file_based_trial_120min_pao2_range_per_severity'] = {
    str(round(float(s), 2)): round(float(g.trial_120min_pao2.max() - g.trial_120min_pao2.min()), 2)
    for s, g in pa.groupby('entry_severity_override')}

# OLS of trial_120min_pao2 on [severity, sex, age, BMI, copd, fibrosis], severities 0.15-0.35
sel = pb[np.isclose(pb.entry_severity_override.values[:, None], [0.15, 0.20, 0.25, 0.30, 0.35]).any(1)].copy()
sel['bmi'] = sel.weight / (sel.height / 100.0) ** 2
reg = ['entry_severity_override', 'sex', 'age', 'bmi', 'pulse_copd_condition', 'pulse_fibrosis_condition']
Xo = np.column_stack([np.ones(len(sel))] + [sel[c].astype(float).values for c in reg])
yo = sel.trial_120min_pao2.values
beta, *_ = np.linalg.lstsq(Xo, yo, rcond=None)
res = yo - Xo @ beta
n, k = Xo.shape
sigma2 = res @ res / (n - k)
se = np.sqrt(np.diag(sigma2 * np.linalg.inv(Xo.T @ Xo)))
r2 = 1 - (res @ res) / ((yo - yo.mean()) @ (yo - yo.mean()))
from scipy import stats
tvals = beta / se
pvals = 2 * stats.t.sf(np.abs(tvals), n - k)
B['ols_trial120_pao2'] = dict(
    n=int(n), severities=[0.15, 0.20, 0.25, 0.30, 0.35], r2=round(float(r2), 4),
    adj_r2=round(float(1 - (1 - r2) * (n - 1) / (n - k)), 4), resid_sd_mmHg=round(float(np.sqrt(sigma2)), 3),
    coef={nm: dict(beta=round(float(b), 4), se=round(float(s_), 4), p=float(p_))
          for nm, b, s_, p_ in zip(['intercept'] + reg, beta, se, pvals)},
    units='severity per 1.0 (multiply by 0.05 for one grid step); sex 1=male (pilot coding); age per yr; BMI per kg/m^2',
    sex_coding_check=pb.groupby('sex').weight.mean().round(2).to_dict())
# R^2 of severity alone, and of severity + sex, for the same subset
for nm, cols in [('severity_only', ['entry_severity_override']), ('severity_sex', ['entry_severity_override', 'sex'])]:
    lrm = LinearRegression().fit(sel[cols].astype(float), yo)
    B['ols_trial120_pao2'][f'r2_{nm}'] = round(float(lrm.score(sel[cols].astype(float), yo)), 4)
Xb = featurize_v2(pb)
yb = pb.weaning_success.astype(int).values
B['cv_auc_lr_deployed_rho0'] = round(cv_auc_lr(Xb, yb), 4)
B['n_success'] = int(yb.sum())
OUT['B_pilot_grid_v2_profile_based'] = B


# ============================================================ C. v1 first step
def first_step_test(d, cols, sev_col, demo_cols, label, seed=0):
    kf = KFold(5, shuffle=True, random_state=seed)
    base = d[['sex', sev_col]].astype(float).values
    rows = []
    for c in cols:
        y = d[c].astype(float).values
        gbr = GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.05, subsample=0.8,
                                        random_state=seed)
        p_g = cross_val_predict(gbr, base, y, cv=kf)
        # KNN within sex: scale severity so the sex indicator separates the groups exactly
        Xk = np.column_stack([base[:, 0] * 100.0, base[:, 1]])
        p_k = cross_val_predict(KNeighborsRegressor(n_neighbors=10, weights='distance'), Xk, y, cv=kf)
        r_g = y - p_g
        D = d[demo_cols].astype(float).values
        gbr2 = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                                         random_state=seed)
        p_r = cross_val_predict(gbr2, D, r_g, cv=kf)
        p_rl = cross_val_predict(LinearRegression(), D, r_g, cv=kf)
        # full model: sex + severity + demographics (gain over base)
        p_full = cross_val_predict(gbr, np.column_stack([base, D]), y, cv=kf)
        rows.append(dict(dataset=label, column=c, n=len(y), sd=round(float(y.std()), 4),
                         cv_r2_gbr_sex_sev=round(r2_score(y, p_g), 4),
                         cv_r2_knn_sex_sev=round(r2_score(y, p_k), 4),
                         cv_r2_gbr_sex_sev_demo=round(r2_score(y, p_full), 4),
                         resid_sd=round(float(r_g.std()), 4),
                         cv_r2_resid_on_demo_gbr=round(r2_score(r_g, p_r), 4),
                         cv_r2_resid_on_demo_linear=round(r2_score(r_g, p_rl), 4)))
    return pd.DataFrame(rows)


v1 = pd.read_csv(os.path.join(DATA, 'vv_ecmo_pulse_5000.csv'))
v1['bmi'] = v1.weight / (v1.height / 100.0) ** 2
DEMO_C = ['age', 'weight', 'height', 'bmi', 'has_copd', 'has_pulmonary_fibrosis', 'days_on_ecmo']
FIRST = ['bf_5_0L_paco2', 'bf_5_0L_pao2', 'bf_5_0L_hr', 'bf_5_0L_map']
t1 = first_step_test(v1, FIRST, 'initial_ards_severity', DEMO_C, 'v1 bf_5_0L (n=5000)')
C = dict(n=len(v1), first_step_ards_equals_initial=bool((v1.bf_5_0L_ards_severity - v1.initial_ards_severity).abs().max() == 0),
         initial_ards_severity_range=[float(v1.initial_ards_severity.min()), float(v1.initial_ards_severity.max())],
         n_distinct_initial_ards_severity=int(v1.initial_ards_severity.round(6).nunique()),
         stored_severity_note=('only the mean of left/right initial severity is stored (initial_ards_severity); '
                               'Pulse received left and right separately, so (sex, mean) does not fully '
                               'identify the engine input and caps the attainable R^2'),
         results=t1.to_dict(orient='records'))
# exact-duplicate (sex, mean severity) groups: within-group spread vs overall
grp = v1.groupby(['sex', v1.initial_ards_severity.round(6)])
sizes = grp.size()
dup_keys = sizes[sizes >= 2].index
dd = v1.set_index(['sex', v1.initial_ards_severity.round(6)]).loc[dup_keys]
C['dup_groups'] = dict(n_groups=int(len(dup_keys)), n_patients=int(sizes[sizes >= 2].sum()))
dg = {}
for c in FIRST:
    w = dd.groupby(level=[0, 1])[c].agg(lambda s: s.max() - s.min())
    other = dd.groupby(level=[0, 1])['age'].agg(lambda s: s.max() - s.min())
    dg[c] = dict(median_within_group_range=round(float(w.median()), 4), max_within_group_range=round(float(w.max()), 4),
                 frac_groups_identical_4dp=round(float((w.round(4) == 0).mean()), 4),
                 overall_sd=round(float(v1[c].std()), 4))
dg['age_median_within_group_range'] = round(float(other.median()), 1)
C['dup_groups']['within_group'] = dg
# Restrict to the v1 modelling cohort as a robustness check
import sys
sys.path.insert(0, os.path.join(ROOT, 'experiments'))
try:
    from review_response import cohort
    coh, info = cohort()
    coh['bmi'] = coh.weight / (coh.height / 100.0) ** 2
    t1c = first_step_test(coh, FIRST, 'initial_ards_severity', DEMO_C, f"v1 modelling cohort (n={info['n']})")
    C['modelling_cohort'] = dict(info=info, results=t1c.to_dict(orient='records'))
    t1 = pd.concat([t1, t1c])
except Exception as e:  # pragma: no cover
    C['modelling_cohort_error'] = repr(e)

# Contrast with v2 (profile-based): full-support step bf_4_0L from (sex, entry severity)
v2 = pd.read_csv(os.path.join(DATA, 'vv_ecmo_pulse_v2_5000.csv'))
v2['bmi'] = v2.weight / (v2.height / 100.0) ** 2
DEMO_C2 = DEMO_C
t2 = first_step_test(v2, ['bf_4_0L_paco2', 'bf_4_0L_pao2', 'bf_4_0L_hr', 'bf_4_0L_map', 'trial_120min_pao2'],
                     'entry_ards_severity', DEMO_C2, 'v2 (n=5000)')
t2.to_csv(os.path.join(HERE, 'f3_v2_fullsupport_contrast.csv'), index=False)
t1.to_csv(os.path.join(HERE, 'f3_v1_firststep.csv'), index=False)
C['v2_contrast'] = dict(
    entry_ards_severity_left_eq_right=bool((v2.entry_ards_severity_left == v2.entry_ards_severity_right).all()),
    results=t2.to_dict(orient='records'))
OUT['C_v1_first_step'] = C

# ============================================================ D. distinct values
D = dict(v2_n=len(v2), v2_trial_120min_pao2_distinct_4dp=int(v2.trial_120min_pao2.round(4).nunique()),
         v2_final_pao2_distinct_4dp=int(v2.final_pao2.round(4).nunique()),
         v1_n=len(v1), v1_final_pao2_distinct_4dp=int(v1.final_pao2.round(4).nunique()),
         v1_trial_120min_pao2_nonmissing=int(v1.trial_120min_pao2.notna().sum()),
         v1_trial_120min_pao2_distinct_4dp=int(v1.trial_120min_pao2.dropna().round(4).nunique()),
         v1_bf_5_0L_pao2_distinct_4dp=int(v1.bf_5_0L_pao2.round(4).nunique()),
         v1_initial_ards_severity_distinct=int(v1.initial_ards_severity.round(6).nunique()),
         v1_final_pao2_range=[round(float(v1.final_pao2.min()), 2), round(float(v1.final_pao2.max()), 2)],
         v2_trial_120min_pao2_range=[round(float(v2.trial_120min_pao2.min()), 2), round(float(v2.trial_120min_pao2.max()), 2)],
         note=('v1 values are continuous because entry severity is continuous and the injury is rescheduled per '
               'step from the latent recovery rate; distinctness alone does not show patient individuality in v1 '
               '- section C does.'))
OUT['D_distinct_values'] = D

with open(os.path.join(HERE, 'f3_results.json'), 'w') as f:
    json.dump(OUT, f, indent=2, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print(json.dumps(OUT, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))[:20000])
