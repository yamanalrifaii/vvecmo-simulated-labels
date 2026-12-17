"""F1 evidence: shared latent recovery schedule in the v1 generator/dataset.
Outputs f1_shared_latent.json next to this script."""
import json, re, os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from sklearn.model_selection import StratifiedKFold, KFold, cross_val_score, cross_val_predict, train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score, confusion_matrix

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
GEN = f"{ROOT}/simulations/generate_labeled_dataset.py.bak-v1"
CSV = f"{ROOT}/data/vv_ecmo_pulse_5000.csv"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "f1_shared_latent.json")
VIT = ['spo2', 'paco2', 'ph', 'map', 'hr', 'rr']
ETI = {"aspiration": 0, "covid": 1, "pneumonia": 2, "sepsis": 3, "trauma": 4}
SEV = {'mild': 0, 'moderate': 1, 'severe': 2}
BF = ['bf_5_0L', 'bf_4_5L', 'bf_4_0L', 'bf_3_5L', 'bf_3_0L', 'bf_2_5L', 'bf_2_0L']
R = {}

# ---------------- 1. code evidence ----------------
lines = open(GEN).read().split("\n")
def find(pat, lo=1, hi=None):
    hi = hi or len(lines)
    return [i + 1 for i in range(lo - 1, hi) if re.search(pat, lines[i])]
def func_range(name):
    s = find(rf"^def {name}\(")[0]
    e = next((i + 1 for i in range(s, len(lines)) if re.match(r"^(def |class )", lines[i])), len(lines))
    return s, e - 1
gp = func_range("generate_patient_profile"); crs = func_range("calculate_recovery_per_step")
gse = func_range("generate_single_example")
code = {
    "generate_patient_profile_range": gp,
    "recovery_score_lines": find(r"recovery_score\s*(\+?=)", *gp),
    "recovery_rate_assign_lines": find(r"recovery_rate\s*=\s*'", *gp),
    "calculate_recovery_per_step_range": crs,
    "base_rates_lines": find(r"'(fast|medium|slow)':\s*0\.", *crs),
    "rate_noise_line": find(r"rate = base_rate \+ random.gauss", *crs),
    "recovery_per_step_call": find(r"recovery_per_step = calculate_recovery_per_step", *gse),
    "step_count_increment_lines": find(r"step_count \+=", *gse),
    "severity_update_lines": find(r"initial_ards_severity_(left|right) - recovery_per_step \* step_count", *gse),
    "phase_markers": {k: find(p, *gse) for k, p in [
        ("flow_loop", r"for i, flow in enumerate\(flow_levels\)"), ("sweep_loop", r"for sweep_level in sweep_levels"),
        ("fdo2_loop", r"for fdo2_val in fdo2_levels"), ("trial_loop", r"for checkpoint in trial_checkpoints"),
        ("final", r"final_ards_left = max")]},
    "flatten_recovery_rate_line": find(r"row\['recovery_rate'\]"),
}
# assign each severity update to a phase
pm = code["phase_markers"]; bounds = sorted([(v[0], k) for k, v in pm.items() if v])
code["severity_update_by_phase"] = {}
for ln in code["severity_update_lines"]:
    ph = [k for s, k in bounds if s <= ln][-1]
    code["severity_update_by_phase"].setdefault(ph, []).append(ln)
code["snippets"] = {str(l): lines[l - 1].strip() for l in sorted(set(
    code["recovery_score_lines"] + code["recovery_rate_assign_lines"] + code["severity_update_lines"]
    + code["base_rates_lines"] + code["rate_noise_line"] + code["recovery_per_step_call"] + code["step_count_increment_lines"]))}
R["code"] = code

# ---------------- 2. cohort ----------------
df = pd.read_csv(CSV)
bad = np.zeros(len(df), bool)
for b in BF: bad |= ((df[f'{b}_spo2'] < 85) | (df[f'{b}_map'] < 60)).fillna(False).values
has75 = df['sg_75pct_paco2'].notna().values
fail75 = has75 & (((df['sg_75pct_paco2'] >= 65) | (df['sg_75pct_ph'] <= 7.20)).fillna(False).values)
keep = has75 & ~bad & ~fail75
d = df[keep].reset_index(drop=True)
y = d.weaning_success.astype(int).values
R["cohort"] = dict(n_total=len(df), n=int(keep.sum()), success_rate=float(y.mean()),
                   excluded_flow_stage=int((~has75 | bad).sum()), excluded_sweep_stage=int(fail75.sum()),
                   n_not_reaching_sg75=int((~has75).sum()), n_bad_flow=int(bad.sum()),
                   n_reach_sg75=int(has75.sum()), all_success_rate=float(df.weaning_success.mean()))

# ---------------- 3. direction tests ----------------
def direction(D, a, b):
    out = {}
    for v in VIT:
        dl = (D[f'{b}_{v}'] - D[f'{a}_{v}']).dropna()
        out[v] = dict(n=int(len(dl)), frac_rise=float((dl > 0).mean()), frac_fall=float((dl < 0).mean()),
                      frac_zero=float((dl == 0).mean()), median=float(dl.median()), mean=float(dl.mean()))
    return out
reach = df[has75].reset_index(drop=True)
R["direction_sweep_bf2_to_sg75"] = {"cohort": direction(d, 'bf_2_0L', 'sg_75pct'),
                                     "all_reaching_sg75": direction(reach, 'bf_2_0L', 'sg_75pct')}
R["direction_flow_bf5_to_bf2"] = {"cohort": direction(d, 'bf_5_0L', 'bf_2_0L'),
                                   "all_with_bf2": direction(df[df.bf_2_0L_paco2.notna()], 'bf_5_0L', 'bf_2_0L')}

# ---------------- 4. ARDS severity per step ----------------
steps = BF + ['sg_75pct']
R["ards_mean_by_step_cohort"] = {s: float(d[f'{s}_ards_severity'].mean()) for s in steps}
drop = d['bf_5_0L_ards_severity'] - d['sg_75pct_ards_severity']
R["ards_drop_bf5_to_sg75_by_recovery_rate"] = {
    str(k): dict(n=int((d.recovery_rate == k).sum()), mean=float(drop[d.recovery_rate == k].mean()),
                 median=float(drop[d.recovery_rate == k].median()),
                 success_rate=float(d.weaning_success[d.recovery_rate == k].mean()))
    for k in (0, 1, 2)}
R["ards_drop_bf5_to_sg75_corr_recovery_rate"] = float(np.corrcoef(drop, d.recovery_rate)[0, 1])

# ---------------- 5. latent from deltas ----------------
Dl = pd.DataFrame({f'd_{v}': d[f'sg_75pct_{v}'] - d[f'bf_2_0L_{v}'] for v in VIT}).astype(float)
rr = d.recovery_rate.astype(float).values
r2_shuf = cross_val_score(LinearRegression(), Dl, rr, cv=KFold(5, shuffle=True, random_state=42), scoring='r2')
r2_noshuf = cross_val_score(LinearRegression(), Dl, rr, cv=KFold(5), scoring='r2')
pear = {c: float(np.corrcoef(Dl[c], rr)[0, 1]) for c in Dl}
R["latent_from_deltas"] = dict(cv5_r2_shuffled_mean=float(r2_shuf.mean()), cv5_r2_shuffled_sd=float(r2_shuf.std()),
                               cv5_r2_unshuffled_mean=float(r2_noshuf.mean()), pearson_r=pear,
                               max_abs_r=float(max(abs(x) for x in pear.values())),
                               max_abs_r_channel=max(pear, key=lambda c: abs(pear[c])),
                               corr_label_recovery_rate=float(np.corrcoef(y, rr)[0, 1]))

# ---------------- 6. baseline snapshot screen ----------------
PROF = ['age', 'weight', 'height', 'sex', 'bsa', 'ards_severity', 'etiology', 'days_on_ecmo', 'lung_compliance',
        'pf_ratio_baseline', 'has_copd', 'has_pulmonary_fibrosis']
P = pd.DataFrame(index=df.index)
for c in PROF:
    if c == 'etiology': P[c] = pd.to_numeric(df[c], errors='coerce').fillna(df[c].map(ETI))
    elif c == 'ards_severity': P[c] = pd.to_numeric(df[c], errors='coerce').fillna(df[c].map(SEV))
    else: P[c] = pd.to_numeric(df[c], errors='coerce')
BASE = [c for c in df.columns if c.startswith('baseline_')]
S = pd.concat([df[BASE].apply(pd.to_numeric, errors='coerce'), P], axis=1).astype(float)
Y = df.weaning_success.astype(int).values
screen = []
for c in S.columns:
    m = S[c].notna().values
    x = S[c].values[m]
    if len(np.unique(x)) < 2 or len(np.unique(Y[m])) < 2:
        screen.append(dict(feature=c, auc=None, n=int(m.sum()), note="constant"))
        continue
    a = roc_auc_score(Y[m], x)
    screen.append(dict(feature=c, auc=float(max(a, 1 - a)), raw_auc=float(a), n=int(m.sum()),
                       n_unique=int(len(np.unique(x)))))
screen.sort(key=lambda r: -(r['auc'] or 0))
named = {k: next(r for r in screen if r['feature'] == k)['auc'] for k in
         ['baseline_shunt_fraction', 'baseline_rr', 'baseline_map', 'baseline_hr']}
nan_counts = {c: int(S[c].isna().sum()) for c in S.columns if S[c].isna().any()}
snap = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(max_iter=5000))
fa = cross_val_score(snap, S, Y, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring='roc_auc')
R["baseline_screen"] = dict(n=len(df), success_rate=float(Y.mean()), ranked=screen,
                            n_ge_090=int(sum(1 for r in screen if r['auc'] is not None and r['auc'] >= 0.90)),
                            n_ge_090_baseline_only=int(sum(1 for r in screen if r['auc'] is not None and r['auc'] >= 0.90 and r['feature'].startswith('baseline_'))),
                            old_paper_named=named, nan_counts=nan_counts,
                            snapshot_model=dict(n_features=S.shape[1], n_baseline=len(BASE), n_profile=len(PROF),
                                                fold_aucs=[float(x) for x in fa], mean=float(fa.mean()),
                                                sd=float(fa.std()), sd_ddof1=float(fa.std(ddof=1)),
                                                imputation="median (only if NaN present)"))

# ---------------- 7/8. demographics and trial-response models on cohort ----------------
X = pd.DataFrame(index=d.index)
X['age'] = d.age; X['sex'] = d.sex; X['bsa'] = d.bsa
X['ards_severity'] = pd.to_numeric(d.ards_severity, errors='coerce').fillna(d.ards_severity.map(SEV))
X['etiology'] = pd.to_numeric(d.etiology, errors='coerce').fillna(d.etiology.map(ETI))
X['has_copd'] = d.has_copd; X['has_pulmonary_fibrosis'] = d.has_pulmonary_fibrosis; X['days_on_ecmo'] = d.days_on_ecmo
for v in VIT: X[f'pre_{v}'] = d[f'bf_2_0L_{v}']
for v in VIT: X[f'sw_{v}'] = d[f'sg_75pct_{v}']
for v in VIT: X[f'd_{v}'] = d[f'sg_75pct_{v}'] - d[f'bf_2_0L_{v}']
X = X.astype(float)
DEMO = ['age', 'sex', 'bsa', 'ards_severity', 'etiology', 'has_copd', 'has_pulmonary_fibrosis', 'days_on_ecmo']
FULL = list(X.columns)
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
cv = StratifiedKFold(5, shuffle=True, random_state=42)
def cvauc(cols, yy):
    fold = cross_val_score(mk(), X[cols], yy, cv=cv, scoring='roc_auc')
    p = cross_val_predict(mk(), X[cols], yy, cv=cv, method='predict_proba')[:, 1]
    return dict(n_features=len(cols), fold_mean=float(fold.mean()), fold_sd=float(fold.std()),
                pooled_oof_auc=float(roc_auc_score(yy, p)), fold_aucs=[float(a) for a in fold])
R["demographics_only_rho0"] = cvauc(DEMO, y)
R["trial_response_rho0"] = cvauc(FULL, y)
n = len(y)
f = np.random.default_rng(3010).random(n) < 0.04
yp = y.copy(); yp[f] = 1 - yp[f]
R["trial_response_rho004_cv"] = cvauc(FULL, yp)
R["demographics_only_rho004_cv"] = cvauc(DEMO, yp)
tr, te = train_test_split(np.arange(n), test_size=0.2, random_state=42, stratify=y)
m = mk().fit(X.iloc[tr][FULL], yp[tr])
pt = m.predict_proba(X.iloc[te][FULL])[:, 1]; pr = (pt >= 0.5).astype(int)
tn, fp, fn, tp = confusion_matrix(yp[te], pr).ravel()
R["headline_rho004"] = dict(n_features=len(FULL), n_flipped_total=int(f.sum()), n_test=int(len(te)),
                            n_flipped_test=int(f[te].sum()), auc=float(roc_auc_score(yp[te], pt)),
                            brier=float(brier_score_loss(yp[te], pt)), accuracy=float(accuracy_score(yp[te], pr)),
                            TN=int(tn), FP=int(fp), FN=int(fn), TP=int(tp),
                            accuracy_vs_clean=float(accuracy_score(y[te], pr)),
                            auc_vs_clean=float(roc_auc_score(y[te], pt)))
json.dump(R, open(OUT, "w"), indent=1)
print(json.dumps({k: v for k, v in R.items() if k not in ("code",)}, indent=1)[:20000])
print(json.dumps(R["code"], indent=1))
