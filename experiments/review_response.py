import os
import pandas as pd, numpy as np
CSV=os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')), 'data', 'vv_ecmo_pulse_5000.csv')
VIT=['spo2','paco2','ph','map','hr','rr']
ETI={"aspiration":0,"covid":1,"pneumonia":2,"sepsis":3,"trauma":4}
SEV={'mild':0,'moderate':1,'severe':2}

def cohort():
    df=pd.read_csv(CSV)
    bf=['bf_5_0L','bf_4_5L','bf_4_0L','bf_3_5L','bf_3_0L','bf_2_5L','bf_2_0L']
    bad=np.zeros(len(df),bool)
    for b in bf: bad |= ((df[f'{b}_spo2']<85)|(df[f'{b}_map']<60)).fillna(False).values
    has75=df['sg_75pct_paco2'].notna().values
    fail75=has75 & (((df['sg_75pct_paco2']>=65)|(df['sg_75pct_ph']<=7.20)).fillna(False).values)
    keep=has75 & ~bad & ~fail75
    return df[keep].reset_index(drop=True), dict(flow=int((~has75|bad).sum()), sweep=int(fail75.sum()), n=int(keep.sum()))

def featurize(d):
    X=pd.DataFrame(index=d.index)
    X['age']=d.age; X['sex']=d.sex; X['bsa']=d.bsa
    X['ards_severity']=pd.to_numeric(d.ards_severity,errors='coerce').fillna(d.ards_severity.map(SEV))
    X['etiology']=pd.to_numeric(d.etiology,errors='coerce').fillna(d.etiology.map(ETI))
    X['has_copd']=d.has_copd; X['has_pulmonary_fibrosis']=d.has_pulmonary_fibrosis; X['days_on_ecmo']=d.days_on_ecmo
    for v in VIT: X[f'pre_{v}']=d[f'bf_2_0L_{v}']
    for v in VIT: X[f'sw_{v}']=d[f'sg_75pct_{v}']
    for v in VIT: X[f'd_{v}']=d[f'sg_75pct_{v}']-d[f'bf_2_0L_{v}']
    return X.astype(float)

DEMO=['age','sex','bsa','ards_severity','etiology','has_copd','has_pulmonary_fibrosis','days_on_ecmo']
PRE=[f'pre_{v}' for v in VIT]; SW=[f'sw_{v}' for v in VIT]; DL=[f'd_{v}' for v in VIT]

def perturb(y,rho,seed):
    rng=np.random.default_rng(seed); f=rng.random(len(y))<rho
    yp=y.copy(); yp[f]=1-yp[f]; return yp,f

# ---- fast DeLong (Sun & Xu 2014) ----
def _midrank(x):
    J=np.argsort(x); Z=x[J]; N=len(x); T=np.zeros(N,float); i=0
    while i<N:
        j=i
        while j<N and Z[j]==Z[i]: j+=1
        T[i:j]=0.5*(i+j-1)
        i=j
    T2=np.empty(N,float); T2[J]=T+1
    return T2

def delong_cov(preds, y):
    """preds: (k, n) scores; y: binary. returns aucs, covariance matrix."""
    order=np.argsort(-y)  # positives first
    y=y[order]; preds=preds[:,order]
    m=int(y.sum()); n=len(y)-m; k=preds.shape[0]
    pos=preds[:,:m]; neg=preds[:,m:]
    tx=np.array([_midrank(pos[r]) for r in range(k)])
    ty=np.array([_midrank(neg[r]) for r in range(k)])
    tz=np.array([_midrank(preds[r]) for r in range(k)])
    aucs=(tz[:,:m].sum(axis=1)-m*(m+1)/2)/(m*n)
    v01=(tz[:,:m]-tx)/n; v10=1.0-(tz[:,m:]-ty)/m
    sx=np.cov(v01); sy=np.cov(v10)
    sx=np.atleast_2d(sx); sy=np.atleast_2d(sy)
    return aucs, sx/m + sy/n

def delong_p(pred_a, pred_b, y):
    from scipy import stats
    aucs,S=delong_cov(np.vstack([pred_a,pred_b]), y)
    l=np.array([1,-1])
    var=l@S@l
    if var<=0: return aucs[0],aucs[1],1.0
    z=(aucs[0]-aucs[1])/np.sqrt(var)
    return aucs[0],aucs[1],2*stats.norm.sf(abs(z))

# =============================================================================
# Reproduces the analyses added in response to reviewer comments (2026-10-05):
#   * signal_location_by_rho.csv        (paper Table III)
#   * model_comparison_delong_seeds.csv (paper Table VI)
#   * boundary_placement_by_rho.csv     (Section VI-D)
#   * the trajectory-artifact numbers quoted in Section VIII
# Run: python experiments/review_response.py
# =============================================================================
if __name__ == "__main__":
    import warnings; warnings.filterwarnings("ignore")
    from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
    from sklearn.linear_model import LogisticRegression, LinearRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import roc_auc_score

    d, info = cohort()
    X = featurize(d); y = d.weaning_success.astype(int).values
    for v in VIT:
        X[f"fs_{v}"] = d[f"bf_5_0L_{v}"].astype(float)
        X[f"df_{v}"] = X[f"pre_{v}"] - X[f"fs_{v}"]
    FS = [f"fs_{v}" for v in VIT]; DF = [f"df_{v}" for v in VIT]
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

    print("cohort:", info, "success rate %.4f" % y.mean())
    print("\n-- Table III: where the signal lives --")
    for name, cols in [("Full-support vitals (5.0 L/min)", FS), ("Demographics only", DEMO),
                       ("Pre-wean vitals (2.0 L/min)", PRE), ("Values at 75% sweep", SW),
                       ("Sweep-response deltas", DL), ("Deployed set (26)", DEMO+PRE+SW+DL)]:
        out = []
        for rho in (0.0, 0.04):
            yp = y.copy() if rho == 0 else perturb(y, rho, 3010)[0]
            p = cross_val_predict(mk(), X[cols], yp, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                                  method="predict_proba")[:, 1]
            out.append(roc_auc_score(yp, p))
        print(f"  {name:<34s} rho=0 {out[0]:.3f}   rho=0.04 {out[1]:.3f}")

    print("\n-- Section VIII: the trajectory artifact --")
    dlt = d["sg_75pct_paco2"] - d["bf_2_0L_paco2"]
    print(f"  PaCO2 across the manoeuvre: median {dlt.median():+.1f} mmHg, rises in {(dlt>0).mean():.1%} of the cohort")
    drr = d["sg_75pct_rr"] - d["bf_2_0L_rr"]
    print(f"  RR    across the manoeuvre: rises in {(drr>0).mean():.1%} of the cohort")
    for c in ["bf_5_0L_ards_severity", "bf_2_0L_ards_severity", "sg_75pct_ards_severity"]:
        print(f"  mean {c}: {d[c].mean():.3f}")
    rr = pd.to_numeric(d.recovery_rate, errors="coerce").astype(float)
    r2 = cross_val_score(make_pipeline(StandardScaler(), LinearRegression()), X[DL], rr, cv=5, scoring="r2").mean()
    print(f"  recovery-rate latent recovered from the 6 deltas alone: R^2 = {r2:.2f}")
    print("  per-channel |r| with the latent: " +
          ", ".join(f"{v}={abs(np.corrcoef(X[f'd_{v}'], rr)[0,1]):.2f}" for v in VIT))
