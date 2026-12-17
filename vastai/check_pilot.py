#!/usr/bin/env python3
"""
Read a pilot CSV from generate_parallel_v2.py and answer the questions the pilot
exists to answer. Runs locally (no Pulse needed).

    python3 vastai/check_pilot.py data/pilot_grid.csv
    python3 vastai/check_pilot.py data/pilot_o2_1.0.csv data/pilot_o2_0.3.csv data/pilot_o2_0.1.csv

Reports, per file:
  1. Failure budget at the observability boundary (flow ramp / 75% sweep / later)
     and the modelling cohort it leaves.
  2. Direction of every channel across the observed manoeuvre (bf_2_0L -> sg_75pct).
     PaCO2 must RISE when sweep gas is withdrawn. v1 fell in 99.4% of patients.
  3. PaO2 / P/F at 75% sweep (v1: 65% of PaO2 > 700 mmHg).
  4. If --severity-grid was used: per-severity tolerance and trial-off outcome, i.e.
     Pulse's response surface, which is what calibrates --entry-retire.
  5. If there are enough failures: 5-fold CV AUC for pre-wean-only vs +manoeuvre,
     so you can see whether the manoeuvre now carries signal beyond pre-wean.
"""
import sys
import numpy as np
import pandas as pd

VIT = ['spo2', 'paco2', 'ph', 'map', 'hr', 'rr']
BF = ['bf_5_0L', 'bf_4_5L', 'bf_4_0L', 'bf_3_5L', 'bf_3_0L', 'bf_2_5L', 'bf_2_0L']


def _is_elso(df):
    return 'protocol' in df and (df['protocol'] == 'elso').all()


def _stages(df):
    """(pre, manoeuvre) column prefixes for the observed manoeuvre.
    v1:   pre = bf_2_0L (maintenance flow, full sweep)  -> sg_75pct (first sweep step)
    elso: pre = fdo2_21pct (FdO2 weaned, sweep 4 L/min) -> sg_75pct (sweep 3 L/min)"""
    return ('fdo2_21pct', 'sg_75pct') if _is_elso(df) else ('bf_2_0L', 'sg_75pct')


def budget(df):
    if _is_elso(df):
        ph = df['protocol_phase_reached']
        fail_ready = int((ph == 'not_ready').sum())
        fail_fdo2 = int((ph == 'fdo2').sum())
        # first sweep step failed = reached sweep phase but has no 50pct row
        fail_75 = int(((ph == 'sweep_gas') & df['sg_50pct_paco2'].isna()).sum())
        keep = (df['sg_75pct_paco2'].notna() & ~((ph == 'sweep_gas') & df['sg_50pct_paco2'].isna())).values
        return dict(n=len(df), fail_flow=fail_ready + fail_fdo2, fail_75=fail_75,
                    cohort=int(keep.sum()), fail_ready=fail_ready, fail_fdo2=fail_fdo2,
                    cohort_success=float(df.loc[keep, 'weaning_success'].mean()) if keep.any() else float('nan')), keep
    bad = np.zeros(len(df), bool)
    for b in BF:
        bad |= ((df[f'{b}_spo2'] < 85) | (df[f'{b}_map'] < 60)).fillna(False).values
    has75 = df['sg_75pct_paco2'].notna().values
    fail75 = has75 & (((df['sg_75pct_paco2'] >= 65) | (df['sg_75pct_ph'] <= 7.20)).fillna(False).values)
    keep = has75 & ~bad & ~fail75
    return dict(n=len(df), fail_flow=int((~has75 | bad).sum()), fail_75=int(fail75.sum()),
                cohort=int(keep.sum()), cohort_success=float(df.loc[keep, 'weaning_success'].mean()) if keep.any() else float('nan')), keep


def report(path):
    df = pd.read_csv(path)
    print('=' * 72)
    print(f'{path}   n={len(df)}')
    if 'injury_mode' in df:
        print(f"  injury_mode={df.injury_mode.iloc[0]}  trial={df.trial_checkpoints_min.iloc[0]} min  "
              f"o2_scale={df.get('o2_conc_scale', pd.Series([1.0])).iloc[0]}  "
              f"mean wall {df.get('gen_wall_s', pd.Series([np.nan])).mean():.0f}s/patient")
    print(f"  overall success {df.weaning_success.mean():.3f}   phase reached: "
          f"{df.protocol_phase_reached.value_counts().to_dict()}")

    b, keep = budget(df)
    if _is_elso(df):
        print(f"\n  1. Failure budget (ELSO): not ready {b['fail_ready']}  FdO2 wean {b['fail_fdo2']}  "
              f"first sweep step {b['fail_75']}  -> modelling cohort {b['cohort']} "
              f"(success rate {b['cohort_success']:.3f})")
        if 'failure_reason' in df:
            print('     failure reasons: ' + str(df.loc[df.weaning_success == 0, 'failure_reason']
                                                 .str.replace(r'[-0-9.]+', '#', regex=True).value_counts().to_dict()))
    else:
        print(f"\n  1. Failure budget: flow-ramp {b['fail_flow']}  75%-sweep {b['fail_75']}  "
              f"-> modelling cohort {b['cohort']} (success rate {b['cohort_success']:.3f})")

    # 0. sanity of the FULL-SUPPORT state (sweep 100%, before the manoeuvre)
    FS = 'bf_4_0L' if _is_elso(df) else 'bf_2_0L'
    if _is_elso(df) and 'blood_flow_L_min' in df:
        FS = f"bf_{float(df['blood_flow_L_min'].iloc[0]):.1f}L".replace('.', '_')
    f = df[df[f'{FS}_paco2'].notna()]
    if len(f):
        apnoea = (f[f'{FS}_rr'] < 2).mean()
        print(f"\n  0. Full support ({FS}, sweep 100%, FdO2 1.0): PaCO2 median {f[f'{FS}_paco2'].median():.1f} "
              f"(want ~35-50)  pH median {f[f'{FS}_ph'].median():.2f}  PaO2 median {f[f'{FS}_pao2'].median():.0f} "
              f"(want ~80-300)  SpO2 median {f[f'{FS}_spo2'].median():.1f}  apnoeic (RR<2): {apnoea:.0%}"
              + ('   <-- OVER-PRESCRIBED' if apnoea > 0.1 or f[f'{FS}_paco2'].median() < 25 else '   OK'))
        if f'{FS}_ven_co2_conc' in f and f[f'{FS}_art_co2_conc'].abs().sum() > 0:
            print(f"     engine gas content at full support (mg/mL): venous O2 {f[f'{FS}_ven_o2_conc'].median():.4f} "
                  f"CO2 {f[f'{FS}_ven_co2_conc'].median():.4f} | arterial O2 {f[f'{FS}_art_o2_conc'].median():.4f} "
                  f"CO2 {f[f'{FS}_art_co2_conc'].median():.4f}")

    PRE, MAN = _stages(df)
    d = df[df[f'{MAN}_paco2'].notna() & df[f'{PRE}_paco2'].notna()]
    if len(d):
        print(f'\n  2. Direction across the manoeuvre ({PRE} -> {MAN}), n=%d' % len(d))
        for v in VIT:
            x = d[f'{MAN}_{v}'] - d[f'{PRE}_{v}']
            flag = ''
            if v == 'paco2':
                flag = '   <-- must be mostly RISING' + ('  OK' if (x > 0).mean() > 0.9 else '  STILL WRONG')
            print(f"     {v:>6s}: median {x.median():+8.2f}   rises in {(x > 0).mean():6.1%}{flag}")
        pao2 = d['sg_75pct_pao2']
        print(f"\n  3. PaO2 at 75% sweep: median {pao2.median():.0f}  max {pao2.max():.0f}  "
              f">700 mmHg in {(pao2 > 700).mean():.1%}   (v1: median 933, 65% > 700)")

    if 'entry_severity_override' in df and df['entry_severity_override'].astype(str).str.len().gt(0).any():
        g = df.copy()
        g['sev'] = pd.to_numeric(g['entry_severity_override'], errors='coerce')
        g['tol_flow'] = g['sg_75pct_paco2'].notna()
        if _is_elso(df) and 'trial_120min_pao2' in g:
            g['offsweep_pao2'] = g['trial_120min_pao2']
        g['tol_75'] = keep
        g['dpaco2'] = g[f'{MAN}_paco2'] - g[f'{PRE}_paco2']
        t = g.groupby('sev').agg(n=('patient_id', 'size'),
                                 tol_flow=('tol_flow', 'mean'), tol_75=('tol_75', 'mean'),
                                 success=('weaning_success', 'mean'),
                                 dPaCO2=('dpaco2', 'median'),
                                 paco2_75=('sg_75pct_paco2', 'median'),
                                 pao2_75=('sg_75pct_pao2', 'median'),
                                 **({'offsweep_pao2': ('offsweep_pao2', 'median')} if 'offsweep_pao2' in g else {}))
        print('\n  4. Pulse response surface by entry severity (this calibrates --entry-retire):')
        print(t.round(3).to_string())
        print('     want: a severity band where tol_75 is high AND success is mixed (0.3-0.9).')

    # 5. rough signal check on the cohort
    c = df[keep]
    nfail = int((c.weaning_success == 0).sum())
    if nfail >= 15 and len(c) >= 60:
        try:
            from sklearn.linear_model import LogisticRegression
            from sklearn.model_selection import StratifiedKFold, cross_val_predict
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.metrics import roc_auc_score
            X = pd.DataFrame({f'pre_{v}': c[f'{PRE}_{v}'] for v in VIT})
            for v in VIT:
                X[f'sw_{v}'] = c[f'{MAN}_{v}']
                X[f'd_{v}'] = c[f'{MAN}_{v}'] - c[f'{PRE}_{v}']
            y = c.weaning_success.astype(int).values
            mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            cv = StratifiedKFold(min(5, nfail), shuffle=True, random_state=42)
            pre = [f'pre_{v}' for v in VIT]
            a1 = roc_auc_score(y, cross_val_predict(mk(), X[pre], y, cv=cv, method='predict_proba')[:, 1])
            a2 = roc_auc_score(y, cross_val_predict(mk(), X, y, cv=cv, method='predict_proba')[:, 1])
            print(f'\n  5. Cohort n={len(c)} ({nfail} failures). CV AUC (oracle labels, rho=0): '
                  f'pre-wean only {a1:.3f}   + manoeuvre {a2:.3f}   delta {a2-a1:+.3f}')
            print('     (v1: 0.997 -> 0.999, i.e. nothing; pilot n is small, treat as directional)')
        except ImportError:
            print('\n  5. sklearn not installed; skip AUC check (pip install scikit-learn)')
    else:
        print(f'\n  5. Cohort n={len(c)} with {nfail} failures: too few for an AUC check.')


if __name__ == '__main__':
    for p in sys.argv[1:]:
        report(p)
