#!/usr/bin/env python3
"""
Reading of run C, the per-patient-pressure arm with the metabolic rate from predicted body weight at full size
(PHASE0_REPORT.md, "Reviewer round (2026-11-04)", C; rules written before the run).
Data: data/v3/vv_ecmo_v3_ventpctbmr_5000.csv; comparator data/v3/vv_ecmo_v3_ventpct_5000.csv (metabolic rate from actual
weight, otherwise identical). Population: patients initialised in this run and in all three earlier v3 arms (count and
the patients that differ reported). Label: label_elso_sustained. AUCs are oriented univariate AUCs.
  Fewer than 30 failures: not read.
  Q-A (mechanism): BMI AUC here, and (comparator BMI AUC minus this one) on the same patients with a patient bootstrap
      95% CI (2,000 resamples, seed 20261104; orientation of each arm fixed from its full sample).
      M1  BMI AUC <= 0.65 and the CI excludes 0 -> the weight-for-height effect comes from the metabolic rate computed
          from actual weight
      M2  BMI AUC >= 0.80, or the CI includes 0 -> the metabolic explanation is not supported
      M3  otherwise -> partial; both AUCs, no causal statement
  Q-B (what the label tracks): entry-severity AUC against BMI AUC here, paired DeLong (Paper 1's).
      S1  severity higher, p < 0.05;  S2  BMI higher, p < 0.05;  S3  otherwise
Descriptive: success overall and by entry severity, first criteria, PBW and weight / PBW AUCs, metabolic and tidal-volume
read-backs, labels against the comparator, COPD coefficient (logistic fit of v3_first_analysis.py, as for the other arms).
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/bmr_full_reading.py
Output: experiments/v3/eval/bmr_full_reading.json (+ .stdout via tee)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
sys.path[:0] = [os.path.join(ROOT, 'experiments'), os.path.join(ROOT, 'experiments', 'v3', 'analysis'), HERE]
import v2_experiments as ve  # noqa: E402  Paper 1's DeLong
import v3_first_analysis as fa  # noqa: E402  the logistic fit used for the COPD coefficients
from ventpct_reading import oriented, pbw, sha, SEV_BINS, CRIT  # noqa: E402

RUN = 'data/v3/vv_ecmo_v3_ventpctbmr_5000'
COMP = 'data/v3/vv_ecmo_v3_ventpct_5000'
OTHERS = ('data/v3/vv_ecmo_v3_spont_5000.csv', 'data/v3/vv_ecmo_v3_vent_5000.csv', COMP + '.csv')


def P(rel):
    return os.path.join(ROOT, rel)


def first_criteria(d):
    out = {}
    for _, r in d[d.label_elso_sustained == 0].iterrows():
        t = {k: r[f'ffs_{k}_min'] for k in CRIT if pd.notna(r[f'ffs_{k}_min'])}
        m = min(t.values())
        key = ' + '.join(CRIT[k] for k in CRIT if k in t and t[k] == m)
        out[key] = out.get(key, 0) + 1
    return out


def main():
    man = json.load(open(P(RUN + '.manifest.json')))
    assert sha(P(RUN + '.csv')) == man['output_sha256'], 'CSV does not match its manifest'
    d_all = pd.read_csv(P(RUN + '.csv'), low_memory=False)
    others = [set(pd.read_csv(P(f), usecols=['patient_id']).patient_id) for f in OTHERS]
    earlier = set.intersection(*others)
    ids = sorted(set(d_all.patient_id) & earlier)
    out = dict(population=dict(rows_this_run=int(len(d_all)), initialised_in_all_earlier_arms=len(earlier),
                               analysed=len(ids), only_this_run=sorted(set(d_all.patient_id) - earlier),
                               only_earlier_arms=sorted(earlier - set(d_all.patient_id))))
    d = d_all.set_index('patient_id').loc[ids].reset_index()
    c = pd.read_csv(P(COMP + '.csv'), low_memory=False).set_index('patient_id').loc[ids].reset_index()
    y, yc = d.label_elso_sustained.astype(int).values, c.label_elso_sustained.astype(int).values
    bmi = (d.weight / (d.height / 100) ** 2).values.astype(float)
    sev = d.entry_severity.values.astype(float)
    size = pbw(d.sex.values, d.height.values)
    n_fail = int((y == 0).sum())

    a_bmi, s_bmi = oriented(y, bmi)
    a_bmi_c, s_bmi_c = oriented(yc, bmi)
    a_sev, s_sev = oriented(y, sev)
    rng = np.random.default_rng(20261104)
    diffs = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max() or yc[i].min() == yc[i].max():
            continue
        diffs.append(roc_auc_score(yc[i], s_bmi_c * bmi[i]) - roc_auc_score(y[i], s_bmi * bmi[i]))
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    _, _, p_sev_bmi = ve.delong_p(s_sev * sev, s_bmi * bmi, y)
    out['q_a'] = dict(auc_bmi=a_bmi, direction_bmi='higher weans' if s_bmi > 0 else 'higher fails',
                      auc_bmi_comparator=a_bmi_c, diff_comparator_minus_this=a_bmi_c - a_bmi,
                      bootstrap_ci95=[float(lo), float(hi)], bootstrap_resamples=len(diffs))
    out['q_b'] = dict(auc_entry_severity=a_sev, auc_bmi=a_bmi, delong_p=p_sev_bmi)
    if n_fail < 30:
        out['reading'] = f'not read: {n_fail} failures (< 30)'
    else:
        ci_excl = lo > 0 or hi < 0
        if a_bmi <= 0.65 and ci_excl:
            ra = f'M1: BMI AUC {a_bmi:.3f} <= 0.65 and the drop from {a_bmi_c:.3f} is significant: the weight-for-height effect comes from the metabolic rate computed from actual weight'
        elif a_bmi >= 0.80 or not ci_excl:
            ra = f'M2: BMI AUC {a_bmi:.3f}, CI of the drop [{lo:.3f}, {hi:.3f}]: the metabolic explanation is not supported'
        else:
            ra = f'M3: BMI AUC {a_bmi:.3f} between 0.65 and 0.80 with a significant drop: partial; no causal statement'
        if a_sev > a_bmi and p_sev_bmi < 0.05:
            rb = f'S1: entry severity {a_sev:.3f} > BMI {a_bmi:.3f} (p {p_sev_bmi:.2g}): the label tracks lung injury more than weight for height'
        elif a_bmi > a_sev and p_sev_bmi < 0.05:
            rb = f'S2: BMI {a_bmi:.3f} > entry severity {a_sev:.3f} (p {p_sev_bmi:.2g}): body composition still dominates'
        else:
            rb = f'S3: entry severity {a_sev:.3f} vs BMI {a_bmi:.3f} (p {p_sev_bmi:.2g}): neither dominates'
        out['reading'] = dict(q_a=ra, q_b=rb)

    b, se = fa.logit(np.column_stack([d.entry_severity, d.has_copd, d.has_pulmonary_fibrosis]).astype(float), y.astype(float))
    bins = pd.cut(d.entry_severity, SEV_BINS + [1.0], right=False).astype(str)
    out['descriptive'] = dict(
        n=int(len(y)), success=float(y.mean()), failures=n_fail, first_criteria=first_criteria(d),
        success_by_entry_severity={k: float(v) for k, v in pd.Series(y).groupby(bins.values).mean().items()},
        auc_pbw=oriented(y, size)[0], auc_weight_over_pbw=oriented(y, d.weight.values / size)[0],
        comparator=dict(success=float(yc.mean()), failures=int((yc == 0).sum()), auc_entry_severity=oriented(yc, sev)[0]),
        labels_vs_comparator=dict(changed=int((y != yc).sum()), fail_to_wean=int(((yc == 0) & (y == 1)).sum()),
                                  wean_to_fail=int(((yc == 1) & (y == 0)).sum())),
        bmr_readback_ratio=dict(min=float(d.bmr_readback_ratio.min()), max=float(d.bmr_readback_ratio.max())),
        vt_ratio=dict(min=float(d.vent_vt_baseline_ratio.min()), median=float(d.vent_vt_baseline_ratio.median()),
                      max=float(d.vent_vt_baseline_ratio.max()),
                      share_within_10pct=float(((d.vent_vt_baseline_ratio - 1).abs() <= 0.10).mean())),
        readbacks_ok=int(((d.readback_sweep_ok == 1) & (d.readback_flow_ok == 1) & (d.readback_fio2_ok == 1) &
                          (d.readback_circuit_ok == 1)).sum()),
        copd_coef=dict(coef=float(b[2]), ci95=[float(b[2] - 1.96 * se[2]), float(b[2] + 1.96 * se[2])]))
    print(json.dumps(out, indent=1, default=float))
    json.dump(out, open(os.path.join(HERE, 'bmr_full_reading.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
