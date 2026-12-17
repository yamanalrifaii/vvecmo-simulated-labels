"""v1 device-model symptoms restricted to the v1 modelling cohort (n = 3,957), so they match Fig. 1.
Cohort = cohort() in experiments/review_response.py. Output: f2_v1_cohort_numbers.json"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..'))
sys.path.insert(0, os.path.join(HERE, '..'))
import importlib.util
spec = importlib.util.spec_from_file_location('rr', os.path.join(HERE, '..', '..', 'review_response.py'))
rr = importlib.util.module_from_spec(spec); spec.loader.exec_module(rr)
rr.CSV = os.path.join(HERE, '..', '..', '..', 'data', 'vv_ecmo_pulse_5000.csv')
d, info = rr.cohort()
bf = ['bf_5_0L', 'bf_4_5L', 'bf_4_0L', 'bf_3_5L', 'bf_3_0L', 'bf_2_5L', 'bf_2_0L']
pooled = np.concatenate([d[f'{b}_pao2'].dropna().values for b in bf])
out = {
    'cohort_n': int(len(d)), 'cohort_info': info,
    'sg75_pao2_frac_gt700': float((d.sg_75pct_pao2 > 700).mean()),
    'sg75_pao2_median': float(d.sg_75pct_pao2.median()), 'sg75_pao2_max': float(d.sg_75pct_pao2.max()),
    'first_sweep_dpao2_median': float((d.sg_75pct_pao2 - d.bf_2_0L_pao2).median()),
    'flow_ramp_pao2_pooled_median': float(np.median(pooled)), 'flow_ramp_pao2_pooled_max': float(pooled.max()),
    'flow_ramp_dpao2_median': float((d.bf_2_0L_pao2 - d.bf_5_0L_pao2).median()),
    'fdo2_21_over_90_pao2_median_ratio': float((d.fdo2_21pct_pao2 / d.fdo2_90pct_pao2).median()),
    'fdo2_90_pao2_median': float(d.fdo2_90pct_pao2.median()), 'fdo2_21_pao2_median': float(d.fdo2_21pct_pao2.median()),
    'trial_last_pao2_median': float(d.trial_120min_pao2.median()), 'trial_last_pao2_n': int(d.trial_120min_pao2.notna().sum()),
    'bf5_paco2_median': float(d.bf_5_0L_paco2.median()), 'bf5_rr_median': float(d.bf_5_0L_rr.median()),
    'bf5_rr_max': float(d.bf_5_0L_rr.max()),
}
json.dump(out, open(os.path.join(HERE, 'f2_v1_cohort_numbers.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
