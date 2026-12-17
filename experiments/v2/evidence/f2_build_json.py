"""Merge the F2 evidence outputs into f2_device_model.json.

Run after f2_code_evidence.py, f2_datasets.py and f2_demo_summary.py.
"""
import json
from pathlib import Path


def _clean(o):
    """NaN -> None so the JSON is strict."""
    import math
    if isinstance(o, float) and math.isnan(o):
        return None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o

HERE = Path(__file__).resolve().parent
code = json.loads((HERE / 'f2_code_evidence.json').read_text())
data = json.loads((HERE / 'f2_datasets.json').read_text())
demo = json.loads((HERE / 'f2_demo.json').read_text())

by = {(c['actuation'], c['entry_severity']): c for c in demo['contrasts']}
sev = sorted({c['entry_severity'] for c in demo['contrasts']})


def col(key):
    return {m: {str(s): by[(m, s)].get(key) for s in sev} for m in ('v1', 'v2')}


summary = {
    'i_flow_ramp_bf5_to_bf2': {
        'dPaCO2': col('i_ramp_dpaco2'), 'dPaO2': col('i_ramp_dpao2'), 'dpH': col('i_ramp_dph'),
        'to_last_bf_step': col('i_ramp_last_bf_step'),
        'dPaCO2_to_last_bf_step': col('i_ramp_to_last_bf_dpaco2'),
    },
    'ii_first_sweep_step_bf2_to_sg75': {'dPaCO2': col('ii_sweep1_dpaco2'), 'dPaO2': col('ii_sweep1_dpao2')},
    'iii_trial_off_vs_pre_trial': {
        'PaO2_fdo2_21pct': col('iii_pre_trial_pao2_fdo2_21'),
        'PaO2_last_trial_checkpoint': col('iii_trial_last_pao2'),
        'trial_minus_fdo2_21': col('iii_trial_minus_pre_pao2'),
        'trial_minus_sg0': col('iii_trial_minus_sg0_pao2'),
    },
    'iv_full_support': {
        'PaCO2_bf_5_0L': col('iv_full_support_paco2_bf_5_0L'),
        'RR_bf_5_0L': col('iv_full_support_rr_bf_5_0L'),
        'n_on_circuit_steps_with_RR_lt2': col('iv_n_steps_apnoea_rr_lt2'),
        'max_PaCO2_on_circuit': col('iv_max_paco2_on_circuit'),
    },
    'outcome': col('outcome'), 'phase_reached': col('phase_reached'), 'failure_reason': col('failure_reason'),
}
out = {
    'failure_mode': 'F2 silently wrong device model (VV-ECMO oxygenator)',
    'code_evidence': code,
    'dataset_evidence': data,
    'pulse_demo': {
        'command_common': ('vastai/generate_parallel_v2.py --seed 20261010 --n-samples 4 --workers 4 '
                           '--protocol v1 --injury-mode frozen --trial-off 3,6,10,15 '
                           '--severity-grid 0.05,0.15,0.25,0.35'),
        'differs_only_in': '--ecmo-actuation v1 | v2',
        'run_errors': demo['run_errors'],
        'trial_column_note': demo['trial_column_note'],
        'summary': summary,
        'per_patient': demo['contrasts'],
        'manifests': demo['manifests'],
    },
}
(HERE / 'f2_device_model.json').write_text(json.dumps(_clean(out), indent=2, default=str))
print(json.dumps(summary, indent=1, default=str))
