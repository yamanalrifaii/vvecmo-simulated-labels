"""F2 (silently wrong device model): code evidence with exact line numbers.

Reads (never modifies) the v1 generator backup and the v2 generator, locates every code site
named in the F2 evidence request, checks the claims programmatically, and writes
f2_code_evidence.json next to this script.
"""
import os
import ast
import json
import re
from pathlib import Path

ROOT = Path(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')))
V1 = ROOT / 'simulations/generate_labeled_dataset.py.bak-v1'
V2 = ROOT / 'simulations/generate_labeled_dataset.py'
OUT = Path(__file__).resolve().parent / 'f2_code_evidence.json'

v1_src = V1.read_text()
v1_lines = v1_src.splitlines()
v2_src = V2.read_text()
v2_lines = v2_src.splitlines()


def grep(lines, pattern, lo=1, hi=None):
    rx = re.compile(pattern)
    hi = hi or len(lines)
    return [(i, lines[i - 1].rstrip()) for i in range(lo, hi + 1) if rx.search(lines[i - 1])]


def func_span(src, name, cls=None):
    """(first_line, last_line) of a function / method, via the AST."""
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if cls is not None and isinstance(node, ast.ClassDef) and node.name == cls:
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == name:
                    return sub.lineno, sub.end_lineno
        if cls is None and isinstance(node, ast.FunctionDef) and node.name == name:
            return node.lineno, node.end_lineno
    raise KeyError(name)


def class_attr(src, cls, attr):
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for sub in node.body:
                if isinstance(sub, ast.Assign) and any(getattr(t, 'id', None) == attr for t in sub.targets):
                    return sub.lineno, sub.end_lineno, ast.literal_eval(sub.value)
    raise KeyError(attr)


ev = {'v1_file': str(V1), 'v2_file': str(V2)}

# (a) concentration maps
lo, hi, o2map = class_attr(v1_src, 'ECMOProtocolSettings', 'O2_CONCENTRATION_MAP')
lo2, hi2, co2map = class_attr(v1_src, 'ECMOProtocolSettings', 'CO2_CONCENTRATION_MAP')
ev['a_O2_CONCENTRATION_MAP'] = {'lines': f'{lo}-{hi}', 'values_mg_per_mL': {str(k): v for k, v in o2map.items()}}
ev['a_CO2_CONCENTRATION_MAP'] = {'lines': f'{lo2}-{hi2}', 'values_mg_per_mL': {str(k): v for k, v in co2map.items()}}
ev['a_map_comment_lines'] = [f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'Blood (O2|CO2) content', lo - 5, lo)]

# (b) attach_ecmo
a0, a1 = func_span(v1_src, 'attach_ecmo', 'PulseSimulator')
body = v1_lines[a0 - 1:a1]
ev['b_attach_ecmo'] = {
    'lines': f'{a0}-{a1}',
    'sets_cannulation': [f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'set_(inflow|outflow)_location', a0, a1)],
    'sets_flow': [f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'get_transfusion_flow', a0, a1)],
    'sets_compound': [f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'set_substance_compound', a0, a1)],
    'process_action': [f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'process_action', a0, a1)],
    'n_substance_concentration_calls': sum('get_substance_concentration' in t for t in body),
}

# (c) set_sweep_gas_level
s0, s1 = func_span(v1_src, 'set_sweep_gas_level', 'PulseSimulator')
ev['c_set_sweep_gas_level'] = {
    'lines': f'{s0}-{s1}',
    'concentration_sets': [f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'get_substance_concentration|get_(o2|co2)_concentration\(\)', s0, s1)],
}

# (d) configure_trial_off
t0, t1 = func_span(v1_src, 'configure_trial_off', 'PulseSimulator')
ev['d_configure_trial_off'] = {
    'lines': f'{t0}-{t1}',
    'fio2_bookkeeping': [f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'self\.fio2\s*=', t0, t1)],
    'prescribed': [f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'CONCENTRATION_MAP\[0\.0\]|2\.0 \* 1000', t0, t1)],
    'prescribed_O2_mg_per_mL': o2map[0.0],
    'prescribed_CO2_mg_per_mL': co2map[0.0],
}

# (e) set_fdo2 + BUGFIX comment
f0, f1 = func_span(v1_src, 'set_fdo2', 'PulseSimulator')
bug = grep(v1_lines, r'BUGFIX', f0, f1)
ev['e_set_fdo2'] = {
    'lines': f'{f0}-{f1}',
    'bugfix_comment_lines': f'{bug[0][0]}-{bug[0][0] + 5}' if bug else None,
    'bugfix_comment': [v1_lines[i - 1].strip() for i in range(bug[0][0], bug[0][0] + 6)] if bug else None,
    'current_scaling_lines': [f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'scaled_o2 = |base_o2 = |old_fdo2', f0, f1)],
}

# (f) trial checkpoints vs column keys
g0, g1 = func_span(v1_src, 'generate_single_example')
fl0, fl1 = func_span(v1_src, 'flatten_example_to_row')
tc = grep(v1_lines, r'^\s*trial_checkpoints\s*=', g0, g1)
atc = grep(v1_lines, r'^\s*all_trial_checkpoints\s*=', fl0, fl1)
ev['f_trial_checkpoints'] = {
    'simulated': f'{tc[0][0]}: {tc[0][1].strip()}',
    'column_keys': f'{atc[0][0]}: {atc[0][1].strip()}',
    'mapping_by_index': [f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'trial_key = f"trial_\{all_trial_checkpoints\[i\]\}min"', fl0, fl1)],
    'docstring_claim': [f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'Trial off \(2 hours', g0, g1)],
    'reduced_comment': [f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'reduced from 15, 30, 60, 120', g0, g1)],
}

# (g) fio2 assignments, P/F, and the ventilator never applied
ev['g_fio2_assignments_all'] = [f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'(simulator|self)\.fio2\s*=(?!=)')]
ev['g_fio2_assignments_in_generate_single_example'] = [
    f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'simulator\.fio2\s*=(?!=)', g0, g1)]
ev['g_pf_ratio_lines'] = [f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'pf_ratio = pao2 / self\.fio2|pf_ratio = vitals\[.pao2.\] / simulator\.fio2')]
vent_calls_all = grep(v1_lines, r'\.(set_ventilator|apply_emprove|titrate_ventilator_for_weaning)\(')
ev['g_ventilator_call_sites_anywhere'] = [f'{i}: {t.strip()}' for i, t in vent_calls_all]
ev['g_ventilator_calls_inside_generate_single_example'] = [
    f'{i}: {t.strip()}' for i, t in vent_calls_all if g0 <= i <= g1]
ev['g_generate_single_example_lines'] = f'{g0}-{g1}'
ev['g_mechanical_ventilator_action_built_only_in'] = [
    f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'SEMechanicalVentilatorPressureControl\(\)')]
ev['g_set_ventilator_lines'] = '%d-%d' % func_span(v1_src, 'set_ventilator', 'PulseSimulator')
# order of phases in v1 (sweep withdrawn BEFORE FdO2)
ev['v1_phase_order'] = [f'{i}: {t.strip()}' for i, t in grep(v1_lines, r'# === PHASE', g0, g1)]
ev['v1_step_lists'] = [f'{i}: {t.strip()}' for i, t in grep(
    v1_lines, r'^\s*(flow_levels|sweep_levels|fdo2_levels|trial_checkpoints)\s*=', g0, g1)]

# ---- v2 fixes ----
v2 = {}
v2['MEMBRANE_constants'] = [f'{i}: {t.strip()}' for i, t in grep(v2_lines, r'^\s*MEMBRANE_\w+\s*=')]
v2['dissolved_gas_comment'] = [f'{i}: {t.strip()}' for i, t in grep(v2_lines, r'DISSOLVED gas|~0\.004 mg/mL')]
v2['membrane_equations'] = [f'{i}: {t.strip()}' for i, t in grep(v2_lines, r'^\s*#\s+outlet P(CO2|O2)\s*=')]
p0, p1 = func_span(v2_src, '_prescribe_relative', 'PulseSimulator')
v2['_prescribe_relative'] = f'{p0}-{p1}'
v2['_prescribe_relative_key_lines'] = [f'{i}: {t.strip()}' for i, t in grep(
    v2_lines, r'_ref_k = \(|po2, pco2 = g\[|pco2 = g\[.pvco2.\] - sweep|po2 = max\(', p0, p1)]
va0, va1 = func_span(v2_src, 'attach_ecmo', 'PulseSimulator')
v2['attach_ecmo'] = f'{va0}-{va1}'
v2['attach_ecmo_v2_branch'] = [f'{i}: {t.strip()}' for i, t in grep(
    v2_lines, r"ecmo_actuation == 'v2'|_prescribe_relative\(1\.0, 1\.0", va0, va1)]
for fn in ('set_sweep_gas_level', 'set_fdo2', 'configure_trial_off'):
    a, b = func_span(v2_src, fn, 'PulseSimulator')
    v2[fn] = f'{a}-{b}'
    v2[fn + '_v2_branch'] = [f'{i}: {t.strip()}' for i, t in grep(v2_lines, r'_prescribe_relative\(', a, b)]
v2['actuation_comment'] = [f'{i}: {t.strip()}' for i, t in grep(v2_lines, r"^\s*# '(v1|v2)': attach")]
v2['gas_content_requests'] = [f'{i}: {t.strip()}' for i, t in grep(v2_lines, r'"(VenaCava|Aorta)", "(Oxygen|CarbonDioxide)", "Concentration"')]
ev['v2_fixes'] = v2

# ---- checks ----
checks = {
    'attach_ecmo_sets_no_gas_concentration': ev['b_attach_ecmo']['n_substance_concentration_calls'] == 0,
    'ventilator_never_called_in_generate_single_example': len(ev['g_ventilator_calls_inside_generate_single_example']) == 0,
    'trial_checkpoints_simulated': [3, 6, 10, 15],
    'trial_columns_written': [15, 30, 60, 120],
    'fdo2_bugfix_present_in_bak_v1': bool(bug),
}
ev['checks'] = checks
OUT.write_text(json.dumps(ev, indent=2))
print(json.dumps(checks, indent=2))
print('wrote', OUT)
