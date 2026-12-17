#!/usr/bin/env python3
"""Independent recomputation of every number in FACTS.md section 10 (v2.2 stored-data analyses).

Written without reading or running the section-10 scripts (v22_settling.py, v22_relabel_criteria.py,
v22_fdo2_paco2.py, v22_reserve_variants.py) or their outputs. Inputs:
  data/vv_ecmo_pulse_v22_5000.csv (sha256 checked against its manifest)
  simulations/generate_labeled_dataset.v22_cad1829b.py (checkpoint timing, read as text)
  experiments/v2_experiments.py (only the shared model definition is re-implemented here, not imported)
  experiments/v22/e3_reserve_band.csv (E3 reference values)

Each check: FACTS text, value as written, recomputed value, PASS / MISMATCH. PASS allows only rounding to the
precision written (|recomputed - written| <= half a unit in the last written digit).
Writes experiments/v2/evidence/v22_section10_independent_check.json.

Run: backend/.venv/bin/python experiments/v2/evidence/v22_section10_independent_check.py
"""
import ast
import hashlib
import json
import os
import re
import warnings
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
CSV = os.path.join(ROOT, 'data', 'vv_ecmo_pulse_v22_5000.csv')
MANIFEST = os.path.join(ROOT, 'data', 'vv_ecmo_pulse_v22_5000.manifest.json')
GEN = os.path.join(ROOT, 'simulations', 'generate_labeled_dataset.v22_cad1829b.py')
GEN_OLD = {'v2 d8492790': os.path.join(ROOT, 'simulations', 'generate_labeled_dataset.v2_d8492790.py'),
           'v2.1 af4d6edf': os.path.join(ROOT, 'simulations', 'generate_labeled_dataset.v21_af4d6edf.py')}
E3 = os.path.join(ROOT, 'experiments', 'v22', 'e3_reserve_band.csv')
OUT = os.path.join(HERE, 'v22_section10_independent_check.json')

CHECKS = []


def _f(x):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x)
    return x


def chk(section, text, written, computed, tol=None, note=None):
    """Numeric check. tol = half a unit of the last written digit (None -> exact equality)."""
    computed = _f(computed)
    if isinstance(written, bool) or tol is None:
        ok = bool(computed == written) if not isinstance(computed, float) else bool(abs(computed - written) < 1e-12)
    else:
        ok = bool(abs(computed - written) <= tol + 1e-12)
    rec = dict(section=section, facts_text=text, written=written,
               recomputed=(round(computed, 8) if isinstance(computed, float) else computed),
               result='PASS' if ok else 'MISMATCH')
    notes = [note] if note else []
    if not ok and tol is not None and not isinstance(written, bool):
        n = int(round(-np.log10(2 * tol)))             # decimals written
        if 0 <= n <= 6:
            q1 = Decimal(repr(computed)).quantize(Decimal(1).scaleb(-(n + 1)), ROUND_HALF_UP)
            q2 = float(q1.quantize(Decimal(1).scaleb(-n), ROUND_HALF_UP))
            if abs(q2 - written) < 1e-12:
                notes.append(f'rounding: correct rounding to {n} dp gives {round(computed, n)}; the written value is '
                             f'obtained only by rounding twice ({float(q1)} -> {q2})')
    if notes:
        rec['note'] = '; '.join(notes)
    CHECKS.append(rec)
    return ok


def dp(n):
    return 0.5 * 10 ** (-n)


def q(x, p):
    return float(np.percentile(np.asarray(x, float), p))


def med(x):
    return float(np.median(np.asarray(x, float)))


# --------------------------------------------------------------------------- data
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


man = json.load(open(MANIFEST))
data_sha = sha256(CSV)
assert data_sha == man['output_sha256'], 'dataset sha256 does not match manifest'
gen_sha = sha256(GEN)
d = pd.read_csv(CSV).sort_values('patient_id').reset_index(drop=True)   # same row order as v2_experiments.load()
N = len(d)
y = d.weaning_success.astype(int).values
OFF = ['sg_0pct', 'trial_15min', 'trial_30min', 'trial_60min', 'trial_120min']   # the five off-sweep readings


def col(step, v):
    return d[f'{step}_{v}'].astype(float).values


# --------------------------------------------------------------------------- checkpoint timing (generator code)
src = open(GEN).read()
tree = ast.parse(src)
fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_generate_single_example_elso')
fsrc = ast.get_source_segment(src, fn)
lines = [ln.strip() for ln in fsrc.splitlines()]


def idx(pat, start=0):
    for i in range(start, len(lines)):
        if re.search(pat, lines[i]):
            return i
    raise AssertionError(f'pattern not found: {pat}')


i_step = idx(r"^step_s = p\['step_minutes'\] \* 60$")
i_off = idx(r"^_must\(simulator\.set_sweep_gas_level\(0\.0\)")
i_adv0 = idx(r"^_adv_gasoff\(step_s\)$", i_off)
i_vit0 = idx(r"^v = _vit\(\)$", i_adv0)
i_app0 = idx(r"^during\.append\(_step\('during_ecmo', v, ts, 'sweep_gas'\)\)", i_vit0)
i_loop = idx(r"^for m in checkpoints:$", i_app0)
i_advm = idx(r"^_adv_gasoff\(\(m - prev\) \* 60\)$", i_loop)
i_prev = idx(r"^prev = m$", i_advm)
i_vitm = idx(r"^v = _vit\(\)$", i_prev)
i_trial = idx(r"^trial\.append\(_step\('trial_off', v, ts, 'trial_off'\)\)$", i_vitm)
i_lab = idx(r"^success, reason = _elso_decannulation_ok\(v, p\)$", i_trial)
order_ok = i_off < i_adv0 < i_vit0 < i_app0 < i_loop < i_advm < i_prev < i_vitm < i_trial < i_lab
# nothing else advances time between switch-off and the label
between = [ln for ln in lines[i_off + 1:i_lab] if re.search(r'_adv\(|_adv_gasoff\(|advance_time', ln)
           and not ln.startswith('def ') and 'return _adv(' not in ln]
# the sweep and FdO2 steps: one _adv(step_s) then one reading each
i_fd = idx(r"^for f in p\['fdo2_steps'\]:$")
fd_block = lines[i_fd:i_fd + 6]
i_sw = idx(r"^for L in levels:$")
sw_block = lines[i_sw:i_sw + 6]
i_att = idx(r"^_must\(simulator\.attach_ecmo\(flow\)")
att_block = lines[i_att:i_att + 7]
one_reading = (sum('_adv(step_s)' in s for s in fd_block) == 1 and sum('_vit()' in s for s in fd_block) == 1 and
               sum('_adv(step_s)' in s for s in sw_block) == 1 and sum('_vit()' in s for s in sw_block) == 1)
att_5 = sum('_adv(step_s)' in s for s in att_block) == 1 and sum('_vit()' in s for s in att_block) == 1

eff = man['elso_effective']
step_min = float(eff['step_minutes'])
cps = list(man['trial_checkpoints_min'])
assert set(d.step_minutes.astype(float)) == {step_min}
t_read = [step_min] + [step_min + m for m in cps]          # sg_0pct, trial_15..120
sec = 'timing'
chk(sec, 'generator file sha256 == manifest generator_sha256', True, gen_sha == man['generator_sha256'])
chk(sec, 'switch-off -> _adv_gasoff(step_s) -> sg_0pct reading -> checkpoints counted from that reading -> label on last',
    True, bool(order_ok and len(between) == 2), note=f'time advances between switch-off and label: {between}')
for name, t_w, t_c in zip(OFF, [5, 20, 35, 65, 125], t_read):
    chk(sec, f'{name} read {t_w} min after switch-off', t_w, t_c)
chk(sec, 'label read 125 min after switch-off', 125, t_read[-1])
chk(sec, 'label read 2 h after the first off-sweep reading (min)', 120, t_read[-1] - t_read[0])
chk(sec, '"same code path in v2 d8492790 and v2.1 af4d6edf" (step_s before sg_0pct reading; (m - prev)*60 loop)', True,
    all(bool(re.search(r"set_sweep_gas_level\(0\.0\).*?\n\s*_adv(_gasoff)?\(step_s\)\n\s*ts \+= step_s\n\s*v = _vit\(\)"
                       r"\n\s*during\.append\(_step\('during_ecmo', v, ts, 'sweep_gas'\)\).*?for m in checkpoints:\n"
                       r"\s*_adv(_gasoff)?\(\(m - prev\) \* 60\)", open(p).read(), re.S)) for p in GEN_OLD.values()))
chk('10a', 'FdO2 steps and 1 L/min sweep steps have one reading each, 5 min after the change', True,
    bool(one_reading and step_min == 5.0))
chk('10c', 'full-support reading taken 5 min after ECMO attachment', True, bool(att_5 and step_min == 5.0))
chk('10c', 'readings at full sweep 4 L/min and flow 4.0 L/min', True,
    bool((d.sweep_full_L_min == 4.0).all() and (d.blood_flow_L_min == 4.0).all()))

# --------------------------------------------------------------------------- 10a settling
S = '10a'
dP = col('trial_120min', 'paco2') - col('sg_0pct', 'paco2')
chk(S, 'PaCO2 125-min minus 5-min median -0.02 mmHg', -0.02, med(dP), dp(2))
chk(S, 'PaCO2 125-5 IQR lower -0.07', -0.07, q(dP, 25), dp(2))
chk(S, 'PaCO2 125-5 IQR upper +0.05', 0.05, q(dP, 75), dp(2))
chk(S, 'PaCO2 125-5 range min -0.41', -0.41, dP.min(), dp(2))
chk(S, 'PaCO2 125-5 range max +0.61', 0.61, dP.max(), dp(2))
step_off = col('sg_0pct', 'paco2') - col('sg_25pct', 'paco2')
chk(S, 'sweep-off step (1 L/min -> off, at 5 min) PaCO2 median +1.36', 1.36, med(step_off), dp(2))
chk(S, 'sweep-off step PaCO2 IQR lower 0.94', 0.94, q(step_off, 25), dp(2))
chk(S, 'sweep-off step PaCO2 IQR upper 1.64', 1.64, q(step_off, 75), dp(2))
P5 = col('sg_0pct', 'paco2')
later = np.column_stack([col(s, 'paco2') for s in OFF[1:]])
maxabs = np.abs(later - P5[:, None]).max(axis=1)
chk(S, 'largest PaCO2 change after 5 min at any checkpoint: median 0.10', 0.10, med(maxabs), dp(2),
    note='per patient max |reading - 5-min reading| over 20/35/65/125 min')
chk(S, 'largest PaCO2 change after 5 min: p99 0.40', 0.40, q(maxabs, 99), dp(2))
chk(S, 'largest PaCO2 change after 5 min: max 0.61', 0.61, maxabs.max(), dp(2))
full5 = col('sg_0pct', 'paco2') - col('fdo2_21pct', 'paco2')
full125 = col('trial_120min', 'paco2') - col('fdo2_21pct', 'paco2')
chk(S, 'full sweep (FdO2 0.21) -> off PaCO2 +2.47 at 5 min (median)', 2.47, med(full5), dp(2))
chk(S, 'full->off PaCO2 at 5 min IQR lower 2.24', 2.24, q(full5, 25), dp(2))
chk(S, 'full->off PaCO2 at 5 min IQR upper 2.61', 2.61, q(full5, 75), dp(2))
chk(S, 'full->off PaCO2 +2.48 at 125 min (median)', 2.48, med(full125), dp(2))
chk(S, 'full->off PaCO2 at 125 min IQR lower 2.22', 2.22, q(full125, 25), dp(2))
chk(S, 'full->off PaCO2 at 125 min IQR upper 2.62', 2.62, q(full125, 75), dp(2))
chk(S, 'full->off PaCO2 rising in 100% at 5 min', 100.0, 100 * np.mean(full5 > 0), None,
    note='strict: every patient')
chk(S, 'full->off PaCO2 rising in 100% at 125 min', 100.0, 100 * np.mean(full125 > 0), None)
chk(S, 'full->off RR +3.61/min at 5 min', 3.61, med(col('sg_0pct', 'rr') - col('fdo2_21pct', 'rr')), dp(2))
chk(S, 'full->off RR +3.64/min at 125 min', 3.64, med(col('trial_120min', 'rr') - col('fdo2_21pct', 'rr')), dp(2))
chk(S, 'full->off pH -0.024 at 5 min', -0.024, med(col('sg_0pct', 'ph') - col('fdo2_21pct', 'ph')), dp(3))
chk(S, 'full->off pH -0.024 at 125 min', -0.024, med(col('trial_120min', 'ph') - col('fdo2_21pct', 'ph')), dp(3))
for v, w_med, w_max, n in [('rr', 0.07, 0.37, 2), ('ph', 0.000, 0.006, 3), ('spo2', 0.06, 0.14, 2)]:
    dv = col('trial_120min', v) - col('sg_0pct', v)
    chk(S, f'{v} 125 vs 5 min median {w_med:+}', w_med, med(dv), dp(n))
    chk(S, f'{v} 125 vs 5 min max |change| {w_max}', w_max, np.abs(dv).max(), dp(n))
dH = col('trial_120min', 'hr') - col('sg_0pct', 'hr')
chk(S, 'HR 5->125 min median -3.80 bpm', -3.80, med(dH), dp(2))
chk(S, 'HR 5->125 IQR lower -5.08', -5.08, q(dH, 25), dp(2))
chk(S, 'HR 5->125 IQR upper -2.30', -2.30, q(dH, 75), dp(2))
chk(S, 'HR 5->125 range min -10.07', -10.07, dH.min(), dp(2))
chk(S, 'HR 5->125 range max +1.15', 1.15, dH.max(), dp(2))
hstep = col('sg_0pct', 'hr') - col('sg_25pct', 'hr')
chk(S, 'HR sweep-off step itself median +1.10', 1.10, med(hstep), dp(2))
chk(S, 'HR 5->125 change larger (in magnitude) than the sweep-off step', True, abs(med(dH)) > abs(med(hstep)))
dO = col('trial_120min', 'pao2') - col('sg_0pct', 'pao2')
chk(S, 'PaO2 5->125 median +0.54', 0.54, med(dO), dp(2))
chk(S, 'PaO2 5->125 IQR lower 0.06', 0.06, q(dO, 25), dp(2))
chk(S, 'PaO2 5->125 IQR upper 0.88', 0.88, q(dO, 75), dp(2))
chk(S, 'PaO2 5->125 range min -0.68', -0.68, dO.min(), dp(2))
chk(S, 'PaO2 5->125 range max +1.83', 1.83, dO.max(), dp(2))
chk(S, 'MAP 5->125 median +0.18', 0.18, med(col('trial_120min', 'map') - col('sg_0pct', 'map')), dp(2))


def elso_ok(step):
    return (col(step, 'pao2') >= 70) & (col(step, 'ph') >= 7.25) & (col(step, 'rr') <= 28)


chk(S, 'ELSO rule at 125 min == stored label (differ count)', 0, int(np.sum(elso_ok('trial_120min').astype(int) != y)))
for step, t, w in zip(OFF[:4], [5, 20, 35, 65], [18, 16, 12, 9]):
    chk(S, f'ELSO rule read at {t} min differs from stored label in {w} patients', w,
        int(np.sum(elso_ok(step).astype(int) != y)))
p125 = col('trial_120min', 'pao2')
near = np.abs(p125 - 70) <= 2
chk(S, 'within 2 mmHg of 70 (n = 432)', 432, int(near.sum()), note='|PaO2(125 min) - 70| <= 2')
chk(S, 'within 2 mmHg: PaO2 5->125 median +0.015', 0.015, med(dO[near]), dp(3))
chk(S, 'within 2 mmHg: range min -0.58', -0.58, dO[near].min(), dp(2))
chk(S, 'within 2 mmHg: range max +0.59', 0.59, dO[near].max(), dp(2))
alt_near = {'|PaO2_125-70|<2': int((np.abs(p125 - 70) < 2).sum()),
            '|PaO2_5-70|<=2': int((np.abs(col('sg_0pct', 'pao2') - 70) <= 2).sum())}

# --------------------------------------------------------------------------- 10b published criteria
S = '10b'
R = {v: np.column_stack([col(s, v) for s in OFF]) for v in ['spo2', 'rr', 'paco2', 'ph', 'hr', 'pao2']}
spo2_min_pat = R['spo2'].min(axis=1)
i_min = int(np.argmin(spo2_min_pat))
chk(S, 'SpO2 min over all off-sweep readings 91.39%', 91.39, spo2_min_pat.min(), dp(2))
chk(S, 'the SpO2-minimum patient is an ELSO failure', True, bool(y[i_min] == 0))
fs = col('trial_120min', 'spo2')[y == 0]
chk(S, 'ELSO failures at 125 min: median SpO2 93.45%', 93.45, med(fs), dp(2))
chk(S, 'ELSO failures at 125 min: SpO2 range min 91.39', 91.39, fs.min(), dp(2))
chk(S, 'ELSO failures at 125 min: SpO2 range max 94.68', 94.68, fs.max(), dp(2))
chk(S, 'RR max over off-sweep readings 23.44/min', 23.44, R['rr'].max(), dp(2))
chk(S, 'PaCO2 max over off-sweep readings 44.47 mmHg', 44.47, R['paco2'].max(), dp(2))
chk(S, '0 patients with PaCO2 above 45', 0, int((R['paco2'] > 45).any(axis=1).sum()))
chk(S, 'pH min over off-sweep readings 7.372', 7.372, R['ph'].min(), dp(3))
REFS = {'sg_25pct': 9.6, 'fdo2_21pct': 11.6, 'bf_4_0L': 9.2}
relhr = {}
for ref, w in REFS.items():
    rc = 100 * np.abs(R['hr'] - col(ref, 'hr')[:, None]) / col(ref, 'hr')[:, None]
    relhr[ref] = rc
    chk(S, f'largest HR change {w}% vs {ref}', w, rc.max(), dp(1), note='max over patients and the 5 off-sweep readings')
any_ = lambda m: int(m.any(axis=1).sum())
fires = {
    'SpO2 < 88% (ECMO-Free, Gannon 2021), any reading': any_(R['spo2'] < 88),
    'SpO2 < 90% (Worku), any reading': any_(R['spo2'] < 90),
    'RR > 35 (ECMO-Free, Gannon 2021), any reading': any_(R['rr'] > 35),
    'RR > 30 (Lazzari), final reading': int((R['rr'][:, -1] > 30).sum()),
    'RR > 30 (Lazzari), any reading': any_(R['rr'] > 30),
    'HR change > 20% strict (every off-sweep reading vs 1 L/min reading)': int((relhr['sg_25pct'] > 20).all(axis=1).sum()),
    'HR change > 20% lenient (any reading vs any of 3 references)':
        int(np.any([(relhr[r] > 20).any(axis=1) for r in REFS], axis=0).sum()),
    'pH < 7.30 (ECMO-Free) at 35/125 min': int(((R['ph'][:, 2] < 7.30) | (R['ph'][:, 4] < 7.30)).sum()),
    'pH < 7.30 (ECMO-Free) any reading': any_(R['ph'] < 7.30),
    'pH <= 7.25 (Lazzari), final reading': int((R['ph'][:, -1] <= 7.25).sum()),
    'pH <= 7.25 (Lazzari), any reading': any_(R['ph'] <= 7.25),
    'PaCO2 > 60 (Lazzari), any reading': any_(R['paco2'] > 60),
    'PaCO2 > 45 with pH < 7.3 (Worku), same reading, any': any_((R['paco2'] > 45) & (R['ph'] < 7.3)),
    'PaCO2 > 45 alone, any reading': any_(R['paco2'] > 45),
}
for k, v in fires.items():
    chk(S, f'fires in 0 of 5,000: {k}', 0, v)
low_final = R['pao2'][:, -1] < 70
low_any = (R['pao2'] < 70).any(axis=1)
chk(S, 'PaO2 < 70 at the final reading: 1,038', 1038, int(low_final.sum()))
chk(S, 'PaO2 < 70 at the final reading == the label (failures)', True, bool(np.array_equal(low_final, y == 0)))
chk(S, 'PaO2 < 70 at any off-sweep reading: 1,058', 1058, int(low_any.sum()))
chk(S, '20 weans dip below 70 earlier', 20, int((low_any & (y == 1)).sum()))
chk(S, 'every final-reading PaO2 failure is in the any-reading set', True, bool((low_final <= low_any).all()))
hr20_any = (relhr['sg_25pct'] > 20).any(axis=1)     # ECMO-Free / Gannon "sustained" HR change, read leniently
fail_ecmofree = (R['spo2'] < 88).any(axis=1) | (R['rr'] > 35).any(axis=1) | hr20_any | \
    (R['ph'][:, 2] < 7.30) | (R['ph'][:, 4] < 7.30)
fail_gannon = (R['spo2'] < 88).any(axis=1) | (R['rr'] > 35).any(axis=1) | hr20_any
fail_worku = (R['spo2'] < 90).any(axis=1) | ((R['paco2'] > 45) & (R['ph'] < 7.3)).any(axis=1)
fail_lazz = (R['rr'][:, -1] > 30) | (R['ph'][:, -1] <= 7.25) | (R['paco2'][:, -1] > 60) | (R['pao2'][:, -1] < 70)
for name, f in [('ECMO-Free-style', fail_ecmofree), ('Gannon-2021-style', fail_gannon), ('Worku-style', fail_worku)]:
    chk(S, f'{name} relabelled success 1.000', 1.000, 1 - f.mean(), dp(3))
    chk(S, f'{name}: all 1,038 failures become weans', 1038, int(((y == 0) & ~f).sum()))
chk(S, 'Lazzari-style (final reading) labels differing from stored labels: 0', 0,
    int(np.sum((~fail_lazz).astype(int) != y)),
    note='assumes the Lazzari-style set includes PaO2 < 70 at the final reading; FACTS 10b does not state Lazzari\'s '
         'oxygenation criterion and the saved Lazzari source is abstract-only')
lazz_without_pao2 = int(np.sum((~((R['rr'][:, -1] > 30) | (R['ph'][:, -1] <= 7.25) | (R['paco2'][:, -1] > 60))).astype(int) != y))

# --------------------------------------------------------------------------- 10c FdO2 -> PaCO2
S = '10c'
FD = ['bf_4_0L', 'fdo2_80pct', 'fdo2_60pct', 'fdo2_40pct', 'fdo2_21pct']
rx = np.column_stack([col(s, 'rx_pco2') for s in FD])
chk(S, 'prescribed outlet PCO2 35.0 mmHg at every FdO2 step, max deviation 0', 0.0, float(np.abs(rx - 35.0).max()))
dv = col('fdo2_21pct', 'ven_co2_conc') - col('bf_4_0L', 'ven_co2_conc')
chk(S, 'venous CO2 content change FdO2 1.0 -> 0.21 median -1e-6 mg/mL', -1e-6, med(dv), 0.5e-6)
chk(S, 'venous CO2 content change IQR lower -2.3e-5', -2.3e-5, q(dv, 25), 0.05e-5)
chk(S, 'venous CO2 content change IQR upper +4.3e-5', 4.3e-5, q(dv, 75), 0.05e-5)
sh = col('fdo2_21pct', 'paco2') - col('bf_4_0L', 'paco2')
chk(S, 'PaCO2 full support -> FdO2 0.21 median +0.32', 0.32, med(sh), dp(2))
chk(S, 'IQR lower 0.08', 0.08, q(sh, 25), dp(2))
chk(S, 'IQR upper 0.88', 0.88, q(sh, 75), dp(2))
chk(S, 'range min -0.59', -0.59, sh.min(), dp(2))
chk(S, 'range max +2.42', 2.42, sh.max(), dp(2))
chk(S, 'rising in 80.6%', 80.6, 100 * np.mean(sh > 0), dp(1))
sh40 = col('fdo2_40pct', 'paco2') - col('bf_4_0L', 'paco2')
chk(S, 'to FdO2 0.4: median +0.41', 0.41, med(sh40), dp(2))
chk(S, 'to FdO2 0.4: IQR lower 0.14', 0.14, q(sh40, 25), dp(2))
chk(S, 'to FdO2 0.4: IQR upper 0.99', 0.99, q(sh40, 75), dp(2))
for a, b, wm, wr in zip(FD[:-1], FD[1:], [0.25, 0.06, -0.04, -0.08], [90.5, 63.3, 33.9, 18.8]):
    ds = col(b, 'paco2') - col(a, 'paco2')
    chk(S, f'per-step median {a} -> {b}: {wm:+}', wm, med(ds), dp(2))
    chk(S, f'per-step rising {a} -> {b}: {wr}%', wr, 100 * np.mean(ds > 0), dp(1))
chk(S, 'RR change (FdO2 1.0 -> 0.21) median +0.08/min', 0.08, med(col('fdo2_21pct', 'rr') - col('bf_4_0L', 'rr')), dp(2))
chk(S, 'pH change median -0.003', -0.003, med(col('fdo2_21pct', 'ph') - col('bf_4_0L', 'ph')), dp(3))
hrc = col('fdo2_21pct', 'hr') - col('bf_4_0L', 'hr')
chk(S, 'HR change median +4.2 bpm', 4.2, med(hrc), dp(1))
chk(S, 'HR rises in 100%', 100.0, 100 * np.mean(hrc > 0), None, note='strict: every patient')
chk(S, 'PaO2 change median -22.1', -22.1, med(col('fdo2_21pct', 'pao2') - col('bf_4_0L', 'pao2')), dp(1))
sw1 = col('sg_75pct', 'paco2') - col('fdo2_21pct', 'paco2')
chk(S, "first sweep step's PaCO2 rise median +0.43", 0.43, med(sw1), dp(2))
ratio = np.abs(sh) / np.abs(sw1)
chk(S, '|FdO2 shift| / |first sweep step| median 0.83', 0.83, med(ratio), dp(2))
chk(S, 'FdO2 shift larger in 44.6% of patients', 44.6, 100 * np.mean(np.abs(sh) > np.abs(sw1)), dp(1))
sig_pre = np.maximum(5.0, 0.08 * np.abs(col('fdo2_21pct', 'paco2'))) / 1.96
sig_fs = np.maximum(5.0, 0.08 * np.abs(col('bf_4_0L', 'paco2'))) / 1.96
chk(S, 'lambda-1 PaCO2 error SD 2.55 mmHg (sigma_1 at the FdO2 0.21 reading, median)', 2.55, med(sig_pre), dp(2),
    note=f'sigma_1 constant 5/1.96 when PaCO2 < 62.5; max PaCO2 at FdO2 0.21 / full support: '
         f'{col("fdo2_21pct", "paco2").max():.2f} / {col("bf_4_0L", "paco2").max():.2f}')
chk(S, 'FdO2 shift = 0.13 of sigma_1 (median shift / sigma_1)', 0.13, med(sh) / med(sig_pre), dp(2),
    note=f'median shift {med(sh):.4f} / sigma_1 {med(sig_pre):.4f}; 0.13 follows from the rounded 0.32 / 2.55 '
         f'(= {0.32 / 2.55:.4f}); median |shift| / sigma_1 = {med(np.abs(sh)) / med(sig_pre):.4f}')
alt_sigma_ratios = {'median(shift/sigma_1)': med(sh / sig_pre), 'median(|shift|)/sigma_1': med(np.abs(sh)) / med(sig_pre),
                    'median(shift)/sigma_1(full support)': med(sh) / med(sig_fs)}
rho_sev = stats.spearmanr(sh, d.entry_ards_severity.astype(float).values).correlation
chk(S, 'Spearman 0.49 with entry severity', 0.49, rho_sev, dp(2))
chk(S, 'median shift ELSO failures +0.72', 0.72, med(sh[y == 0]), dp(2))
chk(S, 'median shift weans +0.26', 0.26, med(sh[y == 1]), dp(2))
auc_sh = roc_auc_score(y, sh)
chk(S, 'univariate AUC 0.654 (oriented)', 0.654, max(auc_sh, 1 - auc_sh), dp(3),
    note=f'raw AUC for success = {auc_sh:.4f} (higher shift -> failure)')
att = col('bf_4_0L', 'paco2') - col('baseline', 'paco2')
chk(S, 'attachment lowers PaCO2 by median 2.75 (change -2.75)', -2.75, med(att), dp(2))
chk(S, 'attachment change IQR lower -3.07', -3.07, q(att, 25), dp(2))
chk(S, 'attachment change IQR upper -2.40', -2.40, q(att, 75), dp(2))
first_fd = col('fdo2_80pct', 'paco2') - col('bf_4_0L', 'paco2')
rho_att = stats.spearmanr(att, first_fd).correlation
chk(S, 'Spearman -0.21 between attachment change and first-FdO2-step change', -0.21, rho_att, dp(2))
alt_att_total = stats.spearmanr(att, sh).correlation

# --------------------------------------------------------------------------- 10d reserve mechanisms
S = '10d'
VIT = ['spo2', 'pao2', 'paco2', 'ph', 'map', 'hr', 'rr']
ETI = {"aspiration": 0, "covid": 1, "pneumonia": 2, "sepsis": 3, "trauma": 4}
X = pd.DataFrame(index=d.index)
for c in ['age', 'sex', 'bsa', 'ards_severity']:
    X[c] = d[c].astype(float)
X['etiology'] = d.etiology.map(ETI).astype(float)
for c in ['has_copd', 'has_pulmonary_fibrosis', 'days_on_ecmo']:
    X[c] = d[c].astype(float)
for v in VIT:
    X[f'pre_{v}'] = col('fdo2_21pct', v)
for v in VIT:
    X[f'sw_{v}'] = col('sg_75pct', v)
for v in VIT:
    X[f'd_{v}'] = X[f'sw_{v}'] - X[f'pre_{v}']
DEP = ['age', 'sex', 'bsa', 'ards_severity', 'etiology', 'has_copd', 'has_pulmonary_fibrosis', 'days_on_ecmo'] + \
      [f'pre_{v}' for v in VIT] + [f'sw_{v}' for v in VIT] + [f'd_{v}' for v in VIT]
assert len(DEP) == 29 and not X[DEP].isna().any().any()
XD = X[DEP].values
SEEDS = list(range(3000, 3020))
pao2_lab = col('trial_120min', 'pao2')
assert roc_auc_score(y, pao2_lab) == 1.0


def oof(yp):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    return cross_val_predict(m, XD, yp, cv=StratifiedKFold(5, shuffle=True, random_state=42),
                             method='predict_proba')[:, 1]


def flip_prob(mech, rho):
    target = rho * N
    if mech == 'NCAR':
        return np.full(N, rho)
    if mech == 'NAR_w2f':
        return np.where(y == 1, target / (y == 1).sum(), 0.0)
    if mech == 'NAR_f2w':
        return np.where(y == 0, target / (y == 0).sum(), 0.0)
    s = float(mech.split('_s')[1])
    k = np.exp(-np.abs(pao2_lab - 70.0) / s)
    A = optimize.brentq(lambda a: np.minimum(1.0, a * k).sum() - target, 1e-9, 1e9, xtol=1e-14, rtol=1e-15)
    return np.minimum(1.0, A * k)


MECHS = ['NCAR', 'NAR_w2f', 'NAR_f2w', 'NNAR_s1', 'NNAR_s2', 'NNAR_s5', 'NNAR_s10']
runs = []
for rho in [0.04, 0.10]:
    for mech in MECHS:
        p = flip_prob(mech, rho)
        assert abs(p.sum() - rho * N) < 1e-6
        for seed in SEEDS:
            f = np.random.default_rng(seed).random(N) < p
            yp = y.copy()
            yp[f] = 1 - yp[f]
            pr = oof(yp)
            a = (y[yp == 1] == 1).mean()          # observed positives that are clean positives
            b = (y[yp == 0] == 0).mean()          # observed negatives that are clean negatives
            ab2 = roc_auc_score(yp, y)            # perfect clean-label ranker == (a+b)/2
            assert abs(ab2 - (a + b) / 2) < 1e-12
            auc = roc_auc_score(yp, pr)
            clean = roc_auc_score(y, pr)
            runs.append(dict(rho=rho, mech=mech, seed=seed, n_flip=int(f.sum()), auc=auc, ab2=ab2,
                             oracle=roc_auc_score(yp, pao2_lab), clean=clean,
                             affine_resid=auc - (0.5 + (a + b - 1) * (clean - 0.5))))
    print(f'rho {rho} done', flush=True)
T = pd.DataFrame(runs)
T['m_ab'] = T.auc - T.ab2
T['m_or'] = T.auc - T.oracle
G = T.groupby(['rho', 'mech'])
M = G.agg(auc=('auc', 'mean'), sd=('auc', lambda v: np.std(v, ddof=1)), ab2=('ab2', 'mean'), oracle=('oracle', 'mean'),
          clean_min=('clean', 'min'), clean_mean=('clean', 'mean'), m_ab=('m_ab', 'mean'), m_or=('m_or', 'mean'),
          resid=('affine_resid', 'mean'), n_flip=('n_flip', 'mean'))

e3 = pd.read_csv(E3).set_index('rho')
chk(S, 'NCAR reproduces E3 at 0.04: mean 0.926 (E3 csv)', float(e3.loc[0.04, 'cv_auc_mean']), M.loc[(0.04, 'NCAR'), 'auc'], dp(3))
chk(S, 'NCAR reproduces E3 at 0.04: SD 0.005 (E3 csv)', float(e3.loc[0.04, 'cv_auc_sd']), M.loc[(0.04, 'NCAR'), 'sd'], dp(3))
chk(S, 'NCAR reproduces E3 at 0.10: mean 0.838 (E3 csv)', float(e3.loc[0.10, 'cv_auc_mean']), M.loc[(0.10, 'NCAR'), 'auc'], dp(3))
chk(S, 'NCAR reproduces E3 at 0.10: SD 0.009 (E3 csv)', float(e3.loc[0.10, 'cv_auc_sd']), M.loc[(0.10, 'NCAR'), 'sd'], dp(3))
TABLE = {  # mech: (mean, sd, sd_decimals, ab2, oracle) at rho_eq 0.04
    'NCAR': (0.926, 0.005, 3, 0.928, 0.927), 'NAR_w2f': (0.920, 0.005, 3, 0.920, 0.919),
    'NAR_f2w': (0.975, 0.002, 3, 0.976, 0.976), 'NNAR_s1': (0.995, 0.0004, 4, 0.934, 0.995),
    'NNAR_s2': (0.990, 0.001, 3, 0.936, 0.991), 'NNAR_s5': (0.980, 0.001, 3, 0.938, 0.981),
    'NNAR_s10': (0.969, 0.003, 3, 0.937, 0.972)}
for mech, (wm, ws, sdd, wab, wor) in TABLE.items():
    r = M.loc[(0.04, mech)]
    chk(S, f'table rho 0.04 {mech}: model CV AUC mean {wm}', wm, r.auc, dp(3))
    chk(S, f'table rho 0.04 {mech}: SD {ws}', ws, r.sd, dp(sdd))
    chk(S, f'table rho 0.04 {mech}: (a+b)/2 {wab}', wab, r.ab2, dp(3))
    chk(S, f'table rho 0.04 {mech}: oracle {wor}', wor, r.oracle, dp(3))
for mech, w in {'NCAR': 0.838, 'NAR_w2f': 0.837, 'NAR_f2w': 0.942, 'NNAR_s1': 0.985, 'NNAR_s2': 0.975,
                'NNAR_s5': 0.953, 'NNAR_s10': 0.929}.items():
    chk(S, f'rho 0.10 {mech}: model CV AUC {w}', w, M.loc[(0.10, mech), 'auc'], dp(3))
chk(S, 'rho 0.10 NCAR SD 0.009', 0.009, M.loc[(0.10, 'NCAR'), 'sd'], dp(3))
nn10 = M.loc[0.10].loc[[m for m in MECHS if m.startswith('NNAR')]]
chk(S, 'rho 0.10 NNAR (a+b)/2 min 0.842', 0.842, nn10.ab2.min(), dp(3))
chk(S, 'rho 0.10 NNAR (a+b)/2 max 0.850', 0.850, nn10.ab2.max(), dp(3))
FI = [m for m in MECHS if not m.startswith('NNAR')]
NN = [m for m in MECHS if m.startswith('NNAR')]
fi = M.loc[[(r, m) for r in (0.04, 0.10) for m in FI]]
nn = M.loc[[(r, m) for r in (0.04, 0.10) for m in NN]]
chk(S, 'NCAR/NAR: mean model - (a+b)/2 lower end -0.002', -0.002, fi.m_ab.min(), dp(3))
chk(S, 'NCAR/NAR: mean model - (a+b)/2 upper end +0.0001', 0.0001, fi.m_ab.max(), dp(4))
chk(S, 'NCAR/NAR: affine identity mean residual lower -0.0007', -0.0007, fi.resid.min(), dp(4))
chk(S, 'NCAR/NAR: affine identity mean residual upper +0.0008', 0.0008, fi.resid.max(), dp(4))
chk(S, 'level depends on flip direction: NAR w->f 0.920', 0.920, M.loc[(0.04, 'NAR_w2f'), 'auc'], dp(3))
chk(S, 'level depends on flip direction: NAR f->w 0.975', 0.975, M.loc[(0.04, 'NAR_f2w'), 'auc'], dp(3))
nn04, nn10m = M.loc[0.04].loc[NN], M.loc[0.10].loc[NN]
chk(S, 'NNAR: model exceeds (a+b)/2 by +0.032 (min) at 0.04', 0.032, nn04.m_ab.min(), dp(3))
chk(S, 'NNAR: model exceeds (a+b)/2 by +0.061 (max) at 0.04', 0.061, nn04.m_ab.max(), dp(3))
chk(S, 'NNAR: model exceeds (a+b)/2 by +0.083 (min) at 0.10', 0.083, nn10m.m_ab.min(), dp(3))
chk(S, 'NNAR: model exceeds (a+b)/2 by +0.142 (max) at 0.10', 0.142, nn10m.m_ab.max(), dp(3))
chk(S, 'within 0.0023 of the oracle under every mechanism (max |mean model - oracle|)', 0.0023,
    float(np.abs(M.m_or).max()), dp(4))
chk(S, 'mean model minus oracle lower -0.0023 (all mechanisms, both rho)', -0.0023, M.m_or.min(), dp(4))
chk(S, 'mean model minus oracle upper +0.0007 (all mechanisms, both rho)', 0.0007, M.m_or.max(), dp(4))
chk(S, 'NNAR mean model minus oracle lower -0.0023', -0.0023, nn.m_or.min(), dp(4))
chk(S, 'NNAR mean model minus oracle upper +0.0002', 0.0002, nn.m_or.max(), dp(4))
nn_runs = T[T.mech.str.startswith('NNAR')]
alt_nn_runs = {'NNAR per-run model-minus-oracle min': float(nn_runs.m_or.min()),
               'NNAR per-run model-minus-oracle max': float(nn_runs.m_or.max()),
               'all per-run model-minus-oracle min': float(T.m_or.min()), 'all per-run max': float(T.m_or.max())}
chk(S, 'model AUC against clean labels >= 0.997 under every mechanism (20-seed mean per mechanism and rho)', True,
    bool(M.clean_mean.min() >= 0.997), note=f'min of mechanism means = {M.clean_mean.min():.5f} (NNAR s=1, rho 0.10); '
    f'individual runs go down to {T.clean.min():.5f}, so the claim holds for means, not for every run')
chk(S, 'at 4% flipped labels CV AUC ranges from 0.920', 0.920, M.loc[0.04].auc.min(), dp(3))
chk(S, 'at 4% flipped labels CV AUC ranges to 0.995', 0.995, M.loc[0.04].auc.max(), dp(3))

# --------------------------------------------------------------------------- output
n_pass = sum(c['result'] == 'PASS' for c in CHECKS)
n_mis = sum(c['result'] == 'MISMATCH' for c in CHECKS)
out = dict(
    script='experiments/v2/evidence/v22_section10_independent_check.py',
    independence='written from FACTS.md section 10 definitions and the raw CSV; the section-10 scripts and their '
                 'outputs were not read, imported or run',
    dataset=os.path.relpath(CSV, ROOT), dataset_sha256=data_sha, manifest_sha256_match=True,
    generator=os.path.relpath(GEN, ROOT), generator_sha256=gen_sha,
    n_checks=len(CHECKS), n_pass=n_pass, n_mismatch=n_mis,
    checks=CHECKS,
    wording_concerns=[
        'Header: "Source wording for the published criteria: section 8 entries added 2026-10-23" - section 8 has no '
        'entry for gannon2021, gannon2026ecmofree, worku2026, lazzari2022 or frenay2014 (dangling pointer).',
        'Header: "full texts under refs/src_2026-10-23/" - lazzari2022 holds only the PubMed abstract and landing pages; '
        'the Lazzari thresholds (RR > 30, pH <= 7.25, PaCO2 > 60) are not traceable to saved source text.',
        f'10b: "Lazzari-style (final reading): identical to the stored labels" holds only if the Lazzari set includes '
        f'PaO2 < 70, which 10b never states; without it {lazz_without_pao2} labels differ.',
        '10b: Gannon 2021 states SpO2 "< 88%" / RR "> 35" in its text but "<= 88%" / ">= 35" in its Table 2 (no effect '
        'here: min SpO2 91.39, max RR 23.44).',
        f'10c Reading: "as large as the direction test\'s signal" overstates: median |FdO2 shift| / |first sweep step| '
        f'= {med(ratio):.2f}, FdO2 shift larger in only {100 * np.mean(np.abs(sh) > np.abs(sw1)):.1f}% ("comparable" fits).',
        f'10d: "stays within 0.0023 of the oracle" and "clean-label AUC >= 0.997 under every mechanism" hold for '
        f'20-seed means only; single runs: model minus oracle {T.m_or.min():+.4f} to {T.m_or.max():+.4f}, '
        f'clean-label AUC down to {T.clean.min():.4f}.',
    ],
    side_values=dict(
        alt_within_2mmHg_counts=alt_near,
        lazzari_style_without_pao2_differ=lazz_without_pao2,
        alt_sigma_ratios={k: round(v, 4) for k, v in alt_sigma_ratios.items()},
        spearman_attachment_vs_total_fdo2_shift=round(float(alt_att_total), 4),
        nnar_runs={k: round(v, 5) for k, v in alt_nn_runs.items()},
        reserve_summary=M.reset_index().round(5).to_dict(orient='records'),
    ),
)
with open(OUT, 'w') as fh:
    json.dump(out, fh, indent=1, default=_f)
print(f'{len(CHECKS)} checks: {n_pass} PASS, {n_mis} MISMATCH')
for c in CHECKS:
    if c['result'] != 'PASS':
        print('MISMATCH', c['section'], '|', c['facts_text'], '| written', c['written'], '| recomputed', c['recomputed'])
print(json.dumps(out['side_values'], indent=1, default=_f)[:3000])
print(f'written {OUT}')
