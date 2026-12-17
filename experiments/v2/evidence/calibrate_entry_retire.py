"""One-parameter calibration of the entry-severity retirement fractions to an external success rate.

  python3 experiments/v2/evidence/calibrate_entry_retire.py --pilot data/<pilot_grid>.csv [--target 0.79]
        [--window 0.15,0.35] [--out experiments/v2/evidence/calibration_<name>.json]

Method (as used for v2): (1) OLS of off-sweep PaO2 (trial_120min_pao2) on [entry severity, sex, age, BMI, COPD
condition, fibrosis condition] fitted on pilot rows whose fixed entry severity lies in the window; (2) for every
candidate offset d, retirement fractions f = default + d (default fast/medium/slow = 0.80/0.55/0.25); replay the
generator's own patient draws (exactly as _entry_severity does: f_i = f[class] + N(0, 0.05) clamped to [0, 0.95],
left/right severity = max(0.05, initial*(1 - f_i)) rounded to 3 dp) and predict wean <=> predicted PaO2 >= 70;
(3) choose d whose predicted success on the full-run seeds is closest to the target. Reports the rehearsal prediction
too. Window default: severities within 0.10 of the empirical 50% boundary of the pilot (at least 4 grid levels)."""
import argparse, importlib.machinery, importlib.util, json, os, random, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
DEFAULT = {'fast': 0.80, 'medium': 0.55, 'slow': 0.25}
COLS = ['sev', 'sex', 'age', 'bmi', 'pulse_copd_condition', 'pulse_fibrosis_condition']

def load_gen():
    path = os.path.join(REPO, 'simulations', 'generate_labeled_dataset.py')
    loader = importlib.machinery.SourceFileLoader('gen_cal', path)
    spec = importlib.util.spec_from_loader('gen_cal', loader); m = importlib.util.module_from_spec(spec); loader.exec_module(m)
    return m

def replay(G, seed, n):
    """Per patient: class, initial L/R, the N(0,0.05) draw, sex, age, BMI, COPD, fibrosis."""
    rows = []
    for i in range(n):
        random.seed(seed + i); np.random.seed(seed + i)
        p = G.generate_patient_profile(f'VV_{i+1:04d}', pulse_valid=True)
        z = random.gauss(0, 0.05)                          # the single draw inside _entry_severity
        rows.append((p.recovery_rate, p.initial_ards_severity_left, p.initial_ards_severity_right, z,
                     1 if p.sex == 'male' else 0, p.age, p.weight / (p.height / 100) ** 2,
                     int(p.has_copd), int(p.has_pulmonary_fibrosis)))
    return pd.DataFrame(rows, columns=['cls', 'L0', 'R0', 'z', 'sex', 'age', 'bmi', 'pulse_copd_condition', 'pulse_fibrosis_condition'])

def entry_sev(df, retire):
    f = df.cls.map(retire).values + df.z.values
    f = np.clip(f, 0.0, 0.95)
    L = np.round(np.maximum(0.05, df.L0.values * (1 - f)), 3); R = np.round(np.maximum(0.05, df.R0.values * (1 - f)), 3)
    return (L + R) / 2

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot', required=True); ap.add_argument('--target', type=float, default=0.79)
    ap.add_argument('--window', default=None); ap.add_argument('--out', default=None)
    ap.add_argument('--full-seed', type=int, default=20261010); ap.add_argument('--full-n', type=int, default=5000)
    ap.add_argument('--reh-seed', type=int, default=777); ap.add_argument('--reh-n', type=int, default=200)
    a = ap.parse_args()
    d = pd.read_csv(a.pilot); d['sev'] = pd.to_numeric(d.entry_severity_override); d['bmi'] = d.weight / (d.height / 100) ** 2
    by = d.groupby('sev').weaning_success.mean()
    if a.window:
        lo, hi = (float(x) for x in a.window.split(','))
    else:
        cross = by.index[np.argmin(np.abs(by.values - 0.5))]
        lv = sorted(by.index); k = lv.index(cross)
        sel = [s for s in lv if abs(s - cross) <= 0.10 + 1e-9]
        while len(sel) < 4 and len(sel) < len(lv):
            cand = [s for s in lv if s not in sel]; sel.append(min(cand, key=lambda s: abs(s - cross)))
        lo, hi = min(sel), max(sel)
    b = d[d.sev.between(lo - 1e-9, hi + 1e-9)]
    X = np.column_stack([np.ones(len(b))] + [b[c].astype(float) for c in COLS]); y = b.trial_120min_pao2.values
    beta, *_ = np.linalg.lstsq(X, y, rcond=None); res = y - X @ beta
    r2 = 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum(); sd = res.std(ddof=X.shape[1])
    rule_acc = float(((X @ beta >= 70) == (b.weaning_success.values == 1)).mean())
    G = load_gen()
    full = replay(G, a.full_seed, a.full_n); reh = replay(G, a.reh_seed, a.reh_n)
    def pred(df, retire):
        Xp = np.column_stack([np.ones(len(df)), entry_sev(df, retire)] + [df[c].astype(float) for c in COLS[1:]])
        return float((Xp @ beta >= 70).mean())
    grid = []
    for off in np.round(np.arange(-0.40, 0.1501, 0.005), 3):
        r = {k: round(v + off, 3) for k, v in DEFAULT.items()}
        grid.append({'offset': float(off), 'retire': r, 'pred_full': pred(full, r)})
    best = min(grid, key=lambda g: (abs(g['pred_full'] - a.target), abs(g['offset'])))
    preds = [g['pred_full'] for g in grid]
    reachable = min(preds) <= a.target <= max(preds)
    at_edge = best['offset'] in (grid[0]['offset'], grid[-1]['offset'])
    out = {'pilot': a.pilot, 'pilot_success_by_severity': {f'{k:.2f}': float(v) for k, v in by.items()},
           'target_reachable_in_scan': bool(reachable), 'best_at_scan_edge': bool(at_edge),
           'pred_range_full_in_scan': [float(min(preds)), float(max(preds))],
           'window': [lo, hi], 'n_fit': int(len(b)), 'ols_coef': dict(zip(['intercept'] + COLS, map(float, beta))),
           'ols_r2': float(r2), 'ols_resid_sd': float(sd), 'rule_accuracy_in_window': rule_acc, 'target': a.target,
           'chosen_offset': best['offset'], 'chosen_retire': best['retire'],
           'pred_success_full': best['pred_full'], 'pred_success_rehearsal': pred(reh, best['retire']),
           'pred_success_full_default_retire': pred(full, DEFAULT), 'grid': grid}
    p = a.out or os.path.join(HERE, 'calibration_' + os.path.splitext(os.path.basename(a.pilot))[0] + '.json')
    json.dump(out, open(p, 'w'), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'grid'}, indent=1)); print('written', p)
    if not reachable or at_edge or abs(best['pred_full'] - a.target) > 0.01:
        print(f"WARNING: target {a.target} not matched inside the scan (predicted range "
              f"{min(preds):.3f}-{max(preds):.3f}; best offset {best['offset']}{' at the scan edge' if at_edge else ''}). "
              "Do not use this offset without checking the outcome model (see calibrate_v21_stratified.py).")
        sys.exit(2)

if __name__ == '__main__':
    main()
