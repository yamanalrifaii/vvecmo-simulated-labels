"""v2.1 calibration check: a COPD-stratified outcome model next to the linear v2 model.

  python3 experiments/v2/evidence/calibrate_v21_stratified.py --pilot data/pilot_grid_v21.csv [--target 0.79]

Why: in the v2.1 pilot, COPD patients' off-sweep PaO2 plateaus at ~68-70 mmHg for entry severities 0.05-0.20
(just under the 70 mmHg label threshold), while non-COPD PaO2 falls with severity. The v2 method
(calibrate_entry_retire.py: one linear OLS fitted on a window around the 50% boundary) cannot represent that
plateau. This script (1) cross-validates both outcome models on the whole pilot, (2) replays the generator's own
patient draws for the full-run and rehearsal seeds (same replay as calibrate_entry_retire.py) and (3) scans the common
retirement offset, reporting the reachable success range and the offset closest to the target.

Stratified model: per COPD stratum, mean off-sweep PaO2 at each pilot grid severity, interpolated piecewise-linearly in
entry severity (flat beyond the grid ends), plus a per-stratum OLS of the residual on sex, age, BMI and fibrosis.
Success is predicted two ways: the hard rule (predicted PaO2 >= 70, as in v2) and the expected rate
P(PaO2 >= 70) = Phi((pred - 70) / sd), with sd the stratum's cross-validated residual SD. The expected rate is the one
to calibrate on when many patients sit within ~1 mmHg of the threshold."""
import argparse, json, math, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from calibrate_entry_retire import DEFAULT, COLS, load_gen, replay, entry_sev   # noqa: E402

THR = 70.0
COV = ['sex', 'age', 'bmi', 'pulse_fibrosis_condition']
# --cov fibxsev adds a fibrosis x entry-severity term (computed from the severity being predicted). Added after the
# v2.2 pilot showed a severity-dependent fibrosis effect: CV residual of fibrosis patients at 0.25-0.30 went from
# +1.06 to -0.10 mmHg with the same CV accuracy (0.970). 'base' reproduces the v2.1 analysis.
COV_SETS = {'base': COV, 'fibxsev': COV + ['fib_x_sev']}


def _cov(frame, sev):
    """Covariate matrix with intercept; interaction terms use the severity being predicted."""
    cols = [frame['pulse_fibrosis_condition'].values.astype(float) * np.asarray(sev, float) if k == 'fib_x_sev'
            else frame[k].values.astype(float) for k in COV]
    return np.column_stack([np.ones(len(frame))] + cols)


def phi(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, float) / math.sqrt(2.0)))


class Stratified:
    def fit(self, d):
        self.grid, self.curve, self.beta = {}, {}, {}
        for c, g in d.groupby('pulse_copd_condition'):
            m = g.groupby('sev').trial_120min_pao2.mean().sort_index()
            self.grid[c], self.curve[c] = m.index.values.astype(float), m.values
            r = g.trial_120min_pao2.values - np.interp(g.sev.values, self.grid[c], self.curve[c])
            X = _cov(g, g.sev.values)
            self.beta[c], *_ = np.linalg.lstsq(X, r, rcond=None)
        return self

    def predict(self, df, sev):
        out = np.empty(len(df))
        for c in (0, 1):
            i = (df.pulse_copd_condition.values == c)
            X = _cov(df[i], sev[i])
            out[i] = np.interp(sev[i], self.grid[c], self.curve[c]) + X @ self.beta[c]
        return out


class Linear:
    """The v2 method: OLS on COLS fitted on the pilot rows inside the window."""
    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi

    def fit(self, d):
        b = d[d.sev.between(self.lo - 1e-9, self.hi + 1e-9)]
        X = np.column_stack([np.ones(len(b))] + [b[c].astype(float) for c in COLS])
        self.beta, *_ = np.linalg.lstsq(X, b.trial_120min_pao2.values, rcond=None)
        return self

    def predict(self, df, sev):
        X = np.column_stack([np.ones(len(df)), sev] + [df[c].astype(float) for c in COLS[1:]])
        return X @ self.beta


def cv(d, make, k=5, seed=0):
    """Out-of-fold predictions, folds stratified on (severity, COPD)."""
    rng = np.random.default_rng(seed)
    fold = np.empty(len(d), int)
    for _, idx in d.groupby(['sev', 'pulse_copd_condition']).groups.items():
        idx = np.array(list(idx)); rng.shuffle(idx)
        fold[d.index.get_indexer(idx)] = np.arange(len(idx)) % k
    pred = np.empty(len(d))
    for f in range(k):
        tr, te = fold != f, fold == f
        pred[te] = make().fit(d[tr]).predict(d[te], d.sev.values[te])
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pilot', required=True); ap.add_argument('--target', type=float, default=0.79)
    ap.add_argument('--window', default='0.15,0.35', help='window of the linear (v2) model')
    ap.add_argument('--full-seed', type=int, default=20261010); ap.add_argument('--full-n', type=int, default=5000)
    ap.add_argument('--reh-seed', type=int, default=777); ap.add_argument('--reh-n', type=int, default=200)
    ap.add_argument('--out', default=None)
    ap.add_argument('--cov', choices=sorted(COV_SETS), default='base', help="stratified-model covariates (see COV_SETS)")
    a = ap.parse_args()
    global COV
    COV = COV_SETS[a.cov]
    # --pilot may list several pilot CSVs (comma-separated), e.g. the coarse grid plus a fine grid near the boundary.
    d = pd.concat([pd.read_csv(p) for p in a.pilot.split(',')], ignore_index=True).copy()
    d['sev'] = pd.to_numeric(d.entry_severity_override); d['bmi'] = d.weight / (d.height / 100) ** 2
    d = d.reset_index(drop=True)
    y, lab = d.trial_120min_pao2.values, d.weaning_success.values == 1
    lo, hi = (float(x) for x in a.window.split(','))
    models = {'stratified': Stratified, 'linear_v2': lambda: Linear(lo, hi)}

    report = {'pilot': a.pilot, 'cov': a.cov, 'covariates': COV, 'n': int(len(d)), 'observed_success': float(lab.mean()), 'threshold': THR,
              'pilot_by_severity_copd': {}}
    t = d.groupby(['sev', 'pulse_copd_condition']).agg(n=('weaning_success', 'size'),
                                                        pao2_mean=('trial_120min_pao2', 'mean'),
                                                        pao2_sd=('trial_120min_pao2', 'std'),
                                                        success=('weaning_success', 'mean'))
    for (s, c), r in t.iterrows():
        report['pilot_by_severity_copd'][f'{s:.2f}|copd={int(c)}'] = {k: float(v) for k, v in r.items()}

    sd = {}
    for name, make in models.items():
        p = cv(d, make)
        res = y - p
        sub = {}
        for key, m in {'all': np.ones(len(d), bool),
                       'copd_sev<=0.20': (d.pulse_copd_condition.values == 1) & (d.sev.values <= 0.20 + 1e-9),
                       'no_copd_sev<=0.20': (d.pulse_copd_condition.values == 0) & (d.sev.values <= 0.20 + 1e-9),
                       'sev>=0.25': d.sev.values >= 0.25 - 1e-9,
                       # fibrosis enters as one additive term per stratum: check it by severity band
                       'fibrosis_sev<=0.20': (d.pulse_fibrosis_condition.values == 1) & (d.sev.values <= 0.20 + 1e-9),
                       'fibrosis_sev0.25-0.30': (d.pulse_fibrosis_condition.values == 1) & (d.sev.values >= 0.25 - 1e-9)
                                                & (d.sev.values <= 0.30 + 1e-9),
                       'fibrosis_sev>=0.35': (d.pulse_fibrosis_condition.values == 1) & (d.sev.values >= 0.35 - 1e-9)}.items():
            sub[key] = {'n': int(m.sum()), 'rule_accuracy': float(((p[m] >= THR) == lab[m]).mean()),
                        'mean_residual': float(res[m].mean()), 'resid_sd': float(res[m].std(ddof=1)),
                        'observed_success': float(lab[m].mean()), 'pred_success_rule': float((p[m] >= THR).mean())}
        sd[name] = {c: float(res[d.pulse_copd_condition.values == c].std(ddof=1)) for c in (0, 1)}
        sub['resid_sd_by_copd'] = {str(c): v for c, v in sd[name].items()}
        sub['pred_success_expected_all'] = float(np.mean(phi((p - THR) / np.where(d.pulse_copd_condition.values == 1, sd[name][1], sd[name][0]))))
        report[f'cv_{name}'] = sub

    G = load_gen()
    full = replay(G, a.full_seed, a.full_n); reh = replay(G, a.reh_seed, a.reh_n)
    report['replay_full'] = {'n': int(len(full)), 'copd_share': float(full.pulse_copd_condition.mean()),
                             'fibrosis_share': float(full.pulse_fibrosis_condition.mean()),
                             'class_share': {k: float(v) for k, v in full.cls.value_counts(normalize=True).items()}}
    fitted = {name: make().fit(d) for name, make in models.items()}

    def rates(df, retire, name):
        sev = entry_sev(df, retire); p = fitted[name].predict(df, sev)
        s = np.where(df.pulse_copd_condition.values == 1, sd[name][1], sd[name][0])
        e = phi((p - THR) / s)
        c = df.pulse_copd_condition.values == 1
        return {'rule': float((p >= THR).mean()), 'expected': float(e.mean()),
                'expected_copd': float(e[c].mean()), 'expected_no_copd': float(e[~c].mean()),
                'sev_median': float(np.median(sev)), 'sev_q25': float(np.quantile(sev, .25)),
                'sev_q75': float(np.quantile(sev, .75)), 'share_sev_le_0.20': float((sev <= 0.20 + 1e-9).mean())}

    # Scan the whole feasible range: f = default + offset is clamped to [0, 0.95] per patient after
    # the noise draw, so offsets below -0.80 or above +0.70 change nothing further. The v2 window
    # (-0.40..+0.15) is reported separately for comparison.
    scan = []
    for off in np.round(np.arange(-0.80, 0.7001, 0.005), 3):
        r = {k: round(v + off, 3) for k, v in DEFAULT.items()}
        scan.append({'offset': float(off), 'retire': r, 'stratified': rates(full, r, 'stratified'),
                     'linear_v2': rates(full, r, 'linear_v2')})
    exp = [s['stratified']['expected'] for s in scan]
    in_v2_window = [s['stratified']['expected'] for s in scan if -0.40 - 1e-9 <= s['offset'] <= 0.15 + 1e-9]
    best = min(scan, key=lambda s: (abs(s['stratified']['expected'] - a.target), abs(s['offset'])))
    lin_best = min(scan, key=lambda s: (abs(s['linear_v2']['rule'] - a.target), abs(s['offset'])))
    at = lambda off: next(s for s in scan if abs(s['offset'] - off) < 1e-9)
    report.update({
        'target': a.target,
        'stratified_expected_range_full': [float(min(exp)), float(max(exp))],
        'stratified_expected_range_full_in_v2_window_-0.40_+0.15': [float(min(in_v2_window)), float(max(in_v2_window))],
        'target_reachable': bool(min(exp) <= a.target <= max(exp)),
        'target_reachable_in_v2_window': bool(min(in_v2_window) <= a.target <= max(in_v2_window)),
        'closest_offset': best['offset'], 'closest_retire': best['retire'], 'at_closest': best,
        'closest_at_scan_edge': best['offset'] in (scan[0]['offset'], scan[-1]['offset']),
        'at_closest_rehearsal': {'stratified': rates(reh, best['retire'], 'stratified')},
        'at_default_offset_0': at(0.0),
        'at_v2_offset_-0.235': at(-0.235),
        'linear_v2_choice': {'offset': lin_best['offset'], 'retire': lin_best['retire'],
                             'linear_rule': lin_best['linear_v2']['rule'],
                             'stratified_expected_there': lin_best['stratified']['expected']},
        'scan': scan})
    out = a.out or os.path.join(HERE, 'calibration_' + os.path.splitext(os.path.basename(a.pilot))[0] + '_stratified.json')
    json.dump(report, open(out, 'w'), indent=1)
    show = {k: v for k, v in report.items() if k not in ('scan', 'pilot_by_severity_copd')}
    print(json.dumps(show, indent=1)); print('written', out)


if __name__ == '__main__':
    main()
