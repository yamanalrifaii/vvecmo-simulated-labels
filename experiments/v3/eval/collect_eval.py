#!/usr/bin/env python3
"""
Collects the v3 evaluation outputs into one file for Paper 2's facts sheet (reads only; no fitting).
Inputs: experiments/v3/eval/<arm>_<reading>[_noprefail]/ (v3_experiments.py), transport*/, vent_label_drivers.json;
Paper 1's v2.2 values from experiments/v22/ (the same code on v2.2) for side-by-side columns.
Output: experiments/v3/eval/eval_summary.json (+ .stdout via tee)
Usage (repo root): backend/.venv/bin/python -I experiments/v3/eval/collect_eval.py | tee experiments/v3/eval/eval_summary.stdout
"""
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
RUNS = {'v2.2 (Paper 1)': os.path.join(ROOT, 'experiments', 'v22'),
        'v3 spontaneous': os.path.join(HERE, 'spontaneous_med'), 'v3 ventilated': os.path.join(HERE, 'ventilated_med'),
        'v3 ventilated, per-patient pressure': os.path.join(HERE, 'ventilated_pct_med'),
        'v3 ventilated, metabolic rate from PBW': os.path.join(HERE, 'ventilated_pctbmr_med')}   # run C, added 2026-11-17
SENS = ['spontaneous_last', 'spontaneous_med_noprefail', 'ventilated_last', 'ventilated_med_noprefail',
        'ventilated_pct_last', 'ventilated_pct_med_noprefail', 'ventilated_pctbmr_last', 'ventilated_pctbmr_med_noprefail']


def rd(x, n=4):
    return None if x is None else round(float(x), n)


def run_summary(d, v3=True):
    s = {}
    e2 = pd.read_csv(os.path.join(d, 'e2_signal_location.csv')).set_index('feature_set')
    s['e2'] = {k: dict(rho0=r.auc_rho0, rho004_mean=r.auc_rho004_mean, rho004_sd=r.auc_rho004_sd) for k, r in e2.iterrows()}
    e3 = pd.read_csv(os.path.join(d, 'e3_reserve_band.csv')).set_index('rho')
    s['e3'] = {str(k): dict(mean=r.cv_auc_mean, sd=r.cv_auc_sd, vs_clean=r.auc_vs_clean_labels) for k, r in e3.iterrows()}
    e4 = pd.read_csv(os.path.join(d, 'e4_noise_sweep.csv'))
    s['e4'] = {f'lam{r.lam:g}_rho{r.rho:g}': dict(mean=r.cv_auc_mean, sd=r.cv_auc_sd) for r in e4.itertuples()}
    e5 = pd.read_csv(os.path.join(d, 'e5_model_comparison.csv'))
    s['e5'] = {r.model: dict(auc=r.auc, p=r.delong_p_vs_lr, brier=r.brier, seed_mean=r.seed_mean, seed_sd=r.seed_sd)
               for r in e5.itertuples()}
    s['e6'] = json.load(open(os.path.join(d, 'e6_headline.json')))
    e7 = pd.read_csv(os.path.join(d, 'e7_ablation.csv'))
    s['e7'] = {f'{r.ards_descriptor}_rho{r.rho:g}': dict(demo=r.demographics_only, plus=r.plus_trial_response, delta=r.delta)
               for r in e7.itertuples()}
    e8 = pd.read_csv(os.path.join(d, 'e8_boundary.csv'))
    s['e8'] = {f'rho{r.rho:g} | {r.boundary}': dict(held_out=r.held_out_auc, p=r.delong_p_vs_deployed,
                                                    seed_mean=r.seed_mean, seed_sd=r.seed_sd) for r in e8.itertuples()}
    if v3:
        e1 = pd.read_csv(os.path.join(d, 'e1_failure_budget.csv'))
        s['e1'] = e1.to_dict(orient='records')
        nb = pd.read_csv(os.path.join(d, 'noise_by_block.csv'))
        s['noise_by_block_rho0'] = {f'{r.set} | lam{r.lam:g}': dict(mean=rd(r.cv_auc_mean), sd=rd(r.cv_auc_sd))
                                    for r in nb[nb.rho == 0].itertuples()}
        s['perfect_ranker'] = json.load(open(os.path.join(d, 'perfect_ranker.json')))
        c2 = json.load(open(os.path.join(d, 'c2_v3.json')))
        s['c2'] = c2
        p = os.path.join(d, 'reserve_v3.json')
        if os.path.exists(p):
            rv = json.load(open(p))['results']
            s['reserve'] = {k: (dict(infeasible=True, max_flip_probability=v['info']['max_flip_probability'])
                                if v.get('infeasible') else
                                {m: dict(mean=rd(v['summary'][m]['mean']), sd=rd(v['summary'][m]['sd']),
                                         min=rd(v['summary'][m]['min']), max=rd(v['summary'][m]['max']))
                                 for m in ('model_cv_auc_flipped', 'perfect_ranker_blind', 'oracle_margin_auc',
                                           'model_minus_oracle', 'model_minus_blind', 'model_cv_auc_clean',
                                           'affine_residual', 'n_flips')})
                            for k, v in rv.items()}
    return s


def main():
    out = {}
    for nm, d in RUNS.items():
        out[nm] = run_summary(d, v3=nm != 'v2.2 (Paper 1)')
    out['sensitivity'] = {}
    for nm in SENS:
        d = os.path.join(HERE, nm)
        e2 = pd.read_csv(os.path.join(d, 'e2_signal_location.csv')).set_index('feature_set')
        nb = pd.read_csv(os.path.join(d, 'noise_by_block.csv'))
        dl = nb[(nb.set == 'sweep-step deltas only (7)') & (nb.rho == 0)].set_index('lam').cv_auc_mean
        e8 = pd.read_csv(os.path.join(d, 'e8_boundary.csv'))
        c2 = json.load(open(os.path.join(d, 'c2_v3.json')))
        e6 = json.load(open(os.path.join(d, 'e6_headline.json')))
        out['sensitivity'][nm] = dict(
            n=e6['n_train'] + e6['n_test'], deployed_rho0=e2.loc['Deployed set (29)', 'auc_rho0'],
            deployed_rho004=e2.loc['Deployed set (29)', 'auc_rho004_mean'], demographics_rho0=e2.loc['Demographics only', 'auc_rho0'],
            deltas_rho0=e2.loc['Sweep-step response deltas only', 'auc_rho0'], deltas_lam1=rd(dl.loc[1.0]),
            heldout_seed3010=e6['auc'], best_single=c2['best_single_observed_reading'],
            best_single_auc=rd(c2['uni_auc.' + c2['best_single_observed_reading']]),
            e8_rho0={r.boundary: dict(held_out=r.held_out_auc, p=r.delong_p_vs_deployed) for r in e8[e8.rho == 0].itertuples()})
    for tag in ('transport', 'transport_last'):
        out[tag] = json.load(open(os.path.join(HERE, tag, 'e9_transport.json')))
    out['vent_label_drivers_POST_HOC'] = json.load(open(os.path.join(HERE, 'vent_label_drivers.json')))
    json.dump(out, open(os.path.join(HERE, 'eval_summary.json'), 'w'), indent=1, default=str)

    # side-by-side print of the headline rows
    rows = []
    for nm in RUNS:
        s = out[nm]
        e2, e4, e5 = s['e2'], s['e4'], s['e5']
        rows.append({'dataset': nm, 'deployed rho0': e2['Deployed set (29)']['rho0'],
                     'deployed rho.04': f"{e2['Deployed set (29)']['rho004_mean']} +/- {e2['Deployed set (29)']['rho004_sd']}",
                     'demographics rho0': e2['Demographics only']['rho0'], 'deltas rho0': e2['Sweep-step response deltas only']['rho0'],
                     'deployed lam1': e4['lam1_rho0']['mean'], 'held-out 3010': s['e6']['auc'],
                     'LR 20-seed held-out': f"{e5['Logistic reg. (deployed)']['seed_mean']} +/- {e5['Logistic reg. (deployed)']['seed_sd']}"})
    print(pd.DataFrame(rows).to_string(index=False))
    print('\nsensitivity\n', pd.DataFrame(out['sensitivity']).T.drop(columns='e8_rho0').to_string())


if __name__ == '__main__':
    main()
