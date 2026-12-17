#!/usr/bin/env python3
"""
v2.2 FdO2 -> PaCO2 cross-effect (actuator separation), stored data only.

Clinical expectation (cited, not computed here): reducing FdO2 has no effect on membrane CO2 clearance (collins2023,
Table 2; at the device level), and PaCO2 was unaffected when FiO2ECMO was reduced to 40% in ten ventilated patients
(schmidt2013). In the generator the outlet PCO2 ignores FdO2 by construction (Eq. (1): outlet PCO2 = PvCO2 - s(PvCO2 -
35), s = sweep / 4 L/min; at full sweep s = 1, so 35 mmHg), so any systemic PaCO2 shift during the FdO2 wean comes from
the engine (native lung, chemoreflex, blood gas chemistry), not from the device prescription.

Readings (sweep 4 L/min, flow 4.0 L/min throughout; one reading 5 min after each FdO2 change):
  bf_4_0L (FdO2 1.0) -> fdo2_80pct (0.8) -> fdo2_60pct (0.6) -> fdo2_40pct (0.4) -> fdo2_21pct (0.21)
Settling of these 5-min readings cannot be tested from stored data (one reading per setting; see v22_settling.py).

Sections
  D   device level: prescribed outlet PCO2 (rx_pco2) and engine venous CO2 content at each FdO2 step
  S   systemic: PaCO2, RR, pH change from full support to each FdO2 step, per step increments, sign shares
  C   comparison: the FdO2-wean PaCO2 shift next to the first sweep step (+0.43 in FACTS), the full sweep-off response,
      and the lambda-1 PaCO2 measurement-error SD (CLIA-based sigma_1 of experiments/v2_experiments.py)
  A   is the FdO2-wean PaCO2 shift informative about the label? (univariate AUC, Spearman with entry severity)

Output: experiments/v2/evidence/v22_fdo2_paco2.json (stdout saved as v22_fdo2_paco2.stdout).
Run:    backend/.venv/bin/python -B experiments/v2/evidence/v22_fdo2_paco2.py | tee experiments/v2/evidence/v22_fdo2_paco2.stdout
Read-only with respect to the project except for the JSON it writes.
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
SCRIPT = 'experiments/v2/evidence/v22_fdo2_paco2.py'
OUT_JSON = 'experiments/v2/evidence/v22_fdo2_paco2.json'
CSV = 'data/vv_ecmo_pulse_v22_5000.csv'
MANIFEST = 'data/vv_ecmo_pulse_v22_5000.manifest.json'
FDO2 = [('bf_4_0L', 1.0), ('fdo2_80pct', 0.8), ('fdo2_60pct', 0.6), ('fdo2_40pct', 0.4), ('fdo2_21pct', 0.21)]


def P(rel):
    return os.path.join(ROOT, rel)


def sha(rel):
    h = hashlib.sha256()
    with open(P(rel), 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def nat(o):
    if isinstance(o, dict):
        return {str(k): nat(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [nat(v) for v in o]
    if isinstance(o, np.ndarray):
        return nat(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    return o


def desc(x):
    x = np.asarray(x, float)
    return dict(n=int(len(x)), median=float(np.median(x)), q25=float(np.quantile(x, .25)),
                q75=float(np.quantile(x, .75)), min=float(x.min()), max=float(x.max()),
                share_pos=float((x > 0).mean()), share_neg=float((x < 0).mean()))


def main():
    man = json.load(open(P(MANIFEST)))
    assert sha(CSV) == man['output_sha256']
    d = pd.read_csv(P(CSV))
    y = d.weaning_success.astype(int).values
    J = dict(script=SCRIPT, dataset=CSV, dataset_sha256=man['output_sha256'],
             readings=[dict(column_prefix=k, fdo2=f) for k, f in FDO2])

    # D: device level
    D = {}
    for k, f in FDO2:
        if f'{k}_fdo2' in d:
            assert np.allclose(d[f'{k}_fdo2'], f), k
        D[k] = dict(fdo2=f, rx_pco2=desc(d[f'{k}_rx_pco2']), max_abs_rx_pco2_minus_35=float((d[f'{k}_rx_pco2'] - 35).abs().max()),
                    ven_co2_conc=desc(d[f'{k}_ven_co2_conc']), art_co2_conc=desc(d[f'{k}_art_co2_conc']),
                    rx_po2=desc(d[f'{k}_rx_po2']))
    D['ven_co2_conc_change_full_to_021'] = desc(d.fdo2_21pct_ven_co2_conc - d.bf_4_0L_ven_co2_conc)
    J['D_device'] = D

    # S: systemic
    S = {}
    for v in ('paco2', 'rr', 'ph', 'pao2', 'hr'):
        base = d[f'bf_4_0L_{v}']
        row = {f'{k}_minus_full': desc(d[f'{k}_{v}'] - base) for k, _ in FDO2[1:]}
        row['per_step'] = {f'{FDO2[i][0]}->{FDO2[i + 1][0]}': desc(d[f'{FDO2[i + 1][0]}_{v}'] - d[f'{FDO2[i][0]}_{v}'])
                           for i in range(len(FDO2) - 1)}
        row['medians'] = {k: float(d[f'{k}_{v}'].median()) for k, _ in FDO2}
        S[v] = row
    inc = np.stack([d[f'{FDO2[i + 1][0]}_paco2'].values - d[f'{FDO2[i][0]}_paco2'].values for i in range(len(FDO2) - 1)], 1)
    S['paco2_monotone_rise_all_steps'] = float((inc > 0).all(axis=1).mean())
    S['paco2_rise_every_step_share'] = {f'step{i + 1}': float((inc[:, i] > 0).mean()) for i in range(inc.shape[1])}
    J['S_systemic'] = S

    # C: comparison
    fd = (d.fdo2_21pct_paco2 - d.bf_4_0L_paco2).values
    fd40 = (d.fdo2_40pct_paco2 - d.bf_4_0L_paco2).values
    sw1 = (d.sg_75pct_paco2 - d.fdo2_21pct_paco2).values
    swoff = (d.sg_0pct_paco2 - d.fdo2_21pct_paco2).values
    sig = np.maximum(5.0, 0.08 * d.fdo2_21pct_paco2.abs().values) / 1.96   # = v2_experiments.sigma1('paco2', x)
    C = dict(fdo2_wean_full_to_021=desc(fd), fdo2_full_to_040=desc(fd40), first_sweep_step=desc(sw1),
             full_sweep_to_off_5min=desc(swoff),
             ratio_fdo2_wean_to_first_sweep_step=desc(np.abs(fd) / np.abs(sw1)),
             share_abs_fdo2_wean_gt_first_sweep_step=float((np.abs(fd) > np.abs(sw1)).mean()),
             ratio_fdo2_wean_to_sweep_off=desc(np.abs(fd) / np.abs(swoff)),
             paco2_sigma1_lambda1=desc(sig), fdo2_wean_over_sigma1=desc(np.abs(fd) / sig))
    J['C_comparison'] = C

    # A: is it informative?
    sev = d.entry_ards_severity.values
    A = dict(auc_fdo2_wean_paco2_change=float(roc_auc_score(y, fd)),
             auc_fdo2_wean_paco2_change_oriented=float(max(roc_auc_score(y, fd), 1 - roc_auc_score(y, fd))),
             spearman_with_entry_severity=float(stats.spearmanr(fd, sev).correlation),
             median_by_label={'wean': float(np.median(fd[y == 1])), 'fail': float(np.median(fd[y == 0]))},
             by_copd={'copd': desc(fd[d.has_copd.values == 1]), 'no_copd': desc(fd[d.has_copd.values == 0])})
    J['A_informative'] = A

    # T: context for reading the first FdO2 step. The full-support reading is taken 5 min after ECMO attachment,
    # so a rise at the first FdO2 step may be continued settling after attachment rather than an FdO2 effect.
    att = (d.bf_4_0L_paco2 - d.baseline_paco2).values
    first = (d.fdo2_80pct_paco2 - d.bf_4_0L_paco2).values
    T = dict(attach_change={v: desc(d[f'bf_4_0L_{v}'] - d[f'baseline_{v}']) for v in ('paco2', 'rr', 'pao2', 'hr', 'ph')},
             spearman_attach_paco2_change_vs_first_fdo2_step=float(stats.spearmanr(att, first).correlation),
             note='bf_4_0L is read 5 min after attach_ecmo; stored data cannot separate an FdO2 effect from '
                  'continued settling after attachment')
    J['T_attachment_context'] = T

    with open(P(OUT_JSON), 'w') as f:
        json.dump(nat(J), f, indent=1)

    print('D device level (FdO2 wean at full sweep):')
    for k, f in FDO2:
        r = D[k]
        print(f"   FdO2 {f:4.2f}  rx_pco2 median {r['rx_pco2']['median']:.4f} (max |rx - 35| {r['max_abs_rx_pco2_minus_35']:.2e})"
              f"  ven CO2 conc median {r['ven_co2_conc']['median']:.5f}  rx_po2 median {r['rx_po2']['median']:.1f}")
    vc = D['ven_co2_conc_change_full_to_021']
    print(f"   venous CO2 content change FdO2 1.0 -> 0.21: median {vc['median']:+.6f} mg/mL [{vc['q25']:+.6f}, {vc['q75']:+.6f}]")
    print('\nS systemic change from full support (FdO2 1.0): median [IQR] (range); share rising')
    for v in ('paco2', 'rr', 'ph', 'pao2', 'hr'):
        for k, _ in FDO2[1:]:
            r = S[v][f'{k}_minus_full']
            print(f"   {v:6s} {k:11s} {r['median']:+8.3f} [{r['q25']:+.3f}, {r['q75']:+.3f}] ({r['min']:+.3f}..{r['max']:+.3f}); rises {r['share_pos']:.4f}")
        print(f"   {v:6s} per step medians: " + ', '.join(f"{s}: {r['median']:+.3f} (rise {r['share_pos']:.3f})" for s, r in S[v]['per_step'].items()))
    print(f"   PaCO2 rises at every FdO2 step in {S['paco2_monotone_rise_all_steps']:.4f} of patients")
    print('\nC comparison (PaCO2, mmHg):')
    for k in ('fdo2_wean_full_to_021', 'fdo2_full_to_040', 'first_sweep_step', 'full_sweep_to_off_5min',
              'ratio_fdo2_wean_to_first_sweep_step', 'paco2_sigma1_lambda1', 'fdo2_wean_over_sigma1'):
        r = C[k]
        print(f"   {k:38s} median {r['median']:+.3f} [{r['q25']:+.3f}, {r['q75']:+.3f}] ({r['min']:+.3f}..{r['max']:+.3f})")
    print(f"   |FdO2-wean shift| > |first sweep step| in {C['share_abs_fdo2_wean_gt_first_sweep_step']:.4f} of patients")
    print('\nA informative?', json.dumps(nat({k: v for k, v in A.items() if k != 'by_copd'})))
    print('   by COPD:', json.dumps(nat({k: {kk: v[kk] for kk in ('n', 'median', 'q25', 'q75')} for k, v in A['by_copd'].items()})))
    print('\nT attachment context (baseline -> full support, 5 min after attach): ' +
          ', '.join(f"{v} {r['median']:+.3f} [{r['q25']:+.3f}, {r['q75']:+.3f}]" for v, r in T['attach_change'].items()))
    print(f"   Spearman(attach PaCO2 change, first FdO2 step PaCO2 change) {T['spearman_attach_paco2_change_vs_first_fdo2_step']:+.3f}")
    print(f'\nwrote {OUT_JSON}')


if __name__ == '__main__':
    main()
