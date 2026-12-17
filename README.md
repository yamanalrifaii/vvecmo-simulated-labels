# Hidden defects and engine-version effects in simulator-generated labels

Code and data for *Hidden defects and engine-version effects in simulator-generated labels for machine learning: a case
study in VV-ECMO weaning prediction* (El Rifai, Turky, Amira). All data are simulated with the Pulse Physiology Engine.

## Setup

```
pip install -r requirements.txt                 # Python 3.12
gunzip -k data/*.csv.gz data/v3/*.csv.gz        # full datasets; each CSV's sha256 is in its manifest
```

The analyses run on the stored data. Regenerating data needs Pulse with Python bindings: release 4.3.2 for v1 to v2.2
and the bridge run, 4.4.0 for the v3 arms (build steps in `vastai/setup_vastai*.sh`). Run scripts from the repository
root; each writes a JSON next to itself, and the stored JSONs hold the values reported in the paper.

## Datasets

| File (`data/`) | Dataset |
|---|---|
| `vv_ecmo_pulse_5000.csv.gz` | v1 (defective; cannot be regenerated from the archived code) |
| `vv_ecmo_pulse_v2_5000.csv.gz` | v2 (superseded) |
| `vv_ecmo_pulse_v22_5000.csv.gz` | v2.2, dataset of record (Pulse 4.3.2) |
| `v3/vv_ecmo_v22e_5000.csv.gz` | Bridge run (Pulse 4.3.2, v3 protocol) |
| `v3/vv_ecmo_v3_spont_5000.csv.gz` | v3 spontaneous (Pulse 4.4.0) |
| `v3/vv_ecmo_v3_vent_5000.csv.gz` | v3 ventilated, fixed pressure |
| `v3/vv_ecmo_v3_ventpct_5000.csv.gz` | v3 ventilated, pressure per patient |
| `v3/vv_ecmo_v3_ventpctbmr_5000.csv.gz` | v3 PBW-metabolism arm |
| `defects/coded/` | Planted-defect runs R01 to R16, with scores |

Pilots are in `data/` and `data/v3/`; data cards in `data/cards/`.

## Code

| Path | Contents |
|---|---|
| `simulations/` | Generators: `generate_labeled_dataset.py` (v2.2), `generate_v3*.py` with `run_v3.py` (v3), `*_v22_v3protocol.py` (bridge run), earlier versions (`.bak-v1`, `.v2_*`, `.v21_*`) |
| `vastai/` | Drivers for v1 to v2.2 (`generate_parallel*.py`) and Pulse build scripts |
| `experiments/v2/evidence/` | v1 defects F1 to F3 and residual F2, v2.2 checks, Fig. 2 |
| `experiments/v2_experiments.py` | Evaluation on v2.2 (`--data data/vv_ecmo_pulse_v22_5000.csv --out experiments/v22`) |
| `experiments/v3/` | Pulse 4.4.0 probes and checks, analysis, evaluation, engine comparison, recalibration; pre-specified rules in `probe/PHASE0_REPORT.md` and `eval/EVAL_PLAN.md` |
| `experiments/defects/` | Planted-defect test: plan, hook, frozen scorer, hashes, key, blind and unblinded results |

## Paper results

| Result | Script |
|---|---|
| Defects F1 to F3, Fig. 2 | `experiments/v2/evidence/f1_*.py`, `f2_*.py`, `f3_*.py`, `figures/fig_failures_before_after_v22.py` |
| Pulse 4.4.0 findings | `experiments/v3/probe/`, `experiments/v3/checks/`, `experiments/v3/evidence/check_full_v3.py` |
| Planted defects (Table 3) | `experiments/defects/score_coded.py`, `analyze_unblinded.py` |
| Configurations (Table 4, Fig. 3) | `experiments/v3/analysis/v3_first_analysis.py`, `experiments/v3/eval/configs_runb.py`, `configs_runc.py`, `figures/fig_paper2.py` |
| Engine against protocol, rank agreement | `experiments/v3/eval/v22e_full_reading.py`, `rank_agreement.py`, `rank_agreement_detail.py` |
| Evaluation (Table 5) | `experiments/v2_experiments.py`, `experiments/v3/eval/v3_experiments.py`, `collect_eval.py` |
| Recalibration | `experiments/v3/eval/recal_curve.py`, `recal_rule_tests.py` |
| Patient characteristics | `experiments/v3/eval/patient_characteristics.py` |

Regeneration commands are in the docstrings of `vastai/generate_parallel_v2.py`, `simulations/run_v3.py` and
`simulations/run_v22_v3protocol.py`; every manifest records the arguments and the sha256 of the code that produced it.

## License

MIT (see `LICENSE`).
