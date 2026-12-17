# Data card: VV-ECMO weaning datasets v3 (Pulse 4.4.0 ECMO device, three configurations)

**Files:** `data/v3/vv_ecmo_v3_spont_5000.csv` (spontaneous arm), `data/v3/vv_ecmo_v3_vent_5000.csv` (ventilated arm,
one inspiratory pressure for all) and `data/v3/vv_ecmo_v3_ventpct_5000.csv` (ventilated, pressure set per patient; added
2026-11-03)

**Status (updated 2026-11-04):** datasets of the second paper (draft in `paper/v3/`). They are not the methods paper's
data: that paper stays on v2.2 (`DATA_CARD_v2_2.md`). Done: first analysis (`experiments/v3/analysis/FIRST_ANALYSIS.md`)
and the model-based evaluation of Paper 1 on all three (`experiments/v3/eval/eval_summary.json`). Running or planned
(reviewer round, `experiments/v3/probe/PHASE0_REPORT.md` "Reviewer round (2026-11-04)"): A, ventilated pilot at FiO2
0.30; B, Pulse 4.3.2 with the v3 protocol (pilot, then a full run); C, the per-patient-pressure arm with the metabolic
rate from predicted body weight (full run). Run C is done (2026-11-08): `data/v3/vv_ecmo_v3_ventpctbmr_5000.csv` (sha256 `68dcd9d597f318db6661d04f9fca127c3a92d01574e2b8b45e44c677aa985462`,
4,971 rows + 29 initialisation failures; success 0.962 on the 4,950 patients initialised in all four v3 configurations;
reading in `experiments/v3/eval/bmr_full_reading.json`: rules M1 and S1). Its full description joins this card with
run B.

Every number on this card comes from `experiments/v3/evidence/check_full_v3.py` (output `check_full_v3.json`) unless
another source is named.

## At a glance

| Item | Spontaneous arm | Ventilated arm (one pressure for all) | Ventilated, pressure per patient |
|:--|:--|:--|:--|
| Rows | 4,973 patients, one row per patient | 4,973 patients, one row per patient | 4,973 patients, one row per patient |
| Initialisation failures | 27 (listed in the errors file) | The same 27 patients | The same 27 patients |
| Columns | 609 | 609 (the same columns) | 615 (the same 609 plus 6 ventilator columns) |
| Primary label | `label_elso_sustained`: success 0.9441 (4,695 weans, 278 failures) | `label_elso_sustained`: success 0.6821 (3,392 weans, 1,581 failures) | `label_elso_sustained`: success 0.7438 (3,699 weans, 1,274 failures) |
| CSV sha256 | `1eeb042639610319afd72fa83408b49d6ec0c8d433d679dfaa8766cef346c5d7` | `5610b18eeb563e012460d4a8e8101e25ca17825659adce67e2aefd58ea028aeb` | `426e0e9c6f06e7c25d654ae4514d698d05a41ca8b2a6e8721368f6e2b268f5f4` |
| Manifest | `data/v3/vv_ecmo_v3_spont_5000.manifest.json` | `data/v3/vv_ecmo_v3_vent_5000.manifest.json` | `data/v3/vv_ecmo_v3_ventpct_5000.manifest.json` |
| Errors file | `data/v3/vv_ecmo_v3_spont_5000.errors.csv` (29 entries; VV_0082 and VV_0174 are logged twice, once per session) | `data/v3/vv_ecmo_v3_vent_5000.errors.csv` (27 entries) | `data/v3/vv_ecmo_v3_ventpct_5000.errors.csv` (27 entries) |
| Generated (UTC, box clock) | 2026-10-25 15:11 to 2026-10-26 20:30, two sessions | 2026-10-26 21:13 to 2026-10-28 00:56, one session | 2026-11-01 23:02 to 2026-11-03 13:19, one session |
| Patient gas | FiO2 0.30, spontaneous breathing | Pressure control (PC-AC), FiO2 0.60, circuit 10 + 10 mL | PC-AC with the inspiratory pressure set per patient for 6 mL/kg predicted body weight, FiO2 0.60, circuit 10 + 10 mL |

All three:

| Item | Value |
|:--|:--|
| Engine | Pulse Physiology Engine 4.4.0, tag REL_4_4_0, commit `5e29e5b13710a08cec90874be7d36ecb192ebcda` |
| Patients | The 5,000 v2.2 profiles and entry severities (same seeds, same retire fractions), so rows pair with v2.2 and with each other by `patient_id` |
| Use | Methods research. Not for clinical use |
| Licences | These datasets, their supporting runs and this card: CC BY 4.0. Generator, driver and analysis code: MIT |

## Purpose and status

The data are synthetic. Each row is one simulated adult with ARDS on veno-venous ECMO who goes through an ELSO weaning
trial in the Pulse Physiology Engine. v3 rebuilds the v2.2 generator on Pulse 4.4.0's ECMO device, which models gas
transfer across the oxygenator membrane from the sweep gas flow and its oxygen fraction (FdO2). In v2.2 the generator
prescribed the oxygenator outlet gas itself, because Pulse 4.3.2 had no oxygenator model.

Two arms run the same 5,000 patients through the same protocol: breathing spontaneously on FiO2 0.30, as in v2.2, and
mechanically ventilated on pressure control. The arm is the only difference, so the two files and v2.2 compare patient
by patient. A third configuration (added 2026-11-03) ventilates the same patients with the inspiratory pressure set per
patient for a tidal volume of 6 mL/kg predicted body weight, instead of one pressure for all; it was run to test whether
the fixed setting caused the body-size effect of the ventilated arm (design and pre-specified reading in
PHASE0_REPORT.md, "Ventilated arm, pressure control with the pressure set per patient").

| Version | What it is | Status |
|:--|:--|:--|
| v2.2 | Pulse 4.3.2, prescribed oxygenator outlet gas, spontaneous breathing only | Methods paper's dataset of record (`DATA_CARD_v2_2.md`) |
| v3 smoke run | 8 patients, both arms, laptop | `data/v3/smoke_v3.*`; set the 10-min sweep steps and the sustained rule |
| v3 pilot | 200 patients at fixed severities 0.05–0.40, both arms, plus 50 spontaneous at 0.45 / 0.50; laptop | `data/v3/pilot_grid_v3.*`, `pilot_ext_v3.*`; ventilated arm failed at Pulse's default circuit |
| v3 ventilated re-pilot | The same 200 patients, ventilated, circuit 10 + 10 mL and 25 + 25 mL | `data/v3/pilot_vent_circ10_v3.*`, `pilot_vent_circ25_v3.*` |
| v3 full runs | 5,000 patients per arm | This card |
| Volume-control pilot | 200 pilot patients, volume control at 6 mL/kg PBW (2026-10-31) | `data/v3/pilot_vent_vc6_v3.*`; all 199 weaned, no full run |
| Pressure-per-patient pilot | 200 pilot patients (2026-11-01) | `data/v3/pilot_vent_pct6_v3.*`; 54 failures, passed its gates |
| Pressure per patient, full run | 5,000 patients (2026-11-01 to 11-03) | This card |
| Metabolic pilot | Pressure per patient with the metabolic rate from PBW (2026-11-03) | `data/v3/pilot_vent_pct6_bmrpbw_v3.*`; 8 failures of 198 |
| Circuit 5 + 5 mL pilot | One pressure for all, circuit 5 + 5 mL (2026-11-03) | `data/v3/pilot_vent_circ5_v3.*`; success 0.729 |
| Reviewer round A | One pressure for all at FiO2 0.30 (2026-11-04) | `data/v3/pilot_vent_fio30_v3.*`; success 0.658; PaO2 first in 10 of 68 failures (rule F1) |
| Reviewer round B | Pulse 4.3.2 with the v3 protocol (2026-11-04) | `data/v3/checks_v22e/`, `data/v3/pilot_v22e_v3.*`; full run `data/v3/vv_ecmo_v22e_5000.*` (5,000 rows, sha256 `93e47a93d129675b6ae86467528f839b0dd5d13760db8a75d526f50084015801`): protocol and rule change 14 of 4,973 v2.2 labels, engine plus device 807 (rule E1) |

## How it was generated

| Item | Value |
|:--|:--|
| Engine | Pulse REL_4_4_0, commit `5e29e5b13710a08cec90874be7d36ecb192ebcda`, built from source on the box by `vastai/setup_vastai_v3.sh` (sha256 `3d8622814f3c17e386b505be654905d03ae3d8fe230aa1cf5ac98e7200326499`). All 91 data files that the build generates were byte-identical to the laptop install |
| Local patch | `vastai/local_macos_patch.diff` (sha256 `6ec26abace099804a389502ae6ddbce55294d2e324939b7cc98ceb1e1add3150`): one example program (`HowTo-ExpandedRespiratory.cpp`, `std::jthread` to `std::thread`), applied on both platforms; no engine code |
| Generator | `simulations/generate_v3.py`, sha256 `3b6d6924610729712a727d0464ec801b600f0253da529438d66e609362c262a9`; frozen copy `simulations/generate_v3.v3_3b6d6924.py` |
| Patient code | Profiles and entry severities come from the v2.2 generator, `simulations/generate_labeled_dataset.v22_cad1829b.py` (sha256 `cad1829ba011dbaf03ecbea1ea212eb141ee3e9f41fccd61c39b62e57464e804`) |
| Driver | `simulations/run_v3.py`, sha256 `b1067d98d0377d4d7ca66fc2a94d44a2d086a03398dd469f658c17bc3f8bd344`; frozen copy `simulations/run_v3.v3_b1067d98.py` |
| Seed rule | Base seed 20261010; patient i (0-based) uses `random.seed(20261010+i)` and `np.random.seed(20261010+i)` |
| Entry severity | `--entry-retire 0.37,0.12,-0.18`, v2.2's values (not recalibrated; see below) |
| Machine | vast.ai m:150342, AMD EPYC 7763 (64 cores, 128 threads, cgroup quota about 122.9 CPUs), Ubuntu 24.04.5, GCC 13.3, Python 3.12; manifest platform `Linux-6.8.0-146-generic-x86_64-with-glibc2.39` |
| Pressure-per-patient run | Generator sha256 `fde8280666c1ab414edfd409fc5d62ab5dd61c9c3a3146eda7a5453522d82f65` (frozen copy `simulations/generate_v3.v3_fde82806.py`; with its options off it reproduces generator 3b6d6924 exactly), same driver and patient code; vast.ai m:48881, AMD EPYC 7B12 (64 cores, 128 threads, cgroup quota about 61.4 CPUs), Ubuntu 24.04.5; manifest platform `Linux-7.0.0-38-generic-x86_64-with-glibc2.39` |

Commands, from the manifests (all other options default):

    run_v3.py --arm spontaneous --seed 20261010 --n 5000 --entry-retire 0.37,0.12,-0.18 \
        --out data/v3/vv_ecmo_v3_spont_5000.csv --timeseries-dir data/v3/vv_ecmo_v3_spont_5000_ts \
        --logs-dir data/v3/vv_ecmo_v3_spont_5000_logs --workers 120          # session 1
    (same command) --workers 64 --resume                                      # session 2
    run_v3.py --arm ventilated --seed 20261010 --n 5000 --entry-retire 0.37,0.12,-0.18 \
        --set vent_ypiece_mL=10 --set vent_connection_mL=10 \
        --out data/v3/vv_ecmo_v3_vent_5000.csv --timeseries-dir data/v3/vv_ecmo_v3_vent_5000_ts \
        --logs-dir data/v3/vv_ecmo_v3_vent_5000_logs --workers 64
    run_v3.py --arm ventilated --seed 20261010 --n 5000 --entry-retire 0.37,0.12,-0.18 \
        --set vent_ypiece_mL=10 --set vent_connection_mL=10 --set vent_pc_vt_ml_per_kg_pbw=6 \
        --out data/v3/vv_ecmo_v3_ventpct_5000.csv --timeseries-dir data/v3/vv_ecmo_v3_ventpct_5000_ts \
        --logs-dir data/v3/vv_ecmo_v3_ventpct_5000_logs --workers 60

Runs:
- **Spontaneous.** Session 1 used 120 workers and wrote 172 rows; it was stopped because 120 workers on 64 physical
  cores ran about 77 patients/h. Session 2 resumed with 64 workers (the driver's resume guard refuses a changed
  generation setting) and wrote the other 4,801 rows in 93,859 s, about 190 patients/h (PHASE0_REPORT.md, "Second box").
- **Ventilated.** One session, 64 workers, 99,783 s.
- **Pressure per patient.** One session, 60 workers, 137,801 s.
- Wall time per patient: median 1,244.5 s (IQR 1,229.5–1,262.1) spontaneous, 1,275.3 s (IQR 1,257.8–1,293.5)
  ventilated, 1,471.8 s (IQR 1,406.0–1,617.4) pressure per patient.

The manifest records the code hashes, the arguments, every protocol constant (`v3_defaults`), the circuit override and
each session.

### Protocol

The protocol is the v2.2 ELSO protocol (Tonna et al., ASAIO J 2021, Table 7) on the new oxygenator. Every constant,
with its source or a MODELLING CHOICE label, is in `V3_DEFAULTS` in the generator.

1. **Patient.** Built from the v2.2 profile (sex, age, weight, height; COPD as bronchitis 0.2 and emphysema 0.3,
   pulmonary fibrosis 0.2, as in v2.2). The ARDS severity of each lung is fixed at its entry value for the whole trial.
   The engine stabilises for 120 s; the patient's gas or ventilator is then set and the patient settles for 600 s;
   a 120-s baseline follows, before ECMO.
2. **Arms.**
   - Spontaneous: FiO2 0.30, as in v2.2 (ELSO Table 5, non-intubated example cap), read back per patient.
   - Ventilated: pressure control, assisted (PC-AC). Inspiratory pressure 20 cmH2O, 10 above a PEEP of 10 (ELSO
     Table 3, CESAR; ELSO Table 5, PEEP ≤ 10; ELSO Table 6, ≤ 28), backup rate 10/min (ELSO Table 3, CESAR), FiO2
     0.60 (Lazzari 2022; ECMO-Free Phase 2; ELSO Table 5 ceiling), inspiratory time 1.0 s and rise time 0.1 s (Kitware
     HowTo values, modelling choices). Ventilator circuit: Y-piece 10 mL and connection 10 mL instead of Pulse's 50 + 50
     mL (see "Ventilator circuit" below). FiO2 and both circuit volumes are read back per patient.
   - Pressure per patient: as the ventilated arm, but during the settle the driving pressure (inspiratory pressure
     minus PEEP) is scaled at 150, 300 and 450 s toward a tidal volume of 6 mL/kg predicted body weight (ARDS Network
     2000; PBW = 50 kg for men or 45.5 kg for women + 0.91 kg per cm above 152.4 cm), from the median tidal volume of the
     last 3 samples, within 5–40 cmH2O (safety bounds, not a clinical cap), then held; the circuit configuration is
     sent again one sample after each change. Final inspiratory pressure 15.3–26.7 cmH2O (median 19.9); baseline tidal
     volume within ±10% of the target in 99.5% of patients (`experiments/v3/eval/ventpct_reading.json`).
3. **Oxygenator.** Pulse 4.4.0 ECMO device in diffusion mode with the Quadrox PLS values from Kitware's
   `SchmidtEtAlDigitalTwins.py`: membrane diffusing capacity 0.53 (O2) and 14.0 (CO2) mL/min/mmHg, liquid volume 250
   mL, supply pressure 0. Drainage from the inferior vena cava, return to the right atrium. Blood flow 4.0 L/min for
   the whole protocol.
4. **Full support,** 5 min: sweep 4 L/min, FdO2 1.0.
5. **FdO2 wean** at full sweep: 0.8, 0.6, 0.4, 0.21, 5 min each (ELSO Table 7 step 1).
6. **Sweep wean** at FdO2 0.21: 3, 2, 1 L/min, 10 min each (ELSO Table 7 step 2; Collins 2023 uses 5–10-min
   intervals). The 10 min was chosen after the smoke run, where PaCO2 had not settled 5 min after a sweep change.
7. **Off-sweep challenge,** 125 min with sweep 0, readings at 5, 20, 35, 65 and 125 min after switch-off.
8. **Logging** every 30 s in every phase. A step's reading is its last sample; the `_med` columns are the median of
   the last 5 samples (2.5 min). The protocol always runs to the end: pre-challenge failures are recorded, not acted on.

### Ventilator circuit

Pulse's ventilator attaches at the mouth, so the upper airway stays in the breathing path (an endotracheal tube would
bypass it), and its default circuit adds a further 100 mL of dead space. With that default, the pilot's ventilated
patients were under-ventilated before ECMO and even near-normal lungs failed (success 0.64 at severity 0.05). The circuit
volumes are ventilator settings; Pulse's Intubation action only changes tracheal resistance. The derivation in
`experiments/v3/evidence/refs/src_2026-10-25/VERIFICATION.md` (Hinkson 2006, Moran 2006, Numa 1996, the Pulse API
documentation and Pulse's source) shows that the upper airway Pulse keeps (about 61 mL at 70 kg ideal body weight)
already covers a tube and Y-piece, so the matching setting is at or below zero. Zero was not tested; 10 + 10 mL is the
base case (a modelling choice that still overstates dead space slightly). 25 + 25 mL is the sensitivity setting. A later
descriptive pilot at 5 + 5 mL (2026-11-03, planned before it ran) gave success 0.729 against 0.683 at 10 + 10 and 0.553
at 25 + 25 on the same 199 patients; 9 labels changed from 10 + 10, all fail to wean
(`experiments/v3/checks/circuit_sensitivity.json`).

The circuit configuration is sent 30 s into the settle: a ventilator configuration sent in the same engine step as the
PC-AC mode replaces the mode (`experiments/v3/checks/vent_cfg_probe.py`).

### Labels

The ELSO failure criteria are PaO2 < 70 mmHg (ELSO Table 7 step 4), pH < 7.25 (v2.2's reading of "acceptable pH") and
RR > 28/min (ELSO Table 5, intubated readiness), checked at every 30-s sample of the off-sweep challenge.

| Column | Definition |
|:--|:--|
| `label_elso_sustained` | **Primary.** 1 if no ELSO criterion holds for 3 consecutive samples (1.5 min) during the challenge |
| `label_elso_continuous` | 1 if no ELSO criterion holds in any single sample |
| `label_elso_end` | v2.2's rule: the ELSO criteria at the 125-min reading only; `label_elso_end_med` uses the 5-sample median there |
| `label_elso_full_protocol` | `label_elso_continuous` and no single-sample failure of readiness, the FdO2 wean or the sweep wean |
| `label_elso_full_protocol_sustained` | `label_elso_sustained` and no median-rule failure of readiness, the FdO2 wean or the sweep wean. Not usable in the ventilated arm (see Known issues) |

The pre-challenge checks are readiness on full support (PaO2 < 70, pH < 7.25 or RR > 28; ELSO Table 5), the FdO2 wean
(SpO2 ≤ 92% and PaO2 < 70 at any FdO2 step; ELSO Table 7 step 1) and the sweep wean (pH < 7.25 or RR > 28 at any sweep
step; ELSO Table 7 step 2). The 3-sample and 5-sample rules (`label_rule_version` = `v3.1-sustained`) were chosen after
the smoke run, because single 30-s RR samples spike in the PC-AC arm.

### Entry severity

Not recalibrated. The full runs keep v2.2's retire fractions, so every patient enters at its v2.2 severity and the
pairing with v2.2 is exact. The spontaneous success rate is therefore 0.944, not a clinical rate. The pilot showed that
v2.2's entry rule cannot bring it much lower: shifting the retire fractions lowers the projected success only to about
0.82, because the rule never raises a patient above its initial severity
(`experiments/v3/checks/calibrate_spont.{py,json}`). A lower rate would need a different severity design, which loses
the pairing; the paired design was chosen (2026-10-25).

## Schema

One row per simulated patient; 609 columns, the same in both arms. The pressure-per-patient file has 6 more:
`vent_mode` (`pc_ac_titrated`), `vent_pbw_kg`, `vent_vt_target_ml`, `vent_pip_final_cmH2O`, `vent_pip_path` (the
pressures set, separated by `;`) and `vent_vt_baseline_ratio` (baseline median tidal volume / target). `patient_id` is unique (for example `VV_3256`). Rows
are in completion order: sort by `patient_index`.

| Family | Columns | Notes |
|:--|:--|:--|
| Identity and run | `patient_id`, `patient_index`, `patient_seed`, `arm`, `severity_override` (empty), `wall_s`, `pulse_version`, `label_rule_version` | |
| Patient profile | `sex` (1 = male), `age`, `weight`, `height`, `bsa`, `ards_class` (mild, moderate, severe), `etiology`, `days_on_ecmo`, `has_copd`, `has_pulmonary_fibrosis` | v2.2 stores the ARDS class as 0 / 1 / 2 in `ards_severity` |
| Hidden generator variables | `recovery_rate` (slow, medium, fast; v2.2 codes 0 / 1 / 2), `initial_severity_left`, `initial_severity_right`, `entry_severity_left`, `entry_severity_right`, `entry_severity` | Not observable at the bedside |
| Readings | `<reading>_<variable>`: 14 readings × 39 variables = 546 columns | Tables below |
| Read-backs | `readback_sweep_ok`, `readback_flow_ok`, `readback_fio2_ok`; ventilated only: `readback_circuit_ok`, `vent_ypiece_ml_readback`, `vent_connection_ml_readback` | The circuit columns are empty in the spontaneous arm |
| Conservation | `offsweep_late_from_min` (10), `offsweep_max_abs_o2_transfer_late`, `offsweep_max_abs_co2_transfer_late` | Largest membrane transfer (mL/min) from 10 min off sweep |
| Pre-challenge failures | `fail_readiness`, `fail_fdo2_wean`, `fail_sweep_wean`, each also with `_med` | Recorded only |
| First-failure times | `ff_<criterion>_min` (single sample) and `ffs_<criterion>_min` (sustained), minutes after switch-off, empty if never; criteria `pao2_lt_70`, `ph_lt_7_25`, `rr_gt_28`, `rr_gt_35`, `paco2_gt_60`, `spo2_lt_88`, `apnoea` (RR ≤ 0); `ff_elso_min`, `ff_elso_sustained_min` = the earliest ELSO criterion | RR > 35, SpO2 < 88% (ECMO-Free, Gannon 2021) and PaCO2 > 60 (Lazzari 2022) are recorded but not used in the labels |
| Labels | the six `label_elso_*` columns above | |
| Engine flags | `flag_apnoea_any` (any RR ≤ 0 sample after stabilisation), `flag_paco2_gt_100_any` | Engine checks, never labels |

Readings and their prefixes:

| Reading | Prefix |
|:--|:--|
| Pre-ECMO baseline, after the settle | `baseline_` |
| Full support: flow 4.0 L/min, sweep 4 L/min, FdO2 1.0 | `fs_` |
| FdO2 wean at full sweep: 0.8, 0.6, 0.4, 0.21 | `fdo2_80_`, `fdo2_60_`, `fdo2_40_`, `fdo2_21_` |
| Sweep 3, 2 and 1 L/min at FdO2 0.21 | `sg_3_`, `sg_2_`, `sg_1_` |
| Off sweep, minutes after switch-off | `off_5min_`, `off_20min_`, `off_35min_`, `off_65min_`, `off_125min_` |

Variables per reading (29 last-sample values, then 10 medians):
- Blood gases and vitals: `pao2`, `paco2`, `ph`, `pvo2`, `pvco2` (mmHg; pH units), `rr` (/min), `spo2` (a fraction,
  0–1), `hr`, `map`, `sbp`, `co` (L/min).
- Breathing: `vt_ml`, `ve_lmin`, `etco2`, `vd_vt_clin` (Pulse's clinical dead-space fraction).
- Other patient values: `blood_volume_ml`, `fio2_readback`.
- ECMO: `ecmo_flow_lmin`, `ecmo_sweep_lmin`, `ecmo_o2_mlmin` and `ecmo_co2_mlmin` (membrane transfer), `ecmo_in_so2`,
  `ecmo_out_so2`, `in_po2`, `in_pco2`, `out_po2`, `out_pco2` (blood at the oxygenator inlet and outlet), `gas_po2`,
  `gas_pco2` (oxygenator gas). Zero at baseline, before ECMO.
- Medians of the last 5 samples: `pao2_med`, `paco2_med`, `ph_med`, `rr_med`, `spo2_med`, `hr_med`, `map_med`,
  `vt_ml_med`, `ve_lmin_med`, `etco2_med`.

**Time series and engine logs.** Every 30-s sample of every patient is saved: one gzipped CSV per patient in
`vv_ecmo_v3_{spont,vent}_5000_ts/` (4,973 per arm; columns `t_s`, `label` (phase), `min_after_off` and the 29
variables) and one engine log per patient in `..._logs/` (5,000 per arm, including the failures). They are in the box
archives (Provenance files, below). `simulations/rederive_v3.py` recomputes every derived column from the time series.

## Verified properties

Checked on 2026-10-28 by `experiments/v3/evidence/check_full_v3.py` (output `check_full_v3.json`), unless another
source is named.

Integrity and provenance:
- Both CSV hashes match their manifests; the generator, driver and patient-code hashes and the Pulse commit are the
  expected ones. The canonical CSVs are byte-identical to the ones in the box archives.
- Rows and initialisation failures together cover VV_0001 to VV_5000 exactly once in each arm.
- The seed rule holds for every row. Every profile column and every entry severity equals v2.2's for the same patient
  (largest entry-severity difference 0.0), and the two arms are identical in every profile column.
- Read-backs: sweep, blood flow and FiO2 correct in all 4,973 patients of each arm (FiO2 0.300000 and 0.600000);
  circuit read back as 10.0 + 10.0 mL in all 4,973 ventilated patients.
- 0 missing or non-finite cells in the 974,708 checked vital cells per arm (PaO2, PaCO2, pH, RR, SpO2, HR and MAP, last
  sample and median, at all 14 readings).

Label mechanics:
- `label_elso_sustained` is 1 exactly when no sustained ELSO failure time is recorded, in both arms.
- Spontaneous: all 278 failures are PaO2 < 70 first, at a median 1.0 min after switch-off (IQR 1.0–5.88). The
  sustained label agrees with v2.2's end-reading rule (`label_elso_end`) in 99.94% of patients.
- Ventilated: all 1,581 failures are breathing-first: RR > 28 in 1,577, RR > 28 and pH < 7.25 at the same sample in 4;
  none is oxygen-first. Median 19.5 min after switch-off (IQR 11.5–35.0). Agreement with the end-reading rule 99.96%.
- Rates of the other labels, spontaneous / ventilated: end 0.9443 / 0.6817, end median 0.9445 / 0.6821, continuous
  0.9429 / 0.6815, full protocol 0.9381 / 0.5395, full protocol sustained 0.9431 / 0.5355.
- Pressure per patient (same checks): CSV hash matches its manifest; seed rule and every profile column and entry
  severity equal v2.2's; read-backs (sweep, flow, FiO2 0.600000, circuit 10.0 + 10.0 mL) correct in all 4,973; 0 of
  974,708 vital cells missing or non-finite. All 1,274 failures are RR > 28 first, median 29.5 min after switch-off
  (IQR 20.0–48.0); agreement with the end-reading rule 99.96%. Other labels: end 0.7434, end median 0.7438, continuous
  0.7434, full protocol 0.6091, full protocol sustained 0.6055.

Conservation with sweep off (membrane transfer from 10 min after switch-off):
- Spontaneous: at most 0.039 mL/min O2 and 0.005 mL/min CO2.
- Ventilated, patients who wean: at most 0.053 mL/min O2 and 0.098 mL/min CO2. 36 patients exceed 1 mL/min (CO2 up to
  11.5); all 36 are failures with PaCO2 > 100, after the label is set (see Known issues).
- Pressure per patient, patients who wean: at most 0.032 mL/min O2 and 0.115 mL/min CO2. 29 patients exceed 1 mL/min
  (CO2 up to 36.3); all 29 are failures with PaCO2 > 100.

Outcome:

| Entry severity | n | Spontaneous success | Ventilated success | Pressure per patient |
|:--|--:|--:|--:|--:|
| < 0.10 | 97 | 1.000 | 0.979 | 0.969 |
| 0.10–0.15 | 503 | 1.000 | 0.901 | 0.897 |
| 0.15–0.20 | 1,085 | 1.000 | 0.809 | 0.816 |
| 0.20–0.25 | 1,282 | 1.000 | 0.687 | 0.707 |
| 0.25–0.30 | 861 | 1.000 | 0.580 | 0.677 |
| 0.30–0.35 | 709 | 0.946 | 0.511 | 0.659 |
| 0.35–0.40 | 436 | 0.450 | 0.514 | 0.716 |

- With COPD / without: spontaneous 0.973 / 0.932, ventilated 0.520 / 0.748, pressure per patient 0.692 / 0.765
  (n = 1,428 / 3,545).
- Between arms (same 4,973 patients): wean in both 3,248, spontaneous only 1,447, ventilated only 144, neither 134.
- Against v2.2 (`weaning_success`, same patients): the spontaneous arm agrees in 0.8393 (778 v2.2 failures wean in v3,
  21 v2.2 weans fail); the ventilated arm in 0.7004; pressure per patient in 0.6986.
- Pressure per patient against one pressure for all: wean in both 2,795, per patient only 904, one pressure only 597,
  neither 677; against the spontaneous arm, agreement 0.739.

Population (both arms): age 18–65 (median 41), BMI 16.03–30.0 (median 24.46), male 50.3%, COPD 28.7%, pulmonary
fibrosis 18.1%; entry severity 0.0725–0.3985 (median 0.233, IQR 0.18–0.2925).

## Validation before the full runs

Sources: `experiments/v3/probe/PHASE0_REPORT.md` (sections named below) and the outputs it cites.

- **Determinism ("Cross-platform replay", "Second box").** The same 16 reference runs (8 patients, both arms) replayed
  bit-identically on one box (run 1 vs run 2) and across two boxes (EPYC 7B12 and EPYC 7763): x86_64 results with this
  build reproduce exactly. Against the laptop (arm64, Apple clang) the labels and failure times were identical but the
  numbers were not (largest row-level difference 0.287 mmHg, `sg_1_sbp`): floating-point differences between builds,
  amplified when a breath or beat starts one engine step earlier.
- **Generator change ("Second box").** With the circuit option off, generator `3b6d6924` reproduces the pilot
  generator's 16 reference runs exactly, rows and time series (`data/v3/checks_newgen/equiv_vs_pilot.compare.json`).
- **Circuit path on the box ("Spontaneous full run: done").** VV_0001 to VV_0008, ventilated at 10 + 10 mL, against the
  laptop re-pilot: circuit read back 10.0 in all; the end, continuous and sustained labels and their failure times
  identical in 8 of 8, and so are the median pre-challenge flags. Only VV_0002's single 30-s samples before switch-off
  differ, which flips its single-sample `label_elso_full_protocol`.
- **Spontaneous pilot ("Pilot").** 249 patients: success 1.00 at severities 0.05–0.25, 0.96 at 0.30, 0.83 at 0.35,
  0.16 at 0.40; every failure is PaO2 < 70.
- **Ventilated re-pilot ("Ventilated re-pilot"; reading fixed before it ran).** 199 patients at 10 + 10 mL: success
  0.96 at severities 0.05 and 0.10 combined (rule: at least 0.90); 0 of 63 failures oxygen-first; all 63 start with
  sustained RR > 28. The arm passed. At 25 + 25 mL, 26 of the same 199 labels change from wean to fail and none the
  other way (agreement 0.869).

## Known issues and limits

1. **27 initialisation failures,** the same patients in all three configurations: Pulse 4.4.0's initialisation returns failure (errors
   file: `initialize_engine failed`).
   The pilot case examined (VV_0047) was a dynamic stabilisation that never converged; the same patient initialised in
   v2.2 on 4.3.2. The 27 enter less severe than the rest (median 0.170 against 0.233, permutation p = 0.002) and
   weaned in 88.9% in v2.2 (FIRST_ANALYSIS.md, D), so their absence removes mostly easy weans; success rates move by
   less than 0.01.
2. **Ventilated arm: breathing rate before switch-off is not physiological.** At low CO2 under PC-AC, RR alternates
   between backup breaths and bursts of patient-triggered breaths (an engine artefact, PHASE0_REPORT.md "Pre-pilot
   checks"). 731 ventilated patients (14.7%) fail the sweep wean on the median rule, all on RR > 28, and 727 of them then
   wean the whole off-sweep challenge (FIRST_ANALYSIS.md, F). So the full-protocol labels in the ventilated arm (0.5395
   and 0.5355) are contaminated: use the off-sweep labels. Single samples before switch-off are also not reproducible
   across platforms (VV_0002 above); use the `_med` columns there.
3. **The ventilated labels depend on the circuit volume,** a modelling choice: 26 of 199 pilot labels change between
   10 + 10 and 25 + 25 mL, all from wean to fail, and 9 between 5 + 5 and 10 + 10 mL, all from fail to wean. Report
   the base case with this sensitivity.
4. **After a ventilated failure the engine runs away.** Every ventilated failure ends in a patient-ventilator lock (RR
   33.33/min with a tidal volume near the dead space), and Pulse writes RR, VT and VE as 0 once no breath is detected
   for more than 15 s. `flag_paco2_gt_100_any` is set in 1,544 ventilated patients, and the 36 conservation outliers
   above fall in this phase. The labels stop at the first failure; the trajectory after it is engine behaviour, and the
   apnoea criterion is not clinical apnoea (PHASE0_REPORT.md, "Pilot").
5. **Apnoea flags in patients who wean** (659 ventilated, 1 spontaneous) come from RR = 0 samples before switch-off,
   on ECMO at low CO2; none is off sweep (`off_sweep_rr0_sample_in_sustained_weans` = 0 in both arms).
6. **The COPD effect has opposite signs in the two arms** (logistic coefficient at fixed severity: spontaneous +2.25,
   95% CI 1.77 to 2.73; ventilated -0.71, -0.85 to -0.58; v2.2 -4.32; FIRST_ANALYSIS.md, C). Pulse 4.4.0's COPD
   condition raises PaO2 at the same ARDS severity (pilot counterfactual, `experiments/v3/checks/copd_counterfactual.py`)
   but lowers ventilation, and the arm decides which effect the label sees. Tested within patients on both engines
   since (PHASE0_REPORT.md, "COPD direction on Pulse 4.3.2"; `experiments/v3/checks/copd_engines_compare.json`): at
   entry severity 0.40 adding COPD lowered off-sweep PaO2 on Pulse 4.3.2 and raised it on 4.4.0, with the same signs
   before ECMO, so the reversal lies in the engine's patient model; at 0.20 it lowered PaO2 on both. Pressure per
   patient: coefficient -0.160 (-0.305 to -0.015).
7. **The spontaneous label is decided by one reading,** PaO2 at the 1 L/min sweep step (oriented AUC 0.998), and
   success drops from 1.000 to 0.450 between severities 0.30 and 0.40. The ventilated label is decided as tightly by
   PaCO2 or pH at the same step (AUC 0.999) (FIRST_ANALYSIS.md, E).
8. **No respiratory muscle fatigue.** Ventilated failures come from dead-space under-ventilation at a fixed inspiratory
   pressure; the generator models no fatigue.
9. **Comparisons with v2.2: engine plus device, not protocol.** Run B (Pulse 4.3.2 with the v3 protocol, read by
   pre-specified rules) shows that the 10-min sweep steps and the sustained label together change 14 of 4,973 v2.2
   labels and the engine with its oxygenator 807. Engine and device cannot be separated (4.3.2 has no membrane device).
10. **What the ventilated labels track.** Under one pressure for all, body size (predicted body weight) predicts the
   label better than entry severity (univariate AUC 0.917 vs 0.683; post hoc). With the pressure set per patient,
   entry severity predicts better than PBW (0.610 vs 0.511; pre-specified reading R1), but weight for height takes over
   (BMI AUC 0.893; post hoc). Pulse computes the metabolic rate from actual weight while the breaths are sized from
   height; in a pilot, computing it from PBW turned 47 of 54 failures into weans (descriptive). In the full run with
   the rate from PBW (run C), BMI AUC fell to 0.649 (rule M1), but age then predicted the label best (AUC 0.922; post
   hoc), through the age term of Pulse's Harris-Benedict formula.
11. **Exact reproduction needs the same platform:** x86_64 with this build. On arm64 the numbers differ slightly; a
    patient within about 0.1 mmHg of a threshold could change label.

## Use notes

- Primary label: `label_elso_sustained` in both arms. In the ventilated arm do not use `label_elso_full_protocol*` or
  single-sample readings taken before switch-off.
- Pair the arms with each other and with v2.2 by `patient_id`. The 27 initialisation failures are absent from both arms.
- The hidden generator variables and entry severity are not bedside observations; do not use them as model features.

## Provenance files

- Data: `data/v3/vv_ecmo_v3_{spont,vent,ventpct}_5000.{csv,manifest.json,errors.csv}`.
- Box archives with the time series, engine logs and session logs: `data/v3/from_box/full_spont_2026-10-26/full_spont_v3.tgz`
  (sha256 `ccb235d0c1ac70d9f7b8018c9846a75a40ee855d06aa8f509de141163ea7ee19`, 491,329,328 bytes) and
  `data/v3/from_box/full_vent_2026-10-28/full_vent_v3.tgz` (sha256
  `fe71ef59b57dfadb90c6c43e5f270df628f34be6eee954e16fb9eba7be8dc516`, 511,195,562 bytes) and
  `data/v3/from_box/full_ventpct_2026-11-03/full_ventpct_v3.tgz` (sha256
  `6cf9019b7faac879c91983d5bd1033ebefaf5f36f0954902473027eedf13d03a`, 513,592,200 bytes), each unpacked under `x/`.
- Code: `simulations/generate_v3.v3_3b6d6924.py`, `simulations/generate_v3.v3_fde82806.py` (pressure per patient),
  `simulations/run_v3.v3_b1067d98.py`,
  `simulations/generate_labeled_dataset.v22_cad1829b.py`, `simulations/rederive_v3.py`, `vastai/setup_vastai_v3.sh`,
  `vastai/local_macos_patch.diff`, `vastai/INSTRUCTIONS_v3.md`.
- Record checks: `experiments/v3/evidence/check_full_v3.py`, output `check_full_v3.json` and `.stdout`.
- First analysis: `experiments/v3/analysis/v3_first_analysis.py`, outputs `v3_first_analysis.json`, `.stdout` and
  `FIRST_ANALYSIS.md`.
- Engine probe, pilots, checks and decisions: `experiments/v3/probe/PHASE0_REPORT.md`; check scripts and outputs in
  `experiments/v3/checks/`; circuit sources in `experiments/v3/evidence/refs/src_2026-10-25/`.
- Pilots: `data/v3/pilot_grid_v3.*`, `pilot_ext_v3.*`, `pilot_vent_circ10_v3.*`, `pilot_vent_circ25_v3.*`; replays in
  `data/v3/from_box/replay_2026-10-24/`, `replay_2026-10-25/`, `replay_vent_2026-10-26/`; generator equivalence in
  `data/v3/checks_newgen/`.
- Analysis environment: `backend/.venv` (pandas 3.0.5, numpy 2.5.2).
- Summary: `data/DATASET_OF_RECORD.md` (v3 section).
