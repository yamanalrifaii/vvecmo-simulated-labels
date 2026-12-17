# Data card: VV-ECMO weaning dataset v1 (documented flawed artifact)

**File:** `data/vv_ecmo_pulse_5000.csv`

**Status:** superseded. v1 is kept and released as a documented flawed artifact: it is the exhibit of the case study
and the failure-mode analysis (Sections III and IV) of the accompanying methods paper. Do not use it to develop or
evaluate weaning models.

## At a glance

| Item | Value |
|:--|:--|
| Rows | 5,000 simulated patients, one row per patient |
| Columns | 790 |
| Label | `weaning_success` (1 = weaned, 0 = failed); 3,599 weaned and 1,401 failed (success 0.720); 0.910 in the modelling cohort (n = 3,957) |
| Engine | Pulse Physiology Engine; release and commit not recorded |
| Seed | Not recorded |
| Generation date | Not recorded |
| Known defects | F1 shared generative latent; F2 silent device-model failure; F3 silent input dropout; bookkeeping and provenance defects |
| Use | Benchmark of known generator artifacts. Not for model development. Not for clinical use |
| Licences | Dataset and this card: CC BY 4.0. Generator, driver and analysis code: MIT |

## Purpose and status

v1 is the dataset behind the original weaning-prediction pipeline. A logistic regression trained on it looked
excellent: 5-fold CV AUC 0.999 against the generator's labels, and held-out AUC 0.854 with reserve rho = 0.04 (an
unobserved label-flip probability). Yet the data contain three independent failure modes and several bookkeeping
defects. The methods paper documents each one: its mechanism, its symptom, why ML metrics did not reveal it, the
check that found it, and the fix.

| Version | What it is | Status |
|:--|:--|:--|
| v1 | Original generator; 5,000 patients (modelling cohort 3,957) | Documented flawed artifact (this card) |
| v2 | Corrected generator on the ELSO protocol; 5,000 patients | Superseded: contains residual F2 (`DATA_CARD_v2.md`) |
| v2.1 | v2 plus the gas-off fix | Run only as a 200-patient room-air pilot (Pilot A); never generated at full scale |
| v2.2 | v2.1 plus supplemental O2 at FiO2 0.30, a 10-min settle and a per-patient read-back | Dataset of record (`DATA_CARD_v2_2.md`) |

## How it was generated (as far as recorded)

| Item | Value |
|:--|:--|
| Source | Pulse trajectories generated with `vastai/generate_parallel.py` (multiprocessing wrapper) around `simulations/generate_labeled_dataset.py` |
| Engine | Pulse Physiology Engine; release and commit not recorded. The engine was not pinned: the moving `stable` branch pointed at release 4.4.0 when v2 was prepared |
| Generator | Not recorded. The closest archived code is `simulations/generate_labeled_dataset.py.bak-v1`, but v1 was produced by a slightly earlier version: v1 initial severities reach 0.55 while the archived code caps them at 0.40, and the FdO2 setter defect is present in the data but only documented by a comment in the archived code. Code-level statements cite the archived file; data-level tests stand on their own |
| CSV sha256 | `8e6fc91704bb8c4a96509f92220b39fbeb27f288f36cebc3c081649733281563` (recorded 2026-10-21; no manifest exists) |
| Generator and driver sha256 | Not recorded |
| Seed rule and command | Not recorded |
| Date | Not recorded. The original download `~/Downloads/vv_ecmo_pulse_5000.csv` (same sha256 as the copy in `data/`) has modification time 2026-05-19 23:35; the copy in `data/` shows its copy time (2026-08-27) |
| Reproducibility | v1 cannot be regenerated from the archived code |

### Protocol (as coded in the archived file)

1. **Flow ramp:** blood flow from 5.0 to 2.0 L/min in 0.5 L/min steps. Tolerance check: SpO2 ≥ 85% and MAP ≥ 60
   mmHg. HR and RR checks were removed; a code comment attributes the persistent tachycardia and tachypnea to Pulse
   "artifacts".
2. **Sweep wean:** 75, 50, 25 and 0% of full sweep ("100% is implicit at start"), so the first sweep step is 75%.
   Tolerance check: PaCO2 < 65 mmHg and pH > 7.20.
3. **FdO2 wean** toward room air. Tolerance check: SpO2 ≥ 88% and PaO2 ≥ 60 mmHg. A setter defect applied the
   per-step ratio, so the FdO2 never reached room air.
4. **Trial-off,** described as two hours but simulated at 3, 6, 10 and 15 min and stored in columns named
   `trial_15min` to `trial_120min`. Tolerance check: P/F ≥ 120, PaCO2 < 65 mmHg, pH > 7.20, SpO2 ≥ 85% and MAP ≥ 60
   mmHg (RR removed as a "Pulse artifact").
5. **Final assessment** after in silico decannulation, then the label.

A failed tolerance check ended the run as a failure.

### Physiology as coded (each item is a documented defect)

- **F1, shared generative latent.** `generate_patient_profile` computes a recovery score from age, ARDS class, days on
  ECMO, etiology and Gaussian noise, and thresholds it into a recovery class (slow, medium, fast). COPD demotes fast to
  medium; pulmonary fibrosis forces slow. `calculate_recovery_per_step` sets a per-step severity decrement of 0.10 /
  0.05 / 0.015 (fast / medium / slow) with 20% noise, and at every protocol step severity = max(0.05, initial - rate ×
  step_count). The lungs "heal" on a schedule, and the same latent sets the label.
- **F2, silent device-model failure.** `attach_ecmo` set flow, cannulation and a saline compound but no O2 or CO2
  concentrations, so the circuit returned blood without gas exchange until the first sweep command. Concentrations
  were prescribed on an O2-content scale (O2 0.30 to 0.18 mg/mL and CO2 0.01 to 0.40 mg/mL from full sweep to sweep
  off), but Pulse's ECMO substance concentration is dissolved gas (the engine's arterial dissolved O2 and CO2 at full
  support in v2 data have medians 0.0044 and 0.0555 mg/mL). v1's full-sweep O2 was 68× arterial (implied PO2 about
  6,650 mmHg) and its CO2 0.18× arterial; its "sweep off" O2 was 69× venous content, so sweep-off and trial-off still
  oxygenated.
- **F3, silent input dropout.** `initialize_patient` loaded `patients/StandardMale.json` or `StandardFemale.json` and
  added the ARDS condition. Age, weight, height, BSA, COPD, fibrosis, etiology and days on ECMO were written to the CSV
  but never passed to the engine.
- **No ventilator call.** Patients breathed room air.

### Calibration

No calibration to an external outcome rate is documented for v1.

## Schema

One row per simulated patient; 790 columns; `patient_id` unique.

| Family | Columns | Notes |
|:--|:--|:--|
| Patient profile | `age`, `sex` (1 = male, 0 = female), `weight`, `height`, `bsa`, `ards_severity` (Berlin class: 0 mild, 1 moderate, 2 severe), `etiology`, `days_on_ecmo`, `has_copd`, `has_pulmonary_fibrosis`, `lung_compliance`, `pf_ratio_baseline` | Written to the CSV, but only sex (through the choice of standard file) and the ARDS condition reached the engine (F3) |
| Hidden generator variables | `recovery_rate` (recovery class: 0 slow, 1 medium, 2 fast; the shared latent of F1), `initial_ards_severity`, and per step `<step>_ards_severity` (the scheduled injury) | Never observable at the bedside |
| Per-step readings | `baseline_*`; flow ramp `bf_5_0L_*` to `bf_2_0L_*`; sweep `sg_75pct_*` to `sg_0pct_*`; FdO2 phase `fdo2_*`; trial-off `trial_15min_*` to `trial_120min_*` (simulated at 3 to 15 min); `final_*` | Readings stop at the step whose tolerance check failed; `final_*` is filled in every row |
| Summary columns | `*_improvement`, `max_*_during_wean`, `*_at_min_flow`, `trial_final_*`, `trial_*_change`, `trial_stable` | |
| Outcome | `weaning_success`, `failure_reason`, `protocol_phase_reached` | `protocol_phase_reached` records how far the patient got |

v1 has no ECMO gas columns and no run-configuration columns.

**Label.** `weaning_success` comes from `determine_weaning_outcome`: a conjunction of thresholds on the final reading
(SpO2, PaO2, pH, P/F, PaCO2, RR, MAP, CI, CVP, PCWP, pulse pressure, HR 50–180 "relaxed ... due to Pulse Engine
artifact", lactate and creatinine trend) and on stability across the protocol (desaturation, pulse-pressure trend, MAP
at low flow). The function takes `profile` as an argument but never reads it: the recovery class reaches the label
only through the scheduled injury, which is applied at the final assessment too. P/F was computed with a FiO2 value
(0.30 during trial-off, 0.40 at the final assessment) that was never applied to the engine, so "P/F ≥ 180" meant PaO2 ≥
72 mmHg at the final assessment (the label). At trial-off checkpoints P/F ≥ 180 entered only the recorded stability
flag (`is_respiratory_stable`), which the label never reads; the trial-off tolerance check used P/F ≥ 120, i.e. PaO2 ≥
36 mmHg at the phantom FiO2 0.30.

**What the paper's evaluation observes.** The v1 model (Section III) targets the modelling cohort: patients who
tolerate the flow ramp and the first sweep step, where a live trial stops (n = 3,957; 45 excluded during the flow ramp
and 998 at the first sweep step). Its 26 features are 8 demographic and history variables plus six vitals (SpO2,
PaCO2, pH, MAP, HR, RR) before the first sweep step (the end of the flow ramp, `bf_2_0L_*`) and at it (`sg_75pct_*`),
and their differences. PaO2 and P/F were excluded as "physiologically impossible". Everything after the first sweep
step is unobserved. The failure-mode analyses (Section IV) use every column, including the hidden ones. v1 statistics
in the paper are on the modelling cohort unless stated otherwise.

## Verified properties: the symptoms

On the modelling cohort (n = 3,957) unless stated. Sources: `experiments/v2/evidence/f1_*`, `f2_*` and `f3_*`;
`paper/methods/FACTS.md` sections 1 to 4.

F1, shared latent:
- Mean ARDS severity falls with the step count: 0.413 at flow 5.0 L/min, 0.119 at 2.0 L/min, 0.087 at the first sweep
  step.
- Withdrawing sweep should raise PaCO2. At the first sweep step PaCO2 fell in 99.4% (it rose in 0.6%, 25 of 3,957),
  median -9.3 mmHg; RR fell in 100%; pH rose in 99.4%. Across the flow ramp PaCO2 fell in 100% (median -61.3 mmHg).
- The six response deltas recover the latent: 5-fold CV R² 0.51; largest |r| 0.67 (delta HR).
- The latent sets the label: success 0.306 in the slow class (n = 451), 0.984 in the medium class (n = 1,824) and
  0.991 in the fast class (n = 1,682).

F2, device model:
- On nominal full support (5.0 L/min): median PaCO2 125.8 mmHg, median RR 61/min.
- PaO2 is flat over the flow ramp (median change -0.7 mmHg; pooled median 135, maximum 144 mmHg). At the first sweep
  step it jumps by a median 654 mmHg, and PaO2 exceeds 700 mmHg in 56.6% (median 789, maximum 4,434 mmHg).
- FdO2 phase: PaO2 unchanged (median ratio FdO2 21% / 90% = 1.001; 353 to 364 mmHg).
- "Trial-off" (no support): median PaO2 403 mmHg (n = 3,608), impossible for injured native lungs.
- A controlled Pulse replay (identical patients, injury held fixed, only the actuation differs; `f2_demo*`): under
  v1 actuation PaCO2 changes only +1.1 to +3.5 mmHg over the whole flow ramp, so the circuit does nothing; at the first
  sweep step PaCO2 falls by 25–83 mmHg and PaO2 rises by 290–633 mmHg, so the oxygenator switches on. With F1
  removed, PaCO2 still fell at the first sweep step under v1 actuation: two independent defects produced the same
  symptom.

F3, input dropout:
- In a pilot with v2 physics but the standard patient files (25 patients at each of 8 fixed severities, 0.05–0.40),
  every vital takes exactly 2 distinct values at every severity (one per sex).
- In v1, the first ECMO step is predicted from sex and initial severity alone (CV R²: PaCO2 0.999, PaO2 0.991, HR
  0.966, MAP 0.947). The residuals share no variance with age, weight, height, BMI, COPD, fibrosis or days on ECMO (CV
  R² between -0.07 and -0.002).
- Over all 5,000 profiles, 2,202 (44.0%) lie outside Pulse 4.3.2's validity domain (age > 65: 1,494; BMI > 30: 953;
  BMI < 16: 58). They never failed because they never reached the engine.

Bookkeeping and provenance:
- The label used a FiO2 the engine never delivered (see Label).
- The trial-off length is mislabelled (15 min stored as 120 min).
- The FdO2 phase never reached room air.
- The engine version, seed, code hashes and command were not recorded, and v1 cannot be regenerated.

Model metrics, and why they did not reveal the defects:
- v1 26-feature trial-response model: 5-fold CV AUC 0.999 at rho = 0; held-out AUC 0.854 at rho = 0.04 (Brier 0.041,
  accuracy 0.958; TN 65, FP 31, FN 2, TP 694). Oracle ceiling 0.999.
- Demographics-only model: CV AUC 0.885 (rho = 0, cohort, pooled out-of-fold).
- Snapshot model (33 baseline and profile features): CV AUC 0.932 ± 0.010. The best single feature is
  `has_pulmonary_fibrosis` (0.766), because fibrosis forces the slow class by construction; no feature reaches 0.90.
  Earlier snapshot numbers from the original v1 write-up do not reproduce on this file and must not be used.
- Full-support vitals: CV AUC 0.752 at rho = 0 and 0.683 at rho = 0.04 (`experiments/signal_location_by_rho.csv`,
  from `experiments/review_response.py`). Under v1 the circuit did no gas exchange during the flow ramp, which hid the
  native lung; in v2.2 the same block reaches 0.999 and 0.926.
- Train and test data came from the same generator, and the trajectories looked clinically coherent (patients
  "improve" as support is withdrawn).

## Checklist results (the paper's v1 column)

| Check | v1 result |
|:--|:--|
| Direction test: first sweep withdrawal raises PaCO2 | Rises in 0.6% |
| Actuator dose-response | Flow ramp at fixed injury (controlled replay): PaCO2 +1.1 to +3.5 mmHg over the whole ramp |
| Range screen: PaO2 | Up to 4,434 mmHg (cohort) |
| Range screen: full-support PaCO2 | Median 125.8 mmHg |
| Conservation: gas off means outlet = inlet | Sweep-off O2 69× venous content |
| Distinctness per configuration | 2 per severity |
| Input round-trip and engine log | Demographics never reached the engine; 44% of profiles outside the validity domain |
| Latent recovery from features | R² 0.51 |
| Univariate and demographics-only screens | Demographics 0.885; best baseline feature 0.766 |
| Oracle ceiling (AUC against unperturbed labels) | 0.999 |
| Bookkeeping audit (recorded = delivered) | FiO2 phantom; trial-off of 15 min labelled 120 min |
| Strict actuation and error accounting | Setters swallowed exceptions |
| Provenance pinning | Engine and seed unrecorded |
| Cross-platform replay | Not possible (v1 not regenerable) |

## Intended use

- A benchmark for detecting generator artifacts. Each defect is documented with its mechanism and with the result
  that each check of the paper's checklist gives (table above), so a detection method can be scored against known
  ground truth. Use it with v2 and v2.2, the corrected versions.
- Teaching and methods research on simulator-generated training data.
- Reproducing the paper's v1 numbers.
- Not for developing or evaluating weaning models, not as evidence about VV-ECMO physiology, and not for clinical use.

## Related files not to use

- `data/vv_ecmo_weaning_5000.csv`: regenerated 2026-08-26 with a diverged generator; non-predictive (baseline AUC
  0.51). It is not the Pulse run.
- `~/Downloads/vv_ecmo_fixed_5000.csv` and `~/Downloads/vv_ecmo_weaning_final_5000.csv`: older Pulse-era variants,
  superseded by `vv_ecmo_pulse_5000.csv`.
- The v1-era metric files in `experiments/` (`final_auc_band.csv`, `ablation_ards_x_rho.csv`, `reserve_ablation.csv`,
  `shap_top12.csv` and their figures) are superseded.

## Provenance files

- Data: `data/vv_ecmo_pulse_5000.csv`.
- Archived code: `simulations/generate_labeled_dataset.py.bak-v1` and the driver `vastai/generate_parallel.py`.
- Evidence: `experiments/v2/evidence/f1_shared_latent.*`, `f2_v1_cohort_numbers.*`, `f2_code_evidence.*`,
  `f2_device_model.json`, `f2_datasets.*`, `f2_demo*`, `f3_*` and `pulse_limits_*`; `experiments/review_response.py`
  and `experiments/signal_location_by_rho.csv`.
- Summaries: `data/DATASET_OF_RECORD.md` (v1 section), `vastai/INSTRUCTIONS_v2.md` (section 9) and
  `paper/methods/FACTS.md` (sections 0 to 5).
