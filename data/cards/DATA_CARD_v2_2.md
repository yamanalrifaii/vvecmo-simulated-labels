# Data card: VV-ECMO weaning dataset v2.2 (dataset of record)

**File:** `data/vv_ecmo_pulse_v22_5000.csv`

**Status:** dataset of record. Every "after" value and every evaluation result (Section VII) of the accompanying
methods paper uses this file. The one exception, the 8-patient replay that validated the gas-off fix, used the v2.1
generator.

## At a glance

| Item | Value |
|:--|:--|
| Rows | 5,000 simulated patients, one row per patient |
| Columns | 951 |
| Label | `weaning_success` (1 = weaned, 0 = failed); success rate 0.7924 (3,962 of 5,000; 1,038 failures) |
| CSV sha256 | `5e2abb2578da23f30cf1c20f84f36c3deb9731f9cc2297c01e47de8da85b67bb` |
| Manifest | `data/vv_ecmo_pulse_v22_5000.manifest.json` |
| Engine | Pulse Physiology Engine 4.3.2, tag REL_4_3_2, commit `e8a36497b8ba78e788dc201a6baf74e1c297c56f` |
| Generated | 2026-10-20 08:52 to 2026-10-21 04:48 (19.8 h run time), 0 errors |
| Patients | The same 5,000 profiles as v2 (same seeds) |
| Use | Methods research and benchmarking. Not for clinical use |
| Licences | This dataset, its supporting runs and this card: CC BY 4.0. Generator, driver and analysis code: MIT |

## Purpose and status

The data are synthetic. Each row is one simulated adult with ARDS on veno-venous ECMO who goes through a weaning trial
in the Pulse Physiology Engine. The dataset was built for a methods paper about simulator-generated training data.
The paper reports three failure modes of such a pipeline, a residual instance of one of them and bookkeeping
defects, with a checklist to detect them, and shows how to evaluate a model trained and tested on a deterministic
simulator. Weaning prediction is the case study.

Version history:

| Version | What it is | Status |
|:--|:--|:--|
| v1 | Original generator; 5,000 patients (modelling cohort 3,957) | Documented flawed artifact (`DATA_CARD_v1.md`) |
| v2 | Corrected generator on the ELSO protocol; 5,000 patients | Superseded: contains residual F2 (`DATA_CARD_v2.md`) |
| v2.1 | v2 plus the gas-off fix | Run only as a 200-patient room-air pilot (Pilot A); never generated at full scale |
| v2.2 | v2.1 plus supplemental O2 at FiO2 0.30 for the whole protocol, a 10-min settle and a per-patient read-back | Dataset of record (this card) |

Compared with v2, the entry severities (recalibrated) and the physiology (gas-off fix, supplemental O2) differ.

## How it was generated

| Item | Value |
|:--|:--|
| Engine | Pulse REL_4_3_2, commit `e8a36497b8ba78e788dc201a6baf74e1c297c56f`, pinned. Java-off build; Pulse's data folders were copied from the matching local 4.3.2 install because that build does not generate them (as for v2) |
| Generator | `simulations/generate_labeled_dataset.py`, sha256 `cad1829ba011dbaf03ecbea1ea212eb141ee3e9f41fccd61c39b62e57464e804`; frozen copy `simulations/generate_labeled_dataset.v22_cad1829b.py` |
| Driver | `vastai/generate_parallel_v2.py`, sha256 `65fa008caf040399e432cf03ac441d8e6067a5d3a26c11fe415e0bb139fcd52b`; frozen copy `vastai/generate_parallel_v2.v22_65fa008c.py` |
| Setup script | `vastai/setup_vastai.sh` (sha256 prefix `272e1c53`) |
| Seed rule | Base seed 20261010; patient i (0-based) uses `random.seed(20261010+i)` and `np.random.seed(20261010+i)` |
| Command | `generate_parallel_v2.py --seed 20261010 --n-samples 5000 --workers 73 --entry-retire 0.37,0.12,-0.18 --output data/vv_ecmo_pulse_v22_5000.csv --resume` (all other options default) |
| Machine | vast.ai container, AMD EPYC 7B13, 73 workers, Ubuntu 22.04; 252.6 patients/h |
| Run | Resumed once, at 09:01, with an identical configuration (enforced by the driver's resume guard); 0 errors |

The manifest records the hashes, the arguments and the effective ELSO settings (`elso_effective`, including the
patient FiO2). The driver refuses a generator that cannot deliver O2.

### Protocol

The protocol follows Table 7 of the 2021 ELSO VV-ECMO guideline (Tonna et al., ASAIO J 67(6):601–610). Every constant,
with its source or a MODELLING CHOICE label, is in `ELSO_DEFAULTS` in the generator.

1. **Patient gas.** Supplemental O2 at FiO2 0.30 for the whole protocol, set as Pulse's ambient O2 fraction. A 10-min
   settle precedes the baseline, and each patient's delivered fraction is read back (`ambient_o2_fraction_readback`;
   a mismatch above 1e-6 raises an error). Source: ELSO Table 5, non-intubated readiness criterion, "no more than a
   moderate amount of supplemental O2 (example: ... FiO2 <=0.3 on high flow nasal cannula)"; 0.30 is that example's
   cap. Using it through the off-sweep challenge is our reading, since ELSO Table 7 states no FiO2 for the off-sweep
   blood gas. The value was chosen after the v2.1 room-air pilot (see below). Modelling choices: an exact FiO2 with no
   device flow, PEEP or dead-space effect, and the 10-min settle.
2. **Blood flow** held at 4.0 L/min (ELSO: weaning by reducing gas flow "with preserved higher blood flows"; 4.0 is
   the upper end of the 3–4 L/min in Grant's protocol, a modelling choice).
3. **Readiness** on full support (sweep 4 L/min, FdO2 1.0): PaO2 ≥ 70 mmHg plus the pH and RR checks of item 7
   (ELSO Table 5, non-intubated column).
4. **FdO2 wean** at full sweep: 1.0, 0.8, 0.6, 0.4, 0.21 (ELSO "decrements of approximately 20%", read as absolute 0.2
   steps). Tolerance: SpO2 > 92% or PaO2 ≥ 70 mmHg (ELSO Table 7 step 1).
5. **Sweep wean** at FdO2 0.21: 4, 3, 2, 1 L/min, then off (ELSO: decrements of 0.5–1 L/min to a goal of 1 L/min).
   Full sweep = 4 L/min is a modelling choice, and CO2 clearance is assumed linear in sweep. The pH and RR checks run
   at every sweep step.
6. **Off-sweep challenge** of 2 h (the lower bound of ELSO's "2–3 hours or longer"), with checkpoints 15, 30, 60
   and 120 min after the sweep-off reading, i.e. 20, 35, 65 and 125 min after switch-off (modelling choice; the
   sweep-off reading itself is 5 min after switch-off).
7. **Label** on the `trial_120min` reading (125 min after switch-off) (ELSO Table 7 step 4): off-sweep PaO2 ≥ 70 mmHg, pH ≥ 7.25 and RR ≤ 28/min. We read
   "acceptable pH" as pH ≥ 7.25 (ELSO Table 1 lists pH < 7.25 as an indication for VV-ECMO) and excessive work of
   breathing as RR > 28 (ELSO Table 5's criterion for intubated patients; ELSO gives no RR number for non-intubated
   patients).
8. Each protocol step simulates 5 min of physiology. This is a compute budget, not a clinical choice: ELSO says weaning
   may take hours to days.

### Physiology

- **Injury fixed for the trial** (`injury_mode='frozen'`). The lung injury at trial entry is set once per patient and
  does not change during the protocol. This removes F1, the scheduled recovery of v1.
- **Oxygenator prescribed by partial pressure** (`ecmo_actuation='v2'`). Pulse 4.3.2's ECMO component takes a blood
  flow and the substance concentrations of the returning blood; it has no sweep-gas or FdO2 input. The generator sets
  the outlet gas by partial pressure and converts it with the engine's own solubility, read at attachment:
  - outlet PCO2 = PvCO2 - s × (PvCO2 - 35 mmHg), with s = sweep / 4 L/min (35 mmHg is a modelling choice that makes
    full support normocapnic);
  - outlet PO2 = max(PvO2, 713 × FdO2 - 40 mmHg) (alveolar-gas-equation form assuming full equilibration; modelling
    choice);
  - gas is applied from attachment, and every actuation call must succeed or the patient is recorded as an error.
- **Gas off** (the v2.1 fix). While sweep is off, the outlet is re-matched to the current venous gas every 60 s
  (`gasoff_refresh_s`; the interval is a modelling choice). v2 matched it only once, at switch-off.
- **Patient model** (`patient_model='profile'`). Each Pulse patient is built from its own sex, age, weight and height.
  COPD (bronchitis 0.2, emphysema 0.3 per lung) and pulmonary fibrosis (0.2) are added as engine conditions; the
  severities are the values in Kitware's Pulse example scripts (modelling choice). Profiles respect Pulse 4.3.2's
  validity limits: age 18–65, and weight is redrawn until BMI is 16–30.
- **No ventilator.** Patients breathe spontaneously on FiO2 0.30.

### Entry severity and calibration

- Entry severity = initial severity × (1 - f), where f is set by the patient's recovery class (fast, medium or slow)
  plus N(0, 0.05) noise. The recovery class is computed from demographics, so **entry severity depends on demographics
  by construction**.
- One parameter is calibrated: a common offset added to the default fractions 0.80 / 0.55 / 0.25. It is chosen so
  that predicted success equals 79%, the VV-ECMO decannulation rate reported by Gerhardinger et al. (Crit Care Med
  2024; 179 of 227 patients). That is a whole-cohort rate: it includes patients who never reached a weaning trial, and
  their trials ran at about 1.5 L/min blood flow. It is a loose anchor, not a trial-level success rate.
- Outcome model used for the fit: a model of off-sweep PaO2, stratified by COPD and with a fibrosis × severity term,
  fitted on Pilot A v2.2 and Pilot A2 (n = 300; cross-validated rule accuracy 0.970; residual SD 1.42 mmHg without COPD
  and 1.50 mmHg with COPD). The fibrosis term removed a +1.06 mmHg bias for fibrosis patients at severities
  0.25–0.30. **The COPD stratification and the fibrosis × severity term were added after the pilots.**
- Result: offset -0.43, so f = 0.37 / 0.12 / -0.18 (fast / medium / slow). **The slow-class value is clipped to 0**:
  all 988 slow-class patients enter at their initial severity. Predicted success 0.789. Without the fibrosis term the
  offset would have been -0.40 (expected 0.790); v2's linear model gives -0.425.
- Validation: the rehearsal (seed 777, n = 200) predicted 0.786 and observed 0.780; the full run predicted 0.789 and
  observed 0.7924.

## Schema

One row per simulated patient; 951 columns. `patient_id` is unique (for example `VV_3256`).

| Family | Columns | Notes |
|:--|:--|:--|
| Run configuration | `generation_seed`, `patient_seed`, `injury_mode`, `ecmo_actuation`, `protocol`, `blood_flow_L_min`, `sweep_full_L_min`, `patient_fio2`, `ambient_o2_fraction_readback`, `gasoff_refresh_s`, `step_minutes`, `trial_checkpoints_min`, `trial_off_minutes`, `pulse_patient_model`, `pulse_copd_condition`, `pulse_fibrosis_condition`, `o2_conc_scale`, `entry_severity_override`, `gen_wall_s`, `pulse_available` | Constant across rows except the per-patient seed, the two condition flags and the wall time |
| Patient profile | `age`, `sex` (1 = male, 0 = female), `weight`, `height`, `bsa`, `ards_severity` (Berlin class: 0 mild, 1 moderate, 2 severe), `etiology`, `days_on_ecmo`, `has_copd`, `has_pulmonary_fibrosis`, `lung_compliance`, `pf_ratio_baseline` | The paper's 8 demographics are age, sex, BSA, ARDS class, etiology, COPD, fibrosis and days on ECMO |
| Hidden generator variables | `recovery_rate` (recovery class: 0 slow, 1 medium, 2 fast), `initial_ards_severity`, `entry_ards_severity`, `entry_ards_severity_left`, `entry_ards_severity_right` | Not observable at the bedside; never model features in the paper |
| Per-step readings | `<step>_<variable>`: blood gases and vitals (SpO2, PaO2, PaCO2, PvO2, pH, RR, HR, MAP and others), haemodynamics, lactate, creatinine and the applied injury (`<step>_ards_severity`, constant within a patient). ECMO steps also hold the engine's venous and arterial gas concentrations (`*_ven_o2_conc`, `*_art_o2_conc` and the CO2 pair) and the prescribed outlet partial pressures (`*_rx_po2`, `*_rx_pco2`) | Step prefixes in the table below |
| Summary columns | `*_improvement`, `max_*_during_wean`, `*_at_min_flow`, `trial_final_*`, `trial_*_change`, `trial_stable` | Inherited from v1; not used in the paper's analyses |
| Outcome | `weaning_success`, `failure_reason`, `protocol_phase_reached` | |

Protocol steps and their column prefixes:

| Protocol step | Column prefix |
|:--|:--|
| Pre-ECMO baseline | `baseline_` |
| Full support: flow 4.0 L/min, sweep 4 L/min, FdO2 1.0 | `bf_4_0L_` |
| FdO2 wean at full sweep: 0.8, 0.6, 0.4, 0.21 | `fdo2_80pct_`, `fdo2_60pct_`, `fdo2_40pct_`, `fdo2_21pct_` |
| Sweep 3, 2 and 1 L/min at FdO2 0.21 | `sg_75pct_`, `sg_50pct_`, `sg_25pct_` |
| Sweep off, read one 5-min step after switch-off | `sg_0pct_` |
| Off-sweep challenge checkpoints, timed from the sweep-off reading | `trial_15min_`, `trial_30min_`, `trial_60min_`, `trial_120min_` |
| After decannulation | `final_` |

The column names are inherited from v1, whose protocol had other steps. Columns for v1 steps that the ELSO protocol
does not run (the other `bf_*` flow levels and the intermediate `fdo2_*` levels) are present but empty. The 13
protocol steps that the paper's range checks cover are the full-support, FdO2, sweep and challenge rows above.

**Label.** `weaning_success` is 1 if the 120-min off-sweep reading has PaO2 ≥ 70 mmHg, pH ≥ 7.25 and RR ≤ 28/min, and 0
otherwise. `failure_reason` names the failed criterion (for example "Off-sweep PaO2 ... < 70 mmHg [ELSO T7]"). In v2.2
only the PaO2 part ever binds.

**What the paper's evaluation observes.** The reference model (the v1 model design, a standardised logistic regression,
retrained on v2.2) sees only what is available before the off-sweep challenge: the 8 demographics; the 7 vitals SpO2,
PaO2, PaCO2, pH, MAP, HR and RR after the FdO2 wean at full sweep (`fdo2_21pct_*`, "PRE") and at the first sweep step,
3 L/min (`sg_75pct_*`, "SW"); and the 7 differences SW - PRE. That gives 29 features. The observation-point analyses
also use the full-support vitals (`bf_4_0L_*`). The later sweep steps, the sweep-off reading, the challenge checkpoints
and the post-decannulation reading are unobserved, and they determine the label. The hidden generator variables are
never features; entry severity appears only as a univariate screen.

## Verified properties

Checked on 2026-10-21 by `experiments/v2/evidence/check_full_v22.py` (output
`check_full_vv_ecmo_pulse_v22_5000.json`), unless another source is named.

Integrity and provenance:
- The CSV hash matches the manifest; the generator and driver hashes and the Pulse release are the expected ones.
- 5,000 unique patients follow the seed rule. Every profile and every entry severity reproduces exactly from the seeds
  (5,000 of 5,000). The profiles are identical to v2's.
- Delivered FiO2 was read back as 0.300000 in all 5,000 patients.
- 0 errors in 5,000; 0 missing or non-finite cells in the 98 per-step vital columns; every patient completed the
  protocol.

Label mechanics:
- All 1,038 failures are the off-sweep PaO2 criterion. No patient fails readiness, the FdO2 wean or a sweep step.
- Every label equals the ELSO step-4 rule applied to the 120-min reading (minimum pH 7.372, maximum RR 23.4).
- 9 labels would differ if read at 60 min instead of 120 min. Within 2 mmHg of 70, the drift from 60 to 120 min is
  -0.143 to +0.253 mmHg.

Outcome and calibration:
- Success 0.7924 against a predicted 0.789. Blocks of 1,000 patients: 0.779, 0.802, 0.791, 0.788, 0.802. With COPD
  0.551, without COPD 0.890.
- Applied to the actual entry severities, the calibration model agrees with 96.8% of labels (rehearsal 98.0%); its
  off-sweep PaO2 residual is -0.45 ± 2.12 mmHg.

Population:
- Age 18–65, BMI 16.0–30.0, male 50.4%, COPD 28.7%, pulmonary fibrosis 18.1%; 266 patients have both conditions.
- Entry severity: minimum 0.0725, median 0.2325 (IQR 0.179–0.2925), maximum 0.3985; 34.2% at or below 0.20.

Physiological checks (the paper's checklist, v2.2 column):
- **Direction.** PaCO2 rises at the first sweep step in 100.0% of patients (5,000 of 5,000; median +0.43 mmHg, IQR
  0.36–0.50). RR rises and pH falls in all.
- **Dose-response.** The FdO2 wean lowers PaO2 at every step in 100%. PaCO2 rises from full sweep to sweep off in 100%
  (median +2.47 mmHg) and at every 1 L/min step in 93.6%. Blood flow is fixed, so the flow-ramp check does not apply.
- **Ranges.** PaO2 spans 59.7–167.4 mmHg over the 13 protocol steps (lowest at 15 min off sweep, highest at full
  support). The baseline minimum is 58.6 and the post-decannulation minimum 59.82. At the first sweep step PaO2 has
  median 105.0 and maximum 142.8; 0 of 5,000 readings exceed 700 mmHg. Full-support PaCO2 is 38.4–41.0 mmHg (median
  40.0). Over the 13 protocol steps pH is 7.372–7.431 and RR 9.55–23.44/min; full-support RR is at least 9.55 (no
  apnoea). No reading has pH < 7.25 or RR > 28; the closest are 0.12 pH units above 7.25 and 4.6/min below 28.
- **Conservation** (gas off means outlet gas equals inlet gas). Outlet minus venous PO2 at 120 min has median 0.003
  mmHg (range -0.019 to +0.010). Per patient, the largest absolute deviation at any checkpoint has median 0.0057,
  99th percentile 0.031 and maximum 0.052 mmHg. In v2 the median gap was 7.2 mmHg.
- **Distinctness.** 4,971 of 5,000 off-sweep PaO2 values are distinct at 4 decimals (all 5,000 unrounded). In Pilot A
  v2.2, 25 of 25 patients per severity are distinct.
- **Oracle ceiling.** The unperturbed CV AUC of the reference model is 1.000 (0.9997).
- **Cross-platform replay** (`experiments/v2/evidence/v22_replay_check.*`). Pulse on macOS arm64 reproduced the Linux
  x86 rows of 4 patients to within 2.5e-7 across 572 numeric columns, with identical labels. The patients were chosen
  deterministically: the one closest to 70 mmHg without COPD (VV_3256, off-sweep PaO2 69.9952), the closest with COPD
  (VV_4217, 69.9967), and the highest and lowest entry severity (VV_4593, VV_1534). Both near-threshold patients fail by
  less than 0.005 mmHg on both platforms. Delivered FiO2 was read back as 0.3 locally.
- **Independent check.** The checklist values were re-verified independently (`v22_independent_check.json`: 698
  numbers, 0 errors).

**One acceptance check failed narrowly and was accepted.** The gas-off check requires outlet minus venous PO2 ≤ 0.05
mmHg. Three patients exceed it, with a maximum of 0.052 mmHg. Their off-sweep PaO2 values are 98.4, 91.8 and 93.2
mmHg, far from the 70 mmHg threshold, so no label depends on the deviation. The check is recorded as failed in the
JSON and was judged benign (it reflects the 60-s refresh granularity).

## Known defects and properties

1. **Near-deterministic labels.** The unperturbed CV AUC is 1.000 (0.9997). PaO2 after the FdO2 wean predicts the
   label-defining off-sweep PaO2 with r = 0.998 (straight-line residual SD 1.09 mmHg), and one cutoff on that reading
   (84.4 mmHg) reproduces 98.4% of labels under 5-fold CV. This is a property of the simulator. The paper's reserve
   parameter rho (independent label flips) exists for it.
2. **A threshold on entry severity.** In the pilots, success is 1.00 up to entry severity 0.27 and falls between 0.28
   and 0.30 (both pilots pooled: 0.96 at 0.28, 0.56 at 0.29, 0.28 at 0.30). From 0.30 up, off-sweep PaO2 without
   COPD plateaus just below 70 mmHg (Pilot A means 69.5, 69.1 and 68.3 mmHg at 0.30, 0.35 and 0.40), so covariates
   (age, BMI, sex) decide those labels by sub-mmHg margins. In the full data, 432 patients (8.6%) end within 2 mmHg of 70,
   236 (4.7%) within 1 mmHg and 2 within 0.01 mmHg.
3. **Only off-sweep PaO2 decides.** Readiness, FdO2-wean and sweep-step checks never fail, and the pH and RR parts of
   the label never bind.
4. **Demographics are predictive by construction.** The 8 demographics predict the hidden entry severity with
   cross-validated R² 0.857, mainly through the Berlin class (R² 0.532 alone). Every fast-class patient (2,375; 47.5%)
   and every mild-ARDS patient (737) weans. Success by recovery class slow / medium / fast is 0.485 / 0.677 / 1.000.
   The demographics-only CV AUC (0.969) reflects this construction and is not evidence about patients.
5. **Clipped slow-class retirement.** The calibrated slow-class fraction (-0.18) is clipped to 0, so all 988
   slow-class patients enter at their initial severity.
6. **Choices made after the pilots.** FiO2 0.30 was chosen after the v2.1 room-air pilot showed COPD patients
   plateauing just under the 70 mmHg threshold; on room air, 79% success was reachable only by collapsing entry
   severity. The outcome model's COPD stratification and fibrosis × severity term were also added after the pilots.
7. **One failed acceptance check** (gas-off deviation 0.052 against a 0.05 mmHg threshold in 3 patients, all far from
   the label threshold), accepted as benign. See above.
8. **Heart rate is an engine readout of injury.** Full-support HR has Spearman correlation 0.92 with entry severity,
   and full-support HR alone has AUC 0.998 (median 114.4 bpm in failures, 68.5 bpm in weans). This is an engine
   property, not evidence about patients.
9. **Fibrosis is inert with COPD.** In Pulse 4.3.2, ARDS + COPD + fibrosis gives vitals identical to ARDS + COPD.
   266 patients have both conditions. Among slow-class COPD patients, fibrosis changes off-sweep PaO2 by -0.1 mmHg
   (95% CI -0.7 to +0.4), against -5.5 mmHg in slow-class patients without COPD.
10. **The trial response is tiny.** The first sweep step raises PaCO2 by a median 0.43 mmHg, which is 0.17 of the
    PaCO2 measurement-error SD used in the paper (2.55 mmHg at lambda 1). Under that sourced noise, the seven
    sweep-step deltas alone fall from AUC 0.9992 to 0.514 at lambda 1. Only noise-free simulation can see this effect.
11. **Labels carry no measurement error.** The paper's noise model perturbs features only. The same PaO2 error applied
    to the label reading would flip 11.4% of labels at lambda 1, 6.5% at 0.5 and 3.3% at 0.25.
12. **Same patients as v2, different labels.** v2 and v2.2 have nearly the same success rate (0.800 and 0.792), yet
    550 labels (11.0%) differ: 295 change from wean to fail (267 of them medium-class COPD patients) and 255 from fail
    to wean (235 slow-class). These mix three changes (gas-off fix, FiO2 0.30, recalibrated entry severity) and cannot be
    attributed to one. A matched rate says little about individual labels.
13. **Simplifications.** No ventilator; supplemental O2 is an exact ambient fraction with no device model; blood flow
    is fixed; each step simulates 5 min; the oxygenator outlet formulas are modelling choices on top of a prescriptive
    ECMO component; the population is limited to Pulse's validity domain (age 18–65, BMI 16–30); the calibration
    target is a loose whole-cohort anchor.

## Intended use

- Methods research on simulator-generated training data:
  - a benchmark for detecting generator artifacts, used together with v1 (three documented failure modes plus
    bookkeeping defects) and v2 (a residual device-model defect on the same 5,000 patients);
  - a test bed for evaluating models trained and tested on a deterministic simulator (oracle ceiling, unobserved
    reserve, sourced measurement noise, error structure);
  - reproducing the methods paper's results.
- **Not for clinical use.** The data are in silico only and carry no claim of clinical validity. Do not use them to
  train, validate or tune models for decisions about real patients, or as evidence about VV-ECMO physiology. The labels
  are a near-deterministic function of simulated inputs, the demographic effects are built in, and some strong
  predictors (heart rate) are engine properties.

## Supporting runs

All four runs used Pulse REL_4_3_2 on vast.ai (AMD EPYC 7B13, 73 workers). The three v2.2 runs used generator
cad1829b and driver 65fa008c; the v2.1 pilot used generator af4d6edf and driver 601a8ae3. Each CSV has a
`.manifest.json` beside it that holds its full hash.

| Run | File (sha256 prefix) | Design | Result |
|:--|:--|:--|:--|
| Pilot A v2.2 | `data/pilot_grid_v22.csv` (`528925db`) | 200 patients: the same seeds and fixed severities as v2.1's Pilot A (25 at each severity, 0.05–0.40) | 0 errors; 53.6 min; FiO2 read back 0.300000 in all; success 0.695; all 61 failures are off-sweep PaO2 < 70 |
| Pilot A2 | `data/pilot_fine_v22.csv` (`7fba2b58`) | 100 patients at severities 0.26–0.29 (seed 20261010, start 200) | 0 errors; FiO2 read back 0.300000 in all 100 |
| Rehearsal | `data/rehearsal_v22.csv` (`47ed555b`) | 200 patients, seed 777, the final retire fractions | Predicted success 0.786, observed 0.780 |
| v2.1 room-air Pilot A | `data/pilot_grid_v21.csv` (`45a37f3d`) | 200 patients, same seeds and severities as Pilot A v2.2, FiO2 0.21 | See the next section |

Pilot A v2.2 paired with the room-air pilot (same 200 patients, FiO2 the only change): off-sweep PaO2 is higher in
every patient (median +19.35 mmHg, range +7.09 to +45.34); 52 labels change from fail to wean and none from wean to
fail. Its acceptance checks (`check_pilot_v22.py`, output `check_pilot_pilot_grid_v22.json`) pass for provenance,
delivered FiO2, pairing, delivery and label mechanics. Four drift and gas-off thresholds, set from room-air data, are
exceeded by small margins and were judged benign (gas-off maximum 0.044 mmHg).

## The v2.1 room-air pilot and the FiO2 decision

v2.1 is v2 plus the gas-off fix: generator `simulations/generate_labeled_dataset.v21_af4d6edf.py` (sha256 prefix
af4d6edf), driver `vastai/generate_parallel_v2.v21_601a8ae3.py` (prefix 601a8ae3), Pulse REL_4_3_2. It was run only
as Pilot A, on room air, on 2026-10-19: 200 patients (25 at each fixed severity, 0.05–0.40), 0 errors, 47.5 min.
Every patient completed the protocol, and every failure is off-sweep PaO2 < 70. On full support, median PaCO2 was
40.3 mmHg and median PaO2 92 mmHg. PaCO2 rose at the first sweep step in 99.5% (median +0.35 mmHg). Gas-off outlet
minus venous PO2 at 120 min had median 0.0022 mmHg (range -0.013 to +0.007).

What the pilot showed:
- **Residual F2, measured directly.** Paired with v2 on the same 200 seeds and severities, with the gas-off refresh
  as the only difference (`f2_pilot_pair_v2_v21.*`), the fix shifts off-sweep PaO2 by a median -5.07 mmHg (IQR -5.43
  to -4.67). 35 of 200 labels flip from wean to fail and none the other way; pilot success falls from 0.61 to 0.435.
- **A COPD plateau on room air.** Mean off-sweep PaO2 at severities 0.05 / 0.10 / 0.15 / 0.20 is 69.8 / 69.6 / 68.5 /
  68.2 mmHg with COPD, against 87.7 / 84.4 / 79.6 / 75.3 without. COPD success is 0.38 / 0.33 / 0.17 / 0.00 (n = 8 / 6
  / 6 / 4); non-COPD success is 1.00 at all four.
- **v2's calibration method fails here.** Its linear outcome model over-predicts COPD off-sweep PaO2 at severity ≤
  0.20 by a mean 8.4 mmHg (rule accuracy in that group 37.5%, against 83.3% for a COPD-stratified model).
- **79% only by collapsing entry severity.** On room air, the stratified model reaches 79% only at offset +0.18 (retire
  0.98 / 0.73 / 0.43). There entry severity collapses to the 0.05 floor (median 0.053; 94.1% ≤ 0.20) and the label
  mostly tracks COPD (expected success 0.34 with COPD, 0.97 without). Inside v2's scan window (offsets -0.40 to +0.15),
  expected success is 50.8–77.2%.

**Decision (2026-10-19):** v2.2 = v2.1 plus supplemental O2 at FiO2 0.30 for the whole protocol. Three automated
reviewers examined it before the v2.2 pilots (19 findings: 1 high, 8 medium, 10 low; `review_v22_fio2_change.json`),
and the fixes added the 10-min settle, the per-patient read-back and the manifest record of the effective settings.
Local checks (`v22_fio2_check.*`, macOS arm64): on Pulse's StandardMale, switching the ambient O2 fraction from 0.21 to
0.30 raised PaO2 from 89.2 to 137.5 mmHg 600 s after the switch. The option `--patient-fio2 0.21` reproduces v2.1: 4
Pilot A patients replayed this way with the v2.2 generator matched the vast.ai rows to within 1.3e-7, with identical
labels.

## Provenance files

- Data: `data/vv_ecmo_pulse_v22_5000.csv` and `data/vv_ecmo_pulse_v22_5000.manifest.json`.
- Code: `simulations/generate_labeled_dataset.v22_cad1829b.py`, `vastai/generate_parallel_v2.v22_65fa008c.py`,
  `vastai/setup_vastai.sh`.
- Full-run checks: `experiments/v2/evidence/check_full_v22.py`, output `check_full_vv_ecmo_pulse_v22_5000.json`;
  rehearsal `check_full_rehearsal_v22.json`.
- After-values and checklist: `v22_after_facts.json`, `v22_claim_diff.json`, `c2_evidence_v22.json` and
  `v22_independent_check.json`, all in `experiments/v2/evidence/`.
- Cross-platform replay: `experiments/v2/evidence/v22_replay_check.*`.
- FiO2 change: `experiments/v2/evidence/v22_fio2_check.*` and `review_v22_fio2_change.json`.
- Pilots and calibration: `check_pilot_v22.py`, output `check_pilot_pilot_grid_v22.json`; `calibrate_v21_stratified.py`,
  outputs `calibration_pilot_v22_grid_fine_stratified_fibxsev.json` (v2.2) and
  `calibration_pilot_grid_v21_stratified.json` (room air); `f2_pilot_pair_v2_v21.*`; `vastai/check_pilot.py`.
- Evaluation (Section VII), with outputs in `experiments/v22/`:
  `experiments/v2_experiments.py --data data/vv_ecmo_pulse_v22_5000.csv --out experiments/v22`. Analysis environment
  `backend/.venv` (scikit-learn 1.9.0, LightGBM 4.7.0, XGBoost 3.4.1, pandas 3.0.5, numpy 2.5.2).
- Summaries: `data/DATASET_OF_RECORD.md` (v2.2 section) and `paper/methods/FACTS.md` (sections 2, 5, 6 and 7).
