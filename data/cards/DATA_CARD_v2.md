# Data card: VV-ECMO weaning dataset v2 (superseded)

**File:** `data/vv_ecmo_pulse_v2_5000.csv`

**Status:** superseded by v2.2 (`DATA_CARD_v2_2.md`). v2 contains a residual instance of the device-model failure F2,
called "residual F2" in the paper. It is kept as a documented artifact. Do not use it for results. Numbers measured on
v2 stay valid as v2 facts.

## At a glance

| Item | Value |
|:--|:--|
| Rows | 5,000 simulated patients, one row per patient |
| Columns | 949 |
| Label | `weaning_success` (1 = weaned, 0 = failed); success rate 0.800 (4,002 of 5,000; 998 failures) |
| CSV sha256 | `1962d15e452b79b8c7edd32e75d7b4da6f0aaf766356fca0a5b48eca3c10bb2f` |
| Manifest | `data/vv_ecmo_pulse_v2_5000.manifest.json` |
| Engine | Pulse Physiology Engine 4.3.2, tag REL_4_3_2, commit `e8a36497b8ba78e788dc201a6baf74e1c297c56f` |
| Generated | 2026-10-12 16:11 to 2026-10-13 12:21 (20.2 h), 0 errors, no resumes |
| Known defect | Residual F2: with sweep off, the oxygenator outlet kept a stale prescription, so off-sweep PaO2 is about 5 mmHg too high |
| Use | Documented artifact for methods research. Not for results. Not for clinical use |
| Licences | Dataset and this card: CC BY 4.0. Generator, driver and analysis code: MIT |

## Purpose and status

v2 was the first corrected generator. It removed the three failure modes found in v1 (F1 shared generative latent,
F2 silent device-model failure, F3 silent input dropout) and the bookkeeping defects, and it runs the ELSO weaning
protocol. After generation, a conservation check (gas off means outlet gas equals inlet gas) found a residual instance
of F2: with sweep off, the oxygenator outlet was matched to the venous gas only once, at switch-off. The fix (v2.1)
and supplemental O2 (v2.2) led to the dataset of record, v2.2.

v2 is kept for two reasons. It is a clean example of a defect that a matched success rate hid. And it shares its
5,000 patient profiles with v2.2, which makes paired comparisons possible.

| Version | What it is | Status |
|:--|:--|:--|
| v1 | Original generator; 5,000 patients (modelling cohort 3,957) | Documented flawed artifact (`DATA_CARD_v1.md`) |
| v2 | Corrected generator on the ELSO protocol; 5,000 patients | Superseded: contains residual F2 (this card) |
| v2.1 | v2 plus the gas-off fix | Run only as a 200-patient room-air pilot (Pilot A); never generated at full scale |
| v2.2 | v2.1 plus supplemental O2 at FiO2 0.30, a 10-min settle and a per-patient read-back | Dataset of record |

## How it was generated

| Item | Value |
|:--|:--|
| Engine | Pulse REL_4_3_2, commit `e8a36497b8ba78e788dc201a6baf74e1c297c56f`, pinned. Pulse's data folders (config, ecg, environments, nutrition, patients, states, substances) were copied from a local 4.3.2 install because the Java-off build does not generate them |
| Generator | `simulations/generate_labeled_dataset.py`, sha256 `d8492790c5ba5f00028b00139d9a1810248fb76af50ca519fef8f41f31562e0c`; frozen copy `simulations/generate_labeled_dataset.v2_d8492790.py` |
| Driver | `vastai/generate_parallel_v2.py`, sha256 `2ee17965ee231a65c3fd44158c5f40ff7ec678931c602bc84836c6bafbdee8a5`; frozen copy `vastai/generate_parallel_v2.v2_2ee17965.py` |
| Seed rule | Base seed 20261010; patient i (0-based) uses `random.seed(20261010+i)` and `np.random.seed(20261010+i)` |
| Command | `generate_parallel_v2.py --seed 20261010 --n-samples 5000 --workers 85 --entry-retire 0.565,0.315,0.015 --output data/vv_ecmo_pulse_v2_5000.csv --resume` (all other options default) |
| Machine | vast.ai container, AMD EPYC 7B12, 85 workers, Ubuntu 22.04 |
| Provenance pinning | Pulse release, seed rule, hashes in the manifest, and the driver's mixing guard |

### Protocol

The same ELSO protocol as v2.2 (Table 7 of the 2021 ELSO VV-ECMO guideline; Tonna et al., ASAIO J 67(6):601–610).
Every constant, with its source or a MODELLING CHOICE label, is in `ELSO_DEFAULTS` in the generator.

- Blood flow held at 4.0 L/min.
- Readiness on full support: PaO2 ≥ 70 mmHg plus pH and RR checks.
- FdO2 wean at full sweep: 1.0, 0.8, 0.6, 0.4, 0.21; tolerance SpO2 > 92% or PaO2 ≥ 70 mmHg.
- Sweep wean: 4, 3, 2, 1 L/min, then off; pH and RR checks at every sweep step.
- Off-sweep challenge of 2 h with checkpoints 15, 30, 60 and 120 min after the sweep-off reading (20, 35, 65 and
  125 min after switch-off; `sg_0pct_` is read 5 min after switch-off).
- Label: ELSO step-4 criteria on the `trial_120min` reading (125 min after switch-off) (off-sweep PaO2 ≥ 70 mmHg, pH ≥ 7.25, RR ≤ 28/min).
- 5 min of physiology per protocol step.

Differences from v2.2: the patient breathes room air (FiO2 0.21, a modelling choice), with no settle and no read-back;
and with sweep off the oxygenator outlet is set to the venous gas once, at switch-off.

### Physiology

- Lung injury fixed for the trial (`injury_mode='frozen'`).
- Oxygenator outlet prescribed by partial pressure in Pulse's own units (`ecmo_actuation='v2'`): outlet PCO2 = PvCO2 -
  s × (PvCO2 - 35 mmHg) with s = sweep / 4 L/min, and outlet PO2 = max(PvO2, 713 × FdO2 - 40 mmHg). Both formulas are
  modelling choices. Gas is applied from attachment.
- Each Pulse patient is built from its own sex, age, weight and height (`patient_model='profile'`), with Pulse COPD
  (bronchitis 0.2, emphysema 0.3 per lung) and pulmonary fibrosis (0.2) conditions for patients with those
  comorbidities. The severities are the values in Kitware's Pulse HowTo examples (modelling choice). Profiles respect
  Pulse 4.3.2's validity limits: age 18–65, BMI 16–30.
- No ventilator: patients breathe room air spontaneously.

### Calibration

- `--entry-retire 0.565,0.315,0.015` is the generator's default fractions (0.80 / 0.55 / 0.25) shifted by one common
  offset, -0.235. The offset was chosen so that predicted success equals 79%, the VV-ECMO decannulation rate of
  Gerhardinger et al. (Crit Care Med 2024). That is a whole-cohort rate and a loose anchor, not a trial-level success
  rate.
- Outcome model: OLS of off-sweep PaO2 on severity, sex, age, BMI, COPD and fibrosis, fitted on Pilot A v2 (severities
  0.15–0.35, n = 125; R² 0.932, residual SD 2.2 mmHg; the PaO2 ≥ 70 rule matches 93.6% of those labels). The fit
  replays the generator's own patient draws, which is exact for all 5,000 patients.
- The default fractions would have given 93.2% success.
- Validation: the rehearsal (seed 777, n = 200) predicted 81.0% and observed 82.0%; the full run predicted 79.0% and
  observed 80.0%. The rule matches 96% of individual labels in both.
- The residual F2 biased off-sweep PaO2 upward. The calibration absorbed that bias at population level (see Known
  defects).

## Schema

The layout is the same as v2.2's; see the schema section of `DATA_CARD_v2_2.md` for the column families and the
step-to-prefix table. In short:

- One row per simulated patient; 949 columns; `patient_id` unique.
- Run configuration columns; patient profile (`age`, `sex` with 1 = male, `weight`, `height`, `bsa`, `ards_severity`
  as the Berlin class with 0 mild, 1 moderate and 2 severe, `etiology`, `days_on_ecmo`, `has_copd`,
  `has_pulmonary_fibrosis`); hidden generator variables (`recovery_rate` with 0 slow, 1 medium and 2 fast,
  `initial_ards_severity`, `entry_ards_severity` and its left and right parts); per-step readings; v1-era summary
  columns; outcome (`weaning_success`, `failure_reason`, `protocol_phase_reached`).
- Step prefixes: `baseline_`, `bf_4_0L_` (full support), `fdo2_80pct_` to `fdo2_21pct_` (FdO2 wean), `sg_75pct_` to
  `sg_25pct_` (sweep 3, 2, 1 L/min), `sg_0pct_` (sweep off), `trial_15min_` to `trial_120min_` (off-sweep challenge),
  `final_` (after decannulation). Columns for v1 steps that the ELSO protocol does not run are present but empty.
- `patient_fio2` is 0.21 in every row. v2 lacks the two columns that v2.2 added, `ambient_o2_fraction_readback` and
  `gasoff_refresh_s`.
- Compared with v1, v2 adds run-configuration columns, the entry-severity columns, and per-step ECMO gas columns: the
  engine's venous and arterial gas concentrations (`*_ven_o2_conc`, `*_art_o2_conc` and the CO2 pair) and the
  prescribed outlet partial pressures (`*_rx_po2`, `*_rx_pco2`). The residual-F2 symptom is read from
  `trial_120min_rx_po2` minus `trial_120min_pvo2`.

**Label.** `weaning_success` is 1 if the 120-min off-sweep reading has PaO2 ≥ 70 mmHg, pH ≥ 7.25 and RR ≤ 28/min, and
0 otherwise. Only the PaO2 part ever binds.

**What the paper's evaluation observes.** The paper's evaluation runs on v2.2. The superseded run of the same analysis
on v2 (FACTS.md section 7-v2) used the same 29 features: the 8 demographics, the 7 vitals after the FdO2 wean at full
sweep (`fdo2_21pct_*`) and at the first sweep step (`sg_75pct_*`), and their 7 differences. The later sweep steps, the
off-sweep challenge and the post-decannulation reading are unobserved. Those v2 results may be quoted only as v2
results.

## Verified properties

From the verification of 2026-10-13 and the later re-checks recorded in `paper/methods/FACTS.md`.

- All 5,000 ids present, 0 duplicates, constant configuration; 0 errors.
- Success 0.800, with no drift across blocks of 1,000 patients (0.794, 0.811, 0.804, 0.791, 0.802).
- Every one of the 998 failures is the ELSO off-sweep PaO2 criterion. No patient failed readiness, the FdO2 wean or a
  sweep step.
- 0 missing values in the 98 per-step vital columns; 0 non-finite cells.
- Ranges: PaO2 57.6–115.4 mmHg over the protocol steps; lower values occur only at the pre-ECMO baseline and the
  post-decannulation reading (53.1 including the latter). Full-support PaCO2 38.0–41.4 mmHg (median 40.2). Over the 13
  protocol steps, pH 7.387–7.436 and RR 9.06–22.56/min; RR 24.0 occurs only at the pre-ECMO baseline and
  post-decannulation readings. No apnoea.
- Direction: PaCO2 rises at the first sweep step in 97.8% of patients (4,888 of 5,000), median +0.32 mmHg.
- Dose-response: gas exchange from attachment, as intended. PaCO2 rises at every sweep step in 71.6% and at the
  sweep-off step in 78.3%.
- Distinctness: 4,951 of 5,000 off-sweep PaO2 values are distinct (4 decimals). In Pilot A v2, 25 of 25 patients per
  severity are distinct (HR, PaCO2, MAP, PaO2), and the outcome is mixed at the boundary (severity 0.25: 88% wean).
- Seed rule: replaying the profile code reproduces all 5,000 profiles exactly (the 2026-10-13 check sampled 200).
- Population: age 18–65, BMI 16.0–30.0, male 50.4%, COPD 28.7%, fibrosis 18.1%; entry severity 0.052–0.394 (median
  0.171).
- Within-severity effects (Pilot A v2, OLS over severities 0.15–0.35, n = 125, R² 0.932): COPD -5.0 mmHg, fibrosis
  -2.7 mmHg, BMI -0.24 mmHg per kg/m², age +0.06 mmHg per year.
- Cross-platform: replaying 8 patients with the v2 generator on Apple-silicon macOS reproduced the Linux x86 rows to
  within 3.4e-7 in every numeric column (PaO2 columns within 3e-8); 471 of 935 columns were bit-identical; all 8
  labels were identical.
- Screens: demographics-only CV AUC 0.961; entry severity 0.990; fibrosis 0.806. Oracle ceiling 1.000.

## Known defects and properties

**Residual F2, the reason v2 is superseded.**
- Mechanism: with sweep off, v2 set the oxygenator outlet to the venous gas once, at switch-off. That venous blood
  was still being oxygenated by the circuit at the last sweep step (outlet PO2 about 110 mmHg at 1 L/min), so the
  prescription was too high. Venous PO2 settles within the first 5 min (from 45.6–51.3 to 38.5–43.4 mmHg in the
  replayed patients) while the outlet stays put. It is a stale prescription, not slow drift.
- Symptom in the data: during the 2 h challenge (read at 120 min), the prescribed outlet PO2 exceeds the engine's
  venous PO2 by a median 7.2 mmHg (IQR 6.9–7.4), and the gap is positive in all 5,000 patients. "Gas off" still added
  oxygen. The stale prescription also kept clearing CO2: in paired room-air pilots that differ only in the gas-off
  refresh, PaCO2 rose when sweep was switched off in 89.0% of patients without the fix and in 100% with it (median
  +0.37 and +0.70 mmHg). In the full v2 data, PaCO2 rises at the sweep-off step in only 78.3% of patients (v2.2: 100%).
- Size: replaying 8 v2 patients with and without a true gas-off circuit (`f2_gasoff_residual.*`) shows that the stale
  prescription raised off-sweep PaO2 by a median 5.1 mmHg (range 4.3–6.1); PaCO2 changed by +0.1 mmHg; 3 of 8 labels
  flip from wean to fail. Six of the 8 were chosen near the 70 mmHg threshold, so 3 of 8 is not a flip rate. On 200
  paired pilot patients (same seeds and severities, v2 against v2.1), the fix shifts off-sweep PaO2 by a median -5.07
  mmHg and flips 35 labels from wean to fail and none the other way.
- Extrapolation to the 5,000 rows (not simulated per patient): a per-row model of the shift predicts 966 label flips
  (19.3%), which would lower success from 80.0% to 60.7%.
- Effect: the v2 label "off-sweep PaO2 ≥ 70 mmHg" corresponds to roughly 65 mmHg of true native-lung PaO2. The
  calibration to 79% absorbed the bias at population level, which is why the success rate did not show it.
- Detection: the conservation check finds it. It was run only after the dataset had been generated.
- Fix: v2.1 re-matches the outlet to the current venous gas every 60 s. The patched generator reproduces the true
  gas-off replay exactly (off-sweep PaO2 difference 0.0 mmHg and identical labels in all 8 patients;
  `f2_gasoff_fix_check.*`).

**Other properties.**
- The outcome is close to deterministic given entry severity and the patient profile (oracle AUC 1.000 at reserve
  rho = 0). This is a property of the simulator; the paper's reserve parameter rho exists for it.
- The trial response is small: the first sweep step changes PaCO2 by only +0.32 mmHg (median), because Pulse's
  spontaneously breathing patient compensates by raising RR.
- Patients breathe room air without a ventilator, so ELSO Table 5's non-intubated criteria apply.
- Demographics are predictive by construction: the 8 demographics predict the hidden entry severity with
  cross-validated R² 0.863 (Berlin class alone 0.310, the other seven 0.505). Every fast-class patient (2,375) and
  every mild-ARDS patient (737) weans. Success by recovery class slow / medium / fast is 0.249 / 0.844 / 1.000.
- Fibrosis is inert when combined with COPD: 266 of the 5,000 patients have both conditions, and for them fibrosis
  has no effect.
- On the same 5,000 patients, 550 labels (11.0%) differ between v2 and v2.2 although the success rates are nearly
  equal (0.800 and 0.792).

## Intended use

- Methods research: a documented residual defect for testing detection methods (a conservation check finds it; the
  success rate does not); paired comparisons with v2.2 on the same 5,000 patients; reproducing the v2-labelled numbers
  in the paper.
- Do not use v2 for results or model development; use v2.2.
- Not for clinical use. The data are in silico only and carry no claim of clinical validity.

## Supporting runs

Each has a `.manifest.json` beside it.

- `data/pilot_grid.csv`: Pilot A before the patient-model fix (standard patient files; superseded). It is the F3
  evidence: every vital takes exactly 2 distinct values at every severity.
- `data/pilot_grid_v2.csv`: Pilot A with the v2 generator, a severity grid of 25 patients at each of 8 fixed
  severities (0.05–0.40). Its severities 0.15–0.35 were used to fit the calibration model.
- `data/rehearsal.csv`: rehearsal, seed 777, 200 patients.

## Provenance files

- Data: `data/vv_ecmo_pulse_v2_5000.csv` and `data/vv_ecmo_pulse_v2_5000.manifest.json`.
- Code: `simulations/generate_labeled_dataset.v2_d8492790.py` and `vastai/generate_parallel_v2.v2_2ee17965.py`.
- Residual F2 evidence: `experiments/v2/evidence/f2_gasoff_residual.*`, `f2_gasoff_fix_check.*` and
  `f2_pilot_pair_v2_v21.*`.
- Patient-model evidence: `experiments/v2/evidence/f3_*`.
- Calibration: `experiments/v2/evidence/calibrate_entry_retire.py`.
- Superseded evaluation: `experiments/v2_experiments.py`, outputs in `experiments/v2/`.
- Summaries: `data/DATASET_OF_RECORD.md` (v2 section) and `paper/methods/FACTS.md` (sections 2, 3, 5, 6 and 7-v2).
