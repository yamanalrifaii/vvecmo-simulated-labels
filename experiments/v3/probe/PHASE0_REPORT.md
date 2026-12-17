# Phase 0 probe: Pulse 4.4.0 ECMO device for the v3 generator (2026-10-23)

Scripts and outputs in this folder: `probe_pulse440.py` (4 v2.2 replay patients, v2.2 ELSO protocol, 30-s logging) →
`out/probe_summary.json`, `out/<id>_timeseries.csv`, `probe.stdout`; `zero_sweep_variants.py` (StandardFemale, ARDS 0.3,
ambient FiO2 0.30) → `out/zero_sweep_variants.json`. Engine: Pulse REL_4_4_0 (commit 5e29e5b1) built locally on macOS
arm64 in `~/pulse440` (own venv; one local patch to an example program only, `~/pulse440/local_macos_patch.diff`),
installed in `~/pulse-install-4.4.0`. Profiles and entry severities regenerated from the v2.2 seeds and asserted equal to
the v2.2 CSV. Oxygenator: Kitware's own Schmidt digital-twin settings (`src/python/pulse/study/ECMO_analysis/
SchmidtEtAlDigitalTwins.py` lines 99-111, "Quadrox PLS specs": IVC drainage, RA return, diffusing capacity O2 0.53 and
CO2 14.0 mL/min/mmHg, oxygenator liquid 250 mL, gas 215 mL, supply pressure 0).

## Verdict: go, with conditions

The real device runs, responds in the right directions and at realistic transfer rates, settles within one step for
PaCO2, and runs at a speed similar to v2.2. Four engine-side problems must be designed around, and one of them
(zero-sweep behaviour at FdO2 1.0) decides which protocols v3 can simulate.

## Findings

1. **Engine defaults give impossible physiology.** With Pulse's default diffusing capacities (5 and 10 mL/s/mmHg, i.e.
   ~570x and ~43x Kitware's Quadrox values) a smoke test gave circuit PO2 > 5,000 mmHg, PaCO2 rising on full sweep and
   membrane "transfer" of about -110 L/min; no error was raised. Use the Quadrox values.
2. **Zero sweep at FdO2 1.0 keeps oxygenating (conservation failure).** Switching sweep 4 → 0 or 1 → 0 at FdO2 1.0: O2
   transfer stays ~165-167 mL/min for 60 min, oxygenator gas PO2 stays ~712 mmHg, outlet minus inlet PO2 ~347 mmHg, CO2
   flows back into blood (-11.3 mL/min). At FdO2 0.21 (4 → 0 or 1 → 0) the gas equilibrates with venous blood within
   ~2-5 min and transfer is ~0.001-0.002 mL/min at 60 min. Our reading of the code (inference): the stagnant gas node is
   re-balanced to its fixed volume each step, so with no N2 present O2 is regenerated. ELSO order (FdO2 to 0.21 before
   sweep off) avoids it; protocols that switch sweep off from high FdO2 (e.g. ECMO-Free-style) need a workaround and the
   conservation check per protocol. Worth reporting to Kitware.
3. **Oxygenator gas volume setting is silently ignored.** Set 215 mL; the gas compartment reads 100 mL (engine
   baseline). In the model source only the liquid volume is applied at connection. Input round-trip failure (F3 class).
4. **Two respiratory outputs are not usable as logged.** PhysiologicDeadSpaceTidalVolumeRatio is identical at full
   support and off sweep (computed against a baseline tidal volume); use the clinical (Bohr-Enghoff) ratio instead.
   RespiratoryMusclePressure is the absolute node pressure (~1,030 cmH2O); effort needs the gauge value and within-breath
   sampling.

## Probe on the four v2.2 replay patients (ELSO protocol; FdO2 0.21 before sweep off)

| Patient | Wall s | Label 4.4.0 / v2.2 | Off-sweep PaO2 4.4.0 / v2.2 | 1st sweep step ΔPaCO2 | Full sweep → off ΔPaCO2 (5 min) | FdO2 wean ΔPaO2 | FdO2 wean ΔPaCO2 |
|---|---|---|---|---|---|---|---|
| VV_3256 | 614 | 1 / 0 | 70.76 / 70.00 | +0.87 / +0.49 | +5.07 / +2.21 | -74.4 / -22.0 | -1.55 / +0.76 |
| VV_4217 | 596 | 1 / 0 | 74.55 / 70.00 | +0.95 / +0.48 | +5.38 / +2.49 | -84.0 / -21.9 | -1.20 / +0.17 |
| VV_4593 | 607 | 0 / 0 | 66.11 / 64.01 | +1.02 / +0.53 | +5.66 / +2.35 | -83.1 / -20.8 | -1.74 / +0.15 |
| VV_1534 | 578 | 1 / 1 | 115.78 / 129.41 | +0.41 / +0.54 | +2.85 / +2.30 | -85.0 / -22.8 | -0.14 / -0.15 |

(Δ values: 4.4.0 / v2.2, mmHg. Off-sweep PaO2 = label reading, 125 min after switch-off.)

- **Zero sweep (Q1):** O2 transfer 0.055-0.079 mL/min at 2 min, 0.0033-0.0048 at 5 min, ≤ 0.0005 at 125 min; largest
  |O2 transfer| after 5 min 0.0040 mL/min. On full support: O2 170.6-178.8 mL/min, CO2 131.5-133.9 mL/min.
- **Responses (Q2):** sweep-off PaCO2 rise 1.24-2.41x v2.2; first sweep step 0.76-1.98x; FdO2 wean lowers PaO2
  3.38-3.99x as much as in v2.2.
- **FdO2 → PaCO2 (Q3):** -0.14 to -1.74 mmHg (v2.2: -0.15 to +0.76), the same sign as Ukita et al.'s 2-3 mmHg decrease.
- **Settling (Q4):** off sweep 5 → 125 min: PaCO2 -0.03 to +0.24 mmHg, PaO2 -1.07 to -1.85 mmHg, HR -0.84 to +0.81 bpm.
- **Labels (Q5):** both patients that failed v2.2 by < 0.005 mmHg now wean (they were chosen at the threshold: not a flip
  rate); off-sweep PaO2 shifts +0.8, +4.6, +2.1 and -13.6 mmHg. A new calibration will be needed.
- **Failure physiology:** off sweep pH 7.369-7.397, RR 13.8-21.9/min, PaCO2 38.9-41.7 mmHg: still no CO2 or RR failure in
  these spontaneously breathing patients. EtCO2 is live (32.4-36.5 mmHg off sweep), so PetCO2/PaCO2 can be computed.
- **Cost (Q6):** 578-614 s wall per patient (whole protocol, 4 in parallel on a 10-core laptop), similar to v2.2.

## Implications for the v3 plan

- Pin the oxygenator configuration (Quadrox values) and assert it by read-back where possible; never rely on defaults.
- Keep FdO2 < 1 at sweep switch-off, or work around finding 2, and run the conservation check for every protocol
  variant (this is the residual-F2 lesson again, now inside the engine).
- The CO2/effort failure gap remains: adding the device does not by itself produce CO2 or effort failures. Mechanical
  ventilation (as in the clinical cohorts) is the next design question.
- Larger trial responses may make the trial response measurable under noise; to be tested on a pilot.

# Phase 1a: ventilated patients (2026-10-23/24; user decision: add mechanical ventilation, ELSO protocol only)

Scripts: `probe_ventilated.py` (modes `cpap_default`, `cpap5`, `pcac`; `--ti`), `vent_mode_check.py`, `cpap_cycle_check.py`;
outputs in `out_vent/`. Ventilator settings (sourced): PEEP 10 cmH2O (ELSO Table 5), FiO2 0.60 during the trial (Lazzari
clinical cohort, ECMO-Free Phase 2, ELSO Table 5 ceiling); pressure support 10 (Lazzari Table 1) or pressure control
10 above PEEP with backup RR 10 (ELSO Table 3, CESAR); inspiratory period and CPAP cycle flow are modelling choices.

## Engine findings

5. **Pulse 4.4.0 has no respiratory fatigue or work-of-breathing model.** `RespiratoryModel::CalculateFatigue()` is an empty
   stub ("ToDo"), and the release notes list "Work of breathing and respiratory fatigue models" under planned
   improvements. Effort failure (Lazzari's main mechanism) cannot arise from modelled physiology; the pleural-pressure
   swing (delta Pes proxy) stayed 4-12 cmH2O in every run and never reached 15.
6. **CPAP / pressure support with default cycling distorts breathing even in a healthy patient.** StandardMale, no ARDS,
   Kitware's HowTo settings (PS 8, PEEP 5, FiO2 0.21), 600 s: RR 62.5, VT 119 mL, PaCO2 58.2, PaO2 38.2 (unventilated: RR
   12.0, VT 513 mL, PaCO2 37.9). An explicit expiration cycle flow of 5 L/min gives plausible breathing (healthy RR 16.0,
   VT 496 mL, PaCO2 43.0; ARDS 0.3 RR 27.3, VT 322 mL, PaCO2 52.5); 10 L/min gives apnoea at ARDS 0.3, 20 L/min at both.
   Over the ELSO protocol with 5 L/min, 4 of 6 patients were apnoeic at 125 min off sweep (one already at baseline).
7. **Ventilator trigger settings cannot be set from Python.** The 4.4.0 serializer writes InspirationPatientTriggerFlow /
   Pressure to non-existent protobuf fields (InspirationCycleFlow / InspirationCyclePressure): AttributeError, all modes.
8. StandardMale with ARDS 0.7 failed to initialise (severities 0.5 and 0.9 initialised).

## Pressure control, assisted (PC-AC): the usable mode

- Baseline and on ECMO plausible (the three moderate replay patients on the ventilator before ECMO: PaCO2 47.2-48.0,
  RR 21.3-22.6, VT 361-386 mL; the mild patient PaCO2 43.5, RR 18.3, VT 414 mL).
- Off sweep the mild patient (VV_1534, entry 0.09/0.055) stays stable for 125 min at every inspiratory time; the three
  moderate patients (entry 0.29-0.40) decompensate with rising RR and PaCO2, then reach a non-physiological locked state
  (brief apnoea, then constant RR and VT while PaCO2 rises to 123-185 mmHg).
- Inspiratory-time sensitivity (first failure during the challenge; first criterion RR > 28 in every case):

| Patient | Fails at Ti 0.8 / 1.0 / 1.5 s | Minutes to first failure |
|---|---|---|
| VV_3256 | yes / yes / yes | 13.5 / 32.0 / 16.0 |
| VV_4217 | yes / yes / yes | 12.0 / 24.0 / 12.5 |
| VV_4593 | yes / yes / yes | 15.0 / 39.0 / 14.0 |
| VV_1534 | no / no / no | none |

- Reading: the binary outcome is robust to the inspiratory time in these four patients, the timing is not (2-3x). With
  FiO2 0.60 no replay patient approaches the PaO2 criterion, so failures in this arm are ventilatory only: the mirror image
  of v2.2, where every failure was hypoxemic. The failure mechanism is set by design choices (ventilation, FiO2), not by
  patient physiology, and without a fatigue model the decompensation is an engine controller/ventilator interaction.

# Phase 1: v3 generator and smoke run (2026-10-24; user chose the two-arm design)

Code: `simulations/generate_v3.py` (V3_DEFAULTS with sources; `derive()` computes every derived column from the protocol
log), `simulations/run_v3.py` (driver: manifest with hashes, errors file, resume guard), `simulations/rederive_v3.py`
(re-derive labels from saved time series), `simulations/check_v3_pilot.py`. Smoke run `data/v3/smoke_v3.csv` (+ `_ts/`,
`_logs/`, manifest): patients 0-7 (seeds 20261010 + i, one per severity 0.05-0.40, same as v2.2 Pilot A), both arms;
16 rows, 0 errors, 45 min on 4 workers, 653-707 s per run; all read-backs ok. Two earlier attempts failed on driver bugs
(request-order assertion; relative output paths after the chdir into Pulse's folder); their files are in
`data/v3/failed_runs/`. Labels re-derived with the sustained rules in `data/v3/smoke_v3.rederived.csv` (readings identical).

- **Spontaneous arm:** weans at 0.05-0.35, fails at 0.40 (PaO2 < 70 from 1.0 min). Paired with v2.2 Pilot A: labels agree
  in 7 of 8 (v2.2 failed the 0.30 patient, v3 weans it); off-sweep PaO2 v3 minus v2.2 median -4.7 mmHg (-19.0 to +5.6).
  Responses (medians): first sweep step PaCO2 +0.92, sweep off (5 min) +4.22 mmHg; FdO2 wean PaO2 -83.4, PaCO2 -0.99 mmHg;
  off sweep 5 → 125 min PaCO2 +0.16, PaO2 -1.47 mmHg (settled). No apnoea, no PaCO2 > 100.
- **Ventilated arm:** weans at 0.05-0.20, fails at 0.25-0.40, always first on RR > 28 (5.5-17.0 min after switch-off);
  agrees with v2.2 in 6 of 8; off-sweep PaO2 64-182 mmHg above v2.2 (FiO2 0.60, PEEP 10). Responses: first sweep step
  PaCO2 +1.91, sweep off +9.93 mmHg; FdO2 wean PaO2 -152.8 mmHg. After failure the engine runs away (apnoea and PaCO2 > 100
  in all 4 failing patients), as in Phase 1a; labels stop at the first failure.
- **Single-sample RR is unreliable in the PC-AC arm.** At low severity, RR within a sweep step alternates between the
  backup rate (8-10) and isolated spikes of 26-37/min at pH >= 7.36 (patient-ventilator periodic breathing at low CO2), so
  a single 30-s sample tripped the sweep-wean RR criterion in 2 patients. Rule adopted (MODELLING CHOICE): a challenge
  criterion counts only after 3 consecutive samples (1.5 min), and step checks use the median of the last 5 samples
  (2.5 min); this removes both spurious failures and leaves every off-sweep failure time unchanged.
- Conservation at zero sweep: |membrane O2 transfer| from 10 min off sweep at most 0.28 mL/min and |CO2| 0.98 mL/min (the
  larger values only in ventilated patients after the runaway; 0.003-0.035 mL/min CO2 in the others).

# Pre-pilot checks (2026-10-24; experiments/v3/checks/)

`v3_smoke_checks.py` on the 16 smoke rows (step values = median of the last 5 samples):
- Dose-response passes in all 16: each FdO2 step lowers PaO2 and membrane O2 transfer, each sweep step lowers membrane
  CO2 transfer. Conservation with gas off, before any failure: |outlet - inlet| PO2 <= 0.003 / PCO2 <= 0.004 mmHg
  (spontaneous), 0.04 / 0.12 mmHg (ventilated); membrane transfer <= 0.25 mL/min. Ranges before failure: spontaneous
  PaO2 58-190, PaCO2 32-43, pH 7.36-7.47, RR 5.6-22; ventilated PaO2 101-404, PaCO2 34-60, pH 7.23-7.46, RR 7.9-37.5.
- **Direction test failed with 5-min sweep steps** in 4 of 8 spontaneous patients (PaCO2 fell at a step, up to -1.85 mmHg
  at sweep off). Cause: the 4.4.0 ventilatory controller overshoots and has not settled 5 min after a sweep change (VV_0001:
  PaCO2 peaks at 2.5 min of the 1 L/min step and is still falling at 5 min; after switch-off it overshoots to 42.6 at
  30 s and settles at ~38.5 by 4.5 min). `settle_and_osc_tests.py` T1: with **10-min sweep steps** PaCO2 rose at every step
  in all 4 retested patients (+0.21 to +1.93 mmHg per step; off-sweep 10 min within 0.3 mmHg of 125 min). Adopted:
  sweep steps 10 min (Collins 2023: 5-10-min intervals), FdO2 steps 5 min. Chosen after the smoke run.
- **Arm difference in the sweep-off PaCO2 rise** (~10 vs ~4 mmHg from full sweep): both arms lose about the same membrane
  CO2 removal at switch-off (median 52-54 mL/min at 1 L/min), but the ventilatory response is about a third in PC-AC
  (median delta VE / delta PaCO2 0.36 vs 0.98 L/min per mmHg): with inspiratory pressure fixed, tidal volume cannot grow
  with drive, so PaCO2 must rise further. A mechanism of the arm design, to be reported.
- **Ventilated label is not carried by the RR cutoff alone:** in all 4 failing patients sustained RR > 28 comes first
  (5.5-17 min), then pH < 7.25 within 1.5-3 min and PaCO2 > 60 within 3-5.5 min; every criterion eventually fires.
- **PC-AC breathing oscillation is an engine artifact, not chemical periodic breathing** (T2, VV_0002 ventilated, 2-s
  logging): RR alternates breath by breath between backup breaths (exactly 10/min, VT 331-395 mL) and patient-triggered
  breaths whose rate ramps from 13.5 to 32.6/min in 160 s while PaCO2 stays at 36.9-37.2 mmHg; corr(RR, PaCO2) -0.10 to
  -0.15 at lags 0-60 s; mean PaCO2 37.44 when RR <= 10.5 vs 36.97 when RR > 25. It appears only during sweep steps at low
  CO2; off sweep every breath is patient-triggered and RR rises smoothly with PaCO2. The sustained / median rules keep it
  out of the labels; report it as a limitation of the ventilated arm (RR during sweep steps is not a physiological signal).
- `ext_severity_init_check.py`: all 10 extension patients (indices 200-209) initialise and settle at entry severity 0.45 /
  0.50 (FiO2 0.30, pre-ECMO: PaO2 57-65, PaCO2 41.6-43.4, pH 7.35-7.37, HR 128-154, MAP 98-107).
- Disk: 16 smoke runs = 2.7 MB (time series ~80 KB per run), so 450 pilot runs ~76 MB.

# Cross-platform replay (2026-10-24; vast.ai m:34586, AMD EPYC 7B12, Ubuntu 24.04, GCC 13.3, x86_64)

Box built with `vastai/setup_vastai_v3.sh` (first attempt failed at configure: `openjdk-21-jdk-headless` lacks AWT, which
Pulse's `find_package(JNI REQUIRED)` needs; fixed to `openjdk-21-jdk`; the configure-time `pip install protobuf==5.35.0`
error is a harmless leftover in Pulse's External_protobuf.cmake line 88 and also appears on the laptop, where the build
step then installs 7.35.0). All 91 generated data files (config, substances, environments, patients, nutrition, ecg) are
byte-identical to the laptop install. Replay: patients VV_0001-0008, both arms, the pilot's exact arguments, same
generator (sha256 32ccde6d342b); outputs in `data/v3/from_box/replay_2026-10-24/`.

- **Labels and failure times identical** (16/16; every label_, ff_, ffs_, fail_ column). `compare_v3_replay.py` first
  reported a mismatch in ff_spo2_lt_88_min: a pandas-3 artefact (astype(str) keeps NaN missing, NaN != NaN) on a column
  empty on both platforms; fixed.
- **Numbers not bit-identical across platforms** (unlike v2.2 on 4.3.2, 2.5e-7 on 4 patients). Post-stabilisation states
  differ by ~1e-9 (VV_0007 7.8e-6); 12 of 16 runs stay within 3e-5 over the whole protocol, VV_0007 spontaneous 6.7e-5,
  and three show visible jumps: VV_0003 spontaneous (max 1.97), VV_0007 ventilated (0.019), VV_0008 spontaneous (0.0018).
  Largest differences over all 16 time series: MAP 1.97, SBP 1.85 mmHg, VT 0.68 mL, HR 0.25 bpm, PaCO2 0.091, PaO2 0.036
  mmHg, RR 0.08/min, pH 0.0009, SpO2 4e-5 %. In VV_0003 the first jump (870 s) is in VT, then BP: consistent with a
  breath or beat starting one engine step earlier (cycle-phase slip), which moves values sampled within the cycle while
  gas values barely move. Row-level max 0.287 (sg_1_sbp).
- **Same-platform determinism is exact:** a second box replay of the same 16 runs is bit-identical (max difference 0.0 in
  every row column and every time-series sample). The cross-platform differences are therefore floating-point differences
  between builds (Apple clang arm64, which contracts to FMA, vs GCC x86_64; Apple libm vs glibc), amplified by discrete
  events, not non-determinism.
- Consequence: the box output is reproducible exactly only on the same platform (x86_64, Ubuntu 24.04, GCC 13.3, this
  build); across platforms labels agreed in this replay, but a patient within ~0.1 mmHg of a gas threshold could flip.
  Report it that way; the dataset of record is the box output, with platform recorded in its manifest.
- Box wall time ~1,140-1,230 s per run at 16 workers (laptop ~600-630 s before Low Power Mode): ~1.9x slower per run.

# Pilot (laptop, 2026-10-24 14:11 to 2026-10-25 01:38)

`experiments/v3/run_pilot_laptop.sh`; generator 32ccde6d342b; checks `simulations/check_v3_pilot.py` ->
`data/v3/pilot_{grid,ext}_v3.check.{json,stdout}`. Main block: patients 0-199 (v2.2 Pilot A seeds, severities
0.05-0.40, 25 each), both arms, 398 rows + 2 errors. Extension: patients 200-249, spontaneous, 0.45 / 0.50, 50 rows, 0
errors. Read-backs ok in all 448; zero-sweep conservation late |O2| <= 0.34, |CO2| <= 0.98 mL/min.

- **Initialisation failure (both arms of VV_0047):** F, 38 y, 65.6 kg, 156.2 cm, COPD, severity 0.35; Pulse 4.4.0
  dynamic stabilisation does not converge (BaroreceptorHeartRateScale cycles 0.990 <-> 1.000 until "Could not converge",
  ~1,025 s simulated). The same patient initialised and completed in v2.2 on 4.3.2. 1 of 250 patients; deterministic.
- **Spontaneous arm (ELSO end label):** success 1.00 at 0.05-0.25, 0.96 at 0.30, 0.83 at 0.35, 0.16 at 0.40, 0.00 at 0.45
  and 0.50 (all 80 failures PaO2 < 70; 2 + 22 fail the FdO2 wean before switch-off). Paired with v2.2 Pilot A: labels
  agree in 0.82 (v3 weans more at 0.30-0.35); off-sweep PaO2 v3 minus v2.2 median -4.1 mmHg (-19.9 to +9.6). One
  apnoea flag (VV_0034, 0.10): a single RR = 0 sample at the start of full support (PaCO2 34.8), the expected ECMO
  apnoeic pause, not the ventilated-arm runaway.
- **Spontaneous calibration (`experiments/v3/checks/calibrate_spont.{py,json,stdout}`):** logistic fit on 249 rows
  (in-sample accuracy 0.964): P(wean) = 0.5 at severity 0.364 without COPD, 0.388 with COPD (COPD coefficient +1.6,
  opposite in sign to v2.2's COPD effect; few patients in the transition zone, to be checked). The v2.2 entry rule
  cannot exceed a patient's initial ARDS severity (retire fraction clipped at 0), so shifting v2.2's retire values
  (0.37 / 0.12 / -0.18) lowers projected success only from 0.954 (v2.2's own values; same patients and severities as
  the dataset of record) to a floor of ~0.82 (median entry severity 0.30, p90 0.38). A lower success rate needs a
  different severity design (e.g. a severity grid), which loses pairing with v2.2.
- **Ventilated arm (PC-AC PIP 20 / PEEP 10 / Ti 1.0 / backup 10 / FiO2 0.60): unusable as configured.** Success 0.64 /
  0.68 / 0.56 / 0.48 / 0.16 / 0.24 / 0.13 / 0.00 at 0.05-0.40; apnoea flag 129 / 199, PaCO2 > 100 126 / 199; first
  failure RR > 28 in 121 / 127; 23 fail readiness and 26-30 the sweep wean before switch-off. Mechanism (VV_0073, 0.05,
  no COPD): off sweep PaCO2 creeps 43.9 -> 49.7 mmHg over 40 min while RR 16 -> 23 and VT 456 -> 402 mL, then a
  rapid-shallow spiral (RR -> 51/min, VT -> 119 mL, VE falling), PaCO2 81, apnoea at 66 min, then RR / VT frozen at
  33.33 / 188.91 while PaCO2 passes 120. The patient is already under-ventilated before ECMO: pre-ECMO PaCO2 45.8 / pH
  7.33 at VE 8.2 L/min on the ventilator vs 39.3 / 7.39 at 6.7 L/min breathing spontaneously, with a lower reported
  clinical VD/VT (0.31 vs 0.46). Pulse's ventilator circuit adds 100 mL of apparatus dead space (Y-piece 0.05 L +
  connection 0.05 L; SetupCircuitsAndCompartments.cpp, SetupMechanicalVentilator), which at VT 475 mL plus anatomic dead
  space predicts PaCO2 ~44. Under PC the patient can raise ventilation mainly by rate, and faster breaths at fixed Ti are
  shallower, so alveolar ventilation falls as drive rises.
- **Ti test (`experiments/v3/checks/vent_spiral_ti.py`, outputs in `vent_spiral/`):** the four non-COPD patients that
  failed at 0.05 (VV_0041, 0065, 0073, 0145), rerun with Ti 0.8 and 0.6 s: all still fail, earlier (sustained failure
  at 4.5-7.5 min with Ti 0.8 and 0.5 min with Ti 0.6, vs 26-51 min with Ti 1.0; PaCO2 5 min off sweep ~52-55 and ~71-73
  vs ~45-46 mmHg). Air trapping at short expiratory times is not the cause; shorter Ti means smaller pressure-limited VT.
- **Driving-pressure test (`vent_spiral_ti.py vent_pip_cmH2O 25,28`, outputs `vent_spiral/vent_spiral_vent_pip_cmH2O.csv`):**
  same four patients. PIP 25 (driving pressure 15, total 25 <= ELSO Table 6's 28): all wean (end and sustained), no
  apnoea, pre-ECMO PaCO2 41.3-41.9 (vs 45.9-46.7 at PIP 20), off-sweep PaCO2 5 / 125 min 41.5-42.2 / 41.5-42.1 (stable),
  pre-ECMO VT 582-589 mL. PIP 28: all wean, PaCO2 ~40, VT 655-659 mL; apnoea flag from RR = 0 samples during the FdO2
  steps on full support (PaCO2 ~33, ECMO apnoeic pause; backup breaths continue), plus the known RR spikes in sweep
  step 1. Confirms under-ventilation at PIP 20 as the cause. VT per predicted body weight (VV_0073, male, 176.4 cm, PBW
  71.8 kg): 6.6 mL/kg at PIP 20, 8.1 at PIP 25, 9.1 at PIP 28, against ELSO Table 5's readiness VT <= 6 mL/kg.
  (Corrected 2026-10-25: an earlier version of this line used VV_0047's height and sex, giving 9.7 / 11.9 / 13.4.)
- **Why the dead space is high:** the ventilator connects at the mouth/nasal cavity (Connection -> DeadSpace -> Mouth,
  NasalCavity), so the upper-airway dead space stays in the path, and the circuit adds 100 mL. Pulse's Intubation action
  (Tracheal) only scales trachea resistance (x 8.8 by default; RespiratoryModel.cpp), it does not remove dead space; the
  v3 generator applies no Intubation action.
- **Why the ventilated patients "stop breathing" (source, RespiratoryModel.cpp; VV_0073 log):** not a fatigue or drive
  failure. (1) The apnoea flag (RR <= 0) is an output artefact: Pulse writes RR, VT and VE as 0 whenever no breath has
  been detected for more than 15 s (line 3129, `m_ElapsedBreathingCycleTime_min > 0.25`); VV_0073 has three such samples,
  at 65.5, 66.0 and 68.0 min off sweep (corrected 2026-10-25; first written as one). (2) From about 75 min, RR / VT lock at 33.33/min and 188.5-188.9 mL (a 1.8-s cycle repeating exactly),
  roughly the anatomic + circuit dead space, so alveolar ventilation is about zero and PaCO2 rises linearly (~0.4
  mmHg/min) past 120. (3) The chemoreceptor drive is saturated, not absent: the MaximumPulmonaryVentilationRate event
  (target ventilation capped at the configured maximum, lines 1833-1838) fires at 113 min off sweep (PaCO2 ~138),
  after the lock began. The `m_NotBreathing` flag is recomputed by the mechanoreceptor code each step (line 5590), so it
  is not a latch. The source of the exact 1.8-s period is not identified (the ventilator's trigger code has no
  refractory time beyond the first step after cycling). Consequence: every ventilated failure ends in this
  patient-ventilator lock; failure onsets (RR > 28, then pH and PaCO2) come from dead-space under-ventilation, the
  locked phase afterwards is engine behaviour, and the apnoea criterion should not be read as clinical apnoea.
- **Circuit dead space is adjustable:** `YPieceVolume` and `ConnectionVolume` are ventilator settings applied by
  MechanicalVentilatorModel.cpp (lines 1141-1159; defaults 0.05 L each from SetupCircuitsAndCompartments.cpp) and
  serialised by the Python API (`get_y_piece_volume`, `get_connection_volume`). Upper-airway dead space is not: the
  ventilator attaches at the mouth and the Intubation action only changes trachea resistance. Baseline VT at PIP 20 is
  already near-protective for most ventilated pilot patients (median 6.0-6.7 mL/kg predicted body weight at 0.05-0.30;
  3.2-3.8 at 0.35-0.40 with RR 31-36), with pre-ECMO PaCO2 45-50 (55-59 at 0.35-0.40). Test: `vent_deadspace.py`.
- **COPD direction check (before the full run; `experiments/v3/checks/copd_direction.{py,json,stdout}`,
  `copd_counterfactual.py`, outputs `copd_cf/`).** COPD effect on weaning at fixed entry severity (logistic, with severity
  and fibrosis): v2.2 full dataset -4.3 (95% CI -4.8 to -3.9; COPD patients also enter sicker, median 0.276 vs 0.217);
  v2.2 Pilot A -2.4 (-4.0 to -0.8; 0.30: 0/9 with COPD vs 7/16 without, 0.35: 0/7 vs 7/18); v3 pilot, same patients,
  +1.5 (-0.4 to +3.3; 0.35: 6/6 vs 14/18, 0.40: 4/11 vs 0/14). Counterfactual: all 25 spontaneous patients at 0.40 rerun
  with COPD flipped (same bronchitis 0.2 / emphysema 0.3 as v2.2), within-patient effect of adding COPD: PaO2 125 min off
  sweep +2.2 mmHg (median; positive in 25/25, +1.9 to +3.3), pre-ECMO PaO2 +2.5, PaCO2 +0.7, VE -0.57 L/min, VT -33 mL,
  cardiac output -0.23 L/min; weaned 6/25 with COPD vs 0/25 without (6 patients flip fail -> wean on COPD alone). The
  reversal is a property of Pulse 4.4.0's COPD condition in combination with ARDS (higher PaO2 at the same ARDS severity),
  not noise. Not yet shown: the same within-patient test on 4.3.2 (v2.2's generator), which would separate an engine
  change from the protocol differences between v2.2 and v3. Report as a direction-check failure of the v3 engine.
- **Ventilator configuration actions replace the mode if sent in the same engine step** (`vent_cfg_probe.py` on the
  StandardMale state): PC-AC plus a merge-Append configuration (circuit volumes only) in one call, or in a second call
  with no time step between, leaves the patient on FiO2 0.21 with default circuit volumes (VT 510 mL, PaCO2 38); after one
  0.02-s step the configuration merges correctly (FiO2 0.60, volumes changed). The generator's FiO2 read-back rejected all
  16 runs of the first dead-space attempt (archived in `vent_deadspace/failed_same_call/`).
- **Circuit dead-space test (`vent_deadspace.py`, outputs `vent_deadspace/vent_deadspace.csv`; PIP 20 / PEEP 10 / Ti 1.0
  unchanged; all 16 runs passed the FiO2 read-back).** Healthy lungs (VV_0041, 0065, 0073, 0145 at 0.05): wean 4/4 with
  Y-piece + connection 25 + 25 mL and 4/4 with 10 + 10 mL (0/4 at the default 50 + 50); pre-ECMO PaCO2 44.0-44.7 and
  43.0-43.6 (45.9-46.7 default), off-sweep PaCO2 at 125 min 44.5-45.3 and 43.3-44.0, VT ~6 mL/kg, no apnoea flag.
  Severity 0.30 (first four non-COPD failures: VV_0006, 0022, 0030, 0038): 1/4 wean at both reduced volumes (VV_0022);
  the other three still fail, later (sustained failure at 8-10.5 min with 25 + 25 and 13-18.5 min with 10 + 10, vs
  3.5-5 min), with pre-ECMO PaCO2 49.6-51.9 / 47.0-48.2 (vs 56.0-59.9) and VT 4.3-5.1 / 5.1-5.7 mL/kg (vs 3.0-3.6); they
  still end in the locked ~32-34/min, ~180-190 mL cycle. Reading: with a smaller circuit, near-normal lungs wean at
  protective VT, and moderately injured lungs fail on RR then CO2 at protective VT (the clinical pattern); the
  post-failure lock remains engine behaviour. Pulse also keeps the upper airway (mouth 0.4, pharynx 0.4, larynx 0.07 mL/kg
  ideal body weight; nasal cavity 0.3) in the ventilator path, which an endotracheal tube would bypass, so a reduced
  circuit setting partly stands in for that. A clinically sourced circuit value is still needed before a re-pilot.

# Ventilated re-pilot: design and pre-specified reading (written 2026-10-25, before it runs)

Design: same 200 pilot patients (seed 20261010, grid 0.05-0.40, 25 per severity), ventilated arm only, PC-AC as in the
pilot (PIP 20, PEEP 10, Ti 1.0, backup 10, FiO2 0.60), ventilator circuit 10 mL Y-piece + 10 mL connection (base case,
derivation in experiments/v3/evidence/refs/src_2026-10-25/VERIFICATION.md), via `run_v3.py --set vent_ypiece_mL=10 --set
vent_connection_mL=10` (generator with the circuit option, default off; read-back of both volumes in every run).
Output `data/v3/pilot_vent_circ10_v3.csv`. The 25 + 25 mL sensitivity setting is run afterwards only if the arm passes.
Labels: the v3.1-sustained ELSO rule as in the pilot; the trajectory after the first failure is engine behaviour (the
locked cycle) and is not used.

Reading, fixed now:
1. Sanity: success >= 0.90 at severities 0.05 and 0.10 combined (near-normal lungs must wean). If not met, the arm is
   still not valid; report it as a model limitation (Pulse cannot keep normal CO2 at protective settings) and stop.
2. If (1) holds and PaO2 < 70 is the first sustained criterion in >= 90% of failures, the arm adds nothing over the
   spontaneous arm; report it as a model limitation and do not run it at scale.
3. If (1) holds and RR / pH / PaCO2 criteria come first in most failures at severities >= 0.25, the arm is usable at this
   setting; run the 25 + 25 mL sensitivity on the same patients before any full run, and report both.

# Second box and spontaneous full run (2026-10-25)

vast.ai m:150342 (Norway, AMD EPYC 7763, 64 cores / 128 threads, cgroup quota ~122.9 CPUs, 251 GB), Ubuntu 24.04.5,
setup with the fixed script (full JDK) and MAKE_JOBS=64, clean (exit 0); all 91 Pulse data files byte-identical to the
laptop. Generator 3b6d69246107 (circuit option, default off; equivalent to the pilot generator: the 16 reference runs
reproduce the pilot rows and time series exactly, `data/v3/checks_newgen/equiv_vs_pilot.compare.json`). Replays of the
16 reference runs, outputs in `data/v3/from_box/replay_2026-10-25/`:
- laptop vs box: labels and failure times identical; numbers as on the first box (row-level max 0.287, sg_1_sbp).
- box run 1 vs run 2: bit-identical (0.0).
- this box (EPYC 7763) vs the first box (EPYC 7B12): bit-identical (0.0), so x86_64 results with this build reproduce
  exactly across machines; only arm64 vs x86_64 differs.
Full run started 2026-10-25 17:11 (local): `--arm spontaneous --seed 20261010 --n 5000 --entry-retire 0.37,0.12,-0.18
--workers 120`, output `data/v3/vv_ecmo_v3_spont_5000.csv` on the box (tmux session full_spont).
- **Ventilated re-pilot result (2026-10-25 20:08; `data/v3/pilot_vent_circ10_v3.csv`, 199 rows + VV_0047 init error;
  circuit and FiO2 read-back ok in all).** Success (sustained ELSO label) 0.92 / 1.00 / 0.92 / 0.72 / 0.60 / 0.60 / 0.33 /
  0.36 at 0.05-0.40 (pilot at the default circuit: 0.64 / 0.68 / 0.56 / 0.48 / 0.16 / 0.24 / 0.13 / 0.00). Reading as
  fixed beforehand: (1) sanity 48/50 = 0.96 >= 0.90, met; (2) oxygen-first failures 0 of 63, so not an oxygen-only arm;
  (3) all 63 failures start with sustained RR > 28 (52 of 52 at severity >= 0.25). The arm is usable at this setting;
  per the plan, the 25 + 25 mL sensitivity run on the same patients started 20:10 (`pilot_vent_circ25_v3.csv`).
  Apnoea flags in weaning patients (27) are all on full support (FdO2 steps, first sweep step; low CO2), none off sweep.
  Open: 35 patients fail the sweep wean before switch-off on the median rule (30 single-sample); not yet examined.
- **Circuit sensitivity, 25 + 25 mL (2026-10-26 00:33; `pilot_vent_circ25_v3.csv`, 199 rows + VV_0047):** read-backs ok.
  Success 0.84 / 0.96 / 0.72 / 0.60 / 0.40 / 0.44 / 0.25 / 0.20 at 0.05-0.40 (overall 0.553 vs 0.683 at 10 + 10); sanity
  45/50 = 0.90; 89 failures, all breathing-first (87 RR > 28, 2 RR and pH together). Same patients: 26 of 199 labels go
  from wean (10 + 10) to fail (25 + 25), none the other way (agreement 0.869). The ventilated label depends monotonically
  on the circuit volume, a modelling choice bounded by the derivation in VERIFICATION.md: report the base case with this
  sensitivity.
- **Full run speed after the restart (2026-10-26 01:00):** 64 workers, median 1,248 s per run, 188-192 runs/h (vs ~77
  at 120 workers); 1,003 / 5,000 rows; start-up failures so far VV_0082, 0174, 0511, 0590, 0909 (~0.5%).

# Spontaneous full run: done (2026-10-26 22:35; downloaded and verified 22:49)

`data/v3/from_box/full_spont_2026-10-26/` (archive sha256 ccb235d0c1ac, identical on box and laptop; unpacked under `x/`).
4,973 rows + 27 initialisation failures = 5,000 (errors file 29 lines: VV_0082 and VV_0174 retried after the restart).
Two sessions: 120 workers (172 rows), then 64 workers (median 1,248 s/run, ~190 runs/h); 93,859 s for session 2.
First look: all sweep / flow / FiO2 read-backs ok; zero-sweep conservation late max |O2| 0.039, |CO2| 0.005 mL/min;
success 0.944 (ELSO end; sustained 0.944; projected 0.954); entry severities identical to v2.2 for every patient.
Paired with v2.2 (4,973): labels agree 0.839; 779 v2.2 failures wean in v3, 21 v2.2 weans fail in v3 (ELSO end label;
778 and 21 with the sustained label, as in DATA_CARD_v3.md).
Initialisation failures vs all: COPD 0.26 vs 0.29, male 0.59 vs 0.50, BMI median 26.4 vs 24.5, entry severity median
0.170 vs 0.232, v2.2 success 0.89 vs 0.79 (n = 27; not yet tested formally).
- **Circuit-path replay on the box (2026-10-26; `data/v3/from_box/replay_vent_2026-10-26/`):** VV_0001-0008, ventilated,
  10 + 10 mL, vs the laptop re-pilot rows. Circuit read back 10.0 in all; ELSO end / continuous / sustained labels and
  their failure times identical in 8/8; the sustained full-protocol label and the median pre-challenge flags identical.
  Differences only for VV_0002 (0.10) in single 30-s samples on full support and in sweep steps (e.g. sg_2 VT 101.6 vs
  413.6 mL, fs RR differs by 18.9/min), which flip its single-sample fail_readiness and fail_sweep_wean flags and hence
  label_elso_full_protocol (laptop 0, box 1). Cause: the PC-AC breathing-rate artefact at low CO2 makes instantaneous
  RR/VT chaotic, so single samples are not reproducible across platforms. Use the sustained / median versions (the
  v3.1 rule) for anything taken before switch-off in the ventilated arm; the full run continues.

# Ventilated full run: done (2026-10-28 ~02:55; downloaded and verified 03:01)

`data/v3/from_box/full_vent_2026-10-28/` (archive sha256 fe71ef59b57d, identical on box and laptop; unpacked under `x/`).
10 + 10 mL circuit, v2.2 patients and entry severities, 64 workers, 99,783 s. 4,973 rows + 27 initialisation failures
(the same 27 patients as the spontaneous arm). Read-backs ok in all (sweep, flow, FiO2, circuit). Success 0.682
(sustained; projected 0.686); 1,581 failures, all breathing-first (1,577 RR > 28 first; 4 with RR, pH and PaCO2 at the
same sample). Paired with the spontaneous arm (4,973): wean in both 3,248; spontaneous only 1,447; ventilated only 144;
neither 134. Conservation off sweep: in weaning runs late |CO2| <= 0.098, |O2| <= 0.053 mL/min; the 36 runs above 1 mL/min
(max 11.5, VV_2740) are all failures with PaCO2 > 100, i.e. transfer transients while blood PCO2 runs away after the
label is set (gas PCO2 tracks inlet PCO2); labels unaffected, report as engine behaviour after failure.

# COPD direction on Pulse 4.3.2: design and pre-specified reading (written 2026-10-29, before it runs)

Question: is the COPD reversal (adding COPD raises off-sweep PaO2 in Pulse 4.4.0, +2.2 mmHg in 25/25 at severity 0.40)
a change between engines, or would Pulse 4.3.2 show the same within-patient effect, so that v2.2's negative COPD
association is between-patient only?

Design: the same within-patient test on Pulse 4.3.2 with the frozen v2.2 generator (`generate_labeled_dataset.py`, sha256
cad1829b) and v2.2 Pilot A's settings (ELSO protocol, FiO2 0.30, frozen injury, severity override), on the same 25
patients at severity 0.40 (pilot positions 7, 15, ..., 199) with COPD flipped after the profile draw (only the engine
condition changes; bronchitis 0.2 / emphysema 0.3 as in v2.2). Paired with the Pilot A rows (`data/pilot_grid_v22.csv`).
Extension, same rule: the 25 patients at severity 0.20 (positions 3, 11, ...; 4 with COPD), on both engines (4.4.0 with
`copd_counterfactual.py 0.20`, paired with the v3 pilot rows). Script `experiments/v3/checks/copd_counterfactual_v22.py`,
outputs `experiments/v3/checks/copd_cf_v22/`.
Replay gate: first, 2 unflipped patients per severity (one with COPD, one without) on local 4.3.2 must match their
Pilot A rows (identical labels, max abs difference <= 1e-5; the v2.2 replay check gave 2.5e-7). If not, stop.

Quantities (COPD on minus COPD off, per patient): PaO2 at the label reading 125 min after switch-off (v2.2
`trial_120min_pao2`, v3 `off_125min_pao2`; sweep off, so the oxygenator exchanges no gas in either generator) and pre-ECMO
baseline PaO2 (`baseline_pao2`: FiO2 0.30, after the 10-min settle, before ECMO, the same in both generators).

Reading, fixed now:
1. If on 4.3.2 adding COPD lowers off-sweep PaO2 at 0.40 (median < 0 and negative in >= 20 of 25), the direction of the
   COPD effect changed between Pulse 4.3.2 and 4.4.0 in this setup.
2. Then the baseline comparison locates it: opposite signs before ECMO too (median effects of opposite sign, each in >= 20
   of 25) = a change in the engine's patient model (COPD condition together with ARDS), not caused by the ECMO device or
   the protocol; same sign before ECMO = the change involves the oxygenator or the protocol.
3. If 4.3.2 also raises off-sweep PaO2 within patient (median > 0, positive in >= 20 of 25), v2.2's negative COPD
   association is not a within-patient effect of the engine's COPD condition (it comes from between-patient differences)
   and there is no engine reversal to report.
4. Anything else (fewer than 20 of 25 in one direction) = mixed; report the distribution without a direction claim.
- **Replay gate result and design change (2026-10-29 03:47, before any flipped run).** The gate failed by its own rule:
  VV_0008 reproduced its Pilot A row to 5.0e-7 (as the v2.2 replay check, 2.5e-7), but VV_0040 differed by up to 0.0043
  in P/F ratio and 0.0013 mmHg in off-sweep PaO2 (68.5001 vs 68.4988; baseline PaO2 within 6e-9; labels identical).
  Pilot A was generated on x86_64 (vast.ai) and this run is on arm64, so this is the cross-platform floating-point drift
  already seen with 4.4.0, here in the off-sweep phase. The gate is not relaxed. Instead the pairing changes so that it
  does not depend on cross-platform identity: all 25 unflipped patients per severity are also run on the laptop, and each
  flipped run is paired with its own laptop original (the 4.4.0 test already pairs within the laptop: its originals are
  the laptop pilot rows). The 25 originals vs Pilot A are reported as a cross-platform replay. The reading rules above
  are unchanged.
- **Pool-chunking bug, found and fixed before any 4.3.2 result (2026-10-29 04:30).** The first 4.4.0 run at severity 0.20
  (6 workers) left 12 of 25 patients unflipped (effect exactly 0.000): `pool.map` gave each worker process 2 patients,
  and the second wrapped the already-patched function, flipping COPD twice. The 0.40 run (8 workers, one patient per
  process) is unaffected: COPD flipped in 25 of 25. The 4.3.2 job had the same flaw (and could run an original with the
  patch) and was stopped after 6 originals had started; nothing from it was used. Fix in both scripts: `chunksize=1`,
  the unpatched function kept on the module so a reused process cannot stack patches, and a check after the run that
  every row carries the intended COPD status. Broken outputs archived in `copd_cf/broken_chunk_bug_2026-10-29/` and
  `copd_cf_v22/aborted_chunk_bug_2026-10-29/`. Both runs restart from scratch.
- **Result (2026-10-29 06:55; `experiments/v3/checks/copd_engines_compare.{py,json,stdout}`).** All runs on the laptop,
  0 errors; every row carries the intended COPD status (checked in the scripts). 4.3.2 originals vs Pilot A: labels
  identical 50/50, off-sweep PaO2 within 0.0067 mmHg (largest row difference 0.153, a derived column). Effect of adding
  COPD (median, range, count by sign):
  - Severity 0.40, off-sweep PaO2 at 125 min: 4.3.2 -5.38 mmHg (-5.81 to +0.57; lower in 24/25), 4.4.0 +2.20 (+1.93 to
    +3.34; higher in 25/25). Pre-ECMO PaO2: 4.3.2 -5.31 (24/25 lower), 4.4.0 +2.46 (25/25 higher). Labels (primary
    sustained rule): 4.4.0 weans 5/25 with COPD vs 0/25 without; 4.3.2 0/25 vs 1/25.
  - Severity 0.20: off-sweep 4.3.2 -14.49 (-15.11 to -7.58; 25/25 lower), 4.4.0 -3.30 (-3.59 to -1.57; 25/25 lower);
    pre-ECMO -14.29 and -3.15 (25/25 lower each); all 25 wean either way on both engines.
  - Reading by the rules fixed beforehand: at 0.40, rules 1-2, the direction changed between Pulse 4.3.2 and 4.4.0, and it
    is present before ECMO in both engines, so it lies in the engine's patient model (the COPD condition together with
    ARDS), not in the oxygenator or the protocol. At 0.20, rule 3: same direction, no reversal. In 4.4.0 the COPD effect
    changes sign between severity 0.20 and 0.40; in 4.3.2 it stays negative and shrinks with severity.
  - Correction to the 4.4.0 line above ("weaned 6/25 with COPD vs 0/25 without"): 6/25 is the end-reading label
    (`label_elso_end`); with the primary sustained label it is 5/25.
  - Not shown: which code change causes it. The 4.4.0 source combines COPD and ARDS dead space as the larger of the two
    increments and raises compliance with emphysema (RespiratoryModel.cpp); whether 4.3.2 differs there needs the 4.3.2
    source, which is not on disk.

# Ventilated arm with breath size scaled to body size: design and pre-specified reading (written 2026-10-31, before any run)

Question: in the ventilated arm (one inspiratory pressure for everyone), body size predicted the label better than lung
injury (post hoc: AUC of predicted body weight 0.917 vs entry severity 0.683; `experiments/v3/eval/vent_label_drivers.json`).
Did the fixed setting cause that? Test: rerun the ventilated arm with the breath size set per patient at 6 mL/kg of
predicted body weight (PBW; lung-protective target, ARDS Network 2000, `experiments/v3/evidence/refs/src_2026-10-29/`),
everything else unchanged (patients, seeds, entry severities, protocol, FiO2 0.60, PEEP 10, backup rate 10/min,
inspiratory time 1.0 s, circuit 10 + 10 mL, label rule v3.1-sustained). PBW = 50 kg (men) or 45.5 kg (women) + 0.91 kg
per cm above 152.4 cm (the formula used in `vent_label_drivers.py`; constants not in the verified abstract).

Step 1, choose how to set the breath size (probe, laptop): volume control, assisted (VC-AC, Pulse 4.4.0
`SEMechanicalVentilatorVolumeControl`) with tidal volume 6 mL/kg PBW and flow 50 L/min (Kitware's example value;
modelling choice), no high-pressure cycling (so the set volume is always delivered; modelling choice). Probe patients:
from the 200 pilot patients, the smallest and the largest PBW at severity 0.05 and at 0.40 (4 patients), full protocol.
VC-AC is used if, in all 4: no engine error; FiO2 and circuit read-backs correct; baseline tidal volume (median of the 5
baseline samples) within +/-10% of the target. Otherwise the fallback is pressure control with the inspiratory pressure
set per patient during the settle to reach the same target, probed with the same criteria. Generator change: the option
is off unless set (`vent_vt_ml_per_kg_pbw`); with it off the generator must reproduce existing pilot rows exactly
(equivalence check on 2 ventilated and 2 spontaneous pilot patients).

Step 2, pilot (laptop, the 200 pilot patients, ventilated arm, the chosen mode). Gates, all required before the full run:
- P1 actuation: baseline tidal volume within +/-10% of 6 mL/kg PBW in >= 95% of patients.
- P2 sanity: success (sustained label) >= 0.90 at severities 0.05 and 0.10 combined (near-normal lungs must wean).
- P3 not oxygen-only: fewer than 90% of failures start with PaO2 < 70 (else the arm adds nothing over the spontaneous arm).
If a gate fails: no full run; report the result and revisit the design with the user.

Step 3, full run (vast.ai, 5,000 patients, same seed and entry-retire values as the other two arms). Primary reading,
fixed now: on the sustained label, compare the univariate AUC of entry severity with that of PBW (paired DeLong test, same
patients and labels).
- R1: entry severity higher than PBW, p < 0.05: the fixed ventilator setting caused the body-size effect of the first
  ventilated arm (scaling breath size to body size makes injury the main predictor).
- R2: PBW higher than entry severity, p < 0.05: the body-size effect persists with size-scaled breaths; the fixed setting
  does not explain it, and it is reported as a property of the engine in this arm.
- R3: otherwise (p >= 0.05): mixed; report both AUCs without a causal statement.
Secondary, descriptive only (no rule): success by PBW quintile within entry-severity bins (as Fig. 1b), overall success,
failure types and timing, CV AUC of size vs severity, the COPD coefficient, and Paper 1's evaluation repeated as for the
other arms.
- **Step 1 result (2026-10-31; `experiments/v3/checks/vent_vc_probe.py`, `vent_vc/summary.json`).** Probe patients VV_0185
  and VV_0193 (severity 0.05; PBW 46.5 and 84.2 kg) and VV_0096 and VV_0184 (0.40; 51.4 and 84.2 kg): no engine error,
  FiO2 and circuit read-backs correct, baseline tidal volume 1.011-1.023 x target (282.1 vs 279.0 mL up to 515.7 vs
  505.3 mL). By the rule, **volume control is chosen**. All 4 weaned; off-sweep PaCO2 peaked at 43.6-51.0 mmHg.
  Equivalence with the option off: all 605-608 compared columns identical in the 4 runs (2 ventilated vs the 10 + 10
  re-pilot, 2 spontaneous vs the pilot). The script's strict flag reads false only because `patient_index` became the
  comparison index and because the spontaneous reference rows predate the circuit read-back columns (added 2026-10-25);
  the option adds no columns when off.
- **Observation not covered by the plan (recorded before the pilot).** Under volume control, 3 of the 4 probe patients
  have samples with RR, VT and VE all written as 0 (up to 65 samples), only during the FdO2 and sweep steps on ECMO at low
  PaCO2 (20.2-34.4 mmHg in VV_0193), never off sweep; between them backup breaths appear (RR 10.0/min, VT ~516 mL). This
  is the known output behaviour (RR, VT, VE set to 0 after 15 s without a detected breath). It cannot change a label (the
  ELSO criteria need RR > 28, pH < 7.25 or PaO2 < 70, off sweep), but in this arm RR and VT readings before switch-off
  are not usable as physiology; the evaluation will report this arm with that caveat. The gates P1-P3 are unchanged.
- **Step 2 result, laptop pilot (2026-10-31 21:07; `data/v3/pilot_vent_vc6_v3.csv`, `experiments/v3/checks/vent_vc/pilot_gates.json`).**
  199 rows + VV_0047 (initialisation, as in every pilot). Gates: P1 tidal volume within +/-10% of target in 199/199 (ratio
  1.003-1.062, median 1.025); P2 success at 0.05 + 0.10 = 1.00; P3 passes only vacuously: **every patient weaned (199/199,
  0 failures)**, against 0.683 under pressure control 20 cmH2O on the same patients (all 63 of its failures wean). The
  challenge did happen: sweep 0 L/min, PaCO2 +14.8 mmHg from the last FdO2 step to 125 min (median), pH down to 7.27,
  RR above 28 in single samples in 38 patients but never sustained; minute ventilation at 125 min 5.6-9.9 L/min
  (pressure control: down to 0 in the locked state). Reading: under volume control each triggered breath gets the full
  6 mL/kg, so a rising drive raises ventilation, whereas under pressure control faster breaths are smaller.
- **Gap in the gates, stated plainly.** The gates did not require any failures. With none, the pre-specified full-run
  reading (AUC of entry severity vs PBW for the label) cannot be computed, so a full run of this design would not answer
  its question. It is not run; per the plan, the design goes back to the user. Also: volume control changes two things
  at once (mode and size scaling); pressure control with the pressure set per patient to 6 mL/kg would change only the
  size scaling.
- **Pre-checks asked for before the next design (2026-11-01; `vent_vc_pilot_margins.{py,json,stdout}`).** (1) Tidal
  volume: baseline 6.02-6.37 mL/kg PBW (median 6.15) in 199/199; end of the challenge median 6.15, one patient above +10%
  (VV_0090, 11.3 mL/kg). (2) Margins: not all large. Smallest sustained margin 0.87 error SD (pH); 1 patient within 1 SD,
  14 within 2 SD, 0 within 0.5 SD; lowest single-sample pH 7.268 (30 patients below 7.30, none below 7.25); lowest PaO2
  97.2 mmHg. (3) Oxygen: in the pressure-control full run, all 80 patients with a PaO2 below 70 at an off-sweep reading
  had failed, and in all 80 the sustained PaO2 failure came after the first ELSO failure (23-109.5 min later, median 49.5):
  hypoxaemia in this arm follows the CO2 spiral and never starts a failure.

# Ventilated arm, pressure control with the pressure set per patient: design and pre-specified reading (2026-11-01, before any run)

User decision 2026-11-01: test size scaling without changing the mode. Everything as in the pressure-control arm (PC-AC,
PEEP 10, backup 10/min, Ti 1.0 s, rise 0.1 s, FiO2 0.60, circuit 10 + 10 mL, label rule v3.1-sustained), except the
inspiratory pressure, set per patient during the 10-min settle so that the tidal volume is 6 mL/kg PBW, then held for the
rest of the protocol. Titration: start at 20 cmH2O; at 150, 300 and 450 s into the settle take the median tidal volume of
the 3 preceding samples and set driving pressure (inspiratory pressure minus PEEP) to driving pressure x target / tidal
volume, within 5-40 cmH2O (safety bounds only; no clinical pressure cap, as in the volume-control pilot, so the two
size-scaled designs differ only in mode); the circuit configuration is sent again one sample after each pressure change.
Option `vent_pc_vt_ml_per_kg_pbw` in the generator, off unless set.

Step 1, probe (laptop): the same 4 probe patients as for volume control; criteria as before (no engine error, read-backs
correct, baseline tidal volume within +/-10% of target in all 4), plus the equivalence check with the option off (2
ventilated, 2 spontaneous pilot patients, all columns identical). If the probe fails: report and revisit.

Step 2, pilot (laptop, the 200 pilot patients). Gates P1 (tidal volume within +/-10% in >= 95%), P2 (success >= 0.90 at
0.05 + 0.10) and P3 (if there are failures, fewer than 90% oxygen-first) as before, and a failure-count gate set by the
user before the run:
- G1, at least 30 failures (sustained label) among the pilot patients: run the cloud full run and read it with R1-R3 as
  written for the volume-control design (entry severity vs PBW, paired DeLong test).
- G2, fewer than 30 failures: conclude that the fixed inspiratory pressure caused the ventilated failures and the
  body-size effect of the first ventilated arm; report both size-scaled pilots; no cloud run.
Whatever the outcome, the volume-control pilot is reported in the paper (199/199 weaned vs 0.683 under the fixed pressure
on the same patients), with the caveat that it changed the mode as well as the breath size.
- **Step 1 result, per-patient pressure probe (2026-11-01; `experiments/v3/checks/vent_vc_probe.py pc`,
  `vent_pct/summary.json`).** Same 4 probe patients: baseline tidal volume 0.996-1.059 x target, FiO2 and circuit
  read-backs correct, no engine error: **probe passes**. Pressure paths (cmH2O, start 20, after each of 3 adjustments):
  VV_0185 (0.05, PBW 46.5 kg) 17.6 / 16.7 / 16.3; VV_0193 (0.05, 84.2 kg) 23.1 / 24.1 / 24.4; VV_0096 (0.40, 51.4 kg)
  19.5 / 18.9 / 18.5; VV_0184 (0.40, 84.2 kg) 25.2 / 24.4 / 23.2. Labels: 3 of 4 fail (sustained, 27.5-31.5 min after
  switch-off), including the small patient at 0.05; under volume control all 4 weaned. Equivalence with the option off:
  0 differences in all 605-608 compared columns (strict flag false for the two known reasons). Pilot started.
- **Step 2 result, per-patient pressure pilot (2026-11-01 05:22; `data/v3/pilot_vent_pct6_v3.csv`,
  `experiments/v3/checks/vent_pct/pilot_gates.json`).** 199 rows + VV_0047. P1 tidal volume within +/-10% in 199/199
  (ratio 0.906-1.059, median 1.014); P2 success at 0.05 + 0.10 = 0.94; P3 no failure oxygen-first (all 54 start with
  sustained RR > 28, median 26.5 min after switch-off). **G1: 54 failures (>= 30), so the cloud full run goes ahead**, read
  with R1-R3. Descriptive only: success 0.729 (fixed pressure, same patients 0.683; 61 labels differ); final inspiratory
  pressure 16.3-26.0 cmH2O (median 20.0), none above 30; pilot AUC of PBW 0.568 vs the severity grid 0.738 (the grid
  design is not the full run's, so this decides nothing).
- **Third box and full run start (2026-11-01, UTC).** vast.ai m:48881 (Japan, AMD EPYC 7B12, 64 cores / 128 threads,
  cgroup quota ~61.4 CPUs), Ubuntu 24.04.5; setup clean (SETUP_EXIT=0, MAKE_JOBS=48), bundle sha256 5263d089.
  Checks before the run: (7a) generator fde82806 with the options off vs the previous box's replay (generator 3b6d6924,
  EPYC 7763): 16 runs, all physiological columns identical (max abs difference 0.0; only `wall_s` differs), labels and
  failure times identical; (7b) per-patient pressure, VV_0001-0008 vs the laptop pilot: labels and failure times
  identical, largest numeric difference 0.0015 mmHg (`off_5min_pao2_med`, cross-platform drift). Full run started 23:02
  UTC: `--arm ventilated --seed 20261010 --n 5000 --entry-retire 0.37,0.12,-0.18 --set vent_ypiece_mL=10 --set
  vent_connection_mL=10 --set vent_pc_vt_ml_per_kg_pbw=6 --workers 60`, output `data/v3/vv_ecmo_v3_ventpct_5000.csv`
  (tmux full_ventpct, log full_ventpct.log).
- **Full run done and the pre-specified reading (2026-11-03).** Run finished 13:19 UTC (137,801 s, 60 workers; one
  neighbour slowed the box about 3x for some hours on 2026-11-02 and then left). 4,973 rows + the same 27 initialisation
  failures as both other arms; archive `data/v3/from_box/full_ventpct_2026-11-03/full_ventpct_v3.tgz` (sha256 6cf9019b,
  identical on box and laptop), CSV sha256 426e0e9c = manifest; canonical copies `data/v3/vv_ecmo_v3_ventpct_5000.*`.
  Actuation: tidal volume within +/-10% of target in 99.5% (ratio 0.823-1.062, median 1.015); final inspiratory pressure
  15.3-26.7 cmH2O (median 19.9), none above 30, Spearman with PBW 0.886; all read-backs correct.
  **Reading (`experiments/v3/eval/ventpct_reading.{py,json,stdout}`): R1.** AUC of entry severity 0.610 (higher fails)
  vs PBW 0.511, paired DeLong p = 9.6e-15: by the rule fixed beforehand, the fixed ventilator setting caused the
  body-size (PBW) effect of the first ventilated arm. Descriptive: success 0.744 (fixed pressure 0.682; agreement 0.698;
  both wean 2,795, per-patient only 904, fixed only 597, neither 677); all 1,274 failures start with sustained RR > 28,
  median 29.5 min (IQR 20.0-48.0); COPD coefficient -0.160 (-0.305 to -0.015) vs -0.712 under fixed pressure.
- **POST HOC, after the reading (`ventpct_drivers_posthoc.{py,json,stdout}`).** Body size still predicts the label, now
  through weight for height: univariate AUC BMI 0.893, weight / PBW 0.829, weight 0.783, against entry severity 0.610
  and PBW 0.511 (fixed pressure: BMI 0.577, PBW 0.917). At every severity the leanest fifth by weight / PBW (<= 0.95)
  weans (1.00) and the heaviest fifth (>= 1.26) 0.31-0.72. Failures start with less ventilation per kg weight (93.7 vs
  107.3 mL/min/kg). Code fact: the generator sets no basal metabolic rate, so Pulse computes it from actual weight
  (Harris-Benedict form, `SetupPatient.cpp` lines 768-772: male 88.632 + 13.397 weight + 4.799 height - 5.677 age, female
  447.593 + 9.247 weight + 3.098 height - 4.330 age). Inference, not tested: CO2 production follows that metabolic rate,
  so breaths scaled to height under-ventilate patients heavy for their height. The label in both ventilated arms follows
  how well the ventilator rule matches each patient's CO2 production more than lung injury.

# Testing the metabolic explanation of the weight-for-height effect: design and pre-specified reading (2026-11-03, before any run)

Question (from the post hoc finding above): in the per-patient-pressure arm, weight for height predicts failure (full run:
BMI AUC 0.893; its 199-patient pilot: BMI AUC 0.901, 54 failures, computed from the existing pilot before this design).
Pulse computes the basal metabolic rate from actual weight; the breaths are sized from height. If the mismatch causes
the effect, setting the metabolic rate from predicted body weight should remove it.
Design: the 199 pilot patients, per-patient pressure exactly as in `pilot_vent_pct6_v3.csv` (6 mL/kg PBW, circuit
10 + 10 mL), plus one change: the patient's basal metabolic rate is set before initialisation to Pulse's own
Harris-Benedict formula (`SetupPatient.cpp` 768-772) with PBW in place of actual weight. Generator option `bmr_from_pbw`,
off unless set; with it off the generator must reproduce existing rows exactly. Read-back: the total metabolic rate at the
end of the baseline is logged; probe (2 patients: the heaviest and the leanest for height at severity 0.20) requires it
within +/-5% of the set rate, no engine error and the usual read-backs.
Reading, fixed now (oriented univariate AUC of BMI against the sustained label, same patients as the comparator pilot):
- M1, BMI AUC <= 0.65: the weight-for-height effect comes from the metabolic rate being computed from actual weight.
- M2, BMI AUC >= 0.80: the metabolic explanation is not supported; the paper says so.
- M3, otherwise: partial; report both AUCs without a causal statement.
- If fewer than 30 patients fail, the AUC is not read (M1-M3 not applied); the number of failures and BMI by label are
  reported descriptively.
Descriptive: success, failure types, AUC of the severity grid and of PBW, labels changed vs the per-patient-pressure pilot.
- **Probe result (2026-11-03; `experiments/v3/checks/bmr_probe.py`, `bmr/summary.json`).** VV_0188 (weight / PBW 1.40) and
  VV_0076 (0.76), severity 0.20: metabolic rate read back exactly as set (ratio 1.000; 1,280.7 vs 1,507.5 kcal/day from
  actual weight, and 2,050.1 vs 1,756.2), tidal volume 1.009 and 1.004 x target, read-backs correct, no engine error:
  **probe passes**. Equivalence with the option off: 0 differences in 614 (per-patient pressure) and 605 (spontaneous)
  compared columns. Pilot started.
- **Metabolic test result (2026-11-03 20:43; `experiments/v3/checks/bmr_pilot_reading.{py,json,stdout}`).** 199 rows + 1
  initialisation failure, but not VV_0047's: with the metabolic rate from PBW, VV_0047 initialised and **VV_0083** failed
  to initialise (initialisation depends on the metabolic setting). Read, as the rule requires, on the 198 patients present
  in both pilots. Actuation: metabolic rate read back exactly (ratio 1.000; set / actual-weight rate 0.83-1.17), tidal
  volume 0.992-1.051 x target. **Only 8 failures** (54 in the comparator; success 0.960 vs 0.727; 47 fail -> wean, 1
  wean -> fail), all starting with RR > 28. **By the pre-specified rule, fewer than 30 failures: the BMI AUC is not read and
  M1-M3 are not applied.** Descriptive only: BMI AUC 0.632 (comparator 0.901), weight / PBW 0.535 (0.854); median BMI of
  the 8 failures 25.9 vs 24.6 in weans. Of the 47 patients who switched to weaning, 85% were in the heaviest two fifths by
  weight / PBW (median 1.25 vs 1.06 for the others). Reading in words: computing the metabolic rate from the same body
  measure as the breaths removed most ventilated failures, mainly in patients heavy for their height; this supports the
  metabolic explanation descriptively, without the pre-set test.

# Circuit below 10 + 10 mL: descriptive sensitivity (written 2026-11-03, before the run)

The paper states that settings below 10 + 10 mL were not tested and that the base case slightly overstates an intubated
patient's dead space. Run: the 200 pilot patients, ventilated arm with the fixed pressure exactly as the 10 + 10 re-pilot,
circuit 5 + 5 mL (`CIRC=5 run_vent_repilot_laptop.sh`, output `data/v3/pilot_vent_circ5_v3.csv`). Zero is not run (a gas
node with no volume may not behave). Descriptive only, no decision: success by severity and labels changed against 10 + 10
and 25 + 25 on the same patients; whether success keeps rising as the circuit shrinks.
- **Result (2026-11-04 01:05; `experiments/v3/checks/circuit_sensitivity.{py,json,stdout}`, data
  `data/v3/pilot_vent_circ5_v3.csv`, generator fd3f2f83, output sha256 7a719de0).** 199 rows + 1 initialisation failure
  (VV_0047, as at 10 + 10); circuit read back 5.0 mL in all 199. Success 0.729 (54 failures) at 5 + 5, 0.683 (63) at
  10 + 10, 0.553 (89) at 25 + 25 on the same 199 patients. By severity 0.05-0.40 at 5 + 5: 0.92 / 1.00 / 0.96 / 0.76 /
  0.76 / 0.64 / 0.375 / 0.40. Labels 5 vs 10: 9 changed, all wean at 5 + 5 and fail at 10 + 10; 5 vs 25: 35 changed, same
  direction; none the other way. Baseline medians PaCO2 43.6 / 44.0 / 45.5 mmHg, tidal volume per kg PBW 6.07 / 6.08 /
  6.10. Reading in words: success keeps rising as the circuit shrinks, with every changed label moving the same way; the
  base case (10 + 10) therefore understates success relative to a smaller circuit, by 0.045 at 5 + 5.

# Reviewer round (2026-11-04): three runs, designs and reading rules written before any of them starts

A review of the Paper 2 draft asked (2) whether the v2.2 -> v3 change comes from the engine or from the protocol and
label rule, (3) whether "oxygen never started a ventilated failure" depends on the ventilated arm's FiO2 of 0.60, and
(4) for the metabolic test at full size. Checked first: the v2.2 dataset holds step readings and off-sweep readings at
15 / 30 / 60 / 120 min only and the v2.2 generator writes no time series, so the sustained rule cannot be reapplied to
v2.2 after the fact; the label-rule effect is separated inside run B below instead. The wider COPD test was considered
and not run (the within-patient test already places the reversal in the patient model; it would map, not identify).

## A. Ventilated arm at FiO2 0.30 (laptop pilot; a test of the claim, not a new base case)

Design: the 200 pilot patients (seed 20261010, grid 0.05-0.40, 25 per severity), ventilated arm with one inspiratory
pressure for all exactly as the 10 + 10 re-pilot (`data/v3/pilot_vent_circ10_v3.csv`), one change: ventilator FiO2 0.30
(`--set vent_fio2=0.30`, generator fd3f2f83; FiO2 read back at the inspiratory valve in every run). PEEP 10, PIP 20,
circuit 10 + 10 mL and everything else unchanged. Output `data/v3/pilot_vent_fio30_v3.csv`.
Reading, fixed now, on the patients present in this pilot and the comparator. "PaO2-first": PaO2 < 70 is the earliest
sustained ELSO criterion of a failure (alone or tied).
- F1: PaO2-first in >= 10 failures and >= 10% of failures -> oxygen starts failures at FiO2 0.30; the paper states that
  the ventilated failure type depends on FiO2, not on ventilation alone.
- F2: PaO2-first in <= 2 failures -> the failure type is ventilatory at both FiO2 values; the paper says so.
- F3: otherwise -> partial; counts reported, no claim either way.
Descriptive: success overall and by severity, failures and first criteria, labels changed against FiO2 0.60 and their
direction, readiness failures, baseline and off-sweep PaO2 medians, FiO2 read-back.

## B. Engine plus device versus protocol plus label rule (Pulse 4.3.2 with the v3 protocol)

v2.2 and v3 differ in the engine (4.3.2 -> 4.4.0), the oxygenator (4.3.2 has no membrane device: v2.2 prescribes the
circuit outlet gas; v3 uses 4.4.0's membrane device), the sweep-step length (5 -> 10 min), the label rule (final
reading after pre-challenge checks -> sustained criterion during the challenge) and the logging. Engine and device
cannot be separated, so the split is "engine plus device" against "protocol plus label rule".
Design: new generator `simulations/generate_v22_v3protocol.py`: the frozen v2.2 generator's PulseSimulator
(`generate_labeled_dataset.v22_cad1829b.py`; Pulse 4.3.2, v2 actuation, membrane PCO2 35 mmHg, PO2 slope 713, gas-off
outlet refresh every 60 s, FiO2 0.30 as ambient gas, profile patients with COPD / fibrosis conditions: all as v2.2)
driven through v3's protocol: 120-s stabilisation (inside v2.2's initialisation), FiO2 0.30 and 600-s settle, 120-s
baseline, full support 5 min, FdO2 0.8 / 0.6 / 0.4 / 0.21 for 5 min each, sweep 3 / 2 / 1 L/min for 10 min each, sweep
off 125 min, every phase logged every 30 s, no early stopping. Labels from v3's `derive()` (same code as v3), plus the
v2.2 rule from the same log (`label_v22_rule`: last sample at 125 min passes PaO2 >= 70, pH >= 7.25, RR <= 28, and no
single-sample failure at readiness, FdO2 or sweep steps). Device quantities 4.3.2 cannot report (membrane transfer, gas
compartment, device sweep read-back) are left empty; commanded sweep and flow are recorded; FiO2 is read back. Same
profiles and entry severities as v2.2 and v3 (seed 20261010, entry retire 0.37 / 0.12 / -0.18).
Pilot on the laptop (the 200 pilot patients), gates before any box run:
- B-G1 actuation: FiO2 read-back 0.30 in every row; no engine error other than initialisation.
- B-G2 equivalence: with v2.2's schedule switched on (5-min sweep steps, v2.2's stabilise-until-stable baseline), the
  first 16 pilot patients reproduce the labels of `data/pilot_grid_v22.csv` exactly (v2.2 rule vs `weaning_success`);
  numeric differences are reported (that pilot ran on x86_64, so cross-platform drift is expected). Any label difference
  stops the run until explained.
- B-G3 sanity: success (sustained label) >= 0.90 at severities 0.05 and 0.10 combined.
Full run reading (4,973-patient scale, box), on the patients initialised in v2.2, v3 spontaneous and this run (count
reported). Labels: A = v2.2 dataset; B1 = this run, v2.2 rule; B2 = this run, sustained rule; C = v3 spontaneous.
A -> B1 is the schedule (10-min sweep steps), B1 -> B2 the label rule, B2 -> C engine plus device. For each step:
success rates, paired disagreement (share of labels that differ) and McNemar's test.
- E1: disagreement(B2, C) > disagreement(A, B2) and |success(C) - success(B2)| > |success(B2) - success(A)| -> engine
  plus device accounts for most of the v2.2 -> v3 change; the paper says "engine and device" where it now says engine.
- E2: both inequalities reversed -> protocol plus label rule account for most; title and headline change accordingly.
- E3: otherwise -> mixed; both reported and the headline names all changes.
Secondary, pre-specified: COPD coefficient at fixed entry severity in B2 (same logistic model as Section V): negative with
a 95% CI excluding 0 -> the protocol and label rule do not explain the COPD sign change; positive -> they do (would
contradict the within-patient reading; reported). Descriptive: failure type in B2 (first sustained criterion);
off-sweep PaO2 shift C - B2 by entry-severity bin (replaces the A-vs-C shift, which mixes protocol and engine).

## C. Metabolic rate from PBW at full size (fifth configuration; box)

Design: the per-patient-pressure arm exactly as `vv_ecmo_v3_ventpct_5000` (seed 20261010, n 5000, entry retire 0.37 /
0.12 / -0.18, circuit 10 + 10 mL, `vent_pc_vt_ml_per_kg_pbw=6`) plus `bmr_from_pbw=1`, generator fd3f2f83 (with the
option off it reproduces the per-patient-pressure rows: 0 differences, 2026-11-03). Box check before the run: 8 pilot
patients reproduce the labels of `data/v3/pilot_vent_pct6_bmrpbw_v3.csv`. Not blind: the 198-patient pilot is known
(8 failures; BMI AUC 0.632, descriptive only).
Population: patients initialised in this run and in all three existing v3 arms (the pilot showed that the metabolic
setting changes which patients initialise); the count and the patients that differ are reported.
Reading, fixed now:
- Fewer than 30 failures: not read (as M1-M3 before).
- Q-A, mechanism. BMI AUC (oriented univariate, against `label_elso_sustained`) in this run, and its difference from the
  per-patient-pressure arm's BMI AUC on the same patients, patient bootstrap 95% CI (2,000 resamples, seed 20261104).
  - M1: BMI AUC <= 0.65 and the CI of (per-patient-pressure minus this) excludes 0 -> the weight-for-height effect comes
    from the metabolic rate being computed from actual weight.
  - M2: BMI AUC >= 0.80, or the CI includes 0 -> the metabolic explanation is not supported.
  - M3: otherwise -> partial; both AUCs, no causal statement.
- Q-B, what the label tracks. Entry-severity AUC against BMI AUC in this run, paired DeLong:
  - S1: severity higher, p < 0.05 -> the label tracks lung injury more than weight for height.
  - S2: BMI higher, p < 0.05 -> body composition still dominates.
  - S3: otherwise -> neither dominates.
Descriptive: success overall and by severity, failure types, PBW and weight / PBW AUCs, metabolic and tidal-volume
read-backs, labels against the per-patient-pressure arm; Paper 1's evaluation applied unchanged as for that arm (same
transport split).
- **B-G2 result (2026-11-04 11:03; `data/v3/checks_v22e/equiv_v22sched.csv`, generator_432 15e8f1bc, driver_432
  d9f4808a).** With v2.2's schedule, the first 16 pilot patients (severities 0.05-0.40, 5 failures) reproduce the labels
  of `data/pilot_grid_v22.csv` in 16 of 16; largest absolute difference over 24 matched readings (PaO2, PaCO2, pH, RR at
  full support, end of FdO2 wean, sweep 3 and 1 L/min, 5 and 125 min off sweep) 1.2e-6, baseline PaO2 1.2e-7 (that
  pilot ran on x86_64, this on arm64). **B-G2 passes**: the generator runs v2.2's engine and oxygenator unchanged. B pilot
  started (v3 protocol, 200 patients).
- **A result (2026-11-04 19:45; `data/v3/pilot_vent_fio30_v3.csv`, generator fd3f2f83; reading
  `experiments/v3/checks/vent_fio2_reading.{py,json,stdout}`).** 199 rows + VV_0047 initialisation failure (as at FiO2
  0.60); FiO2 read back 0.30 in all 199. Success 0.658 (68 failures) vs 0.683 (63) at FiO2 0.60 on the same 199; 5
  labels changed, all wean -> fail. First sustained criterion: RR 58, PaO2 alone 7, PaO2 and RR together 3, so
  **PaO2-first in 10 of 68 failures (14.7%): by the pre-specified rule, F1 (at its threshold of 10): oxygen starts
  ventilated failures at FiO2 0.30**; the paper states that the ventilated failure type depends on FiO2. Descriptive
  (added after the reading): all 10 PaO2-first patients (entry severity 0.30-0.40) also failed at FiO2 0.60, by RR and
  later in every one (PaO2 at 0.5-6.5 min at 0.30; RR at 2.0-19.0 min at 0.60): the FiO2 decides the failure type more
  than the label. Readiness failures (median rule) 7 vs 1; baseline PaO2 median 79.6 vs 137.2 mmHg; off-sweep PaO2 at
  125 min 78.7 vs 154.7 mmHg. The laptop slept 13:38 to about 16:40 on battery (paused; only wall_s of the rows in
  flight is inflated).
- **B pilot result (2026-11-04 22:17; `data/v3/pilot_v22e_v3.csv`, 200 rows, 0 errors: VV_0047 initialises on 4.3.2;
  gates `experiments/v3/checks/v22e_pilot_gates.py` -> `v22e/pilot_gates.{json,stdout}`).** B-G1: FiO2 read back 0.30
  in 200 of 200, no engine error. B-G2: 16 of 16 labels identical (above). B-G3: success 1.000 at severities 0.05 and
  0.10 (50 patients). **All gates pass; the full run may go to the box.** Descriptive only (the decision is on the full
  run), the 199 patients present in the v2.2 pilot, this pilot and the v3 spontaneous pilot: success A (v2.2) 0.698, B1
  (4.3.2, v3 schedule, v2.2 rule) 0.698, B2 (4.3.2, sustained rule) 0.698, C (v3 spontaneous) 0.864; labels differing
  A vs B1 0 of 199, B1 vs B2 0, B2 vs C 35 (17.6%). By severity, B2 equals A at every grid value (1.00 to 0.25, 0.28,
  0.29, 0.00 at 0.30-0.40) while C has 0.96, 0.83, 0.12. On the pilot grid the whole v2.2 -> v3 label change comes from
  engine plus device; schedule and label rule change no label. (The laptop slept on battery 13:38 to about 16:40.)
- **Fourth box (2026-11-06, UTC).** vast.ai m:34586 (Thailand, AMD EPYC 7B12, cgroup quota 81.9 CPUs, about 150 GB
  RAM, 130 GB disk), Ubuntu 24.04.5; bundle sha256 2059450a, pulse432_data.tgz b05701d2. Pulse 4.4.0 setup clean
  (SETUP_V3_EXIT=0). Pulse 4.3.2 setup failed at first (its protobuf pip step used /usr/bin/python3, which has no pip);
  fixed in `vastai/setup_vastai_v22e.sh` (venv first on PATH, FIND_VIRTUALENV=ONLY, check of the pip step's Python,
  clean build folder), then clean (SETUP_V22E_EXIT=0; Pulse 4.3.2 imported from /root/pulse-source/src/python).
  Run C check (8b): VV_0001-0008 with the metabolic rate from PBW vs the laptop pilot: labels and failure times
  identical (`data/v3/replay_box_bmr.compare.json`; numbers drift as across platforms before). **Run C full run
  started 14:07 UTC**, 48 workers, tmux full_bmr, output `data/v3/vv_ecmo_v3_ventpctbmr_5000.csv`. Run B check (8c,
  16 patients) running.
- **Run B check and start (2026-11-06, UTC).** 8c: the first 16 B-pilot patients replayed on the box (Pulse 4.3.2, x86_64)
  vs the laptop pilot: labels and failure times identical, largest numeric difference 8.2e-7
  (`data/v3/replay_box_v22e.compare.json`). **Run B full run started 14:29 UTC**, 32 workers, tmux full_v22e, output
  `data/v3/vv_ecmo_v22e_5000.csv`. Box now runs C (48 workers) and B (32).
- **C result (2026-11-08; `data/v3/vv_ecmo_v3_ventpctbmr_5000.csv`, sha256 68dcd9d5 = manifest, generator fd3f2f83,
  overrides circuit 10 + 10, `vent_pc_vt_ml_per_kg_pbw=6`, `bmr_from_pbw=1`; 4,971 rows + 29 initialisation failures,
  box m:34586, 170,955 s; reading `experiments/v3/eval/bmr_full_reading.{py,json,stdout}`).** Population: 4,950 patients
  initialised in this run and all three earlier v3 arms (21 of the earlier 27 initialisation failures initialise here;
  23 patients that initialised before do not). Not below 30 failures (189), so read. **Q-A: BMI AUC 0.649 (higher
  fails), against 0.893 with the metabolic rate from actual weight on the same patients; drop 0.244, bootstrap 95% CI
  0.207 to 0.281 (2,000 resamples): M1 (just below its 0.65 threshold): the weight-for-height effect comes from the
  metabolic rate being computed from actual weight. Q-B: entry severity AUC 0.735 vs BMI 0.649, paired DeLong
  p = 0.00082: S1: the label tracks lung injury more than weight for height.** Descriptive: success 0.962 (189
  failures, all RR > 28 first); by entry severity 1.000 (< 0.15), 0.996, 0.969, 0.932, 0.925, 0.922 (0.35-0.40); PBW
  AUC 0.646, weight / PBW 0.549; against the per-patient-pressure arm 1,137 labels changed (1,108 fail -> wean, 29 wean
  -> fail; its success on these patients 0.744); metabolic rate read back exactly (ratio 1.000); baseline tidal volume
  0.991-1.053 x target (all within 10%); read-backs correct in 4,950; COPD coefficient -0.497 (-0.804 to -0.189).
  Still to do as pre-specified: Paper 1's evaluation on this arm (descriptive).

# Training across simulator configurations (domain randomization): design and pre-specified reading (2026-11-08, before any fit)

Question: does a model trained on several simulator configurations transfer to a configuration it has not seen better
than a model trained on one? The Discussion of Paper 2 claims that training across configurations widens what a model
has seen but cannot supply a failure mechanism that no training configuration produces; this tests both halves.
Data: five configurations of the same patients, `--reading med` features exactly as Section VI (Paper 1's 29 deployed
features; v2.2 single readings): v2.2, v3 spontaneous, v3 ventilated with one pressure, v3 ventilated with the pressure
per patient, run C (pressure per patient, metabolic rate from PBW). Run B (Pulse 4.3.2 with the v3 protocol) is left
out: its pilot labels equal v2.2's in 199 of 199, so it would count v2.2's configuration twice. Label
`label_elso_sustained` (v2.2: `weaning_success`). Patients: those present in all five; split: the Section VI transport
split (computed on the four earlier datasets, stratified on the first three labels, random_state 42) restricted to them,
so train and test patients are disjoint across all configurations. Model: Paper 1's reference model (`ve.lr()`).
Analyses (script `experiments/v3/eval/loco_pooling.py`):
- Single source: train on one configuration, test on another (the transport table, recomputed on these patients).
- LOCO pooled: for each target T, train on the training patients of the four other configurations stacked (each
  patient up to four rows, each with its configuration's features and label), test on T's test patients.
- Family-out pooled: train on one failure-type family and test on the other: spontaneous family (v2.2, v3
  spontaneous; oxygen failures) -> each ventilated configuration, and ventilated family (the three ventilated) -> each
  spontaneous configuration.
Reading, fixed now (AUC on T's test patients):
- L1 (pooling helps): the LOCO pooled AUC exceeds the mean single-source AUC for that target by >= 0.05 in >= 4 of the
  5 targets and is not below the worst single source in any.
- L2 (pooling does not help): the pooled AUC is below the mean single-source AUC + 0.05 in >= 4 of 5 targets.
- L3: otherwise, mixed; per target only.
- F1 (no mechanism from pooling): family-out pooled AUC <= 0.65 in every cross-family target -> supports the
  Discussion's claim. F2: >= 0.75 in any cross-family target -> the claim is weakened and the paper says so. F3:
  otherwise, mixed.
Descriptive: pooled vs best single source per target (paired DeLong on the same test patients), accuracy at 0.5, Brier,
mean predicted vs observed success. Reported in Paper 2's supplement whatever the outcome, with one sentence in the
Discussion.
- **Result (2026-11-08; `experiments/v3/eval/loco_pooling.{py}`, outputs in `loco_pooling/`).** 4,950 patients in all
  five configurations; train 3,958, test 992. Per target (in-domain / mean single / best single (source) / LOCO pooled
  / family-out): v2.2 1.000 / 0.683 / 0.993 (v3 spontaneous) / 0.909 / 0.553; v3 spontaneous 0.998 / 0.646 / 0.992
  (v2.2) / 0.906 / 0.210; v3 ventilated 0.996 / 0.742 / 0.992 (per-patient pressure) / 0.979 / 0.600; per-patient
  pressure 0.982 / 0.683 / 0.866 (v3 ventilated) / 0.945 / 0.568; metabolic rate from PBW 0.994 / 0.775 / 0.963
  (per-patient pressure) / 0.976 / 0.705. **L1: pooled exceeds the mean single source by 0.202-0.261 in 5 of 5 targets
  and is never below the worst.** Pooled vs best single source (paired DeLong): higher in 2 (per-patient pressure,
  p 4.2e-21; metabolic rate from PBW, p 0.0087), lower in 3 (v2.2 p 2.7e-21, v3 spontaneous p 1.4e-10, v3 ventilated
  p 3.4e-6). Pooled calibration: mean predicted success 0.064 vs observed 0.792 for v2.2 (accuracy 0.265), 0.809 vs
  0.944, 0.734 vs 0.681, 0.800 vs 0.742, 0.885 vs 0.959. **Family-out: F3 (mixed): 0.210-0.705**; ventilated family ->
  v2.2 0.553 and -> v3 spontaneous 0.210 (inverted ranking); spontaneous family -> ventilated 0.600, 0.568, 0.705.
- **POST HOC after the C reading (2026-11-08; `experiments/v3/eval/bmr_drivers_posthoc.{py,json,stdout}`).** Paper 1's
  core output on run C listed age among the strongest single variables. On the 4,950 patients present in all four v3
  arms, oriented univariate AUCs in run C: **age 0.922 (higher weans)**, set metabolic rate 0.805 (higher fails), sex
  0.753 (men fail more), entry severity 0.735, weight 0.692, BMI 0.649, PBW 0.646, weight / PBW 0.549. Success by age:
  18-30 0.857 (n 1,299), 31-40 0.997, 41-50 1.000, 51-60 1.000, 61-65 1.000. Age AUC in the other arms: spontaneous
  0.559, fixed pressure 0.540, pressure per patient 0.705. Reading in words: Pulse's Harris-Benedict rate falls with
  age and is higher for men, while the breaths follow height (PBW) only; with the weight term matched, the age and sex
  terms carry the CO2-load mismatch. The pre-specified readings stand (M1; S1 compares entry severity with BMI only),
  but entry severity is not the strongest predictor in run C. The paper had said it was (corrected the same day).
- **B result (2026-11-08 20:40 UTC; `data/v3/vv_ecmo_v22e_5000.csv`, sha256 93e47a93 = manifest, 5,000 rows, 0 errors;
  sessions: 3,711 rows on 32 workers (stopped by hand to restart with more workers) and 1,289 on 80; reading
  `experiments/v3/eval/v22e_full_reading.{py,json,stdout}`).** Patients in v2.2, v3 spontaneous and this run: 4,973.
  Success A 0.7919, B1 0.7907, B2 0.7891, C 0.9441. A -> B1 (schedule) 8 labels changed (disagreement 0.0016,
  McNemar p 0.070); B1 -> B2 (label rule) 8 (0.0016, p 0.0078); A -> B2 (protocol plus rule) 14 (0.0028, all wean ->
  fail, p 0.0001); B2 -> C (engine plus device) 807 (0.1623; 789 fail -> wean, 18 wean -> fail; success +0.155).
  **By the pre-specified rule: E1, engine plus device accounts for most of the v2.2 -> v3 change.** Secondary,
  pre-specified: COPD coefficient in B2 -4.270 (-4.703 to -3.837): negative, so the protocol and label rule do not
  explain the COPD sign change. Descriptive: all 1,049 B2 failures PaO2 < 70 first; final off-sweep PaO2 shift C - B2
  median -7.08 mmHg (IQR -15.86 to +2.73), by entry severity < 0.20 -17.19, 0.20-0.25 -11.17, 0.25-0.30 +1.43,
  0.30-0.35 +6.61, 0.35-0.40 +4.93; B2 - A median -0.09 mmHg (IQR -0.13 to -0.05).
- **Downloads verified (2026-11-08 23:10 local).** Run C: `data/v3/from_box/full_ventpctbmr_2026-11-08/full_ventpctbmr_v3.tgz`
  (sha256 5a85fc99, 514 MB; 4,971 time series, 5,000 logs; CSV identical to the canonical file). Run B:
  `data/v3/from_box/full_v22e_2026-11-08/full_v22e_v3.tgz` (sha256 08cd9f0c, 288 MB; 5,000 time series, 5,000 logs; CSV
  identical, sha256 93e47a93), with the box's setup logs. Both archives unpacked under `x/`. Box m:34586 no longer needed.
- **C, Paper 1's evaluation (pre-specified, descriptive; 2026-11-08 run, written into the paper 2026-11-17).** Outputs in
  `experiments/v3/eval/ventilated_pctbmr_{med,last,med_noprefail}/` (the margin step's switch in `v3_experiments.py`
  was changed from `len(d) == 4973` to "not the no-pre-challenge subset", since run C has 4,971 rows; earlier arms
  unaffected). Reference model 0.993, demographics only 0.984, pH on full support 0.954 (one cut-off 96.3%); 4%
  reserve 0.737 against a perfect ranker of 0.743; sourced noise 0.9856. Supplement Table S3.
