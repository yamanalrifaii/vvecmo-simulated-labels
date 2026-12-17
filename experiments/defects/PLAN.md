# Defect-injection experiment: pre-registration

Written 2026-11-30, before any coded run exists and before the co-author has assigned defects to runs.

## Question

Does the generator checklist catch known defects planted in a correct generator (v2.2), including defect types it was
not derived from, at more than one strength, while the usual ML metrics do not notice them?

## Design

- **Generator:** the frozen v2.2 generator (sha256 cad1829b...) and driver (65fa008c...), unmodified.
- **Defect injection:** either the driver's own flags, or the import hook `hook/sitecustomize.py` (sha256 below). The
  hook is inactive unless `ECMO_DEFECT` is set; with it unset, the generator is unchanged.
- **Runs:** 100 virtual patients each, 25 at each fixed entry severity 0.10, 0.20, 0.30, 0.40. Seed 20261010; patient
  indices 0-99, or 100-199 for `clean_new`.
- **Menu:** 16 entries, defined in `plant.py`.
  - Two clean controls: `clean_same`, `clean_new`.
  - Four defect types like those in the case history, at two strengths each:
    - H1, a hidden latent heals the lungs;
    - H2, silent actuation failure;
    - H3, a stale gas-off outlet;
    - H4, inputs dropped.
  - Three defect types the checklist was not derived from, at two strengths each:
    - N1, an actuator sign error on FdO2;
    - N2, a time offset in readings;
    - N3, a unit error in weight.
- **Blinding:** a co-author runs `plant.py`, which assigns menu entries to codes R01... in a secret random order and
  writes `KEY.json`. The analyst launches `run_coded.sh` and scores the coded runs without opening the key or the run
  logs. The results table is written and its sha256 posted before the key is opened; the key's sha256 is posted by the
  co-author when it is created.
- **Scoring:** the frozen `score_checklist.py` (sha256 below) applies 10 checks (C1-C10) with thresholds fixed before
  any defect run.
  - Two thresholds, C4 and C10, were set on the known-clean v2.2 pilot only: 100 patients at the same severities,
    which flag 0 checks.
  - ML metrics are recorded for every run: success rate; CV AUC of the reference model (29 features); CV AUC of
    demographics only; best single reading. An ML flag means a CV AUC below 0.80.

## Outcomes

1. Detection: share of defect runs flagged by at least one check, by strength and by type (historical vs new).
2. False alarms: number of checks flagging each clean control (expected 0).
3. ML blindness: share of defect runs with no ML flag (CV AUC >= 0.80).
4. Which check catches which defect type.

## Predictions (analyst, before the assignment is known)

| Entry | Expected flags | ML flag expected? |
|---|---|---|
| clean_same, clean_new | none | no |
| H1 latent, strong | C9 latent (R^2 >= 0.20) | no |
| H1 latent, mild | possibly C9; may be missed | no |
| H2 silent actuation, strong / mild | C1 direction and C2 dose-response | no |
| H3 stale gas-off, strong / mild | C4 conservation | no |
| H4 inputs, strong | C5 distinctness and C6 round-trip | no |
| H4 inputs, mild | C6 round-trip | no |
| N1 FdO2 sign, strong / mild | C2 dose-response | no |
| N2 reading lag, strong / mild | C2 dose-response (full-support reading shows the pre-ECMO baseline); C1 uncertain | no |
| N3 weight unit, strong / mild | C8 errors (Pulse rejects BMI above 30) | strong: not computable (no completed patients) |

A defect that no check flags will be reported as a miss, together with the check that would have caught it.

## Hashes (recorded before any coded run)

See `PLAN.sha256` (written next to this file when the plan is frozen).

## Revision before any coded run (2026-11-30, same day)

One-patient smoke tests of every menu entry, on patient index 900 (outside the experiment's patients 0-199), showed
that two hook defects were loud rather than silent. The step columns were named by the device state, so the expected
columns were empty, which would crash any pipeline:
- N1 (sign error): the records followed the flipped FdO2.
- N2 (time offset): the lagged readings carried the old device settings.

The hook now keeps the records at the intended settings while the device or the physiology is wrong. That makes both
defects silent, as intended. The scorer, the thresholds and the predictions are unchanged. The weight unit error (N3) was
rejected by Pulse at initialization, as predicted. `PLAN.sha256` was recomputed after this revision.
