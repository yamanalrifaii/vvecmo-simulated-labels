# Deviations from PLAN.md

1. **Who created the key (2026-11-30).** PLAN.md says a co-author creates `KEY.json`. It was created instead by the
   first author (Y. El Rifai) with `plant.py --all`, which uses every menu entry once and shuffles the order with a
   secret random seed. Nobody chose which entries to run or in what order. The analyst who scores the runs remained
   blind to the assignment.
   - KEY.json sha256: 44d4971cf8ca47465b2d43b9dd1e205e300922e23c2b63864bc74340d033a620 (also in `KEY.sha256`; shared
     with the co-authors when it was created).
   - Coded runs launched 2026-11-30 01:28 with 8 workers.

2. **A run with no completed patients (2026-12-01, before the key was opened).** R04 lost all 100 patients at engine
   initialization, so the driver wrote no CSV and left the manifest unfinished (no `errors` count). The frozen scorer
   reads a CSV, so `score_coded.py` applies it unchanged to an empty table with the coded runs' columns and a manifest
   whose `errors` is the 100 rows of `R04.errors.csv`. Consequence of the frozen code path: with no completed patient,
   C7 also flags (the label check cannot pass), in addition to C8. All other runs were scored by the frozen scorer
   directly. Thresholds and checks are unchanged.

3. **What the analyst saw before unblinding (2026-12-01).** To handle R04, the analyst printed the manifests of R01,
   R04 and R16, which the scorer reads anyway. They include the `elso_overrides` field (R01: comorbidity conditions
   off; R04 and R16: none), which partly reveals R01's assignment. The analyst also read the error messages in
   `R04.errors.csv` and `R16.errors.csv` (engine initialization failures). The scoring is mechanical with frozen
   thresholds and had already been fixed, so this could not change any statistic, but it is reported. The key and the
   per-run logs were not opened.
