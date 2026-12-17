# v3 model-based evaluation: plan (written 2026-10-29, before any model was fitted on v3)

Not blind: the first analysis (`experiments/v3/analysis/FIRST_ANALYSIS.md`) already reported univariate AUCs, in-sample
cut-off accuracies and the first-step deltas under noise. Everything below repeats Paper 1's evaluation; the choices that
had to change for v3 are fixed here and listed with the reason.

## What is repeated unchanged
Paper 1's code is imported, not copied: `experiments/v2_experiments.py` (E2 to E8, figures), with the same models, seeds
(reserve 3000-3019, held-out realisation 3010), splits (held-out 20%, `random_state` 42, stratified on unperturbed labels;
5-fold CV, `random_state` 42), reserve grid (rho 0 to 0.15), noise grid (lambda 0 to 2) and sourced error model. Also as
in Paper 1: the noise sweep by feature block (`v22_claim_diff.e4_rec`), single-variable AUCs, the one-cut-off rule with
5-fold CV (`best_threshold`), the label-noise asymmetry (expected flips of the label under the error model), the
construction checks (entry severity from demographics, CV R^2; HR vs entry severity) and the reserve mechanisms (NCAR,
NAR, NNAR; `v22_reserve_variants`).

## v3 choices (fixed now)
1. **Datasets and label.** `data/v3/vv_ecmo_v3_{spont,vent}_5000.csv`, each 4,973 patients; label `label_elso_sustained`.
   All patients are kept, including those who fail a pre-challenge check on the median rule (the protocol always ran
   to the end). Sensitivity: exclude them.
2. **Features.** Paper 1's 29 (8 demographics; the 7 vitals after the FdO2 wean at full sweep, PRE = `fdo2_21`; at the
   first sweep step, SW = `sg_3`; the 7 differences SW - PRE). Full support FS = `fs`. ARDS class coded 0/1/2 and
   etiology coded as in Paper 1. SpO2 in percent (v3 stores a fraction), so the error model's 4.0% applies.
3. **Readings: the 5-sample median** (`_med`, the 2.5 min ending at the step's end) is primary. Reason: single 30-s
   samples before switch-off are not reproducible across platforms in the ventilated arm (PC-AC breathing-rate artefact,
   DATA_CARD_v3.md). Sensitivity: the last sample, Paper 1's single reading.
4. **Step length.** The first sweep step lasts 10 min in v3 (5 in v2.2). Not changed; stated.
5. **E1 failure budget** is rebuilt for v3: each patient is counted at the first stage whose median-rule check fails
   (readiness, FdO2 wean, first sweep step, later sweep steps), else by its challenge label; and the challenge outcome
   is given within each stage.
6. **Oracle and NNAR.** The label is the sustained rule over the whole challenge, not one reading. The label-defining
   score is the sustained margin from the stored time series: per criterion, the closest approach of any 3-sample run to
   its threshold (PaO2: smallest 3-sample maximum minus 70; pH: smallest 3-sample maximum minus 7.25; RR: 28 minus the
   largest 3-sample minimum), each divided by its lambda-1 error SD at the threshold (PaO2 15/1.96, pH 0.04/1.96, RR
   3.15/1.96), and the smallest of the three. Its sign must reproduce `label_elso_sustained` in every patient, or the
   oracle is not used. NNAR flips use this margin with s = 1, 2, 5, 10 mmHg converted to PaO2 error SDs (divided by
   15/1.96), so the spontaneous arm is on Paper 1's scale.
7. **Label-noise asymmetry** is computed on the end reading (`off_125min`, single sample, the v2.2 rule; it agrees with
   the sustained label in 99.94% / 99.96%): the probability that independent errors on PaO2, pH and RR change the
   end label, averaged over patients, at lambda 0.25, 0.5, 1 and 2.
8. **New for Paper 2, E9 transport.** The deployed logistic regression (rho 0) trained on one dataset and tested on
   another, on the same patients: v2.2, v3 spontaneous and v3 ventilated, all six directions plus each within-dataset
   reference. One split of the 4,973 shared patients (20% held out, `random_state` 42, stratified on the three labels
   jointly). v2.2 features are Paper 1's single readings (its dataset has no medians); v3 uses choice 3. Reported: AUC,
   accuracy at 0.5, Brier, recall of failures, and mean predicted vs observed success.

## Reading rules (fixed now)
- A v3 result "repeats Paper 1" when it is within the 20-seed SD of the corresponding v2.2 value or on the same side of
  the stated benchmark (chance 0.5, the perfect-ranker value (a + b)/2, the oracle). Otherwise it is reported as a
  difference.
- No result is tuned on the held-out set; seed 3010 values are a single realisation, as in Paper 1.

Outputs: `experiments/v3/eval/<arm>_<reading>/` (Paper 1's e1..e8 file names plus `c2_v3.json`, `reserve_v3.json`,
`noise_by_block.csv`) and `experiments/v3/eval/transport/e9_transport.{csv,json}`.
