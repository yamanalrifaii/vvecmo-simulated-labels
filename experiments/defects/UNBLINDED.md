# Defect-injection experiment: unblinded results

- detection_all: 14 of 14
- detection_by_strength: {'strong': '7 of 7', 'mild': '7 of 7'}
- detection_by_kind: {'historical': '8 of 8', 'new': '6 of 6'}
- false_alarms_clean: {'clean_same': [], 'clean_new': []}
- ml_flags_in_defect_runs: 0
- ml_computable_defect_runs: 11
- cv_auc_range_defect_runs: [0.9807, 1.0]
- ml_not_computable: ['N3_unit_strong', 'N2_lag_strong', 'N2_lag_mild']
- clean_cv_auc: {'clean_same': 0.9889, 'clean_new': 0.9941}
- all_predicted_checks_fired: 14

| run | entry | flags | predicted | extra | completed | errors | success | CV AUC |
|---|---|---|---|---|---|---|---|---|
| R01 | H4_inputs_mild | C6 | C6 |  | 100 | 0 | 0.65 | 0.9807 |
| R02 | H3_stale_mild | C4 | C4 |  | 100 | 0 | 0.58 | 0.9975 |
| R03 | clean_same | none | none |  | 100 | 0 | 0.58 | 0.9889 |
| R04 | N3_unit_strong | C7 C8 | C8 | C7 | 0 | 100 | None | None |
| R05 | H1_latent_strong | C1 C2 C9 | C9 | C1 C2 | 100 | 0 | 0.95 | 0.9958 |
| R06 | N1_sign_strong | C1 C2 | C2 | C1 | 100 | 0 | 0.58 | 0.9869 |
| R07 | H2_silent_strong | C1 C2 | C1, C2 |  | 100 | 0 | 0.58 | 0.9906 |
| R08 | H4_inputs_strong | C5 C6 | C5, C6 |  | 100 | 0 | 0.75 | 1.0 |
| R09 | H1_latent_mild | C9 | C9 (possibly missed) |  | 100 | 0 | 0.81 | 0.9903 |
| R10 | N2_lag_strong | C1 C2 C4 C5 | C2, C1 uncertain | C1 C4 C5 | 55 | 0 | 0.55 | None |
| R11 | N1_sign_mild | C1 C2 | C2 | C1 | 100 | 0 | 0.58 | 0.9873 |
| R12 | clean_new | none | none |  | 100 | 0 | 0.61 | 0.9941 |
| R13 | N2_lag_mild | C1 C2 C4 C5 | C2, C1 uncertain | C1 C4 C5 | 55 | 0 | 0.55 | None |
| R14 | H3_stale_strong | C4 | C4 |  | 100 | 0 | 0.88 | 0.9858 |
| R15 | H2_silent_mild | C1 C2 | C1, C2 |  | 100 | 0 | 0.58 | 0.993 |
| R16 | N3_unit_mild | C5 C8 | C8 | C5 | 71 | 29 | 0.5211 | 0.9921 |
