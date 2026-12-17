# Blind results of the coded defect runs (scored before the key was opened)

Frozen scorer score_checklist.py (sha256 80257f3cafa973ac0305594069073b9e80b911a9c00113bc2022d1f4d721ee1d), applied by score_coded.py. Per-check statistics are in data/defects/coded/RUNxx.score.json. An empty AUC means it was not computable; the scorer then reports ml_flag False, which here means "not computable", not "no ML flag".

| run | rows | completed | errors | n_flags | flags | success_rate | cv_auc_reference | cv_auc_demographics | best_single_auc | ml_flag | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R01 | 100 | 100 | 0 | 1 | C6 | 0.65 | 0.9807 | 0.5204 | 0.9895 | False |  |
| R02 | 100 | 100 | 0 | 1 | C4 | 0.58 | 0.9975 | 0.5267 | 1.0 | False |  |
| R03 | 100 | 100 | 0 | 0 | none | 0.58 | 0.9889 | 0.5599 | 0.9971 | False |  |
| R04 | 0 | 0 | 100 | 2 | C7 C8 |  |  |  |  |  | no CSV: all 100 patients failed; errors counted from R04.errors.csv |
| R05 | 100 | 100 | 0 | 3 | C1 C2 C9 | 0.95 | 0.9958 | 0.6632 | 0.9937 | False |  |
| R06 | 100 | 100 | 0 | 2 | C1 C2 | 0.58 | 0.9869 | 0.5599 | 0.9967 | False |  |
| R07 | 100 | 100 | 0 | 2 | C1 C2 | 0.58 | 0.9906 | 0.5599 | 0.9951 | False |  |
| R08 | 100 | 100 | 0 | 2 | C5 C6 | 0.75 | 1.0 | 0.4267 | 1.0 | False |  |
| R09 | 100 | 100 | 0 | 1 | C9 | 0.81 | 0.9903 | 0.6433 | 0.9922 | False |  |
| R10 | 100 | 55 | 0 | 4 | C1 C2 C4 C5 | 0.55 |  |  |  | False |  |
| R11 | 100 | 100 | 0 | 2 | C1 C2 | 0.58 | 0.9873 | 0.5599 | 0.9967 | False |  |
| R12 | 100 | 100 | 0 | 0 | none | 0.61 | 0.9941 | 0.5885 | 0.9992 | False |  |
| R13 | 100 | 55 | 0 | 4 | C1 C2 C4 C5 | 0.55 |  |  |  | False |  |
| R14 | 100 | 100 | 0 | 1 | C4 | 0.88 | 0.9858 | 0.8883 | 0.9943 | False |  |
| R15 | 100 | 100 | 0 | 2 | C1 C2 | 0.58 | 0.993 | 0.5599 | 0.991 | False |  |
| R16 | 71 | 71 | 29 | 2 | C5 C8 | 0.5211 | 0.9921 | 0.5461 | 1.0 | False |  |

