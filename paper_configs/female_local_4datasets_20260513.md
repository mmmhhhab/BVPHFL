# Paper local physiology suite (4 datasets, 2026-05-13)

This configuration replaces the previous 5-dataset wearable template with the four datasets currently available locally:
- NInFEA
- CTU-UHB Intrapartum CTG
- WESAD (female-only)
- PPG-DaLiA (female-only)

## Common setup
- rounds (accuracy runs): 30
- rounds (chain-cost runs): 1
- epochs: 1
- batch size: 128
- optimizer: SGD
- lr: 0.01
- private model: `cnn1`
- proxy model: `cnn1`
- dml_weight: 0.2
- major_percent: 0.3
- DP: off (`use_private_SGD=0`)

## Dataset list
- `fed_ninfea_8c` (8 clients)
- `fed_ctu_uhb_ctg_8c` (8 clients)
- `fed_wesad_female_3c` (3 clients; female-only leaves only 3 subjects)
- `fed_ppg_dalia_female_8c` (8 clients; female-only)

See `results/local_female4_dataset_suite_20260513.md` for the exact preprocessing commands, processed statistics, and rerun commands.
