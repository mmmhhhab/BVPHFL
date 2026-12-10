# Paper wearable/physiology suite (5 datasets)

This template replaces the previous benchmark mix with:
- PPG-DaLiA
- WESAD
- PAMAP2
- SleepAccel
- WISDM Smartphone+Smartwatch

## Common training setup
- clients: 8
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

## Dataset-specific preparation commands
```bash
python scripts/federated_datasets/prepare_fed_ppg_dalia.py --out-name fed_ppg_dalia_8c --n-clients 8 --seed 0
python scripts/federated_datasets/prepare_fed_wesad.py --out-name fed_wesad_8c --n-clients 8 --seed 0
python scripts/federated_datasets/prepare_fed_pamap2.py --out-name fed_pamap2_8c --n-clients 8 --seed 0
python scripts/federated_datasets/prepare_fed_sleepaccel.py --out-name fed_sleepaccel_8c --n-clients 8 --seed 0
python scripts/federated_datasets/prepare_fed_wisdm_watch.py --out-name fed_wisdm_watch_8c --n-clients 8 --seed 0
```

## Accuracy run template
```bash
mpiexec -n 8 python run_exp.py \
  --comm_backend file \
  --dataset {dataset} \
  --algorithm ProxyFL \
  --partition_type class \
  --private_model_type cnn1 \
  --proxy_model_type cnn1 \
  --optimizer sgd \
  --optimizer_type sgd \
  --lr 0.01 \
  --dml_weight 0.2 \
  --major_percent 0.3 \
  --use_private_SGD 0 \
  --noise_multiplier 1.0 \
  --l2_norm_clip 1.0 \
  --n_clients 8 \
  --n_rounds 30 \
  --n_epochs 1 \
  --batch_size 128 \
  --seed 0 --verbose 1
```

## Chain-cost / proof-cost run template
```bash
CHAIN_USE_IPFS=0 ENCRYPT_PAYLOADS=0 CHAIN_REQUIRE_ZK_VERIFY=1 \
REJECT_ROUND_ON_ERROR=1 AGGREGATE_VERIFIED_ONLY=1 DELEGATE_STRICT=1 \
DELEGATE_VERIFY_PROOF=1 RUST_PROVE_VERIFY_EACH_ROUND=1 RUST_VERIFY_EACH_ROUND=0 \
RUST_POST_TRAIN_PROVE_VERIFY=0 RUST_ROUND_ROOT_ONLY_VERIFY=1 \
RUST_ROUND_ROOT_VERIFY_LOCAL=1 PROOF_SYSTEM=recursive \
CHAIN_VERIFY_ROOT_ONCHAIN=1 CHAIN_REQUIRE_ROOT_ONCHAIN=1 \
HALO2_EVM_SAFE_VERIFIER=1 ONCHAIN_WRITE_RESULT=0 VERIFY_STRICT_VK_HASH=0 \
RUST_K=18 RUST_K_MAX=18 RUST_ROUND_ROOT_K=18 RUST_ROUND_ROOT_K_MAX=20 \
N_CLIENTS=8 N_ROUNDS=1 N_EPOCHS=1 BATCH_SIZE=128 \
DATASET={dataset} PRIVATE_MODEL=cnn1 PROXY_MODEL=cnn1 \
OPTIMIZER=sgd OPTIMIZER_TYPE=sgd LR=0.01 DML_WEIGHT=0.2 MAJOR_PERCENT=0.3 \
bash run_chain_agg_verify.sh
```

## Notes
- `prepare_fed_pamap2.py` already exists and is included directly.
- The four new scripts are scaffolds for local subject-wise exports.
- For PPG-DaLiA, the default task in this template is `hr_zone` classification.
- For the newer WISDM dataset, this template targets the smartphone+smartwatch consumer-wearable variant, not `WISDM_ar_v1.1`.
