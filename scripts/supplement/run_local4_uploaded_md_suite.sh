#!/usr/bin/env bash
set -euo pipefail

# Helper runner generated from wearable_experiment_summary_20260512.md
# Current local datasets:
#   fed_ninfea_8c
#   fed_ctu_uhb_ctg_8c
#   fed_wesad_female_3c
#   fed_ppg_dalia_female_8c

ROOT="${REPO_ROOT}"
cd "$ROOT"

run_clean() {
  local ds="$1"; local nc="$2"; local log="$3"
  mpiexec -n "$nc" python run_exp.py \
    --comm_backend file \
    --dataset "$ds" \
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
    --n_clients "$nc" \
    --n_rounds 30 \
    --n_epochs 1 \
    --batch_size 128 \
    --seed 0 --verbose 1 | tee "$log"
}

mkdir -p results/local4_uploaded_md_suite_logs

# Examples (uncomment as needed)
# run_clean fed_ninfea_8c 8 results/local4_uploaded_md_suite_logs/ninfea_clean_8c30r.log
# run_clean fed_ctu_uhb_ctg_8c 8 results/local4_uploaded_md_suite_logs/ctu_clean_8c30r.log
# run_clean fed_wesad_female_3c 3 results/local4_uploaded_md_suite_logs/wesad_female_clean_3c30r.log
# run_clean fed_ppg_dalia_female_8c 8 results/local4_uploaded_md_suite_logs/ppg_female_clean_8c30r.log

echo "Edit this script to uncomment the runs you want, or copy the exact commands from results/wearable_experiment_summary_local4_20260513.md"
