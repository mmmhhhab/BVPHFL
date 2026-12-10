#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/wearable_energy_sim_suite_${TS}}"
SAMPLE_INTERVAL="${SAMPLE_INTERVAL:-0.5}"
REPEATS="${REPEATS:-3}"
N_ROUNDS="${N_ROUNDS:-1}"
BATTERY_MAH="${BATTERY_MAH:-300}"
BATTERY_V="${BATTERY_V:-3.85}"
POWER_IDLE_W="${POWER_IDLE_W:-0.25}"
POWER_MAX_W="${POWER_MAX_W:-1.20}"
mkdir -p "${OUT_DIR}" "${OUT_DIR}/logs"
echo "${OUT_DIR}" > /tmp/wearable_energy_sim_suite_last_dir.txt

log(){
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

manifest="${OUT_DIR}/manifest.csv"
echo 'case_key,repeat_idx,name,dataset,n_clients,n_rounds,n_client_data,private_model,proxy_model,batch_size,lr,use_private_SGD,noise_multiplier,l2_norm_clip,out_case_dir,returncode,command_file' > "${manifest}"

run_profile_case(){
  local case_key="$1"; shift
  local repeat_idx="$1"; shift
  local name="$1"; shift
  local dataset="$1"; shift
  local n_clients="$1"; shift
  local n_rounds="$1"; shift
  local n_client_data="$1"; shift
  local private_model="$1"; shift
  local proxy_model="$1"; shift
  local batch_size="$1"; shift
  local lr="$1"; shift
  local use_private_SGD="$1"; shift
  local noise_multiplier="$1"; shift
  local l2_norm_clip="$1"; shift
  local case_dir="${OUT_DIR}/${name}"
  local cmd_file="${case_dir}/command.sh"
  mkdir -p "${case_dir}"
  printf '%s\n' "$*" > "${cmd_file}"
  chmod +x "${cmd_file}"
  log "start case: ${name}"
  set +e
  python scripts/device_profile.py \
    --name "${name}" \
    --out-dir "${case_dir}" \
    --sample-interval "${SAMPLE_INTERVAL}" \
    -- bash "${cmd_file}"
  local rc=$?
  set -e
  echo "${case_key},${repeat_idx},${name},${dataset},${n_clients},${n_rounds},${n_client_data},${private_model},${proxy_model},${batch_size},${lr},${use_private_SGD},${noise_multiplier},${l2_norm_clip},${case_dir},${rc},${cmd_file}" >> "${manifest}"
  log "done case: ${name} (rc=${rc})"
}

make_train_cmd(){
  local dataset="$1" n_clients="$2" n_client_data="$3" priv="$4" proxy="$5" batch="$6" lr="$7" num_classes="$8" n_rounds="$9" dp="${10}" noise="${11}" clip="${12}"
  cat <<CMD
cd "${ROOT_DIR}"
exec mpiexec --oversubscribe \
  --mca pml ob1 \
  --mca btl self,vader \
  --mca btl_vader_single_copy_mechanism none \
  --mca oob_tcp_if_include lo \
  --mca btl_tcp_if_include lo \
  -n "${n_clients}" python run_exp.py \
    --comm_backend file \
    --dataset "${dataset}" \
    --algorithm ProxyFL \
    --seed 0 \
    --partition_type class \
    --n_clients "${n_clients}" \
    --n_client_data "${n_client_data}" \
    --private_model_type "${priv}" \
    --proxy_model_type "${proxy}" \
    --use_private_SGD "${dp}" \
    --noise_multiplier "${noise}" \
    --l2_norm_clip "${clip}" \
    --optimizer sgd \
    --optimizer_type sgd \
    --lr "${lr}" \
    --dml_weight 0.2 \
    --major_percent 0.3 \
    --n_epochs 1 \
    --n_rounds "${n_rounds}" \
    --batch_size "${batch}" \
    --verbose 1 \
    --file_gradient_aggregation 0 \
    --malicious_clients '[]' \
    --malicious_mode none \
    --malicious_strength 0.0 \
    --label_flip_prob 0.0 \
    --num_classes "${num_classes}" \
    --malicious_rounds_mode all \
    --malicious_rounds_ratio 0.0 \
    --ce_weight_priv 0.0 \
    --kl_weight_priv 1.0 \
    --mse_weight_priv 0.0 \
    --ce_weight_proxy 0.2 \
    --kl_weight_proxy 0.4 \
    --mse_weight_proxy 0.4 \
    --temperature 2.0 \
    --result_path "${OUT_DIR}/${dataset}_wearable_energy"
CMD
}

# 使用当前仓库里已跑通的小模型配置：
# - physiology / wearable: cnn1
# - tabular maternal: HeartMLP
CASES=(
  "ninfea|fed_ninfea_8c|8|28270|cnn1|cnn1|128|0.01|2|1|1.0|1.0"
  "ctu|fed_ctu_uhb_ctg_8c|8|4914|cnn1|cnn1|128|0.01|2|1|1.0|1.0"
  "ppg|fed_ppg_dalia_female_8c|8|232|cnn1|cnn1|128|0.01|4|1|1.0|1.0"
  "maternal|fed_maternal_health_4c|4|205|HeartMLP|HeartMLP|32|0.05|3|1|1.0|1.0"
)

for row in "${CASES[@]}"; do
  IFS='|' read -r tag dataset n_clients n_client_data priv proxy batch lr num_classes dp noise clip <<< "${row}"
  for ((rep=1; rep<=REPEATS; rep++)); do
    name="${tag}_wearable_train_${N_ROUNDS}r_rep${rep}"
    run_profile_case "${tag}" "${rep}" "${name}" "${dataset}" "${n_clients}" "${N_ROUNDS}" "${n_client_data}" "${priv}" "${proxy}" "${batch}" "${lr}" "${dp}" "${noise}" "${clip}" \
      "$(make_train_cmd "${dataset}" "${n_clients}" "${n_client_data}" "${priv}" "${proxy}" "${batch}" "${lr}" "${num_classes}" "${N_ROUNDS}" "${dp}" "${noise}" "${clip}")"
  done
done

python scripts/supplement/summarize_wearable_energy_sim_suite.py \
  --suite-dir "${OUT_DIR}" \
  --battery-mah "${BATTERY_MAH}" \
  --battery-v "${BATTERY_V}" \
  --power-idle-w "${POWER_IDLE_W}" \
  --power-max-w "${POWER_MAX_W}"

log "wearable energy simulation suite done: ${OUT_DIR}"
