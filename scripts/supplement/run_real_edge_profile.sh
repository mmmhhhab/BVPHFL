#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT_DIR}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
OUT_DIR="${OUT_DIR:-results/real_edge_profile_${TS}}"
SAMPLE_INTERVAL="${SAMPLE_INTERVAL:-0.5}"
N_ROUNDS="${N_ROUNDS:-1}"
N_EPOCHS="${N_EPOCHS:-1}"
SEED="${SEED:-0}"
DEVICE_LABEL="${DEVICE_LABEL:-edge_gateway_sim}"
SIM_ACTIVE_POWER_W="${SIM_ACTIVE_POWER_W:-4.0}"
SIM_BATTERY_WH="${SIM_BATTERY_WH:-15.0}"
PROFILE_SCOPE="${PROFILE_SCOPE:-full4}"   # quick2 | full4
mkdir -p "${OUT_DIR}" "${OUT_DIR}/logs" "${OUT_DIR}/proofs" "${OUT_DIR}/run_results"
echo "${OUT_DIR}" > /tmp/real_edge_profile_last_dir.txt

log(){
  echo "[$(date '+%F %T')] $*" | tee -a "${OUT_DIR}/driver.log"
}

manifest="${OUT_DIR}/manifest.csv"
echo 'case_key,dataset,n_clients,n_client_data,private_model,proxy_model,optimizer,optimizer_type,lr,batch_size,num_classes,use_private_SGD,noise_multiplier,l2_norm_clip,class_balance_mode,class_balance_power,dml_weight,major_percent,ce_weight_priv,kl_weight_priv,mse_weight_priv,ce_weight_proxy,kl_weight_proxy,mse_weight_proxy,temperature,out_case_dir,result_dir,proof_dir,returncode,command_file' > "${manifest}"

copy_metrics(){
  local case_dir="$1"
  cp -f metrics/summary_seed_${SEED}_client_0.csv "${case_dir}/summary_seed_${SEED}_client_0.csv" 2>/dev/null || true
  cp -f metrics/round_metrics_seed_${SEED}_client_0.csv "${case_dir}/round_metrics_seed_${SEED}_client_0.csv" 2>/dev/null || true
  cp -f metrics/comm_metrics_seed_${SEED}_client_0.csv "${case_dir}/comm_metrics_seed_${SEED}_client_0.csv" 2>/dev/null || true
}

make_cmd(){
  local dataset="$1" n_clients="$2" n_client_data="$3" priv="$4" proxy="$5" optimizer="$6" opt_type="$7" lr="$8" batch="$9" num_classes="${10}" dp="${11}" noise="${12}" clip="${13}" balance_mode="${14}" balance_power="${15}" dml_weight="${16}" major_percent="${17}" ce_priv="${18}" kl_priv="${19}" mse_priv="${20}" ce_proxy="${21}" kl_proxy="${22}" mse_proxy="${23}" temperature="${24}" result_dir="${25}" proof_dir="${26}"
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
    --seed "${SEED}" \
    --partition_type class \
    --n_clients "${n_clients}" \
    --n_client_data "${n_client_data}" \
    --private_model_type "${priv}" \
    --proxy_model_type "${proxy}" \
    --optimizer "${optimizer}" \
    --optimizer_type "${opt_type}" \
    --lr "${lr}" \
    --dml_weight "${dml_weight}" \
    --major_percent "${major_percent}" \
    --use_private_SGD "${dp}" \
    --noise_multiplier "${noise}" \
    --l2_norm_clip "${clip}" \
    --n_epochs "${N_EPOCHS}" \
    --n_rounds "${N_ROUNDS}" \
    --batch_size "${batch}" \
    --num_classes "${num_classes}" \
    --class_balance_mode "${balance_mode}" \
    --class_balance_power "${balance_power}" \
    --ce_weight_priv "${ce_priv}" \
    --kl_weight_priv "${kl_priv}" \
    --mse_weight_priv "${mse_priv}" \
    --ce_weight_proxy "${ce_proxy}" \
    --kl_weight_proxy "${kl_proxy}" \
    --mse_weight_proxy "${mse_proxy}" \
    --temperature "${temperature}" \
    --verbose 1 \
    --file_gradient_aggregation 0 \
    --malicious_clients '[]' \
    --malicious_mode none \
    --malicious_strength 0.0 \
    --label_flip_prob 0.0 \
    --malicious_rounds_mode all \
    --malicious_rounds_ratio 0.0 \
    --zk_proof_dir "${proof_dir}" \
    --result_path "${result_dir}"
CMD
}

run_case(){
  local case_key="$1" dataset="$2" n_clients="$3" n_client_data="$4" priv="$5" proxy="$6" optimizer="$7" opt_type="$8" lr="$9" batch="${10}" num_classes="${11}" dp="${12}" noise="${13}" clip="${14}" balance_mode="${15}" balance_power="${16}" dml_weight="${17}" major_percent="${18}" ce_priv="${19}" kl_priv="${20}" mse_priv="${21}" ce_proxy="${22}" kl_proxy="${23}" mse_proxy="${24}" temperature="${25}"
  local case_dir="${OUT_DIR}/${case_key}"
  local result_dir="${OUT_DIR}/run_results/${case_key}"
  local proof_dir="${OUT_DIR}/proofs/${case_key}"
  local cmd_file="${case_dir}/command.sh"
  mkdir -p "${case_dir}" "${result_dir}" "${proof_dir}"
  make_cmd "$dataset" "$n_clients" "$n_client_data" "$priv" "$proxy" "$optimizer" "$opt_type" "$lr" "$batch" "$num_classes" "$dp" "$noise" "$clip" "$balance_mode" "$balance_power" "$dml_weight" "$major_percent" "$ce_priv" "$kl_priv" "$mse_priv" "$ce_proxy" "$kl_proxy" "$mse_proxy" "$temperature" "$result_dir" "$proof_dir" > "${cmd_file}"
  chmod +x "${cmd_file}"
  log "start case: ${case_key}"
  set +e
  python scripts/device_profile.py \
    --name "${case_key}" \
    --out-dir "${case_dir}" \
    --sample-interval "${SAMPLE_INTERVAL}" \
    -- bash "${cmd_file}"
  local rc=$?
  set -e
  copy_metrics "${case_dir}"
  echo "${case_key},${dataset},${n_clients},${n_client_data},${priv},${proxy},${optimizer},${opt_type},${lr},${batch},${num_classes},${dp},${noise},${clip},${balance_mode},${balance_power},${dml_weight},${major_percent},${ce_priv},${kl_priv},${mse_priv},${ce_proxy},${kl_proxy},${mse_proxy},${temperature},${case_dir},${result_dir},${proof_dir},${rc},${cmd_file}" >> "${manifest}"
  log "done case: ${case_key} (rc=${rc})"
}

QUICK_CASES=(
  "ppg_edge_profile|fed_ppg_dalia_female_8c|8|232|cnn1|cnn1|sgd|sgd|0.005|32|4|1|1.0|1.0|both|0.7|0.2|0.3|0.6|0.4|0.0|0.6|0.4|0.0|1.5"
  "maternal_edge_profile|fed_maternal_health_4c|4|205|HeartMLP|HeartMLP|adam|adam|0.001|32|3|1|1.0|1.0|both|0.7|0.2|0.3|1.0|0.0|0.0|1.0|0.0|0.0|1.0"
)
FULL_CASES=(
  "ninfea_edge_profile|fed_ninfea_8c|8|28270|cnn1|cnn1|sgd|sgd|0.01|128|2|1|1.0|1.0|auto|0.5|0.2|0.3|0.0|1.0|0.0|0.2|0.4|0.4|2.0"
  "ctu_edge_profile|fed_ctu_uhb_ctg_8c|8|4914|cnn1|cnn1|sgd|sgd|0.01|128|2|1|1.0|1.0|both|0.7|0.2|0.3|0.0|1.0|0.0|0.2|0.4|0.4|2.0"
  "ppg_edge_profile|fed_ppg_dalia_female_8c|8|232|cnn1|cnn1|sgd|sgd|0.005|32|4|1|1.0|1.0|both|0.7|0.2|0.3|0.6|0.4|0.0|0.6|0.4|0.0|1.5"
  "maternal_edge_profile|fed_maternal_health_4c|4|205|HeartMLP|HeartMLP|adam|adam|0.001|32|3|1|1.0|1.0|both|0.7|0.2|0.3|1.0|0.0|0.0|1.0|0.0|0.0|1.0"
)

if [[ "${PROFILE_SCOPE}" == "quick2" ]]; then
  CASES=("${QUICK_CASES[@]}")
else
  CASES=("${FULL_CASES[@]}")
fi

cat > "${OUT_DIR}/config.env" <<CFG
TS=${TS}
OUT_DIR=${OUT_DIR}
N_ROUNDS=${N_ROUNDS}
N_EPOCHS=${N_EPOCHS}
SEED=${SEED}
DEVICE_LABEL=${DEVICE_LABEL}
SIM_ACTIVE_POWER_W=${SIM_ACTIVE_POWER_W}
SIM_BATTERY_WH=${SIM_BATTERY_WH}
PROFILE_SCOPE=${PROFILE_SCOPE}
CFG

for row in "${CASES[@]}"; do
  IFS='|' read -r case_key dataset n_clients n_client_data priv proxy optimizer opt_type lr batch num_classes dp noise clip balance_mode balance_power dml_weight major_percent ce_priv kl_priv mse_priv ce_proxy kl_proxy mse_proxy temperature <<< "${row}"
  run_case "$case_key" "$dataset" "$n_clients" "$n_client_data" "$priv" "$proxy" "$optimizer" "$opt_type" "$lr" "$batch" "$num_classes" "$dp" "$noise" "$clip" "$balance_mode" "$balance_power" "$dml_weight" "$major_percent" "$ce_priv" "$kl_priv" "$mse_priv" "$ce_proxy" "$kl_proxy" "$mse_proxy" "$temperature"
done

python scripts/supplement/summarize_real_edge_profile.py \
  --suite-dir "${OUT_DIR}" \
  --device-label "${DEVICE_LABEL}" \
  --sim-active-power-w "${SIM_ACTIVE_POWER_W}" \
  --sim-battery-wh "${SIM_BATTERY_WH}"

log "real edge profile suite done: ${OUT_DIR}"
