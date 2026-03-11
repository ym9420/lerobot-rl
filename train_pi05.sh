cat > /root/train_pi05_shutdown_anyway.sh << 'EOF'
#!/usr/bin/env bash
set -Eeuo pipefail

# -------- paths --------
WORKDIR="/root/autodl-tmp/lerobot"
OUTDIR="/root/autodl-fs/lerobot_outputs/pi_mj"
LOG_DIR="${OUTDIR}/logs"
mkdir -p "${LOG_DIR}"

LOG_FILE="${LOG_DIR}/train_$(date +%Y%m%d_%H%M%S).log"

# -------- shutdown on ANY exit (success or failure) --------
cleanup_and_shutdown() {
  rc=$?
  echo "[INFO] Script exiting with code=${rc} at $(date)" | tee -a "${LOG_FILE}"
  echo "[INFO] Shutting down NOW (success or failure)..." | tee -a "${LOG_FILE}"

  # 尽量先刷盘，减少日志丢失风险
  sync || true

  # root 一般可直接关机；若容器里需要 sudo，也兼容
  /sbin/shutdown -h now || sudo /sbin/shutdown -h now || poweroff || true
}
trap cleanup_and_shutdown EXIT

# -------- start --------
cd "${WORKDIR}"

echo "[INFO] Start: $(date)" | tee -a "${LOG_FILE}"
echo "[INFO] WORKDIR=${WORKDIR}" | tee -a "${LOG_FILE}"
echo "[INFO] OUTDIR=${OUTDIR}" | tee -a "${LOG_FILE}"
echo "[INFO] LOG_FILE=${LOG_FILE}" | tee -a "${LOG_FILE}"

python src/lerobot/scripts/lerobot_train.py \
  --dataset.repo_id=real_piper_dual_pick_towel_placement \
  --dataset.root=/root/autodl-tmp/lerobot/real_piper_dual_pick_towel_placement \
  --policy.type=pi05 \
  --policy.repo_id=pi05_lora_real_piper_local \
  --policy.push_to_hub=false \
  --policy.use_lora=true \
  --policy.lora_r=8 \
  --policy.lora_alpha=16 \
  --policy.lora_dropout=0.05 \
  --policy.train_small_heads=true \
  --policy.gradient_checkpointing=true \
  --policy.pretrained_path=/root/autodl-tmp/lerobot/pi05 \
  --policy.dtype=bfloat16 \
  --policy.device=cuda \
  --batch_size=8 \
  --steps=50000 \
  --wandb.enable=false \
  --output_dir="${OUTDIR}" \
  2>&1 | tee -a "${LOG_FILE}"
EOF

chmod +x /root/train_pi05_shutdown_anyway.sh
