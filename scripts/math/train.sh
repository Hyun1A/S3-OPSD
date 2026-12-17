set -euo pipefail

USAGE="usage: bash scripts/math/train.sh <grpo|sdpo|sdft|opsd|tip|tropd|s3opsd> <qwen3-1.7b|qwen3-4b|qwen3-8b|gemma4-e2b|gemma4-e4b> [trainer arguments]"
METHOD=${1:?${USAGE}}
MODEL_KEY=${2:?${USAGE}}
shift 2
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${ROOT}"
source env.sh
source "configs/math/models/${MODEL_KEY}.sh"
[[ -n "${PER_DEVICE_BATCH[${METHOD}]:-}" ]] || { echo "${METHOD} is not configured for ${MODEL_KEY}" >&2; exit 2; }

NGPU=${NUM_GPUS[${METHOD}]}
PER_DEVICE=${PER_DEVICE_BATCH[${METHOD}]}
ACCUM=$(( 32 / (PER_DEVICE * NGPU) ))
(( PER_DEVICE * ACCUM * NGPU == 32 )) || { echo "per-device batch x accumulation x GPUs must be 32" >&2; exit 2; }
OUTPUT=${OUTPUT:-runs/math/${MODEL_KEY}/${METHOD}}
export VLLM_KV_CACHE_GB=${VLLM_KV_CACHE[${METHOD}]:-0}

ARGS=(--config "configs/math/${METHOD}.yaml"
      --model_name_or_path "${MODEL_PATH:-${MODEL_ID}}" --output_dir "${OUTPUT}"
      --per_device_train_batch_size "${PER_DEVICE}" --gradient_accumulation_steps "${ACCUM}"
      --vllm_gpu_memory_utilization "${VLLM_GPU_MEMORY[${METHOD}]}"
      --attn_implementation "${ATTN_IMPLEMENTATION}")
case "${METHOD}" in
  grpo)   MODULE=opd.train_grpo ;;
  s3opsd) MODULE=s3opsd.train; ARGS+=(--block_size "${S3OPSD_BLOCK_SIZE}") ;;
  tropd)  MODULE=opd.train_distill
          ARGS+=(--learning_rate "${BASELINE_LEARNING_RATE}"
                 --tropd_teacher_rollouts "data/math/tropd_rollouts/${MODEL_KEY}/teacher_rollouts.jsonl") ;;
  *)      MODULE=opd.train_distill; ARGS+=(--learning_rate "${BASELINE_LEARNING_RATE}") ;;
esac

mkdir -p "${OUTPUT}"
accelerate launch --config_file "configs/accelerate/${NGPU}gpu.yaml" \
  --main_process_port "${MASTER_PORT:-29500}" -m "${MODULE}" "${ARGS[@]}" "$@" 2>&1 | tee -a "${OUTPUT}/train.log"
