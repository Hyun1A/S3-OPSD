set -euo pipefail

USAGE="usage: bash scripts/math/evaluate.sh <model> <run directory | base> [steps, default \"100 300 500\"]"
MODEL_KEY=${1:?${USAGE}}
RUN=${2:?${USAGE}}
STEPS=${3:-"100 300 500"}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${ROOT}"
source env.sh
source "configs/math/models/${MODEL_KEY}.sh"
BASE=${MODEL_PATH:-${MODEL_ID}}
VAL_N=${VAL_N:-12}

evaluate() {
  local model=$1 out=$2
  for bench in aime24 aime25 hmmt25; do
    [[ -f "${out}/${bench}.json" ]] && continue
    python -m opd.evaluation.evaluate_math --model "${model}" --dataset "${bench}" \
      --dataset_path "data/math/benchmarks/${bench}" --val_n "${VAL_N}" \
      --gpu_memory_utilization "${EVAL_GPU_MEMORY:-0.85}" --output_file "${out}/${bench}.json"
  done
}

if [[ "${RUN}" == base ]]; then
  evaluate "${BASE}" "results/math/${MODEL_KEY}/base"
  exit 0
fi
for step in ${STEPS}; do
  merged="${RUN}/merged/checkpoint-${step}"
  python -m opd.evaluation.merge_lora --base-model "${BASE}" --checkpoint "${RUN}/checkpoint-${step}" --output "${merged}"
  evaluate "${merged}" "results/math/${MODEL_KEY}/$(basename "${RUN}")/step${step}"
done
