set -euo pipefail

USAGE="usage: bash scripts/multitask/evaluate.sh <sft|sdpo|sdft|opsd|tip|tropd|s3opsd|base> [comma-separated steps]"
ARM=${1:?${USAGE}}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${ROOT}"
source env.sh
STEPS=${2:-$(seq -s, 25 25 500)}
[[ "${ARM}" == base ]] && STEPS=0
python -m multitask.evaluate --run "runs/multitask/${ARM}" --steps "${STEPS}" --data data/multitask \
  --results "results/multitask/${ARM}" --base-model "${MODEL_PATH:-Qwen/Qwen3-1.7B}"
