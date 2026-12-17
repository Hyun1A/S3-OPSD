set -euo pipefail

USAGE="usage: bash scripts/math/generate_tropd_rollouts.sh <qwen3-1.7b|qwen3-4b|qwen3-8b|gemma4-e2b|gemma4-e4b>"
MODEL_KEY=${1:?${USAGE}}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${ROOT}"
source env.sh
source "configs/math/models/${MODEL_KEY}.sh"
python -m opd.data.generate_tropd_rollouts --model "${MODEL_PATH:-${MODEL_ID}}" \
  --out "data/math/tropd_rollouts/${MODEL_KEY}/teacher_rollouts.jsonl"
