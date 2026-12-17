set -euo pipefail

USAGE="usage: bash scripts/multitask/train.sh <sft|sdpo|sdft|opsd|tip|tropd|s3opsd> [trainer arguments]"
ARM=${1:?${USAGE}}
shift
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${ROOT}"
source env.sh
OUTPUT=${OUTPUT:-runs/multitask/${ARM}}
mkdir -p "${OUTPUT}"
python -m multitask.train --config "configs/multitask/${ARM}.yaml" --model "${MODEL_PATH:-Qwen/Qwen3-1.7B}" \
  --data data/multitask/train/mixture.jsonl --output "${OUTPUT}" "$@" 2>&1 | tee -a "${OUTPUT}/train.log"
