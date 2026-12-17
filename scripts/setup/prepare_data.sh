set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
cd "${ROOT}"
source env.sh
python -m opd.data.prepare_math --out data/math --pids data/math/train_pids.txt
python -m multitask.data.build --out data/multitask
