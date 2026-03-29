#!/bin/bash
set -euo pipefail

# 始终在仓库根目录执行（与 run.sh 同级有 scripts/、configs/、.env）
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1

# 若存在 .env，则导出其中变量（密钥放 .env，勿提交；见 .env.example）
if [ -f .env ]; then
    set -a
    # shellcheck source=/dev/null
    source .env
    set +a
fi

DATASET_NAME="${1:-novel}"
MODE="${2:-run}" # run or eval
LIMIT="${3:-50}"

if [ "$MODE" == "run" ]; then
    python scripts/batch_runner.py \
        --config configs/example.yaml \
        --questions "data/${DATASET_NAME}/questions.json" \
        --output "results/${DATASET_NAME}/" \
        --limit "$LIMIT"
fi

if [ "$MODE" == "eval" ]; then
    # 在运行前导出：ARAG_API_KEY、ARAG_BASE_URL、ARAG_MODEL（勿把密钥提交到 git）
    python scripts/eval.py --predictions "results/${DATASET_NAME}/predictions.jsonl" --workers 10
fi
