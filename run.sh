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
MODE="${2:-1}" # 1: run and eval, 2: run only, 3: eval only
LIMIT="${3:-50}"
# 第 4 参数或 RUN_TAG：结果 predictions_<tag>.jsonl；续跑须用同一 tag（否则会换文件、从头计已完成）
TAG="${4:-${RUN_TAG:-}}"
# 与题目同属一套语料/索引（configs/example.yaml 里默认是 novel，换数据集时必须一致）
CHUNKS_FILE="data/${DATASET_NAME}/chunks.json"
INDEX_DIR="data/${DATASET_NAME}/index"
STRENGTH_WEAK_K="${5:-0.5}"

if [[ "$MODE" == "1" || "$MODE" == "2" ]]; then
    TAG_ARGS=()
    if [ -n "$TAG" ]; then
        TAG_ARGS=(--tag "$TAG")
    fi
    python scripts/batch_runner.py \
        --config configs/example.yaml \
        --questions "data/${DATASET_NAME}/questions.json" \
        --chunks-file "$CHUNKS_FILE" \
        --index-dir "$INDEX_DIR" \
        --output "results/${DATASET_NAME}/" \
        --limit "$LIMIT" \
        --strong-weak-k "$STRENGTH_WEAK_K" \
        "${TAG_ARGS[@]}"
fi

if [[ "$MODE" == "3" || "$MODE" == "1" ]]; then
    if [ -n "$TAG" ]; then
        PRED_FILE="results/${DATASET_NAME}/predictions_${TAG}.jsonl"
    else
        PRED_FILE="results/${DATASET_NAME}/predictions.jsonl"
    fi
    python scripts/eval.py --predictions "$PRED_FILE" --workers 10
fi
