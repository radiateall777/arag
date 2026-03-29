#!/bin/bash

# Configuration
DATASETS=("musique")
WORKERS=10
LIMIT=50 # Set this to e.g. "--limit 10" if you only want to test a few examples

# Inference model configuration
export ARAG_API_KEY="sk-h4Zgnyn4JTUi7NwWrSCLGJyHvDHThoskHx6PHNa0ef8aWQSK"
export ARAG_BASE_URL="https://api.chatanywhere.tech/v1"
# export ARAG_MODEL="gpt-5-mini"

# Evaluation model configuration (leave empty to use the same as inference model)
export EVAL_BASE_URL="https://api.chatanywhere.tech/v1"
# export EVAL_API_KEY="sk-ycpjPjHEgo5PswWLFPMQ91TEZ8FezfdbZGhUnQHmwgQlIr6O"
export EVAL_API_KEY="sk-h4Zgnyn4JTUi7NwWrSCLGJyHvDHThoskHx6PHNa0ef8aWQSK"
export EVAL_MODEL="gpt-5-mini"

# Build eval args
EVAL_ARGS=""
if [ -n "$EVAL_MODEL" ]; then
    EVAL_ARGS="$EVAL_ARGS --eval-model $EVAL_MODEL"
fi
if [ -n "$EVAL_API_KEY" ]; then
    EVAL_ARGS="$EVAL_ARGS --eval-api-key $EVAL_API_KEY"
fi
if [ -n "$EVAL_BASE_URL" ]; then
    EVAL_ARGS="$EVAL_ARGS --eval-base-url $EVAL_BASE_URL"
fi

for DATASET in "${DATASETS[@]}"; do
    echo "=================================================="
    echo "Running dataset: $DATASET"
    echo "=================================================="
    
    OUTPUT_DIR="results-gpt-4o-mini-optimized/${DATASET}"

    # 1. Run batch inference
    echo "[1/2] Running inference..."
    uv run python scripts/batch_runner.py \
        --config configs/${DATASET}.yaml \
        --questions data/${DATASET}/questions.json \
        --output ${OUTPUT_DIR} \
        --workers ${WORKERS} \
        --limit ${LIMIT}
        
    # 2. Evaluate
    echo "[2/2] Running evaluation..."
    uv run python scripts/eval.py \
        --predictions ${OUTPUT_DIR}/predictions.jsonl \
        --workers ${WORKERS}
        
    echo "Done with $DATASET!"
    echo ""
done

echo "All datasets completed!"
