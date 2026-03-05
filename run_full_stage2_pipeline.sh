#!/bin/bash
# Full Stage 2 Pipeline: two-stage inference + combine results
#
# Runs inference for all 4 classes (ConvNeXtV2 and EfficientNet-B3),
# then combines per-class outputs into per-slide GeoJSON files.
# Checkpoint paths are set in run_stage2_inference_all.sh.
#
# Usage:
#   CONTAINER_ID=<id> ./run_full_stage2_pipeline.sh

set -e

CONTAINER_ID="${CONTAINER_ID:-xxxx}"
WORKSPACE="/workspace"

if [ "$CONTAINER_ID" = "xxxx" ]; then
    echo "error: CONTAINER_ID not set. Usage: CONTAINER_ID=<id> $0"
    echo "       Run 'docker ps' to find the container ID."
    exit 1
fi

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

echo "running two-stage inference..."
chmod +x "${SCRIPT_DIR}/run_stage2_inference_all.sh"
"${SCRIPT_DIR}/run_stage2_inference_all.sh"

echo "combining convnext results..."
docker exec "${CONTAINER_ID}" python ${WORKSPACE}/combine_stage2_results.py \
    --model convnext \
    --inference_base ${WORKSPACE}/inference_results \
    --output ${WORKSPACE}/inference_results/convnext_stage2_combined \
    --thresholds 0.5 0.6 0.7 0.8 0.9

echo "combining efficientnet results..."
docker exec "${CONTAINER_ID}" python ${WORKSPACE}/combine_stage2_results.py \
    --model efficientnet \
    --inference_base ${WORKSPACE}/inference_results \
    --output ${WORKSPACE}/inference_results/efficientnet_stage2_combined \
    --thresholds 0.5 0.6 0.7 0.8 0.9

echo "done"
echo "  convnext:    inference_results/convnext_stage2_combined/"
echo "  efficientnet: inference_results/efficientnet_stage2_combined/"
