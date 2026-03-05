#!/bin/bash
# ==============================================================================
# PAIP + WisePAIP Training: EfficientNet-B3 and ConvNeXtV2
# ==============================================================================
# Trains both models using PAIP (150) + WisePAIP (~112) WSIs:
#   - ~217 slides for train+val (split 85/15)
#   - 45 slides for holdout test from PAIP (same as original)
#
# ValidTest data source is disabled.
#
# Usage:
#   ./run_train_paip_only.sh                    # Train both models sequentially
#   ./run_train_paip_only.sh efficientnet       # Train EfficientNet only
#   ./run_train_paip_only.sh convnext           # Train ConvNeXt only
# ==============================================================================

set -e

CONTAINER_ID="${CONTAINER_ID:-xxxx}"

if [ "$CONTAINER_ID" = "xxxx" ]; then
    echo "error: CONTAINER_ID not set. Usage: CONTAINER_ID=<id> $0"
    echo "       Run 'docker ps' to find the container ID."
    exit 1
fi

WORKDIR="/workspace/training"
OUTPUT_DIR="outputs_paip_only"

echo "=============================================="
echo "PAIP + WisePAIP Training"
echo "  Data: 150 PAIP + ~112 WisePAIP WSIs"
echo "  Train+Val: ~217 slides, Test: 45 (PAIP holdout)"
echo "  Models: EfficientNet-B3, ConvNeXtV2"
echo "=============================================="

run_efficientnet() {
    echo ""
    echo "----------------------------------------------"
    echo "Training EfficientNet-B3 (PAIP-only)"
    echo "----------------------------------------------"
    docker exec -it "$CONTAINER_ID" bash -c "cd $WORKDIR && python train_paip_only.py \
        --model efficientnet_b3 \
        --config configs/base_config_paip_only.yaml \
        --model_config configs/efficientnet_paip_only.yaml \
        --output_dir $OUTPUT_DIR"
}

run_convnext() {
    echo ""
    echo "----------------------------------------------"
    echo "Training ConvNeXtV2 (PAIP-only)"
    echo "----------------------------------------------"
    docker exec -it "$CONTAINER_ID" bash -c "cd $WORKDIR && python train_paip_only.py \
        --model convnextv2 \
        --config configs/base_config_paip_only.yaml \
        --model_config configs/convnextv2_paip_only.yaml \
        --output_dir $OUTPUT_DIR"
}

case "${1:-both}" in
    efficientnet|effnet)
        run_efficientnet
        ;;
    convnext|convnextv2)
        run_convnext
        ;;
    both|"")
        run_efficientnet && run_convnext
        ;;
    *)
        echo "Usage: $0 [efficientnet|convnext|both]"
        exit 1
        ;;
esac

echo ""
echo "=============================================="
echo "DONE!"
echo "=============================================="
echo "Output: training/$OUTPUT_DIR/"
