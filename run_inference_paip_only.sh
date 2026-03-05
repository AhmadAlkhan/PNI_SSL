#!/bin/bash
# ==============================================================================
# Run Inference on Holdout Test Slides - PAIP-Only Models
# ==============================================================================
# Runs Stage 1 inference on all 45 holdout test slides using the models
# trained on PAIP + WisePAIP (without ValidTest).
#
# Usage:
#   ./run_inference_paip_only.sh                # Run both models sequentially
#   ./run_inference_paip_only.sh efficientnet   # Run EfficientNet only
#   ./run_inference_paip_only.sh convnext       # Run ConvNeXt only
# ==============================================================================

set -e

CONTAINER_ID="${CONTAINER_ID:-xxxx}"

if [ "$CONTAINER_ID" = "xxxx" ]; then
    echo "error: CONTAINER_ID not set. Usage: CONTAINER_ID=<id> $0"
    echo "       Run 'docker ps' to find the container ID."
    exit 1
fi

# Checkpoints from PAIP-only training
EFFNET_CHECKPOINT="/workspace/training/outputs_paip_only/efficientnet_b3_[xxxx]/best_model.pth"
CONVNEXT_CHECKPOINT="/workspace/training/outputs_paip_only/convnextv2_[xxxx]/best_model.pth"

# Output directories (separate from original inference results)
EFFNET_OUTPUT="/workspace/inference_results/efficientnet_paip_only"
CONVNEXT_OUTPUT="/workspace/inference_results/convnext_paip_only"

# All 45 holdout test slides
SLIDES=(
    # Colon (15 slides)
    "Col_x" "Col_y"
    # Pancreas (15 slides)
    "Pan_x" "Pan_y"
    # Prostate (15 slides)
    "Pros_x" "Pros_y"
)

run_inference() {
    local MODEL_NAME="$1"
    local CHECKPOINT="$2"
    local OUTPUT="$3"

    echo ""
    echo "=============================================="
    echo "Running Inference: $MODEL_NAME (PAIP-only)"
    echo "  Checkpoint: $CHECKPOINT"
    echo "  Output: $OUTPUT"
    echo "=============================================="

    local total=${#SLIDES[@]}
    local current=0
    local success=0
    local failed=0

    for slide in "${SLIDES[@]}"; do
        current=$((current + 1))

        # Convert short ID to full SVS path
        organ=$(echo $slide | cut -d'_' -f1)
        num=$(echo $slide | cut -d'_' -f2)
        svs_path="/data/svs_folder/${organ}_PNI2021chall_train_${num}.svs"
        full_name="${organ}_PNI2021chall_train_${num}"

        echo "----------------------------------------------"
        echo "[$current/$total] Processing: $slide"
        echo "----------------------------------------------"

        # Check if already processed
        result_dir="${OUTPUT}/${full_name}"
        if docker exec ${CONTAINER_ID} test -f "${result_dir}/results.json" 2>/dev/null; then
            echo "  Already processed, skipping..."
            success=$((success + 1))
            continue
        fi

        # Run inference
        if docker exec ${CONTAINER_ID} test -f "$svs_path" 2>/dev/null; then
            docker exec -it ${CONTAINER_ID} python /workspace/training/inference/inference.py \
                --wsi "$svs_path" \
                --checkpoint "$CHECKPOINT" \
                --output "$OUTPUT" \
                --level 0 \
                --batch_size 64 \
                --thresholds 0.5 0.6 0.7 0.8 0.9 \
                --export_per_class \
                --generate_heatmaps \
                --heatmap_classes PNI tumor nerve

            if [ $? -eq 0 ]; then
                success=$((success + 1))
            else
                failed=$((failed + 1))
                echo "  ERROR: Failed to process $slide"
            fi
        else
            echo "  WARNING: File not found: $svs_path"
            failed=$((failed + 1))
        fi
    done

    echo ""
    echo "=============================================="
    echo "$MODEL_NAME Inference Complete!"
    echo "  Total: $total | Success: $success | Failed: $failed"
    echo "  Results: $OUTPUT"
    echo "=============================================="
}

case "${1:-both}" in
    efficientnet|effnet)
        run_inference "EfficientNet-B3" "$EFFNET_CHECKPOINT" "$EFFNET_OUTPUT"
        ;;
    convnext|convnextv2)
        run_inference "ConvNeXtV2" "$CONVNEXT_CHECKPOINT" "$CONVNEXT_OUTPUT"
        ;;
    both|"")
        run_inference "EfficientNet-B3" "$EFFNET_CHECKPOINT" "$EFFNET_OUTPUT"
        run_inference "ConvNeXtV2" "$CONVNEXT_CHECKPOINT" "$CONVNEXT_OUTPUT"
        ;;
    *)
        echo "Usage: $0 [efficientnet|convnext|both]"
        exit 1
        ;;
esac

echo ""
echo "=============================================="
echo "ALL DONE!"
echo "=============================================="
