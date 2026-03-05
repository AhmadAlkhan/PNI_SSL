#!/bin/bash
# ==============================================================================
# Run Inference on All Holdout Test Slides
# ==============================================================================
# This script runs inference on all 45 slides in the holdout test set.
#
# Usage (from host):
#   ./run_holdout_inference.sh
#
# Or manually specify checkpoint and output:
#   ./run_holdout_inference.sh /path/to/checkpoint.pth /path/to/output
# ==============================================================================

set -e

CONTAINER_ID="${CONTAINER_ID:-xxxx}"

if [ "$CONTAINER_ID" = "xxxx" ]; then
    echo "error: CONTAINER_ID not set. Usage: CONTAINER_ID=<id> $0"
    echo "       Run 'docker ps' to find the container ID."
    exit 1
fi

# Default checkpoint and output — update [xxxx] to your training run timestamp
CHECKPOINT=${1:-"/workspace/outputs/convnextv2_[xxxx]/best_model.pth"}
OUTPUT=${2:-"/workspace/inference_results/convnext_[xxxx]"}

echo "=============================================="
echo "Running Inference on Holdout Test Set"
echo "=============================================="
echo "Checkpoint: $CHECKPOINT"
echo "Output: $OUTPUT"
echo ""

# All 45 holdout test slides
SLIDES=(
    # Colon (15 slides)
    "Col_x" "Col_y"
    # Pancreas (15 slides)
    "Pan_x" "Pan_y"
    # Prostate (15 slides)
    "Pros_x" "Pros_y" 
)

total=${#SLIDES[@]}
current=0
success=0
failed=0

for slide in "${SLIDES[@]}"; do
    current=$((current + 1))
    
    # Convert short ID to full SVS path
    organ=$(echo $slide | cut -d'_' -f1)
    num=$(echo $slide | cut -d'_' -f2)
    svs_path="/data/svs_folder/${organ}_PNI2021chall_train_${num}.svs"
    
    echo "=============================================="
    echo "[$current/$total] Processing: $slide"
    echo "SVS: $svs_path"
    echo "=============================================="
    
    # Check if already processed
    result_dir="${OUTPUT}/${organ}_PNI2021chall_train_${num}"
    if docker exec ${CONTAINER_ID} test -f "${result_dir}/results.json" 2>/dev/null; then
        echo "Already processed, skipping..."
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
            --thresholds 0.5 0.7 0.85 0.9 0.95 \
            --export_per_class \
            --generate_heatmaps
        
        if [ $? -eq 0 ]; then
            success=$((success + 1))
        else
            failed=$((failed + 1))
            echo "ERROR: Failed to process $slide"
        fi
    else
        echo "WARNING: File not found: $svs_path"
        failed=$((failed + 1))
    fi
    echo ""
done

echo "=============================================="
echo "Inference Complete!"
echo "=============================================="
echo "Total slides: $total"
echo "Successful: $success"
echo "Failed: $failed"
echo "Results saved to: $OUTPUT"
echo ""
echo "To view in QuPath:"
echo "  1. Open a WSI in QuPath"
echo "  2. File → Import Objects"
echo "  3. Select the .geojson file from threshold_50/ or threshold_70/"
