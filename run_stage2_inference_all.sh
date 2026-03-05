#!/bin/bash
# ==============================================================================
# Run Two-Stage Inference (All Classes) on Holdout Test Set
# ==============================================================================
# This script runs the complete two-stage inference pipeline for both models
# (ConvNext and EfficientNet) on all 45 holdout test slides.
#
# Stage 1: 4-class classifier (PNI, tumor, nerve, benign)
# Stage 2: Binary refinement classifiers for each class group
#
# Usage:
#   ./run_stage2_inference_all.sh
# ==============================================================================

set -e

CONTAINER_ID="${CONTAINER_ID:-xxxx}"

if [ "$CONTAINER_ID" = "xxxx" ]; then
    echo "error: CONTAINER_ID not set. Usage: CONTAINER_ID=<id> $0"
    echo "       Run 'docker ps' to find the container ID."
    exit 1
fi

# SVS root directory — path inside the container where raw WSI files are located
SVS_ROOT="/data/svs_folder"

# Output directories
CONVNEXT_OUTPUT="/workspace/inference_results/convnext_stage2_all"
EFFNET_OUTPUT="/workspace/inference_results/efficientnet_stage2_all"

# ConvNeXtV2 checkpoints (replace [xxxx] with your training run timestamps)
CONVNEXT_STAGE1="/workspace/outputs/convnextv2_[xxxx]/best_model.pth"
CONVNEXT_STAGE2_PNI_NERVE="/workspace/outputs/convnextv2_stage2_[xxxx]/best_model.pth"
CONVNEXT_STAGE2_TUMOR="/workspace/training/outputs/convnextv2_stage2_tumor_[xxxx]/best_model.pth"
CONVNEXT_STAGE2_BENIGN="/workspace/training/outputs/convnextv2_stage2_benign_[xxxx]/best_model.pth"

# EfficientNet-B3 checkpoints
EFFNET_STAGE1="/workspace/outputs/efficientnet_b3_[xxxx]/best_model.pth"
EFFNET_STAGE2_PNI_NERVE="/workspace/outputs/efficientnet_stage2_[xxxx]/best_model.pth"
EFFNET_STAGE2_TUMOR="/workspace/training/outputs/efficientnet_b3_stage2_tumor_[xxxx]/best_model.pth"
EFFNET_STAGE2_BENIGN="/workspace/training/outputs/efficientnet_b3_stage2_benign_[xxxx]/best_model.pth"

# Holdout test slides (45 total: 15 per organ)
SLIDES=(
    # Colon (15 slides)
    "Col_x" "Col_y"
    # Pancreas (15 slides)  
    "Pan_x" "Pan_y"
    # Prostate (15 slides)
    "Pros_x" "Pros_y"
)

# Function to convert short ID to full SVS path
get_svs_path() {
    local short_id=$1
    local organ=$(echo $short_id | cut -d'_' -f1)
    local num=$(echo $short_id | cut -d'_' -f2)
    echo "${SVS_ROOT}/${organ}_PNI2021chall_train_${num}.svs"
}

run_inference() {
    local model_name=$1
    local output_dir=$2
    local stage1_ckpt=$3
    local stage2_pni_nerve=$4
    local stage2_tumor=$5
    local stage2_benign=$6
    
    echo ""
    echo "=============================================="
    echo "Running ${model_name} Two-Stage Inference"
    echo "=============================================="
    echo "Output: ${output_dir}"
    echo ""
    
    local total=${#SLIDES[@]}
    local current=0
    local success=0
    local failed=0
    
    for slide in "${SLIDES[@]}"; do
        current=$((current + 1))
        svs_path=$(get_svs_path $slide)
        slide_output="${output_dir}/${slide}"
        
        echo "[${current}/${total}] Processing ${slide}..."
        
        docker exec ${CONTAINER_ID} python /workspace/training/inference/inference_two_stage_all_classes.py \
            --wsi "${svs_path}" \
            --output "${slide_output}" \
            --stage1_checkpoint "${stage1_ckpt}" \
            --stage2_pni_nerve_checkpoint "${stage2_pni_nerve}" \
            --stage2_tumor_checkpoint "${stage2_tumor}" \
            --stage2_benign_checkpoint "${stage2_benign}" \
            --stage1_threshold 0.3 \
            --stage2_threshold 0.5 \
            --level 0 \
            --patch_size 224 \
            --batch_size 64 \
            --use_amp \
            --export_thresholds 0.5 0.7 0.85 0.9 0.95
        
        if [ $? -eq 0 ]; then
            success=$((success + 1))
        else
            failed=$((failed + 1))
            echo "  failed: ${slide}"
        fi
    done
    
    echo ""
    echo "=============================================="
    echo "${model_name} Inference Complete"
    echo "Success: ${success}/${total}"
    echo "Failed: ${failed}/${total}"
    echo "=============================================="
}

# ==============================================================================
# MAIN
# ==============================================================================
echo "=============================================="
echo "Two-Stage Inference Pipeline (All Classes)"
echo "=============================================="
echo "Total slides: ${#SLIDES[@]}"
echo ""

# Run ConvNext inference
run_inference "ConvNeXtV2" \
    "${CONVNEXT_OUTPUT}" \
    "${CONVNEXT_STAGE1}" \
    "${CONVNEXT_STAGE2_PNI_NERVE}" \
    "${CONVNEXT_STAGE2_TUMOR}" \
    "${CONVNEXT_STAGE2_BENIGN}"

# Run EfficientNet inference
run_inference "EfficientNet-B3" \
    "${EFFNET_OUTPUT}" \
    "${EFFNET_STAGE1}" \
    "${EFFNET_STAGE2_PNI_NERVE}" \
    "${EFFNET_STAGE2_TUMOR}" \
    "${EFFNET_STAGE2_BENIGN}"

echo ""
echo "=============================================="
echo "All Inference Complete!"
echo "=============================================="
echo "ConvNext results: ${CONVNEXT_OUTPUT}"
echo "EfficientNet results: ${EFFNET_OUTPUT}"
