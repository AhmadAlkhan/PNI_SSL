#!/bin/bash
# =============================================================================
# Two-Stage Inference for ALL Classes (PNI, Nerve, Tumor, Benign)
# =============================================================================
# Runs inference using both Stage 1 and Stage 2 models for all 4 classes.
#
# Usage (inside docker):
#   cd /workspace && bash run_two_stage_inference_all_classes.sh efficientnet
#   cd /workspace && bash run_two_stage_inference_all_classes.sh convnext
#   cd /workspace && bash run_two_stage_inference_all_classes.sh all
# =============================================================================

set -e

MODEL_TYPE=${1:-"all"}

echo "=============================================="
echo "Two-Stage Inference - All Classes"
echo "=============================================="
echo "Model type: ${MODEL_TYPE}"
echo "Start time: $(date)"
echo ""

# Configuration
WORKSPACE="/workspace"
TRAINING_DIR="${WORKSPACE}/training"
OUTPUT_DIR="${WORKSPACE}/training/outputs"
INFERENCE_OUTPUT="${WORKSPACE}/inference_results"
SVS_DIR="/data/PAIP2021_train"
TEST_SLIDES_FILE="${TRAINING_DIR}/configs/test_split.json"

# Export thresholds
EXPORT_THRESHOLDS="0.5 0.6 0.7 0.8 0.9"

# Stage 1 checkpoints
EFFNET_STAGE1="${OUTPUT_DIR}/efficientnet_b3_[xxxx]/best_model.pth"
CONVNEXT_STAGE1="${OUTPUT_DIR}/convnextv2_[xxxx]/best_model.pth"

# Stage 2 PNI+Nerve checkpoints (already trained)
EFFNET_PNI_NERVE="${OUTPUT_DIR}/efficientnet_stage2_[xxxx]/best_model.pth"
CONVNEXT_PNI_NERVE="${OUTPUT_DIR}/convnextv2_stage2_[xxxx]/best_model.pth"

# Stage 2 Tumor and Benign checkpoints - read from JSON if exists, otherwise use latest
if [ -f "${WORKSPACE}/stage2_tumor_benign_checkpoints.json" ]; then
    EFFNET_TUMOR=$(python3 -c "import json; print(json.load(open('${WORKSPACE}/stage2_tumor_benign_checkpoints.json'))['efficientnet_tumor'])")
    CONVNEXT_TUMOR=$(python3 -c "import json; print(json.load(open('${WORKSPACE}/stage2_tumor_benign_checkpoints.json'))['convnext_tumor'])")
    EFFNET_BENIGN=$(python3 -c "import json; print(json.load(open('${WORKSPACE}/stage2_tumor_benign_checkpoints.json'))['efficientnet_benign'])")
    CONVNEXT_BENIGN=$(python3 -c "import json; print(json.load(open('${WORKSPACE}/stage2_tumor_benign_checkpoints.json'))['convnext_benign'])")
else
    # Find latest checkpoints
    EFFNET_TUMOR_DIR=$(ls -td ${OUTPUT_DIR}/efficientnet_b3_stage2_tumor_* 2>/dev/null | head -1)
    CONVNEXT_TUMOR_DIR=$(ls -td ${OUTPUT_DIR}/convnextv2_stage2_tumor_* 2>/dev/null | head -1)
    EFFNET_BENIGN_DIR=$(ls -td ${OUTPUT_DIR}/efficientnet_b3_stage2_benign_* 2>/dev/null | head -1)
    CONVNEXT_BENIGN_DIR=$(ls -td ${OUTPUT_DIR}/convnextv2_stage2_benign_* 2>/dev/null | head -1)
    
    EFFNET_TUMOR="${EFFNET_TUMOR_DIR}/best_model.pth"
    CONVNEXT_TUMOR="${CONVNEXT_TUMOR_DIR}/best_model.pth"
    EFFNET_BENIGN="${EFFNET_BENIGN_DIR}/best_model.pth"
    CONVNEXT_BENIGN="${CONVNEXT_BENIGN_DIR}/best_model.pth"
fi

echo "Stage 2 Checkpoints:"
echo "  EfficientNet PNI+Nerve: ${EFFNET_PNI_NERVE}"
echo "  EfficientNet Tumor: ${EFFNET_TUMOR}"
echo "  EfficientNet Benign: ${EFFNET_BENIGN}"
echo "  ConvNeXt PNI+Nerve: ${CONVNEXT_PNI_NERVE}"
echo "  ConvNeXt Tumor: ${CONVNEXT_TUMOR}"
echo "  ConvNeXt Benign: ${CONVNEXT_BENIGN}"
echo ""

# Get test slides (key is 'test_wsis' in the JSON)
TEST_SLIDES=$(python3 -c "import json; print(' '.join(json.load(open('${TEST_SLIDES_FILE}'))['test_wsis']))")

run_efficientnet_inference() {
    echo ""
    echo "=============================================="
    echo "Running EfficientNet Two-Stage Inference"
    echo "=============================================="
    
    for SLIDE_ID in ${TEST_SLIDES}; do
        # Map short ID to full SVS filename
        ORG=$(echo ${SLIDE_ID} | cut -d'_' -f1)
        NUM=$(echo ${SLIDE_ID} | cut -d'_' -f2)
        SVS_FILE="${SVS_DIR}/${ORG}_PNI2021chall_train_${NUM}.svs"
        
        if [ ! -f "${SVS_FILE}" ]; then
            echo "WARNING: ${SVS_FILE} not found, skipping..."
            continue
        fi
        
        echo "Processing ${SLIDE_ID}..."
        python ${TRAINING_DIR}/inference/inference_two_stage_all_classes.py \
            --wsi "${SVS_FILE}" \
            --stage1_checkpoint "${EFFNET_STAGE1}" \
            --stage2_pni_nerve_checkpoint "${EFFNET_PNI_NERVE}" \
            --stage2_tumor_checkpoint "${EFFNET_TUMOR}" \
            --stage2_benign_checkpoint "${EFFNET_BENIGN}" \
            --output "${INFERENCE_OUTPUT}/efficientnet_two_stage_all" \
            --export_thresholds ${EXPORT_THRESHOLDS}
    done
    
    echo "EfficientNet inference complete!"
}

run_convnext_inference() {
    echo ""
    echo "=============================================="
    echo "Running ConvNeXt Two-Stage Inference"
    echo "=============================================="
    
    for SLIDE_ID in ${TEST_SLIDES}; do
        ORG=$(echo ${SLIDE_ID} | cut -d'_' -f1)
        NUM=$(echo ${SLIDE_ID} | cut -d'_' -f2)
        SVS_FILE="${SVS_DIR}/${ORG}_PNI2021chall_train_${NUM}.svs"
        
        if [ ! -f "${SVS_FILE}" ]; then
            echo "WARNING: ${SVS_FILE} not found, skipping..."
            continue
        fi
        
        echo "Processing ${SLIDE_ID}..."
        python ${TRAINING_DIR}/inference/inference_two_stage_all_classes.py \
            --wsi "${SVS_FILE}" \
            --stage1_checkpoint "${CONVNEXT_STAGE1}" \
            --stage2_pni_nerve_checkpoint "${CONVNEXT_PNI_NERVE}" \
            --stage2_tumor_checkpoint "${CONVNEXT_TUMOR}" \
            --stage2_benign_checkpoint "${CONVNEXT_BENIGN}" \
            --output "${INFERENCE_OUTPUT}/convnext_two_stage_all" \
            --export_thresholds ${EXPORT_THRESHOLDS}
    done
    
    echo "ConvNeXt inference complete!"
}

# Run based on model type
case ${MODEL_TYPE} in
    "efficientnet")
        run_efficientnet_inference
        ;;
    "convnext")
        run_convnext_inference
        ;;
    "all")
        run_efficientnet_inference
        run_convnext_inference
        ;;
    *)
        echo "Unknown model type: ${MODEL_TYPE}"
        echo "Usage: $0 [efficientnet|convnext|all]"
        exit 1
        ;;
esac

echo ""
echo "=============================================="
echo "INFERENCE COMPLETE!"
echo "=============================================="
echo "Results saved to:"
echo "  EfficientNet: ${INFERENCE_OUTPUT}/efficientnet_two_stage_all"
echo "  ConvNeXt: ${INFERENCE_OUTPUT}/convnext_two_stage_all"
echo ""
echo "End time: $(date)"
