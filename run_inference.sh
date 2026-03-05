#!/bin/bash
# ==============================================================================
# Inference Script for Patch Classification
# ==============================================================================
# 
# This script runs inference on whole slide images using trained models.
# Results are exported as GeoJSON files compatible with QuPath.
#
# Usage:
#   ./run_inference.sh <WSI_PATH> <CHECKPOINT_PATH> <OUTPUT_DIR>
#
# Example:
#   ./run_inference.sh /data/slides/Pan_0051.svs \
#       /workspace/outputs/efficientnet_b3_[xxxx]/best_model.pth \
#       /workspace/inference_results
#
# ==============================================================================

set -e

# Default values
LEVEL=0
PATCH_SIZE=224
STRIDE=224
BATCH_SIZE=32
THRESHOLDS="0.3 0.5 0.7 0.9"

# Parse arguments
WSI_PATH=$1
CHECKPOINT=$2
OUTPUT_DIR=$3

if [ -z "$WSI_PATH" ] || [ -z "$CHECKPOINT" ] || [ -z "$OUTPUT_DIR" ]; then
    echo "Usage: $0 <WSI_PATH> <CHECKPOINT_PATH> <OUTPUT_DIR>"
    echo ""
    echo "Arguments:"
    echo "  WSI_PATH       Path to WSI file or directory"
    echo "  CHECKPOINT     Path to model checkpoint (.pth)"
    echo "  OUTPUT_DIR     Output directory for results"
    exit 1
fi

# Run inference
echo "Running inference..."
echo "  WSI: $WSI_PATH"
echo "  Checkpoint: $CHECKPOINT"
echo "  Output: $OUTPUT_DIR"

python /workspace/training/inference/inference.py \
    --wsi "$WSI_PATH" \
    --checkpoint "$CHECKPOINT" \
    --output "$OUTPUT_DIR" \
    --level $LEVEL \
    --patch_size $PATCH_SIZE \
    --stride $STRIDE \
    --batch_size $BATCH_SIZE \
    --thresholds $THRESHOLDS \
    --export_per_class \
    --filter_tissue \
    --generate_heatmaps

echo ""
echo "Inference complete!"
echo "Results saved to: $OUTPUT_DIR"
echo ""
echo "To view in QuPath:"
echo "  1. Open the WSI in QuPath"
echo "  2. File → Import Objects"
echo "  3. Select the .geojson file for desired threshold/class"
