#!/bin/bash
# =============================================================================
# Virchow2 Training Launch Script
# =============================================================================
#
# Usage:
#   ./run_virchow2_training.sh                              # Default training (local)
#   ./run_virchow2_training.sh --docker                     # Run in Docker container
#   ./run_virchow2_training.sh --docker --data_dir /path/to/data
#   ./run_virchow2_training.sh --resume <path>              # Resume from checkpoint
#
# Environment variables:
#   DATA_DIR   Host path to data root (mounted as /data in Docker). Default: /data
#
# =============================================================================

set -e

# Script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Default paths
CONFIG="training/configs/virchow2_config.yaml"
OUTPUT_DIR="outputs"
# DATA_DIR: path to your data root on the host (mounted as /data inside Docker)
DATA_DIR="${DATA_DIR:-/data}"

# Parse arguments
USE_DOCKER=false
RESUME=""
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --docker)
            USE_DOCKER=true
            shift
            ;;
        --resume)
            RESUME="$2"
            shift 2
            ;;
        --config)
            CONFIG="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --data_dir)
            DATA_DIR="$2"
            shift 2
            ;;
        *)
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift
            ;;
    esac
done

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "=============================================="
echo "Virchow2 PNI Classification Training"
echo "=============================================="
echo "Config: $CONFIG"
echo "Output: $OUTPUT_DIR"
echo "Data: $DATA_DIR"
echo ""

# Check CUDA availability
if command -v nvidia-smi &> /dev/null; then
    echo "GPU Info:"
    nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
    echo ""
fi

if [ "$USE_DOCKER" = true ]; then
    echo "Running in Docker container..."
    
    # Build Docker image if needed
    if [[ "$(docker images -q virchow2-pni:latest 2> /dev/null)" == "" ]]; then
        echo "Building Docker image..."
        docker build -f Dockerfile.virchow2 -t virchow2-pni:latest .
    fi
    
    # Run training in Docker
    DOCKER_CMD="docker run --gpus all --rm \
        -v $DATA_DIR:/data \
        -v $SCRIPT_DIR/$OUTPUT_DIR:/outputs \
        -v $SCRIPT_DIR/training:/workspace/training \
        --shm-size=16g \
        virchow2-pni:latest \
        python training/train_virchow2.py \
        --config training/configs/virchow2_config.yaml \
        --output_dir /outputs"
    
    if [ -n "$RESUME" ]; then
        DOCKER_CMD="$DOCKER_CMD --resume $RESUME"
    fi
    
    echo "Docker command: $DOCKER_CMD"
    eval $DOCKER_CMD
    
else
    echo "Running locally..."
    
    # Check Python environment
    if ! command -v python &> /dev/null; then
        echo "Error: Python not found"
        exit 1
    fi
    
    echo "Python: $(python --version)"
    echo "PyTorch: $(python -c 'import torch; print(torch.__version__)')"
    echo "CUDA available: $(python -c 'import torch; print(torch.cuda.is_available())')"
    echo ""
    
    # Build command
    CMD="python training/train_virchow2.py \
        --config $CONFIG \
        --output_dir $OUTPUT_DIR"
    
    if [ -n "$RESUME" ]; then
        CMD="$CMD --resume $RESUME"
    fi
    
    CMD="$CMD $EXTRA_ARGS"
    
    echo "Command: $CMD"
    echo ""
    echo "Starting training..."
    echo "=============================================="
    
    eval $CMD
fi

echo ""
echo "=============================================="
echo "Training complete!"
echo "Results saved to: $OUTPUT_DIR"
echo "=============================================="
