# SSL vs. Non-SSL for PNI Detection: A Benchmark

This repository contains the code for our benchmark study comparing **self-supervised learning (SSL)** and **non-SSL** patch classifiers for **Perineural Invasion (PNI) detection** in whole slide images (WSIs). The study uses data from the [PAIP 2021 Challenge](https://paip2021.grand-challenge.org/).

## Overview

Perineural invasion (PNI) — cancer cells growing along nerve sheaths — is a critical prognostic factor in multiple cancer types. This project benchmarks three model architectures on a 4-class patch classification task (PNI, tumor, nerve, benign) using a two-stage pipeline:

- **Stage 1**: 4-class classifier that screens all patches at high recall
- **Stage 2**: Binary refinement classifiers that boost precision per class group

| Model | Pre-training | Type |
|---|---|---|
| EfficientNet-B3 | ImageNet (supervised) | Non-SSL |
| ConvNeXtV2-Base | ImageNet-22k → ImageNet-1k (supervised) | Non-SSL |
| Virchow2 (ViT-H/14) | 3M+ pathology images (DINOv2 SSL) | SSL |

---

## Repository Structure

```
├── Dockerfile                        # Docker image (PyTorch 1.10 + CUDA 11.3)
├── Dockerfile.virchow2               # Docker image for Virchow2 (PyTorch 2.1 + CUDA 12.1)
├── training/
│   ├── train.py                      # Stage 1 training (EfficientNet / ConvNeXtV2)
│   ├── train_paip_only.py            # Stage 1 training — PAIP+WisePAIP only (ablation)
│   ├── train_virchow2.py             # Stage 1 training — Virchow2
│   ├── train_efficientnet_stage2.py  # Stage 2 binary fine-tuning — EfficientNet
│   ├── train_convnextv2_stage2.py    # Stage 2 binary fine-tuning — ConvNeXtV2
│   ├── train_virchow2_stage2.py      # Stage 2 binary fine-tuning — Virchow2
│   ├── inference_pipeline_virchow.py # Two-stage inference pipeline — Virchow2
│   ├── benchmark.py                  # Standalone benchmarking utilities
│   ├── configs/                      # YAML configs for all models and stages
│   ├── data/                         # Dataset classes, splits, samplers, transforms
│   ├── models/                       # Model definitions
│   ├── inference/                    # Inference scripts and WSI processing
│   └── utils/                        # Losses, metrics, logging, checkpointing
├── run_train_paip_only.sh            # Launch Stage 1 PAIP-only training (via Docker)
├── run_virchow2_training.sh          # Launch Virchow2 training (local or Docker)
├── run_holdout_inference.sh          # Stage 1 inference on 45 holdout test slides
├── run_inference_paip_only.sh        # Stage 1 inference using PAIP-only models
├── run_stage2_inference_all.sh       # Two-stage inference (all 4 classes)
├── run_two_stage_inference_all_classes.sh  # Two-stage inference (runs inside Docker)
├── run_full_stage2_pipeline.sh       # Orchestrator: two-stage inference + combine results
└── run_inference.sh                  # Single-slide inference utility (inside Docker)
```

---

## Requirements

### Datasets

The following datasets are required:

| Dataset | Description | Source |
|---|---|---|
| **PAIP 2021** | 150 training WSIs (colon, pancreas, prostate) + 45 holdout test WSIs | [PAIP Challenge](https://paip2021.grand-challenge.org/) |
| **WisePAIP** | ~112 labeled PNI WSIs from multiple institutions | Institutional collaboration |
| **ValidTest** | Additional unlabeled WSIs for semi-supervised signal | Institutional |

> **Note**: The PAIP 2021 training data is publicly available upon registration at the challenge website. WisePAIP and ValidTest are not publicly redistributed; contact the authors for access.

### Preprocessing

Patches must be extracted from the raw WSIs before training. The expected patch directory structure is:

```
/data/
├── patches_bbox_train_paip/       # PAIP + WisePAIP labeled patches
│   └── <slide_id>/
│       └── <class>/               # PNI, tumor, nerve, benign
│           └── img/
│               └── *.png
├── wisepaip_labeled_patches/      # (may be merged with the above)
├── unlabeled_patches_validtest/   # ValidTest patches (optional)
├── paip_train/patches/            # Alternative layout used by Virchow2 configs
├── wisepaip_train/patches/
├── validtest/patches/
└── svs_folder/                    # Raw WSI files for inference
    └── <Organ>_PNI2021chall_train_<num>.svs
```

> The `base_config.yaml` (EfficientNet/ConvNeXtV2) and `virchow2_config.yaml` use slightly different directory names; update the `data:` section of the relevant YAML config to match your layout before training.

---

## Setup

### Option 1: Docker (recommended for EfficientNet / ConvNeXtV2)

```bash
# Build the image
docker build -t pni-classifier:latest .

# Run a persistent container (mount your data and workspace)
docker run -d --gpus all \
    -v /path/to/your/data:/data \
    -v $(pwd):/workspace \
    --shm-size=16g \
    --name pni-train \
    pni-classifier:latest \
    tail -f /dev/null
```

Note the container ID for the training and inference scripts:

```bash
docker ps   # find the CONTAINER ID
export CONTAINER_ID=<your_container_id>
```

### Option 2: Docker (Virchow2)

```bash
# Build the Virchow2-specific image
docker build -f Dockerfile.virchow2 -t virchow2-pni:latest .
```

> **HuggingFace access required**: Virchow2 is a gated model. Before using it you must:
> 1. Create a [HuggingFace account](https://huggingface.co/join)
> 2. Visit [`paige-ai/Virchow2`](https://huggingface.co/paige-ai/Virchow2) and request access
> 3. Once approved, generate a HuggingFace access token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
> 4. Log in before running training:
>    ```bash
>    pip install huggingface-hub
>    huggingface-cli login   # paste your token when prompted
>    ```
>    Or pass the token directly via the `HF_TOKEN` environment variable:
>    ```bash
>    docker run ... -e HF_TOKEN=hf_your_token_here ... virchow2-pni:latest
>    ```
>
> The model weights are then downloaded automatically on first run. Without approved access the download will fail with a 401 error.

### Option 3: Local environment

Install dependencies manually (adjust CUDA version as needed):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install timm albumentations openslide-python monai tqdm scikit-image
pip install transformers huggingface-hub  # for Virchow2 only
```

---

## Training Pipeline

### Stage 1 — 4-Class Classification

Train models to classify patches into 4 classes: PNI, tumor, nerve, benign.

#### EfficientNet-B3 and ConvNeXtV2 (full dataset)

Edit the data paths in the relevant config if your directory layout differs from the defaults in `training/configs/base_config.yaml`:

```yaml
data:
  paip_train_root: "/data/patches_bbox_train_paip"
  wisepaip_root:   "/data/wisepaip_labeled_patches"
  validtest_root:  "/data/unlabeled_patches_validtest"
  test_split_file: "/workspace/training/configs/test_split.json"
```

Then run training from inside the container:

```bash
# EfficientNet-B3
docker exec -it $CONTAINER_ID bash -c "cd /workspace/training && \
    python train.py \
        --model efficientnet_b3 \
        --config configs/efficientnet_config.yaml \
        --output_dir outputs"

# ConvNeXtV2
docker exec -it $CONTAINER_ID bash -c "cd /workspace/training && \
    python train.py \
        --model convnextv2 \
        --config configs/convnextv2_config.yaml \
        --output_dir outputs"
```

#### EfficientNet-B3 and ConvNeXtV2 (PAIP+WisePAIP only — ablation)

```bash
CONTAINER_ID=<your_id> ./run_train_paip_only.sh            # both models
CONTAINER_ID=<your_id> ./run_train_paip_only.sh efficientnet
CONTAINER_ID=<your_id> ./run_train_paip_only.sh convnext
```

#### Virchow2

```bash
# Local (update data paths in training/configs/virchow2_config.yaml first)
./run_virchow2_training.sh

# Docker
./run_virchow2_training.sh --docker --data_dir /path/to/your/data

# Resume from checkpoint
./run_virchow2_training.sh --resume outputs/virchow2_<timestamp>/checkpoint_epoch_10.pth
```

---

### Stage 2 — Binary Fine-Tuning

Stage 2 trains three separate binary classifiers per backbone to refine Stage 1 predictions:

| Task | Positive class | Config suffix |
|---|---|---|
| PNI + Nerve vs Other | PNI, nerve | `_stage2.yaml` |
| Tumor vs Other | tumor | `_stage2_tumor.yaml` |
| Benign vs Other | benign | `_stage2_benign.yaml` |

Before running Stage 2, update `stage1_model_path` in each stage 2 config to point to the best Stage 1 checkpoint from your run:

```yaml
# e.g. training/configs/convnextv2_config_stage2.yaml
stage2:
  stage1_model_path: "outputs/convnextv2_<timestamp>/best_model.pth"
```

Then run from inside the container:

```bash
# ConvNeXtV2 Stage 2 — PNI+Nerve, Tumor, Benign
docker exec -it $CONTAINER_ID bash -c "cd /workspace/training && \
    python train_convnextv2_stage2.py \
        --config configs/convnextv2_config_stage2.yaml \
        --output_dir outputs"

docker exec -it $CONTAINER_ID bash -c "cd /workspace/training && \
    python train_convnextv2_stage2.py \
        --config configs/convnextv2_config_stage2_tumor.yaml \
        --output_dir outputs"

docker exec -it $CONTAINER_ID bash -c "cd /workspace/training && \
    python train_convnextv2_stage2.py \
        --config configs/convnextv2_config_stage2_benign.yaml \
        --output_dir outputs"

# EfficientNet-B3 Stage 2 — same pattern with train_efficientnet_stage2.py
```

---

## Inference

### Stage 1 Only (single-slide, utility)

Use `run_inference.sh` from **inside** a running container for quick single-slide inference:

```bash
docker exec -it $CONTAINER_ID bash -c \
    "cd /workspace && bash run_inference.sh \
        /data/svs_folder/Col_PNI2021chall_train_0001.svs \
        outputs/convnextv2_<timestamp>/best_model.pth \
        inference_results/col_0001"
```

### Stage 1 on All 45 Holdout Slides

```bash
# Using a ConvNeXtV2 checkpoint
CONTAINER_ID=<your_id> ./run_holdout_inference.sh \
    /workspace/outputs/convnextv2_<timestamp>/best_model.pth \
    /workspace/inference_results

# PAIP-only models (ablation)
CONTAINER_ID=<your_id> ./run_inference_paip_only.sh            # both models
CONTAINER_ID=<your_id> ./run_inference_paip_only.sh efficientnet
CONTAINER_ID=<your_id> ./run_inference_paip_only.sh convnext
```

### Two-Stage Inference on All 45 Holdout Slides

First, update the checkpoint paths in `run_stage2_inference_all.sh` (replace `[xxxx]` placeholders with your actual training run timestamps), then:

```bash
CONTAINER_ID=<your_id> ./run_stage2_inference_all.sh
```

Alternatively, run the inference from **inside** the container (all checkpoints auto-discovered from latest runs):

```bash
docker exec -it $CONTAINER_ID bash -c \
    "cd /workspace && bash run_two_stage_inference_all_classes.sh all"
```

### Virchow2 Two-Stage Inference

```bash
docker exec -it $CONTAINER_ID bash -c \
    "cd /workspace && python training/inference_pipeline_virchow.py \
        --stage1_checkpoint outputs/virchow2_<timestamp>/best_model.pth \
        --stage2_checkpoint outputs/virchow2_stage2_<timestamp>/best_model.pth \
        --test_split training/configs/test_split.json \
        --output_dir inference_results/virchow2"
```

### Combining All Stage 2 Results

After running all Stage 2 inference, combine results across all 4 classes:

```bash
CONTAINER_ID=<your_id> ./run_full_stage2_pipeline.sh
```

This produces per-slide GeoJSON files compatible with **QuPath** for visualization.

---

## Results and Output

Each inference run produces the following per slide:

```
inference_results/<model>/<slide_id>/
├── results.json                      # Patch-level predictions
├── threshold_50/
│   ├── <slide>_all_classes_t50.geojson
│   ├── <slide>_PNI_t50.geojson
│   ├── <slide>_tumor_t50.geojson
│   ├── <slide>_nerve_t50.geojson
│   └── <slide>_benign_t50.geojson
└── threshold_70/ ...
```

To visualize in **QuPath**:
1. Open the WSI
2. `File → Import Objects`
3. Select the `.geojson` file for your desired threshold / class

---

## Configuration Reference

Key config parameters to update before training:

| Parameter | Location | Description |
|---|---|---|
| `data.paip_train_root` | all `*_config*.yaml` | Path to PAIP patches inside container |
| `data.wisepaip_root` | all `*_config*.yaml` | Path to WisePAIP patches inside container |
| `data.validtest_root` | `base_config.yaml`, `virchow2_config.yaml` | Path to ValidTest patches (set to `null` to disable) |
| `stage2.stage1_model_path` | `*_config_stage2*.yaml` | Path to Stage 1 best checkpoint |
| `CONTAINER_ID` | all `run_*.sh` scripts | Docker container ID (or set env var) |

---

## Script Overview

| Script | Purpose | Run from |
|---|---|---|
| `run_train_paip_only.sh` | Stage 1 training, PAIP+WisePAIP only | Host (via `docker exec`) |
| `run_virchow2_training.sh` | Stage 1 training, Virchow2 | Host (local or Docker) |
| `run_holdout_inference.sh` | Stage 1 inference, 45 holdout slides | Host (via `docker exec`) |
| `run_holdout_inference_convnext.sh` | Same as above, ConvNeXt default paths | Host (via `docker exec`) |
| `run_inference_paip_only.sh` | Stage 1 inference, PAIP-only models | Host (via `docker exec`) |
| `run_stage2_inference_all.sh` | Two-stage inference (all 4 classes), 45 slides | Host (via `docker exec`) |
| `run_two_stage_inference_all_classes.sh` | Same, with auto-discovery of latest checkpoints | Inside Docker |
| `run_full_stage2_pipeline.sh` | Orchestrator: runs two-stage inference then combines results | Host |
| `run_inference.sh` | Utility: single-slide Stage 1 inference | Inside Docker |

> **Note on `run_holdout_inference_convnext.sh`**: This is functionally equivalent to `run_holdout_inference.sh` with a ConvNeXt-specific default output path. Both accept the same arguments.

---

## Citation

If you use this code or find this benchmark helpful, please cite:

```bibtex
@article{your_citation_here,
  title   = {SSL vs. Non-SSL for Perineural Invasion Detection: A Benchmark},
  author  = {Your Name and Co-authors},
  journal = {Journal Name},
  year    = {2026}
}
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
