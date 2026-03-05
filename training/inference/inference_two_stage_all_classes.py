#!/usr/bin/env python3
"""
Two-Stage Inference Pipeline for ALL Classes (PNI, Nerve, Tumor, Benign).

This pipeline runs Stage 1 (4-class) and applies respective Stage 2 models
for each class group:
    - PNI+Nerve: Uses pni_nerve Stage 2 model
    - Tumor: Uses tumor Stage 2 model  
    - Benign: Uses benign Stage 2 model

Usage:
    python inference_two_stage_all_classes.py \
        --wsi /path/to/slide.svs \
        --stage1_checkpoint outputs/convnextv2_20260113_132624/best_model.pth \
        --stage2_pni_nerve_checkpoint outputs/convnextv2_stage2_20260202_171346/best_model.pth \
        --stage2_tumor_checkpoint outputs/convnextv2_stage2_tumor_XXXXXXXX/best_model.pth \
        --stage2_benign_checkpoint outputs/convnextv2_stage2_benign_XXXXXXXX/best_model.pth \
        --output /output/dir
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import List, Optional, Dict, Tuple
from datetime import datetime
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.model_loader import (
    load_model_from_checkpoint,
    create_inference_transform,
    get_preprocessing_config,
)
from inference.wsi_processor import WSIProcessor
from inference.geojson_exporter import QuPathGeoJSONExporter


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


# Stage 1 class indices
STAGE1_CLASSES = {
    "PNI": 0,
    "tumor": 1,
    "nerve": 2, 
    "benign": 3,
}

# Stage 2 positive class is always index 1
STAGE2_POSITIVE_CLASS = 1


@dataclass
class PatchPrediction:
    """Container for patch prediction results."""
    x: int
    y: int
    width: int
    height: int
    stage1_class: int
    stage1_probs: np.ndarray
    # Per-class Stage 2 results
    stage2_pni_nerve_prob: Optional[float] = None
    stage2_tumor_prob: Optional[float] = None
    stage2_benign_prob: Optional[float] = None
    # Final decisions per class
    final_classes: Dict[str, bool] = field(default_factory=dict)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Two-stage inference for all classes",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Input/Output
    parser.add_argument("--wsi", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    
    # Checkpoints
    parser.add_argument("--stage1_checkpoint", type=str, required=True,
                        help="Path to Stage 1 (4-class) model checkpoint")
    parser.add_argument("--stage2_pni_nerve_checkpoint", type=str, default=None,
                        help="Path to Stage 2 PNI+Nerve model")
    parser.add_argument("--stage2_tumor_checkpoint", type=str, default=None,
                        help="Path to Stage 2 Tumor model")
    parser.add_argument("--stage2_benign_checkpoint", type=str, default=None,
                        help="Path to Stage 2 Benign model")
    
    # Thresholds
    parser.add_argument("--stage1_threshold", type=float, default=0.3)
    parser.add_argument("--stage2_threshold", type=float, default=0.5)
    
    # Extraction parameters  
    parser.add_argument("--level", type=int, default=0)
    parser.add_argument("--patch_size", type=int, default=224)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--filter_tissue", action="store_true", default=True)
    parser.add_argument("--tissue_threshold", type=float, default=0.1)
    
    # Inference
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--use_amp", action="store_true", default=True)
    
    # Output
    parser.add_argument("--export_thresholds", type=float, nargs="+",
                        default=[0.5, 0.6, 0.7, 0.8, 0.9])
    
    return parser.parse_args()


class MultiClassTwoStageEngine:
    """
    Two-stage inference engine for all classes.
    
    Stage 1: 4-class classifier 
    Stage 2: Separate binary classifiers for each class group
    """
    
    def __init__(
        self,
        stage1_checkpoint: str,
        stage2_pni_nerve_checkpoint: Optional[str] = None,
        stage2_tumor_checkpoint: Optional[str] = None,
        stage2_benign_checkpoint: Optional[str] = None,
        device: str = "cuda",
        use_amp: bool = True,
        stage1_threshold: float = 0.3,
        stage2_threshold: float = 0.5,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_amp = use_amp and self.device.type == "cuda"
        self.stage1_threshold = stage1_threshold
        self.stage2_threshold = stage2_threshold
        
        # Load Stage 1 model
        logger.info(f"Loading Stage 1 model from {stage1_checkpoint}")
        self.stage1_model, self.stage1_config = load_model_from_checkpoint(
            stage1_checkpoint, device=str(self.device)
        )
        self.stage1_class_names = self.stage1_config["_inference"]["class_names"]
        logger.info(f"Stage 1 classes: {self.stage1_class_names}")
        
        # Load Stage 2 models (if provided)
        self.stage2_models = {}
        
        if stage2_pni_nerve_checkpoint and os.path.exists(stage2_pni_nerve_checkpoint):
            logger.info(f"Loading Stage 2 PNI+Nerve model from {stage2_pni_nerve_checkpoint}")
            model, config = load_model_from_checkpoint(
                stage2_pni_nerve_checkpoint, device=str(self.device)
            )
            self.stage2_models["pni_nerve"] = model
            
        if stage2_tumor_checkpoint and os.path.exists(stage2_tumor_checkpoint):
            logger.info(f"Loading Stage 2 Tumor model from {stage2_tumor_checkpoint}")
            model, config = load_model_from_checkpoint(
                stage2_tumor_checkpoint, device=str(self.device)
            )
            self.stage2_models["tumor"] = model
            
        if stage2_benign_checkpoint and os.path.exists(stage2_benign_checkpoint):
            logger.info(f"Loading Stage 2 Benign model from {stage2_benign_checkpoint}")
            model, config = load_model_from_checkpoint(
                stage2_benign_checkpoint, device=str(self.device)
            )
            self.stage2_models["benign"] = model
        
        logger.info(f"Loaded Stage 2 models: {list(self.stage2_models.keys())}")
        
        # Create transform using Stage 1 config
        self.transform = create_inference_transform(self.stage1_config)
    
    def run_stage1(self, patches: List[np.ndarray]) -> np.ndarray:
        """Run Stage 1 inference."""
        self.stage1_model.eval()
        all_probs = []
        
        for i in range(0, len(patches), 32):
            batch = patches[i:i+32]
            batch_tensor = torch.stack([self.transform(Image.fromarray(p)) for p in batch])
            batch_tensor = batch_tensor.to(self.device)
            
            with torch.no_grad():
                if self.use_amp:
                    with torch.cuda.amp.autocast():
                        logits = self.stage1_model(batch_tensor)
                else:
                    logits = self.stage1_model(batch_tensor)
                
                probs = F.softmax(logits, dim=1).cpu().numpy()
                all_probs.append(probs)
        
        return np.vstack(all_probs)
    
    def run_stage2(self, patches: List[np.ndarray], model_key: str) -> np.ndarray:
        """Run Stage 2 inference for a specific model."""
        if model_key not in self.stage2_models:
            return None
            
        model = self.stage2_models[model_key]
        model.eval()
        all_probs = []
        
        for i in range(0, len(patches), 32):
            batch = patches[i:i+32]
            batch_tensor = torch.stack([self.transform(Image.fromarray(p)) for p in batch])
            batch_tensor = batch_tensor.to(self.device)
            
            with torch.no_grad():
                if self.use_amp:
                    with torch.cuda.amp.autocast():
                        logits = model(batch_tensor)
                else:
                    logits = model(batch_tensor)
                
                probs = F.softmax(logits, dim=1).cpu().numpy()
                all_probs.append(probs[:, STAGE2_POSITIVE_CLASS])
        
        return np.concatenate(all_probs)
    
    def process_wsi(
        self,
        wsi_path: str,
        output_dir: str,
        patch_size: int = 224,
        stride: int = None,
        level: int = 0,
        filter_tissue: bool = True,
        tissue_threshold: float = 0.1,
        export_thresholds: List[float] = [0.5, 0.6, 0.7, 0.8, 0.9],
    ) -> Dict:
        """Process a single WSI through the two-stage pipeline."""
        
        stride = stride or patch_size
        wsi_name = Path(wsi_path).stem
        
        logger.info(f"Processing: {wsi_name}")
        
        # Initialize WSI processor with extraction parameters
        processor = WSIProcessor(
            wsi_path=wsi_path,
            patch_size=patch_size,
            level=level,
            stride=stride,
            tissue_threshold=tissue_threshold,
        )
        
        # Extract patches
        logger.info("Extracting patches...")
        patches_list = []
        coordinates_list = []
        for patch, coord in processor.extract_patches(filter_tissue=filter_tissue):
            patches_list.append(patch)
            coordinates_list.append(coord)
        patches = patches_list
        coordinates = coordinates_list
        
        if len(patches) == 0:
            logger.warning(f"No patches extracted from {wsi_name}")
            return {}
        
        logger.info(f"Extracted {len(patches)} patches")
        
        # Stage 1 inference
        logger.info("Running Stage 1 inference...")
        stage1_probs = self.run_stage1(patches)
        stage1_classes = np.argmax(stage1_probs, axis=1)
        
        # Results storage
        results = {
            "wsi_name": wsi_name,
            "total_patches": len(patches),
            "classes": {},
        }
        
        # Process each class group
        class_groups = {
            "pni_nerve": {
                "stage1_classes": [STAGE1_CLASSES["PNI"], STAGE1_CLASSES["nerve"]],
                "model_key": "pni_nerve",
                "output_classes": ["PNI", "nerve"],
            },
            "tumor": {
                "stage1_classes": [STAGE1_CLASSES["tumor"]],
                "model_key": "tumor", 
                "output_classes": ["tumor"],
            },
            "benign": {
                "stage1_classes": [STAGE1_CLASSES["benign"]],
                "model_key": "benign",
                "output_classes": ["benign"],
            },
        }
        
        for group_name, group_config in class_groups.items():
            s1_classes = group_config["stage1_classes"]
            model_key = group_config["model_key"]
            
            # Find Stage 1 candidates
            candidates_mask = np.zeros(len(patches), dtype=bool)
            for cls_idx in s1_classes:
                candidates_mask |= (stage1_probs[:, cls_idx] >= self.stage1_threshold)
            
            candidate_indices = np.where(candidates_mask)[0]
            logger.info(f"{group_name}: {len(candidate_indices)} Stage 1 candidates")
            
            if len(candidate_indices) == 0:
                results["classes"][group_name] = {"candidates": 0, "verified": {}}
                continue
            
            # Get candidate patches
            candidate_patches = [patches[i] for i in candidate_indices]
            candidate_coords = [coordinates[i] for i in candidate_indices]
            candidate_s1_probs = stage1_probs[candidate_indices]
            
            # Run Stage 2 if model available
            if model_key in self.stage2_models:
                logger.info(f"Running Stage 2 {group_name} inference...")
                stage2_probs = self.run_stage2(candidate_patches, model_key)
            else:
                # Use Stage 1 probabilities
                stage2_probs = np.max(candidate_s1_probs[:, s1_classes], axis=1)
            
            # Export at different thresholds
            results["classes"][group_name] = {
                "candidates": len(candidate_indices),
                "verified": {},
            }
            
            for thresh in export_thresholds:
                thresh_int = int(thresh * 100)
                verified_mask = stage2_probs >= thresh
                verified_indices = np.where(verified_mask)[0]
                
                logger.info(f"  {group_name} @ {thresh_int}%: {len(verified_indices)} verified")
                
                results["classes"][group_name]["verified"][thresh_int] = len(verified_indices)
                
                # Export GeoJSON for each output class
                for output_class in group_config["output_classes"]:
                    output_subdir = os.path.join(
                        output_dir, "final_two_stage", f"threshold_{thresh_int}"
                    )
                    os.makedirs(output_subdir, exist_ok=True)
                    
                    geojson_path = os.path.join(
                        output_subdir,
                        f"{wsi_name}_two_stage_{output_class}_t{thresh_int}.geojson"
                    )
                    
                    # Create features
                    features = []
                    for idx in verified_indices:
                        coord = candidate_coords[idx]
                        x, y = coord[0], coord[1]
                        s2_prob = float(stage2_probs[idx])
                        
                        # Get Stage 1 probability for this specific class
                        if output_class == "PNI":
                            s1_prob = float(candidate_s1_probs[idx, STAGE1_CLASSES["PNI"]])
                        elif output_class == "nerve":
                            s1_prob = float(candidate_s1_probs[idx, STAGE1_CLASSES["nerve"]])
                        elif output_class == "tumor":
                            s1_prob = float(candidate_s1_probs[idx, STAGE1_CLASSES["tumor"]])
                        else:
                            s1_prob = float(candidate_s1_probs[idx, STAGE1_CLASSES["benign"]])
                        
                        feature = {
                            "type": "Feature",
                            "geometry": {
                                "type": "Polygon",
                                "coordinates": [[
                                    [x, y],
                                    [x + patch_size, y],
                                    [x + patch_size, y + patch_size],
                                    [x, y + patch_size],
                                    [x, y],
                                ]]
                            },
                            "properties": {
                                "objectType": "detection",
                                "classification": {"name": output_class},
                                "measurements": {
                                    f"prob_{output_class}": s2_prob,
                                    "prob_stage1": s1_prob,
                                    "prob_stage2": s2_prob,
                                },
                            }
                        }
                        features.append(feature)
                    
                    # Write GeoJSON
                    geojson = {"type": "FeatureCollection", "features": features}
                    with open(geojson_path, 'w') as f:
                        json.dump(geojson, f, indent=2)
        
        return results


def main():
    args = parse_args()
    
    # Initialize engine
    engine = MultiClassTwoStageEngine(
        stage1_checkpoint=args.stage1_checkpoint,
        stage2_pni_nerve_checkpoint=args.stage2_pni_nerve_checkpoint,
        stage2_tumor_checkpoint=args.stage2_tumor_checkpoint,
        stage2_benign_checkpoint=args.stage2_benign_checkpoint,
        device=args.device,
        use_amp=args.use_amp,
        stage1_threshold=args.stage1_threshold,
        stage2_threshold=args.stage2_threshold,
    )
    
    # Get WSI files
    wsi_path = Path(args.wsi)
    if wsi_path.is_file():
        wsi_files = [str(wsi_path)]
    else:
        wsi_files = list(wsi_path.glob("*.svs")) + list(wsi_path.glob("*.tiff"))
        wsi_files = [str(f) for f in wsi_files]
    
    logger.info(f"Found {len(wsi_files)} WSI files")
    
    # Process each WSI
    all_results = []
    for wsi_file in tqdm(wsi_files, desc="Processing WSIs"):
        wsi_name = Path(wsi_file).stem
        output_dir = os.path.join(args.output, wsi_name)
        os.makedirs(output_dir, exist_ok=True)
        
        results = engine.process_wsi(
            wsi_path=wsi_file,
            output_dir=output_dir,
            patch_size=args.patch_size,
            stride=args.stride,
            level=args.level,
            filter_tissue=args.filter_tissue,
            tissue_threshold=args.tissue_threshold,
            export_thresholds=args.export_thresholds,
        )
        
        all_results.append(results)
        
        # Save per-slide results
        with open(os.path.join(output_dir, "inference_results.json"), 'w') as f:
            json.dump(results, f, indent=2)
    
    # Save summary
    summary_path = os.path.join(args.output, "inference_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    logger.info(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
