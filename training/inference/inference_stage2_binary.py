#!/usr/bin/env python3
"""
Stage 2 Binary Inference for a Specific Class (Tumor or Benign).

This script applies a Stage 2 binary classifier to refine predictions
for a specific class (e.g., tumor vs non-tumor, benign vs non-benign).

It reads existing Stage 1 predictions from CSV and refines them using
the Stage 2 model.

Usage:
    python inference_stage2_binary.py \
        --wsi /path/to/slide.svs \
        --stage1_csv /path/to/raw_predictions.csv \
        --stage2_checkpoint /path/to/stage2_model.pth \
        --target_class tumor \
        --output /output/dir

    # For benign:
    python inference_stage2_binary.py \
        --wsi /path/to/slide.svs \
        --stage1_csv /path/to/raw_predictions.csv \
        --stage2_checkpoint /path/to/stage2_benign_model.pth \
        --target_class benign \
        --output /output/dir
"""

import os
import sys
import json
import csv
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

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.model_loader import (
    load_model_from_checkpoint,
    create_inference_transform,
)
from inference.geojson_exporter import QuPathGeoJSONExporter

try:
    import openslide
    HAS_OPENSLIDE = True
except ImportError:
    HAS_OPENSLIDE = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


# Class name mapping
CLASS_NAME_TO_IDX = {
    "PNI": 0,
    "tumor": 1,
    "nerve": 2,
    "benign": 3,
}

CLASS_IDX_TO_NAME = {v: k for k, v in CLASS_NAME_TO_IDX.items()}

# Stage 2 positive class is always index 1
STAGE2_POSITIVE_CLASS = 1


@dataclass
class PatchPrediction:
    """Container for patch prediction results."""
    x: int
    y: int
    width: int
    height: int
    stage1_class: str
    stage1_confidence: float
    stage1_probs: Dict[str, float]
    stage2_positive_prob: Optional[float] = None
    stage2_verified: Optional[bool] = None
    final_class: Optional[str] = None
    final_confidence: Optional[float] = None


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stage 2 binary inference for a specific class",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    parser.add_argument("--wsi", type=str, required=True,
                        help="Path to WSI file")
    parser.add_argument("--stage1_csv", type=str, required=True,
                        help="Path to Stage 1 raw predictions CSV")
    parser.add_argument("--stage2_checkpoint", type=str, required=True,
                        help="Path to Stage 2 binary model checkpoint")
    parser.add_argument("--target_class", type=str, required=True,
                        choices=["tumor", "benign"],
                        help="Target class for Stage 2 refinement")
    parser.add_argument("--output", type=str, required=True,
                        help="Output directory")
    
    parser.add_argument("--stage1_threshold", type=float, default=0.3,
                        help="Stage 1 confidence threshold for candidates")
    parser.add_argument("--stage2_threshold", type=float, default=0.5,
                        help="Stage 2 threshold for verification")
    
    parser.add_argument("--level", type=int, default=0,
                        help="WSI extraction level")
    parser.add_argument("--patch_size", type=int, default=224,
                        help="Patch size")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for inference")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device for inference")
    parser.add_argument("--use_amp", action="store_true", default=True,
                        help="Use mixed precision")
    
    parser.add_argument("--export_thresholds", type=float, nargs="+",
                        default=[0.5, 0.6, 0.7, 0.8, 0.9],
                        help="Confidence thresholds for GeoJSON export")
    
    return parser.parse_args()


def load_stage1_predictions(csv_path: str) -> List[Dict]:
    """Load Stage 1 predictions from CSV."""
    predictions = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            predictions.append({
                'x': int(row['x']),
                'y': int(row['y']),
                'width': int(row['width']),
                'height': int(row['height']),
                'predicted_class': row['predicted_class'],
                'confidence': float(row['confidence']),
                'prob_PNI': float(row['prob_PNI']),
                'prob_tumor': float(row['prob_tumor']),
                'prob_nerve': float(row['prob_nerve']),
                'prob_benign': float(row['prob_benign']),
            })
    return predictions


def extract_patch(slide, x: int, y: int, level: int, patch_size: int) -> np.ndarray:
    """Extract a single patch from the WSI."""
    region = slide.read_region((x, y), level, (patch_size, patch_size))
    return np.array(region.convert("RGB"))


class Stage2BinaryInference:
    """Stage 2 binary classifier inference engine."""
    
    def __init__(
        self,
        stage2_checkpoint: str,
        target_class: str,
        device: str = "cuda",
        use_amp: bool = True,
        stage1_threshold: float = 0.3,
        stage2_threshold: float = 0.5,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_amp = use_amp and torch.cuda.is_available()
        self.target_class = target_class
        self.stage1_threshold = stage1_threshold
        self.stage2_threshold = stage2_threshold
        
        # Load Stage 2 model
        logger.info(f"Loading Stage 2 {target_class} model from {stage2_checkpoint}")
        self.model, self.config = load_model_from_checkpoint(
            stage2_checkpoint, device=str(self.device)
        )
        self.model.eval()
        
        # Create transform
        self.transform = create_inference_transform(self.config)
        
        # Statistics
        self.stats = {
            "total_patches": 0,
            "target_class_candidates": 0,
            "stage2_verified": 0,
            "stage2_rejected": 0,
        }
    
    def run_stage2_batch(self, patches: List[np.ndarray]) -> np.ndarray:
        """Run Stage 2 inference on a batch of patches."""
        if not patches:
            return np.array([])
        
        batch_tensor = torch.stack([
            self.transform(Image.fromarray(p)) for p in patches
        ])
        batch_tensor = batch_tensor.to(self.device)
        
        with torch.no_grad():
            if self.use_amp:
                with torch.cuda.amp.autocast():
                    logits = self.model(batch_tensor)
            else:
                logits = self.model(batch_tensor)
            
            probs = F.softmax(logits, dim=1).cpu().numpy()
        
        return probs
    
    def process_slide(
        self,
        wsi_path: str,
        stage1_predictions: List[Dict],
        level: int = 0,
        patch_size: int = 224,
        batch_size: int = 64,
    ) -> List[PatchPrediction]:
        """Process all patches that were predicted as target class."""
        
        if not HAS_OPENSLIDE:
            raise ImportError("openslide-python is required")
        
        slide = openslide.OpenSlide(wsi_path)
        downsample = slide.level_downsamples[level]
        
        # Get candidates (patches predicted as target class by Stage 1)
        candidates = []
        for pred in stage1_predictions:
            prob_key = f"prob_{self.target_class}"
            class_prob = pred[prob_key]
            
            if pred['predicted_class'] == self.target_class or class_prob >= self.stage1_threshold:
                candidates.append(pred)
        
        self.stats["total_patches"] = len(stage1_predictions)
        self.stats["target_class_candidates"] = len(candidates)
        
        logger.info(f"Total patches: {len(stage1_predictions)}")
        logger.info(f"{self.target_class} candidates: {len(candidates)}")
        
        # Process candidates in batches
        results = []
        batch_patches = []
        batch_indices = []
        
        for i, pred in enumerate(tqdm(candidates, desc=f"Stage 2 {self.target_class}")):
            # Extract patch
            patch = extract_patch(slide, pred['x'], pred['y'], level, patch_size)
            batch_patches.append(patch)
            batch_indices.append(i)
            
            if len(batch_patches) >= batch_size:
                # Run Stage 2
                probs = self.run_stage2_batch(batch_patches)
                
                for j, idx in enumerate(batch_indices):
                    cand = candidates[idx]
                    positive_prob = probs[j][STAGE2_POSITIVE_CLASS]
                    verified = positive_prob >= self.stage2_threshold
                    
                    if verified:
                        self.stats["stage2_verified"] += 1
                        final_class = self.target_class
                        final_confidence = float(positive_prob)
                    else:
                        self.stats["stage2_rejected"] += 1
                        # Keep original prediction but mark as rejected
                        final_class = cand['predicted_class']
                        final_confidence = float(1 - positive_prob)
                    
                    results.append(PatchPrediction(
                        x=cand['x'],
                        y=cand['y'],
                        width=cand['width'],
                        height=cand['height'],
                        stage1_class=cand['predicted_class'],
                        stage1_confidence=cand['confidence'],
                        stage1_probs={
                            'PNI': cand['prob_PNI'],
                            'tumor': cand['prob_tumor'],
                            'nerve': cand['prob_nerve'],
                            'benign': cand['prob_benign'],
                        },
                        stage2_positive_prob=float(positive_prob),
                        stage2_verified=verified,
                        final_class=final_class,
                        final_confidence=final_confidence,
                    ))
                
                batch_patches = []
                batch_indices = []
        
        # Process remaining
        if batch_patches:
            probs = self.run_stage2_batch(batch_patches)
            
            for j, idx in enumerate(batch_indices):
                cand = candidates[idx]
                positive_prob = probs[j][STAGE2_POSITIVE_CLASS]
                verified = positive_prob >= self.stage2_threshold
                
                if verified:
                    self.stats["stage2_verified"] += 1
                    final_class = self.target_class
                    final_confidence = float(positive_prob)
                else:
                    self.stats["stage2_rejected"] += 1
                    final_class = cand['predicted_class']
                    final_confidence = float(1 - positive_prob)
                
                results.append(PatchPrediction(
                    x=cand['x'],
                    y=cand['y'],
                    width=cand['width'],
                    height=cand['height'],
                    stage1_class=cand['predicted_class'],
                    stage1_confidence=cand['confidence'],
                    stage1_probs={
                        'PNI': cand['prob_PNI'],
                        'tumor': cand['prob_tumor'],
                        'nerve': cand['prob_nerve'],
                        'benign': cand['prob_benign'],
                    },
                    stage2_positive_prob=float(positive_prob),
                    stage2_verified=verified,
                    final_class=final_class,
                    final_confidence=final_confidence,
                ))
        
        slide.close()
        
        logger.info(f"Stage 2 verified: {self.stats['stage2_verified']}")
        logger.info(f"Stage 2 rejected: {self.stats['stage2_rejected']}")
        
        return results


def export_results(
    predictions: List[PatchPrediction],
    output_dir: str,
    slide_id: str,
    target_class: str,
    export_thresholds: List[float],
    patch_size: int = 224,
):
    """Export results to CSV and GeoJSON."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Export CSV
    csv_path = os.path.join(output_dir, f"{slide_id}_stage2_{target_class}.csv")
    with open(csv_path, 'w', newline='') as f:
        fieldnames = [
            'x', 'y', 'width', 'height',
            'stage1_class', 'stage1_confidence',
            'prob_PNI', 'prob_tumor', 'prob_nerve', 'prob_benign',
            f'stage2_{target_class}_prob', 'stage2_verified',
            'final_class', 'final_confidence'
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for pred in predictions:
            writer.writerow({
                'x': pred.x,
                'y': pred.y,
                'width': pred.width,
                'height': pred.height,
                'stage1_class': pred.stage1_class,
                'stage1_confidence': pred.stage1_confidence,
                'prob_PNI': pred.stage1_probs['PNI'],
                'prob_tumor': pred.stage1_probs['tumor'],
                'prob_nerve': pred.stage1_probs['nerve'],
                'prob_benign': pred.stage1_probs['benign'],
                f'stage2_{target_class}_prob': pred.stage2_positive_prob,
                'stage2_verified': pred.stage2_verified,
                'final_class': pred.final_class,
                'final_confidence': pred.final_confidence,
            })
    
    logger.info(f"Saved CSV: {csv_path}")
    
    # Export GeoJSON for each threshold
    for threshold in export_thresholds:
        thresh_dir = os.path.join(output_dir, f"threshold_{int(threshold*100)}")
        os.makedirs(thresh_dir, exist_ok=True)
        
        # Create GeoJSON for verified predictions above threshold
        features = []
        for pred in predictions:
            if pred.stage2_verified and pred.stage2_positive_prob >= threshold:
                feature = {
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [[
                            [pred.x, pred.y],
                            [pred.x + pred.width, pred.y],
                            [pred.x + pred.width, pred.y + pred.height],
                            [pred.x, pred.y + pred.height],
                            [pred.x, pred.y]
                        ]]
                    },
                    "properties": {
                        "objectType": "annotation",
                        "classification": {
                            "name": target_class,
                            "color": [0, 180, 0] if target_class == "tumor" else [0, 0, 255]
                        },
                        "measurements": {
                            "confidence": pred.final_confidence,
                            f"prob_{target_class}": pred.stage2_positive_prob,
                            "stage1_class": pred.stage1_class,
                        }
                    }
                }
                features.append(feature)
        
        geojson = {
            "type": "FeatureCollection",
            "features": features
        }
        
        geojson_path = os.path.join(
            thresh_dir,
            f"{slide_id}_stage2_{target_class}_t{int(threshold*100)}.geojson"
        )
        with open(geojson_path, 'w') as f:
            json.dump(geojson, f, indent=2)
        
        logger.info(f"Saved GeoJSON ({len(features)} features): {geojson_path}")


def main():
    args = parse_args()
    
    logger.info("=" * 60)
    logger.info(f"Stage 2 {args.target_class.upper()} Inference")
    logger.info("=" * 60)
    
    # Load Stage 1 predictions
    logger.info(f"Loading Stage 1 predictions from {args.stage1_csv}")
    stage1_predictions = load_stage1_predictions(args.stage1_csv)
    logger.info(f"Loaded {len(stage1_predictions)} predictions")
    
    # Initialize inference engine
    engine = Stage2BinaryInference(
        stage2_checkpoint=args.stage2_checkpoint,
        target_class=args.target_class,
        device=args.device,
        use_amp=args.use_amp,
        stage1_threshold=args.stage1_threshold,
        stage2_threshold=args.stage2_threshold,
    )
    
    # Process slide
    predictions = engine.process_slide(
        wsi_path=args.wsi,
        stage1_predictions=stage1_predictions,
        level=args.level,
        patch_size=args.patch_size,
        batch_size=args.batch_size,
    )
    
    # Export results
    slide_id = os.path.splitext(os.path.basename(args.wsi))[0]
    export_results(
        predictions=predictions,
        output_dir=args.output,
        slide_id=slide_id,
        target_class=args.target_class,
        export_thresholds=args.export_thresholds,
        patch_size=args.patch_size,
    )
    
    # Save summary
    summary = {
        "slide_id": slide_id,
        "target_class": args.target_class,
        "stage2_checkpoint": args.stage2_checkpoint,
        "stage1_threshold": args.stage1_threshold,
        "stage2_threshold": args.stage2_threshold,
        "stats": engine.stats,
        "timestamp": datetime.now().isoformat(),
    }
    
    summary_path = os.path.join(args.output, f"{slide_id}_stage2_{args.target_class}_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    logger.info(f"Saved summary: {summary_path}")
    logger.info("Done!")


if __name__ == "__main__":
    main()
