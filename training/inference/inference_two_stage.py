#!/usr/bin/env python3
"""
Two-Stage Inference Pipeline for PNI+Nerve Detection.

This pipeline combines Stage 1 (4-class, high recall) and Stage 2 (binary, high precision)
models for optimal PNI+Nerve detection.

Pipeline:
    Stage 1: 4-class classifier identifies potential PNI/nerve patches (high recall)
    Stage 2: Binary classifier filters false positives from Stage 1 (improves precision)

Usage:
    python inference_two_stage.py \
        --wsi /path/to/slide.svs \
        --stage1_checkpoint outputs/convnextv2_20260113_132624/best_model.pth \
        --stage2_checkpoint outputs/convnextv2_stage2_20260202_171346/best_model.pth \
        --output /output/dir

    # With custom thresholds
    python inference_two_stage.py \
        --wsi /path/to/slides/ \
        --stage1_checkpoint outputs/efficientnet_b3_20260111_121158/best_model.pth \
        --stage2_checkpoint outputs/efficientnet_stage2_20260202_213852/best_model.pth \
        --stage1_threshold 0.3 \
        --stage2_threshold 0.5 \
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
from dataclasses import dataclass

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


# Stage 1 class indices for PNI and Nerve (in 4-class model)
STAGE1_PNI_CLASS = 0
STAGE1_NERVE_CLASS = 2
STAGE1_TUMOR_CLASS = 1
STAGE1_BENIGN_CLASS = 3

# Stage 2 binary class indices
STAGE2_POSITIVE_CLASS = 1  # PNI+Nerve
STAGE2_NEGATIVE_CLASS = 0  # Other (tumor+benign)


@dataclass
class PatchPrediction:
    """Container for patch prediction results."""
    x: int
    y: int
    width: int
    height: int
    stage1_class: int
    stage1_probs: np.ndarray
    stage2_class: Optional[int] = None
    stage2_probs: Optional[np.ndarray] = None
    final_class: Optional[int] = None
    final_confidence: Optional[float] = None
    is_pni_nerve: bool = False


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Two-stage inference for PNI+Nerve detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    
    # Input/Output
    parser.add_argument(
        "--wsi",
        type=str,
        required=True,
        help="Path to WSI file or directory containing WSIs",
    )
    parser.add_argument(
        "--stage1_checkpoint",
        type=str,
        required=True,
        help="Path to Stage 1 (4-class) model checkpoint",
    )
    parser.add_argument(
        "--stage2_checkpoint",
        type=str,
        required=True,
        help="Path to Stage 2 (binary) model checkpoint",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for results",
    )
    
    # Threshold parameters
    parser.add_argument(
        "--stage1_threshold",
        type=float,
        default=0.3,
        help="Confidence threshold for Stage 1 PNI/nerve detection (lower = higher recall)",
    )
    parser.add_argument(
        "--stage2_threshold",
        type=float,
        default=0.5,
        help="Confidence threshold for Stage 2 verification",
    )
    
    # Extraction parameters
    parser.add_argument(
        "--level",
        type=int,
        default=0,
        help="Pyramid level for extraction (0=full res)",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        default=224,
        help="Patch size in pixels",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=None,
        help="Stride between patches (default: patch_size)",
    )
    parser.add_argument(
        "--filter_tissue",
        action="store_true",
        default=True,
        help="Skip background patches",
    )
    parser.add_argument(
        "--tissue_threshold",
        type=float,
        default=0.1,
        help="Minimum tissue fraction for a patch",
    )
    
    # Inference parameters
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for inference",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device for inference (cuda/cpu)",
    )
    parser.add_argument(
        "--use_amp",
        action="store_true",
        default=True,
        help="Use automatic mixed precision",
    )
    
    # Output options
    parser.add_argument(
        "--export_thresholds",
        type=float,
        nargs="+",
        default=[0.5, 0.6, 0.7, 0.8, 0.9],
        help="Confidence thresholds for GeoJSON export (default: 50%%-90%% in 10%% increments)",
    )
    parser.add_argument(
        "--export_all_stages",
        action="store_true",
        help="Export Stage 1 results in addition to final results",
    )
    
    return parser.parse_args()


class TwoStageInferenceEngine:
    """
    Two-stage inference engine for PNI+Nerve detection.
    
    Stage 1: 4-class classifier (PNI, tumor, nerve, benign) - high recall
    Stage 2: Binary classifier (PNI+nerve vs other) - high precision
    """
    
    def __init__(
        self,
        stage1_checkpoint: str,
        stage2_checkpoint: str,
        device: str = "cuda",
        use_amp: bool = True,
        stage1_threshold: float = 0.3,
        stage2_threshold: float = 0.5,
    ):
        """
        Initialize two-stage inference engine.
        
        Args:
            stage1_checkpoint: Path to Stage 1 (4-class) model
            stage2_checkpoint: Path to Stage 2 (binary) model
            device: Device for inference
            use_amp: Use automatic mixed precision
            stage1_threshold: Threshold for Stage 1 PNI/nerve detection
            stage2_threshold: Threshold for Stage 2 verification
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_amp = use_amp and self.device.type == "cuda"
        self.stage1_threshold = stage1_threshold
        self.stage2_threshold = stage2_threshold
        
        # Load Stage 1 model (4-class)
        logger.info(f"Loading Stage 1 model from {stage1_checkpoint}")
        self.stage1_model, self.stage1_config = load_model_from_checkpoint(
            stage1_checkpoint,
            device=str(self.device),
        )
        self.stage1_class_names = self.stage1_config["_inference"]["class_names"]
        logger.info(f"Stage 1 classes: {self.stage1_class_names}")
        
        # Load Stage 2 model (binary)
        logger.info(f"Loading Stage 2 model from {stage2_checkpoint}")
        self.stage2_model, self.stage2_config = load_model_from_checkpoint(
            stage2_checkpoint,
            device=str(self.device),
        )
        self.stage2_class_names = self.stage2_config["_inference"]["class_names"]
        logger.info(f"Stage 2 classes: {self.stage2_class_names}")
        
        # Create transforms (should be same for both)
        self.transform = create_inference_transform(self.stage1_config)
        
        # Statistics tracking
        self.stats = {
            "total_patches": 0,
            "stage1_pni_nerve_candidates": 0,
            "stage2_verified": 0,
            "stage2_rejected": 0,
        }
    
    @torch.no_grad()
    def predict_stage1(self, patches: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run Stage 1 inference (4-class classification).
        
        Args:
            patches: List of RGB patches
            
        Returns:
            Tuple of (predicted_classes, probabilities)
        """
        tensors = [self.transform(patch) for patch in patches]
        batch = torch.stack(tensors).to(self.device)
        
        if self.use_amp:
            with torch.cuda.amp.autocast():
                logits = self.stage1_model(batch)
        else:
            logits = self.stage1_model(batch)
        
        probs = F.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        
        return preds, probs
    
    @torch.no_grad()
    def predict_stage2(self, patches: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run Stage 2 inference (binary classification).
        
        Args:
            patches: List of RGB patches
            
        Returns:
            Tuple of (predicted_classes, probabilities)
        """
        if not patches:
            return np.array([]), np.array([])
        
        tensors = [self.transform(patch) for patch in patches]
        batch = torch.stack(tensors).to(self.device)
        
        if self.use_amp:
            with torch.cuda.amp.autocast():
                logits = self.stage2_model(batch)
        else:
            logits = self.stage2_model(batch)
        
        probs = F.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        
        return preds, probs
    
    def is_stage1_positive(self, probs: np.ndarray) -> bool:
        """
        Check if Stage 1 prediction is a PNI or Nerve candidate.
        
        Args:
            probs: Stage 1 probability vector [PNI, tumor, nerve, benign]
            
        Returns:
            True if PNI or nerve probability exceeds threshold
        """
        pni_prob = probs[STAGE1_PNI_CLASS]
        nerve_prob = probs[STAGE1_NERVE_CLASS]
        
        # Consider positive if either PNI or nerve exceeds threshold
        return (pni_prob >= self.stage1_threshold) or (nerve_prob >= self.stage1_threshold)
    
    def get_combined_pni_nerve_prob(self, probs: np.ndarray) -> float:
        """Get combined PNI+nerve probability from Stage 1."""
        return probs[STAGE1_PNI_CLASS] + probs[STAGE1_NERVE_CLASS]
    
    def run_two_stage_batch(
        self,
        patches: List[np.ndarray],
        coords: List[Tuple[int, int]],
        patch_size_level0: int,
    ) -> List[PatchPrediction]:
        """
        Run two-stage inference on a batch of patches.
        
        Args:
            patches: List of RGB patches
            coords: List of (x, y) coordinates
            patch_size_level0: Patch size at level 0
            
        Returns:
            List of PatchPrediction objects
        """
        predictions = []
        
        # Stage 1: Run on all patches
        stage1_preds, stage1_probs = self.predict_stage1(patches)
        
        # Identify candidates for Stage 2
        stage2_indices = []
        stage2_patches = []
        
        for i, (pred, probs) in enumerate(zip(stage1_preds, stage1_probs)):
            x, y = coords[i]
            
            pred_obj = PatchPrediction(
                x=x,
                y=y,
                width=patch_size_level0,
                height=patch_size_level0,
                stage1_class=int(pred),
                stage1_probs=probs,
            )
            
            # Check if this is a PNI/nerve candidate
            if self.is_stage1_positive(probs):
                stage2_indices.append(i)
                stage2_patches.append(patches[i])
                self.stats["stage1_pni_nerve_candidates"] += 1
            else:
                # Not a candidate - final class is Stage 1 prediction
                pred_obj.final_class = int(pred)
                pred_obj.final_confidence = float(probs[pred])
                pred_obj.is_pni_nerve = False
            
            predictions.append(pred_obj)
        
        self.stats["total_patches"] += len(patches)
        
        # Stage 2: Run on candidates only
        if stage2_patches:
            stage2_preds, stage2_probs = self.predict_stage2(stage2_patches)
            
            for idx, (s2_pred, s2_probs) in zip(stage2_indices, zip(stage2_preds, stage2_probs)):
                pred_obj = predictions[idx]
                pred_obj.stage2_class = int(s2_pred)
                pred_obj.stage2_probs = s2_probs
                
                # Final decision based on Stage 2
                pni_nerve_prob = s2_probs[STAGE2_POSITIVE_CLASS]
                
                if pni_nerve_prob >= self.stage2_threshold:
                    # Stage 2 verified as PNI+nerve
                    pred_obj.is_pni_nerve = True
                    pred_obj.final_confidence = float(pni_nerve_prob)
                    
                    # Determine if it's specifically PNI or nerve based on Stage 1
                    if pred_obj.stage1_probs[STAGE1_PNI_CLASS] > pred_obj.stage1_probs[STAGE1_NERVE_CLASS]:
                        pred_obj.final_class = STAGE1_PNI_CLASS  # PNI
                    else:
                        pred_obj.final_class = STAGE1_NERVE_CLASS  # Nerve
                    
                    self.stats["stage2_verified"] += 1
                else:
                    # Stage 2 rejected - reclassify as tumor or benign
                    pred_obj.is_pni_nerve = False
                    pred_obj.final_confidence = float(1 - pni_nerve_prob)
                    
                    # Use Stage 1 tumor vs benign probabilities to decide
                    if pred_obj.stage1_probs[STAGE1_TUMOR_CLASS] > pred_obj.stage1_probs[STAGE1_BENIGN_CLASS]:
                        pred_obj.final_class = STAGE1_TUMOR_CLASS
                    else:
                        pred_obj.final_class = STAGE1_BENIGN_CLASS
                    
                    self.stats["stage2_rejected"] += 1
        
        return predictions
    
    def run_on_wsi(
        self,
        wsi_path: str,
        output_dir: str,
        level: int = 0,
        patch_size: int = 224,
        stride: Optional[int] = None,
        batch_size: int = 32,
        filter_tissue: bool = True,
        tissue_threshold: float = 0.1,
        export_thresholds: List[float] = [0.3, 0.5, 0.7, 0.9],
        export_all_stages: bool = False,
    ) -> Dict:
        """
        Run complete two-stage inference on a WSI.
        
        Args:
            wsi_path: Path to WSI file
            output_dir: Output directory
            level: Extraction level
            patch_size: Patch size
            stride: Stride (default: patch_size)
            batch_size: Batch size
            filter_tissue: Skip background patches
            tissue_threshold: Minimum tissue fraction
            export_thresholds: Confidence thresholds for export
            export_all_stages: Also export Stage 1 results
            
        Returns:
            Dict with result paths and statistics
        """
        logger.info(f"Processing: {wsi_path}")
        logger.info(f"Stage 1 threshold: {self.stage1_threshold}")
        logger.info(f"Stage 2 threshold: {self.stage2_threshold}")
        
        # Reset statistics
        self.stats = {
            "total_patches": 0,
            "stage1_pni_nerve_candidates": 0,
            "stage2_verified": 0,
            "stage2_rejected": 0,
        }
        
        # Create output directory
        slide_id = os.path.splitext(os.path.basename(wsi_path))[0]
        slide_output_dir = os.path.join(output_dir, slide_id)
        os.makedirs(slide_output_dir, exist_ok=True)
        
        # Setup logging to file
        file_handler = logging.FileHandler(
            os.path.join(slide_output_dir, "inference_two_stage.log")
        )
        file_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(file_handler)
        
        try:
            with WSIProcessor(
                wsi_path,
                patch_size=patch_size,
                level=level,
                stride=stride,
                tissue_threshold=tissue_threshold,
            ) as processor:
                
                slide_info = processor.get_slide_info()
                logger.info(f"Slide dimensions: {slide_info['level0_dimensions']}")
                logger.info(f"Extraction level: {level}")
                logger.info(f"Grid size: {slide_info['grid_size']}")
                
                # Initialize exporter for final (two-stage) results
                final_exporter = QuPathGeoJSONExporter(
                    class_names=self.stage1_class_names,
                    thresholds=export_thresholds,
                )
                final_exporter.set_slide_info(slide_info)
                
                # Optional: Stage 1 exporter
                if export_all_stages:
                    stage1_exporter = QuPathGeoJSONExporter(
                        class_names=self.stage1_class_names,
                        thresholds=export_thresholds,
                    )
                    stage1_exporter.set_slide_info(slide_info)
                
                # Collect predictions
                all_predictions = []
                batch_patches = []
                batch_coords = []
                
                logger.info("Running two-stage inference...")
                
                pbar = tqdm(
                    processor.extract_patches(filter_tissue=filter_tissue),
                    total=processor.total_patches,
                    desc="Two-Stage Inference",
                )
                
                for patch, (x, y) in pbar:
                    batch_patches.append(patch)
                    batch_coords.append((x, y))
                    
                    if len(batch_patches) >= batch_size:
                        predictions = self.run_two_stage_batch(
                            batch_patches,
                            batch_coords,
                            processor.patch_size_level0,
                        )
                        all_predictions.extend(predictions)
                        
                        # Add to exporters
                        for pred in predictions:
                            final_exporter.add_prediction(
                                x=pred.x,
                                y=pred.y,
                                width=pred.width,
                                height=pred.height,
                                class_idx=pred.final_class,
                                probabilities=self._create_final_prob_vector(pred),
                            )
                            
                            if export_all_stages:
                                stage1_exporter.add_prediction(
                                    x=pred.x,
                                    y=pred.y,
                                    width=pred.width,
                                    height=pred.height,
                                    class_idx=pred.stage1_class,
                                    probabilities=pred.stage1_probs,
                                )
                        
                        # Update progress bar
                        verified_pct = (
                            100 * self.stats["stage2_verified"] / 
                            max(1, self.stats["stage1_pni_nerve_candidates"])
                        )
                        pbar.set_postfix({
                            "candidates": self.stats["stage1_pni_nerve_candidates"],
                            "verified": f"{verified_pct:.1f}%",
                        })
                        
                        batch_patches = []
                        batch_coords = []
                
                # Process remaining
                if batch_patches:
                    predictions = self.run_two_stage_batch(
                        batch_patches,
                        batch_coords,
                        processor.patch_size_level0,
                    )
                    all_predictions.extend(predictions)
                    
                    for pred in predictions:
                        final_exporter.add_prediction(
                            x=pred.x,
                            y=pred.y,
                            width=pred.width,
                            height=pred.height,
                            class_idx=pred.final_class,
                            probabilities=self._create_final_prob_vector(pred),
                        )
                        
                        if export_all_stages:
                            stage1_exporter.add_prediction(
                                x=pred.x,
                                y=pred.y,
                                width=pred.width,
                                height=pred.height,
                                class_idx=pred.stage1_class,
                                probabilities=pred.stage1_probs,
                            )
                
                # Log statistics
                logger.info(f"\n{'='*60}")
                logger.info("Two-Stage Inference Statistics")
                logger.info(f"{'='*60}")
                logger.info(f"Total patches processed: {self.stats['total_patches']}")
                logger.info(f"Stage 1 PNI/nerve candidates: {self.stats['stage1_pni_nerve_candidates']}")
                logger.info(f"Stage 2 verified: {self.stats['stage2_verified']}")
                logger.info(f"Stage 2 rejected: {self.stats['stage2_rejected']}")
                
                if self.stats['stage1_pni_nerve_candidates'] > 0:
                    precision_boost = (
                        100 * self.stats['stage2_verified'] / 
                        self.stats['stage1_pni_nerve_candidates']
                    )
                    logger.info(f"Precision boost (rejection rate): {100 - precision_boost:.1f}% false positives filtered")
                
                # Export results
                logger.info("\nExporting results...")
                
                results = {
                    "slide_id": slide_id,
                    "wsi_path": wsi_path,
                    "output_dir": slide_output_dir,
                    "pipeline": "two_stage",
                    "stage1_threshold": self.stage1_threshold,
                    "stage2_threshold": self.stage2_threshold,
                    "statistics": self.stats.copy(),
                    "exports": {},
                }
                
                # Export final (two-stage) results
                final_dir = os.path.join(slide_output_dir, "final_two_stage")
                os.makedirs(final_dir, exist_ok=True)
                
                threshold_results = final_exporter.export_multi_threshold(
                    final_dir,
                    f"{slide_id}_two_stage",
                    thresholds=export_thresholds,
                    by_class=True,
                )
                results["exports"]["final"] = threshold_results
                
                # Export raw predictions
                raw_csv_path = os.path.join(final_dir, f"{slide_id}_two_stage_predictions.csv")
                final_exporter.export_raw_predictions(raw_csv_path)
                results["exports"]["raw_csv"] = raw_csv_path
                
                # Export summary
                summary_path = os.path.join(final_dir, f"{slide_id}_two_stage_summary.json")
                final_exporter.export_summary(summary_path)
                results["exports"]["summary"] = summary_path
                
                # Export Stage 1 results if requested
                if export_all_stages:
                    stage1_dir = os.path.join(slide_output_dir, "stage1_only")
                    os.makedirs(stage1_dir, exist_ok=True)
                    
                    stage1_results = stage1_exporter.export_multi_threshold(
                        stage1_dir,
                        f"{slide_id}_stage1",
                        thresholds=export_thresholds,
                        by_class=True,
                    )
                    results["exports"]["stage1"] = stage1_results
                
                # Save detailed predictions JSON
                predictions_json = []
                for pred in all_predictions:
                    predictions_json.append({
                        "x": pred.x,
                        "y": pred.y,
                        "stage1_class": int(pred.stage1_class),
                        "stage1_class_name": self.stage1_class_names[pred.stage1_class],
                        "stage1_probs": pred.stage1_probs.tolist(),
                        "stage2_class": int(pred.stage2_class) if pred.stage2_class is not None else None,
                        "stage2_probs": pred.stage2_probs.tolist() if pred.stage2_probs is not None else None,
                        "final_class": int(pred.final_class),
                        "final_class_name": self.stage1_class_names[pred.final_class],
                        "final_confidence": float(pred.final_confidence),
                        "is_pni_nerve": pred.is_pni_nerve,
                    })
                
                predictions_path = os.path.join(slide_output_dir, f"{slide_id}_detailed_predictions.json")
                with open(predictions_path, 'w') as f:
                    json.dump(predictions_json, f, indent=2)
                results["exports"]["detailed_predictions"] = predictions_path
                
                # Save results metadata
                results_path = os.path.join(slide_output_dir, "results.json")
                with open(results_path, 'w') as f:
                    json.dump(results, f, indent=2, default=str)
                
                logger.info(f"Results saved to: {slide_output_dir}")
                
                return results
                
        finally:
            logger.removeHandler(file_handler)
            file_handler.close()
    
    def _create_final_prob_vector(self, pred: PatchPrediction) -> np.ndarray:
        """
        Create final probability vector for export.
        
        Adjusts probabilities based on Stage 2 verification.
        """
        probs = pred.stage1_probs.copy()
        
        if pred.stage2_probs is not None:
            # Adjust based on Stage 2 verification
            s2_positive_prob = pred.stage2_probs[STAGE2_POSITIVE_CLASS]
            
            # Scale PNI and nerve probabilities by Stage 2 confidence
            probs[STAGE1_PNI_CLASS] *= s2_positive_prob
            probs[STAGE1_NERVE_CLASS] *= s2_positive_prob
            
            # Redistribute rejected probability to tumor/benign
            rejected_prob = 1 - s2_positive_prob
            tumor_benign_sum = probs[STAGE1_TUMOR_CLASS] + probs[STAGE1_BENIGN_CLASS]
            
            if tumor_benign_sum > 0:
                probs[STAGE1_TUMOR_CLASS] += rejected_prob * (probs[STAGE1_TUMOR_CLASS] / tumor_benign_sum)
                probs[STAGE1_BENIGN_CLASS] += rejected_prob * (probs[STAGE1_BENIGN_CLASS] / tumor_benign_sum)
            else:
                probs[STAGE1_TUMOR_CLASS] += rejected_prob / 2
                probs[STAGE1_BENIGN_CLASS] += rejected_prob / 2
            
            # Renormalize
            probs = probs / probs.sum()
        
        return probs


def main():
    """Main entry point."""
    args = parse_args()
    
    # Validate inputs
    if not os.path.exists(args.stage1_checkpoint):
        logger.error(f"Stage 1 checkpoint not found: {args.stage1_checkpoint}")
        sys.exit(1)
    
    if not os.path.exists(args.stage2_checkpoint):
        logger.error(f"Stage 2 checkpoint not found: {args.stage2_checkpoint}")
        sys.exit(1)
    
    # Initialize engine
    engine = TwoStageInferenceEngine(
        stage1_checkpoint=args.stage1_checkpoint,
        stage2_checkpoint=args.stage2_checkpoint,
        device=args.device,
        use_amp=args.use_amp,
        stage1_threshold=args.stage1_threshold,
        stage2_threshold=args.stage2_threshold,
    )
    
    # Get list of WSIs
    wsi_path = Path(args.wsi)
    
    if wsi_path.is_file():
        wsi_files = [str(wsi_path)]
    elif wsi_path.is_dir():
        extensions = ['.svs', '.tif', '.tiff', '.ndpi', '.mrxs', '.vms']
        wsi_files = []
        for ext in extensions:
            wsi_files.extend([str(f) for f in wsi_path.glob(f'*{ext}')])
            wsi_files.extend([str(f) for f in wsi_path.glob(f'*{ext.upper()}')])
        
        if not wsi_files:
            logger.error(f"No WSI files found in: {args.wsi}")
            sys.exit(1)
        
        logger.info(f"Found {len(wsi_files)} WSI files")
    else:
        logger.error(f"WSI path not found: {args.wsi}")
        sys.exit(1)
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Process each WSI
    all_results = []
    
    for wsi_file in wsi_files:
        try:
            result = engine.run_on_wsi(
                wsi_path=wsi_file,
                output_dir=args.output,
                level=args.level,
                patch_size=args.patch_size,
                stride=args.stride,
                batch_size=args.batch_size,
                filter_tissue=args.filter_tissue,
                tissue_threshold=args.tissue_threshold,
                export_thresholds=args.export_thresholds,
                export_all_stages=args.export_all_stages,
            )
            all_results.append(result)
            
        except Exception as e:
            logger.error(f"Failed to process {wsi_file}: {e}")
            import traceback
            traceback.print_exc()
    
    # Save batch results
    if len(wsi_files) > 1:
        batch_results_path = os.path.join(args.output, "batch_results_two_stage.json")
        with open(batch_results_path, 'w') as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "stage1_checkpoint": args.stage1_checkpoint,
                "stage2_checkpoint": args.stage2_checkpoint,
                "stage1_threshold": args.stage1_threshold,
                "stage2_threshold": args.stage2_threshold,
                "results": all_results,
            }, f, indent=2, default=str)
        
        logger.info(f"Batch results saved to: {batch_results_path}")
    
    # Print summary
    logger.info(f"\n{'='*60}")
    logger.info("Two-Stage Inference Complete!")
    logger.info(f"{'='*60}")
    
    total_verified = sum(r["statistics"]["stage2_verified"] for r in all_results)
    total_candidates = sum(r["statistics"]["stage1_pni_nerve_candidates"] for r in all_results)
    
    if total_candidates > 0:
        logger.info(f"Total PNI/nerve candidates (Stage 1): {total_candidates}")
        logger.info(f"Total verified (Stage 2): {total_verified}")
        logger.info(f"False positive rejection rate: {100 * (total_candidates - total_verified) / total_candidates:.1f}%")


if __name__ == "__main__":
    main()
