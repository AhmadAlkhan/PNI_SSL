#!/usr/bin/env python3
"""
Two-Stage Inference Pipeline for Virchow2 PNI Detection.

This pipeline combines:
    Stage 1: High-recall linear probe (~93% recall) for initial screening
    Stage 2: High-precision fine-tuned binary classifier for verification

The two-stage approach achieves:
    - High sensitivity (don't miss PNI cases)
    - High specificity (reduce false positives for pathologist review)

Usage:
    # Inference on a directory of patches
    python inference_pipeline_virchow.py \\
        --stage1_model outputs/virchow2_xxx/best_model.pth \\
        --stage2_model outputs/virchow2_stage2_xxx/best_model.pth \\
        --input_dir /path/to/patches \\
        --output_dir /path/to/results

    # Inference on a single slide
    python inference_pipeline_virchow.py \\
        --stage1_model outputs/virchow2_xxx/best_model.pth \\
        --stage2_model outputs/virchow2_stage2_xxx/best_model.pth \\
        --slide_dir /path/to/slide/patches \\
        --output_dir /path/to/results
"""

import os
import sys
import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from PIL import Image
import yaml

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.transforms import get_val_transforms
from models.virchow2 import Virchow2Model


# Class names
CLASS_NAMES_4 = ["PNI", "tumor", "nerve", "benign"]
CLASS_NAMES_2 = ["non_pni", "pni"]


class PatchInferenceDataset(Dataset):
    """Simple dataset for inference on patch images."""
    
    def __init__(
        self,
        patch_paths: List[str],
        transform=None,
        img_size: int = 224,
    ):
        self.patch_paths = patch_paths
        self.transform = transform or get_val_transforms(img_size)
        
    def __len__(self):
        return len(self.patch_paths)
    
    def __getitem__(self, idx):
        path = self.patch_paths[idx]
        
        # Load image
        image = Image.open(path).convert("RGB")
        image = np.array(image)
        
        # Apply transform
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed["image"]
        
        return {
            "image": image,
            "path": path,
            "idx": idx,
        }


def load_model(
    checkpoint_path: str,
    config_path: Optional[str],
    num_classes: int,
    device: torch.device,
) -> Virchow2Model:
    """Load a Virchow2 model from checkpoint."""
    
    # Load config if provided, otherwise use defaults
    if config_path and os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    else:
        # Default config
        config = {
            "model": {
                "name": "virchow2",
                "model_id": "paige-ai/Virchow2",
                "training_mode": "feature_extract",
                "classifier": {
                    "hidden_dims": [512, 256],
                    "dropout": 0.3,
                    "activation": "gelu",
                    "use_layer_norm": True,
                },
                "multi_magnification": {"enabled": False},
            }
        }
    
    # Update num_classes
    config["classes"] = {"num_classes": num_classes}
    
    # Create model
    model = Virchow2Model(config, num_classes)
    
    # Load weights
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    
    model = model.to(device)
    model.eval()
    
    return model


class TwoStagePipeline:
    """
    Two-stage inference pipeline for PNI detection.
    
    Stage 1: 4-class classifier with high recall for PNI
    Stage 2: Binary classifier (PNI vs non-PNI) for precision
    """
    
    def __init__(
        self,
        stage1_model: nn.Module,
        stage2_model: nn.Module,
        device: torch.device,
        stage1_threshold: float = 0.3,
        stage2_threshold: float = 0.5,
        batch_size: int = 32,
        num_workers: int = 4,
        use_fp16: bool = True,
        use_compile: bool = False,
    ):
        """
        Args:
            stage1_model: 4-class Virchow2 model (high recall)
            stage2_model: Binary Virchow2 model (high precision)
            device: torch device
            stage1_threshold: Threshold for Stage 1 PNI prediction (lower = more sensitive)
            stage2_threshold: Threshold for Stage 2 PNI verification
            batch_size: Batch size for inference
            num_workers: Number of data loading workers
            use_fp16: Use FP16 mixed precision for faster inference
            use_compile: Use torch.compile for optimization (PyTorch 2.0+)
        """
        self.stage1_model = stage1_model
        self.stage2_model = stage2_model
        self.device = device
        self.stage1_threshold = stage1_threshold
        self.stage2_threshold = stage2_threshold
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.use_fp16 = use_fp16 and device.type == "cuda"
        
        self.stage1_model.eval()
        self.stage2_model.eval()
        
        # Compile models for faster inference (PyTorch 2.0+)
        if use_compile and hasattr(torch, "compile"):
            print("Compiling models with torch.compile()...")
            self.stage1_model = torch.compile(self.stage1_model, mode="reduce-overhead")
            self.stage2_model = torch.compile(self.stage2_model, mode="reduce-overhead")
        
        if self.use_fp16:
            print("Using FP16 mixed precision for inference")
    
    @torch.no_grad()
    def predict_batch(self, images: torch.Tensor, stage: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Run prediction on a batch of images."""
        images = images.to(self.device)
        
        # Use FP16 for faster inference
        with torch.cuda.amp.autocast(enabled=self.use_fp16):
            if stage == 1:
                outputs = self.stage1_model(images)
            else:
                outputs = self.stage2_model(images)
        
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        preds = outputs.argmax(dim=1).cpu().numpy()
        
        return preds, probs
    
    def predict_patches(
        self,
        patch_paths: List[str],
        return_stage1_all: bool = False,
    ) -> Dict:
        """
        Run two-stage prediction on a list of patches.
        
        Args:
            patch_paths: List of paths to patch images
            return_stage1_all: If True, return Stage 1 predictions for all classes
            
        Returns:
            Dict with:
                - final_predictions: Final PNI predictions after both stages
                - stage1_results: Stage 1 predictions and probabilities
                - stage2_results: Stage 2 predictions for PNI candidates
                - pni_patches: List of patches predicted as PNI
                - statistics: Summary statistics
        """
        if not patch_paths:
            return {"error": "No patches provided"}
        
        print(f"\n{'='*60}")
        print(f"Two-Stage PNI Detection Pipeline")
        print(f"{'='*60}")
        print(f"Total patches: {len(patch_paths)}")
        print(f"Stage 1 threshold: {self.stage1_threshold}")
        print(f"Stage 2 threshold: {self.stage2_threshold}")
        
        # Create dataset
        dataset = PatchInferenceDataset(patch_paths)
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
        
        # ==================== STAGE 1 ====================
        print(f"\n[Stage 1] Running high-recall screening...")
        
        stage1_preds = []
        stage1_probs = []
        stage1_paths = []
        
        for batch in tqdm(dataloader, desc="Stage 1"):
            images = batch["image"]
            paths = batch["path"]
            
            preds, probs = self.predict_batch(images, stage=1)
            
            stage1_preds.extend(preds)
            stage1_probs.extend(probs)
            stage1_paths.extend(paths)
        
        stage1_preds = np.array(stage1_preds)
        stage1_probs = np.array(stage1_probs)
        
        # Find PNI candidates (class 0 in 4-class = PNI)
        # Use threshold on PNI probability
        pni_probs_stage1 = stage1_probs[:, 0]  # PNI is class 0 in 4-class
        pni_candidates_mask = pni_probs_stage1 >= self.stage1_threshold
        
        num_candidates = pni_candidates_mask.sum()
        print(f"  Stage 1 PNI candidates: {num_candidates} ({100*num_candidates/len(patch_paths):.1f}%)")
        
        # ==================== STAGE 2 ====================
        print(f"\n[Stage 2] Verifying PNI candidates...")
        
        # Initialize final predictions (default: use Stage 1 for non-PNI)
        final_pni_predictions = np.zeros(len(patch_paths), dtype=bool)
        stage2_probs_all = np.zeros(len(patch_paths))
        
        if num_candidates > 0:
            # Get candidate paths and indices
            candidate_indices = np.where(pni_candidates_mask)[0]
            candidate_paths = [stage1_paths[i] for i in candidate_indices]
            
            # Create dataset for candidates only
            candidate_dataset = PatchInferenceDataset(candidate_paths)
            candidate_loader = DataLoader(
                candidate_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                num_workers=self.num_workers,
                pin_memory=True,
            )
            
            # Run Stage 2 on candidates
            stage2_preds = []
            stage2_probs = []
            
            for batch in tqdm(candidate_loader, desc="Stage 2"):
                images = batch["image"]
                preds, probs = self.predict_batch(images, stage=2)
                
                stage2_preds.extend(preds)
                stage2_probs.extend(probs[:, 1])  # PNI prob in binary (class 1)
            
            stage2_preds = np.array(stage2_preds)
            stage2_probs = np.array(stage2_probs)
            
            # Apply Stage 2 threshold
            verified_pni = stage2_probs >= self.stage2_threshold
            
            # Update final predictions
            for i, idx in enumerate(candidate_indices):
                final_pni_predictions[idx] = verified_pni[i]
                stage2_probs_all[idx] = stage2_probs[i]
            
            num_verified = verified_pni.sum()
            print(f"  Stage 2 verified PNI: {num_verified} ({100*num_verified/num_candidates:.1f}% of candidates)")
        else:
            num_verified = 0
        
        # ==================== RESULTS ====================
        print(f"\n[Results]")
        print(f"  Final PNI predictions: {final_pni_predictions.sum()}")
        print(f"  Reduction from Stage 1: {num_candidates - final_pni_predictions.sum()} false positives filtered")
        
        # Compile results
        results = {
            "final_predictions": {
                "is_pni": final_pni_predictions.tolist(),
                "paths": stage1_paths,
            },
            "stage1_results": {
                "predictions": stage1_preds.tolist(),
                "pni_probabilities": pni_probs_stage1.tolist(),
                "num_candidates": int(num_candidates),
            },
            "stage2_results": {
                "pni_probabilities": stage2_probs_all.tolist(),
                "num_verified": int(final_pni_predictions.sum()),
            },
            "pni_patches": [
                stage1_paths[i] for i in range(len(stage1_paths)) 
                if final_pni_predictions[i]
            ],
            "statistics": {
                "total_patches": len(patch_paths),
                "stage1_candidates": int(num_candidates),
                "stage1_candidate_rate": float(num_candidates / len(patch_paths)),
                "final_pni_count": int(final_pni_predictions.sum()),
                "final_pni_rate": float(final_pni_predictions.sum() / len(patch_paths)),
                "false_positive_reduction": int(num_candidates - final_pni_predictions.sum()),
            },
            "thresholds": {
                "stage1": self.stage1_threshold,
                "stage2": self.stage2_threshold,
            },
        }
        
        if return_stage1_all:
            results["stage1_results"]["all_probabilities"] = stage1_probs.tolist()
            results["stage1_results"]["class_names"] = CLASS_NAMES_4
        
        return results
    
    def predict_slide(
        self,
        slide_dir: str,
        level: int = 0,
        output_dir: Optional[str] = None,
    ) -> Dict:
        """
        Run prediction on all patches from a slide.
        
        Args:
            slide_dir: Directory containing slide patches (organized by class or flat)
            level: Pyramid level to use
            output_dir: Optional directory to save results
            
        Returns:
            Results dict with predictions and statistics
        """
        slide_dir = Path(slide_dir)
        slide_id = slide_dir.name
        
        print(f"\nProcessing slide: {slide_id}")
        
        # Find all patch images
        patch_paths = []
        
        # Check for class-organized structure
        class_dirs = ["pni", "tumor", "nerve", "benign", "PNI", "Tumor", "Nerve", "Benign"]
        for class_dir in class_dirs:
            class_path = slide_dir / class_dir
            if class_path.exists():
                for ext in ["*.png", "*.jpg", "*.tif", "*.tiff"]:
                    patch_paths.extend([str(p) for p in class_path.glob(f"**/{ext}")])
        
        # If no class structure, look for flat patches
        if not patch_paths:
            for ext in ["*.png", "*.jpg", "*.tif", "*.tiff"]:
                patch_paths.extend([str(p) for p in slide_dir.glob(f"**/{ext}")])
        
        # Filter by level if specified
        if level is not None:
            level_str = f"level{level}" if "level" not in str(patch_paths[0] if patch_paths else "") else f"_{level}_"
            # This is a simple heuristic - adjust based on your naming convention
        
        if not patch_paths:
            return {"error": f"No patches found in {slide_dir}"}
        
        # Run prediction
        results = self.predict_patches(patch_paths)
        results["slide_id"] = slide_id
        results["slide_dir"] = str(slide_dir)
        
        # Save results if output_dir provided
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            output_file = output_dir / f"{slide_id}_predictions.json"
            with open(output_file, "w") as f:
                json.dump(results, f, indent=2)
            print(f"Results saved to: {output_file}")
        
        return results


def compute_per_slide_results(results: Dict, patch_paths: List[str]) -> Dict:
    """Compute per-slide statistics from patch predictions."""
    slide_stats = defaultdict(lambda: {
        "total_patches": 0,
        "stage1_candidates": 0,
        "final_pni": 0,
        "pni_patches": [],
        "ground_truth": {"pni": 0, "tumor": 0, "nerve": 0, "benign": 0},
    })
    
    final_pni = results["final_predictions"]["is_pni"]
    stage1_probs = results["stage1_results"]["pni_probabilities"]
    stage1_threshold = results["thresholds"]["stage1"]
    
    for i, path in enumerate(patch_paths):
        # Extract slide ID from path
        parts = Path(path).parts
        slide_id = None
        for j, part in enumerate(parts):
            if part.startswith(("Col_", "Pan_", "Pros_")):
                slide_id = part
                break
        
        if not slide_id:
            continue
        
        slide_stats[slide_id]["total_patches"] += 1
        
        # Check ground truth from path (class0=PNI, class1=tumor, etc.)
        if "class0" in path:
            slide_stats[slide_id]["ground_truth"]["pni"] += 1
        elif "class1" in path:
            slide_stats[slide_id]["ground_truth"]["tumor"] += 1
        elif "class2" in path:
            slide_stats[slide_id]["ground_truth"]["nerve"] += 1
        elif "class3" in path:
            slide_stats[slide_id]["ground_truth"]["benign"] += 1
        
        # Stage 1 candidate
        if stage1_probs[i] >= stage1_threshold:
            slide_stats[slide_id]["stage1_candidates"] += 1
        
        # Final PNI prediction
        if final_pni[i]:
            slide_stats[slide_id]["final_pni"] += 1
            slide_stats[slide_id]["pni_patches"].append(path)
    
    # Convert to regular dict and compute metrics
    output = {}
    for slide_id, stats in slide_stats.items():
        gt_pni = stats["ground_truth"]["pni"]
        pred_pni = stats["final_pni"]
        
        # Compute simple metrics
        output[slide_id] = {
            "total_patches": stats["total_patches"],
            "stage1_candidates": stats["stage1_candidates"],
            "final_pni_predictions": pred_pni,
            "ground_truth_pni": gt_pni,
            "ground_truth": stats["ground_truth"],
            "pni_patch_paths": stats["pni_patches"][:10],  # First 10 for brevity
            "has_true_pni": gt_pni > 0,
            "detected_pni": pred_pni > 0,
        }
    
    # Summary
    summary = {
        "total_slides": len(output),
        "slides_with_true_pni": sum(1 for s in output.values() if s["has_true_pni"]),
        "slides_with_detected_pni": sum(1 for s in output.values() if s["detected_pni"]),
        "total_true_pni_patches": sum(s["ground_truth_pni"] for s in output.values()),
        "total_predicted_pni_patches": sum(s["final_pni_predictions"] for s in output.values()),
    }
    
    return {"summary": summary, "per_slide": output}


def main():
    parser = argparse.ArgumentParser(description="Two-Stage Virchow2 PNI Detection Pipeline")
    
    # Model paths
    parser.add_argument("--stage1_model", type=str, required=True,
                        help="Path to Stage 1 model checkpoint (4-class)")
    parser.add_argument("--stage2_model", type=str, required=True,
                        help="Path to Stage 2 model checkpoint (binary)")
    parser.add_argument("--stage1_config", type=str, default=None,
                        help="Path to Stage 1 config (optional)")
    parser.add_argument("--stage2_config", type=str, default=None,
                        help="Path to Stage 2 config (optional)")
    
    # Input
    parser.add_argument("--input_dir", type=str, default=None,
                        help="Directory containing patches to process")
    parser.add_argument("--slide_dir", type=str, default=None,
                        help="Directory of a single slide to process")
    parser.add_argument("--patch_list", type=str, default=None,
                        help="Text file with list of patch paths")
    parser.add_argument("--test_split", type=str, default=None,
                        help="JSON file with test slide IDs (only process these slides)")
    parser.add_argument("--data_roots", type=str, nargs="+", default=None,
                        help="List of data root directories to search for test slides")
    
    # Output
    parser.add_argument("--output_dir", type=str, default="inference_results",
                        help="Output directory for results")
    
    # Thresholds
    parser.add_argument("--stage1_threshold", type=float, default=0.3,
                        help="Stage 1 PNI probability threshold (lower = more sensitive)")
    parser.add_argument("--stage2_threshold", type=float, default=0.5,
                        help="Stage 2 PNI probability threshold")
    
    # Processing
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Batch size for inference (larger = faster)")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="Number of data loading workers")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use (cuda or cpu)")
    parser.add_argument("--no_fp16", action="store_true",
                        help="Disable FP16 mixed precision")
    parser.add_argument("--compile", action="store_true",
                        help="Use torch.compile for faster inference")
    
    args = parser.parse_args()
    
    # Validate input
    if not any([args.input_dir, args.slide_dir, args.patch_list, args.test_split]):
        parser.error("Must provide one of: --input_dir, --slide_dir, --patch_list, or --test_split")
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load models
    print("\nLoading Stage 1 model (4-class)...")
    stage1_model = load_model(
        args.stage1_model,
        args.stage1_config,
        num_classes=4,
        device=device,
    )
    
    print("\nLoading Stage 2 model (binary)...")
    stage2_model = load_model(
        args.stage2_model,
        args.stage2_config,
        num_classes=2,
        device=device,
    )
    
    # Create pipeline
    pipeline = TwoStagePipeline(
        stage1_model=stage1_model,
        stage2_model=stage2_model,
        device=device,
        stage1_threshold=args.stage1_threshold,
        stage2_threshold=args.stage2_threshold,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_fp16=not args.no_fp16,
        use_compile=args.compile,
    )
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Run inference
    if args.test_split:
        # Process only test slides from the split file
        with open(args.test_split, "r") as f:
            test_data = json.load(f)
        test_slides = test_data.get("test_wsis", [])
        
        print(f"\nProcessing {len(test_slides)} test slides from: {args.test_split}")
        
        # Default data roots if not provided via --data_roots argument
        # These paths assume the standard Docker layout (/data mounted from host)
        data_roots = args.data_roots or [
            "/data/paip_train/patches",
            "/data/validtest/patches",
            "/data/wisepaip_train/patches",
        ]
        
        # Find all patches from test slides
        patch_paths = []
        found_slides = []
        
        for slide_id in test_slides:
            slide_found = False
            for data_root in data_roots:
                slide_path = Path(data_root) / slide_id
                if slide_path.exists():
                    slide_found = True
                    found_slides.append(slide_id)
                    # Find all patches in this slide
                    for ext in ["*.png", "*.jpg"]:
                        patch_paths.extend([str(p) for p in slide_path.glob(f"**/img/{ext}")])
                    break
            if not slide_found:
                print(f"  Warning: Slide {slide_id} not found in any data root")
        
        print(f"  Found {len(found_slides)}/{len(test_slides)} slides")
        print(f"  Total patches: {len(patch_paths)}")
        
        if not patch_paths:
            print("No patches found!")
            return
        
        # Run prediction
        results = pipeline.predict_patches(patch_paths, return_stage1_all=True)
        results["test_slides"] = found_slides
        results["test_split_file"] = args.test_split
        
        # Save results
        output_file = output_dir / "test_predictions.json"
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")
        
        # Also save per-slide results
        slide_results = compute_per_slide_results(results, patch_paths)
        slide_output = output_dir / "test_per_slide_results.json"
        with open(slide_output, "w") as f:
            json.dump(slide_results, f, indent=2)
        print(f"Per-slide results saved to: {slide_output}")
        
    elif args.slide_dir:
        # Process single slide
        results = pipeline.predict_slide(
            args.slide_dir,
            output_dir=output_dir,
        )
        
    elif args.patch_list:
        # Process patches from list
        with open(args.patch_list, "r") as f:
            patch_paths = [line.strip() for line in f if line.strip()]
        
        results = pipeline.predict_patches(patch_paths)
        
        # Save results
        output_file = output_dir / "predictions.json"
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")
        
    elif args.input_dir:
        # Process all patches in directory
        input_dir = Path(args.input_dir)
        
        # Find all patch images
        patch_paths = []
        for ext in ["*.png", "*.jpg", "*.tif", "*.tiff"]:
            patch_paths.extend([str(p) for p in input_dir.glob(f"**/{ext}")])
        
        if not patch_paths:
            print(f"No patches found in {input_dir}")
            return
        
        results = pipeline.predict_patches(patch_paths)
        
        # Save results
        output_file = output_dir / "predictions.json"
        with open(output_file, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {output_file}")
    
    # Print summary
    if "statistics" in results:
        stats = results["statistics"]
        print(f"\n{'='*60}")
        print("Summary")
        print(f"{'='*60}")
        print(f"Total patches processed: {stats['total_patches']}")
        print(f"Stage 1 PNI candidates: {stats['stage1_candidates']} ({100*stats['stage1_candidate_rate']:.2f}%)")
        print(f"Final PNI predictions: {stats['final_pni_count']} ({100*stats['final_pni_rate']:.4f}%)")
        print(f"False positives filtered: {stats['false_positive_reduction']}")
        print(f"{'='*60}")


if __name__ == "__main__":
    main()
