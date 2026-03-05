#!/usr/bin/env python3
"""
Main inference script for patch classification on whole slide images.

Generates:
- GeoJSON annotations for QuPath (per-class and multi-threshold)
- Activation maps for interpretability
- Raw predictions CSV for offline analysis
- Summary statistics

Usage:
    python inference.py --wsi /path/to/slide.svs --checkpoint /path/to/model.pth --output /output/dir
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import List, Optional, Dict, Tuple
from datetime import datetime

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
from inference.activation_maps import ActivationMapGenerator
from inference.geojson_exporter import QuPathGeoJSONExporter


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Run inference on whole slide images",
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
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint (.pth file)",
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output directory for results",
    )
    
    # Extraction parameters
    parser.add_argument(
        "--level",
        type=int,
        default=0,
        help="Pyramid level for extraction (0=full res best for PNI, 1=4x faster)",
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
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.3, 0.5, 0.7, 0.9],
        help="Confidence thresholds for GeoJSON export",
    )
    parser.add_argument(
        "--export_per_class",
        action="store_true",
        default=True,
        help="Export separate GeoJSON per class",
    )
    parser.add_argument(
        "--generate_heatmaps",
        action="store_true",
        help="Generate activation maps for each patch",
    )
    parser.add_argument(
        "--heatmap_classes",
        type=str,
        nargs="+",
        default=None,
        help="Classes to generate heatmaps for (default: all)",
    )
    parser.add_argument(
        "--save_activation_maps",
        action="store_true",
        help="Save individual activation map images",
    )
    
    return parser.parse_args()


class WSIInferenceEngine:
    """
    Engine for running inference on whole slide images.
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda",
        use_amp: bool = True,
    ):
        """
        Initialize inference engine.
        
        Args:
            checkpoint_path: Path to model checkpoint
            device: Device for inference
            use_amp: Use automatic mixed precision
        """
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_amp = use_amp and self.device.type == "cuda"
        
        logger.info(f"Loading model from {checkpoint_path}")
        
        # Load model
        self.model, self.config = load_model_from_checkpoint(
            checkpoint_path,
            device=str(self.device),
        )
        
        # Get class info
        self.class_names = self.config["_inference"]["class_names"]
        self.num_classes = self.config["_inference"]["num_classes"]
        self.model_name = self.config["_inference"]["model_name"]
        
        logger.info(f"Model: {self.model_name}")
        logger.info(f"Classes: {self.class_names}")
        
        # Create transform
        self.transform = create_inference_transform(self.config)
        
        # Create activation map generator
        if self.use_amp:
            self.activation_generator = None  # Initialize on demand
        else:
            self.activation_generator = ActivationMapGenerator(
                self.model,
                self.model_name,
            )
    
    def _get_activation_generator(self):
        """Get or create activation map generator."""
        if self.activation_generator is None:
            self.activation_generator = ActivationMapGenerator(
                self.model,
                self.model_name,
            )
        return self.activation_generator
    
    @torch.no_grad()
    def predict_batch(
        self,
        patches: List[np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run inference on a batch of patches.
        
        Args:
            patches: List of RGB patches as numpy arrays
            
        Returns:
            Tuple of (predicted_classes, probabilities)
        """
        # Preprocess
        tensors = [self.transform(patch) for patch in patches]
        batch = torch.stack(tensors).to(self.device)
        
        # Inference
        if self.use_amp:
            with torch.cuda.amp.autocast():
                logits = self.model(batch)
        else:
            logits = self.model(batch)
        
        # Convert to probabilities
        probs = F.softmax(logits, dim=1).cpu().numpy()
        preds = probs.argmax(axis=1)
        
        return preds, probs
    
    def generate_activation_map(
        self,
        patch: np.ndarray,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate activation map for a single patch.
        
        Args:
            patch: RGB patch as numpy array
            target_class: Target class (uses predicted if None)
            
        Returns:
            Activation map as numpy array
        """
        generator = self._get_activation_generator()
        
        # Preprocess
        tensor = self.transform(patch).unsqueeze(0).to(self.device)
        
        # Generate activation map
        activation_map = generator.generate(tensor, target_class)
        
        return activation_map
    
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
        thresholds: List[float] = [0.3, 0.5, 0.7, 0.9],
        export_per_class: bool = True,
        generate_heatmaps: bool = False,
        save_activation_maps: bool = False,
        heatmap_classes: Optional[List[str]] = None,
    ) -> Dict:
        """
        Run complete inference pipeline on a WSI.
        
        Args:
            wsi_path: Path to WSI file
            output_dir: Output directory
            level: Extraction level
            patch_size: Patch size
            stride: Stride (default: patch_size)
            batch_size: Batch size
            filter_tissue: Skip background patches
            tissue_threshold: Minimum tissue fraction
            thresholds: Confidence thresholds for export
            export_per_class: Export separate GeoJSON per class
            generate_heatmaps: Generate activation maps
            save_activation_maps: Save activation map images
            heatmap_classes: Classes for heatmap generation
            
        Returns:
            Dict with result paths and statistics
        """
        logger.info(f"Processing: {wsi_path}")
        
        # Create output directory
        slide_id = os.path.splitext(os.path.basename(wsi_path))[0]
        slide_output_dir = os.path.join(output_dir, slide_id)
        os.makedirs(slide_output_dir, exist_ok=True)
        
        # Setup logging to file
        file_handler = logging.FileHandler(
            os.path.join(slide_output_dir, "inference.log")
        )
        file_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
        logger.addHandler(file_handler)
        
        try:
            # Initialize WSI processor
            with WSIProcessor(
                wsi_path,
                patch_size=patch_size,
                level=level,
                stride=stride,
                tissue_threshold=tissue_threshold,
            ) as processor:
                
                slide_info = processor.get_slide_info()
                logger.info(f"Slide dimensions: {slide_info['level0_dimensions']}")
                logger.info(f"Extraction level: {level}, downsample: {slide_info['downsample_factor']}")
                logger.info(f"Grid size: {slide_info['grid_size']}")
                
                # Initialize exporter
                exporter = QuPathGeoJSONExporter(
                    class_names=self.class_names,
                    thresholds=thresholds,
                )
                exporter.set_slide_info(slide_info)
                
                # Activation maps directory
                if save_activation_maps:
                    activation_dir = os.path.join(slide_output_dir, "activation_maps")
                    os.makedirs(activation_dir, exist_ok=True)
                
                # Collect patches in batches
                batch_patches = []
                batch_coords = []
                batch_images = []  # For activation maps
                
                total_patches = 0
                processed_patches = 0
                
                logger.info("Extracting and classifying patches...")
                
                # Progress bar
                pbar = tqdm(
                    processor.extract_patches(filter_tissue=filter_tissue),
                    total=processor.total_patches,
                    desc="Inference",
                )
                
                for patch, (x, y) in pbar:
                    batch_patches.append(patch)
                    batch_coords.append((x, y))
                    batch_images.append(patch.copy())
                    total_patches += 1
                    
                    # Process batch
                    if len(batch_patches) >= batch_size:
                        self._process_batch(
                            batch_patches,
                            batch_coords,
                            batch_images,
                            exporter,
                            processor,
                            generate_heatmaps,
                            save_activation_maps,
                            activation_dir if save_activation_maps else None,
                            heatmap_classes,
                        )
                        processed_patches += len(batch_patches)
                        pbar.set_postfix({"processed": processed_patches})
                        
                        batch_patches = []
                        batch_coords = []
                        batch_images = []
                
                # Process remaining patches
                if batch_patches:
                    self._process_batch(
                        batch_patches,
                        batch_coords,
                        batch_images,
                        exporter,
                        processor,
                        generate_heatmaps,
                        save_activation_maps,
                        activation_dir if save_activation_maps else None,
                        heatmap_classes,
                    )
                    processed_patches += len(batch_patches)
                
                logger.info(f"Processed {processed_patches} patches out of {total_patches} total")
                
                # Export results
                logger.info("Exporting results...")
                
                results = {
                    "slide_id": slide_id,
                    "wsi_path": wsi_path,
                    "output_dir": slide_output_dir,
                    "total_patches": total_patches,
                    "processed_patches": processed_patches,
                    "exports": {},
                }
                
                # Export multi-threshold GeoJSON
                threshold_results = exporter.export_multi_threshold(
                    slide_output_dir,
                    slide_id,
                    thresholds=thresholds,
                    by_class=export_per_class,
                )
                results["exports"]["geojson"] = threshold_results
                
                # Export raw predictions
                raw_csv_path = os.path.join(slide_output_dir, f"{slide_id}_raw_predictions.csv")
                exporter.export_raw_predictions(raw_csv_path)
                results["exports"]["raw_csv"] = raw_csv_path
                
                # Export summary
                summary_path = os.path.join(slide_output_dir, f"{slide_id}_summary.json")
                exporter.export_summary(summary_path)
                results["exports"]["summary"] = summary_path
                
                # Generate class probability heatmaps
                if generate_heatmaps:
                    heatmap_dir = os.path.join(slide_output_dir, "probability_heatmaps")
                    os.makedirs(heatmap_dir, exist_ok=True)
                    
                    for class_name in self.class_names:
                        heatmap_data = exporter.get_class_heatmap_data(
                            class_name,
                            slide_info["grid_size"],
                        )
                        
                        # Save as image
                        self._save_heatmap_image(
                            heatmap_data,
                            os.path.join(heatmap_dir, f"{slide_id}_{class_name}_heatmap.png"),
                            class_name,
                        )
                    
                    results["exports"]["heatmaps"] = heatmap_dir
                
                # Save results metadata
                results_path = os.path.join(slide_output_dir, "results.json")
                with open(results_path, 'w') as f:
                    # Convert paths to relative for portability
                    json.dump(results, f, indent=2, default=str)
                
                logger.info(f"Results saved to: {slide_output_dir}")
                
                return results
                
        finally:
            logger.removeHandler(file_handler)
            file_handler.close()
    
    def _process_batch(
        self,
        patches: List[np.ndarray],
        coords: List[Tuple[int, int]],
        images: List[np.ndarray],
        exporter: QuPathGeoJSONExporter,
        processor: WSIProcessor,
        generate_heatmaps: bool,
        save_activation_maps: bool,
        activation_dir: Optional[str],
        heatmap_classes: Optional[List[str]],
    ):
        """Process a batch of patches."""
        # Run inference
        preds, probs = self.predict_batch(patches)
        
        # Add predictions to exporter
        for i, ((x, y), pred_class, prob) in enumerate(zip(coords, preds, probs)):
            activation_path = None
            
            # Generate and save activation map
            if generate_heatmaps and save_activation_maps:
                class_name = self.class_names[pred_class]
                
                # Check if we should generate for this class
                if heatmap_classes is None or class_name in heatmap_classes:
                    try:
                        activation_map = self.generate_activation_map(
                            images[i],
                            target_class=pred_class,
                        )
                        
                        # Save
                        activation_path = os.path.join(
                            activation_dir,
                            f"x{x}_y{y}_{class_name}.png",
                        )
                        
                        generator = self._get_activation_generator()
                        generator.save_activation_map(
                            activation_map,
                            activation_path,
                            image=images[i],
                            include_overlay=True,
                        )
                    except Exception as e:
                        logger.warning(f"Failed to generate activation map: {e}")
            
            exporter.add_prediction(
                x=x,
                y=y,
                width=processor.patch_size_level0,
                height=processor.patch_size_level0,
                class_idx=pred_class,
                probabilities=prob,
                activation_map_path=activation_path,
            )
    
    def _save_heatmap_image(
        self,
        heatmap: np.ndarray,
        output_path: str,
        class_name: str,
    ):
        """Save probability heatmap as image."""
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 10))
        plt.imshow(heatmap, cmap='hot', vmin=0, vmax=1)
        plt.colorbar(label='Probability')
        plt.title(f'{class_name} Probability Heatmap')
        plt.xlabel('X (patches)')
        plt.ylabel('Y (patches)')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()


def main():
    """Main entry point."""
    args = parse_args()
    
    # Validate inputs
    if not os.path.exists(args.checkpoint):
        logger.error(f"Checkpoint not found: {args.checkpoint}")
        sys.exit(1)
    
    # Initialize engine
    engine = WSIInferenceEngine(
        checkpoint_path=args.checkpoint,
        device=args.device,
        use_amp=args.use_amp,
    )
    
    # Get list of WSIs to process
    wsi_path = Path(args.wsi)
    
    if wsi_path.is_file():
        wsi_files = [str(wsi_path)]
    elif wsi_path.is_dir():
        # Find all WSI files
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
                thresholds=args.thresholds,
                export_per_class=args.export_per_class,
                generate_heatmaps=args.generate_heatmaps,
                save_activation_maps=args.save_activation_maps,
                heatmap_classes=args.heatmap_classes,
            )
            all_results.append(result)
            
        except Exception as e:
            logger.error(f"Failed to process {wsi_file}: {e}")
            import traceback
            traceback.print_exc()
    
    # Save batch results
    if len(wsi_files) > 1:
        batch_results_path = os.path.join(args.output, "batch_results.json")
        with open(batch_results_path, 'w') as f:
            json.dump({
                "timestamp": datetime.now().isoformat(),
                "checkpoint": args.checkpoint,
                "results": all_results,
            }, f, indent=2, default=str)
        
        logger.info(f"Batch results saved to: {batch_results_path}")
    
    logger.info("Inference complete!")


if __name__ == "__main__":
    main()
