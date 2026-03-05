"""
GeoJSON exporter for QuPath integration.

Exports patch predictions as annotations compatible with QuPath import.
Supports multiple thresholds and per-class exports.
"""

import os
import json
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict
import numpy as np


class QuPathGeoJSONExporter:
    """
    Export predictions as GeoJSON for QuPath.
    
    Supports:
    - Per-class GeoJSON files
    - Multiple threshold exports
    - Probability storage for post-hoc analysis
    - Color-coded classifications
    """
    
    # QuPath-compatible class colors (RGB)
    DEFAULT_COLORS = {
        "PNI": [255, 0, 0],        # Red - high visibility for target class
        "tumor": [0, 180, 0],      # Green
        "nerve": [255, 200, 0],    # Yellow/Orange
        "benign": [100, 100, 255], # Blue
    }
    
    # Thresholds for multi-threshold export
    DEFAULT_THRESHOLDS = [0.3, 0.5, 0.7, 0.9]
    
    def __init__(
        self,
        class_names: List[str],
        colors: Optional[Dict[str, List[int]]] = None,
        thresholds: Optional[List[float]] = None,
    ):
        """
        Initialize exporter.
        
        Args:
            class_names: List of class names
            colors: Dict mapping class name to RGB color
            thresholds: List of confidence thresholds for export
        """
        self.class_names = class_names
        self.colors = colors or self.DEFAULT_COLORS
        self.thresholds = thresholds or self.DEFAULT_THRESHOLDS
        
        # Storage for predictions
        self.predictions: List[Dict] = []
        
        # Slide metadata
        self.slide_info: Dict = {}
    
    def set_slide_info(self, info: Dict):
        """Set slide metadata."""
        self.slide_info = info
    
    def add_prediction(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        class_idx: int,
        probabilities: np.ndarray,
        activation_map_path: Optional[str] = None,
    ):
        """
        Add a patch prediction.
        
        Args:
            x: X coordinate (level 0)
            y: Y coordinate (level 0)
            width: Patch width (level 0)
            height: Patch height (level 0)
            class_idx: Predicted class index
            probabilities: Class probabilities array
            activation_map_path: Optional path to activation map
        """
        class_name = self.class_names[class_idx]
        confidence = float(probabilities[class_idx])
        
        prediction = {
            "x": int(x),
            "y": int(y),
            "width": int(width),
            "height": int(height),
            "class_idx": int(class_idx),
            "class_name": class_name,
            "confidence": confidence,
            "probabilities": {
                name: float(prob) 
                for name, prob in zip(self.class_names, probabilities)
            },
        }
        
        if activation_map_path:
            prediction["activation_map"] = activation_map_path
        
        self.predictions.append(prediction)
    
    def _create_polygon_coords(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
    ) -> List[List[List[float]]]:
        """Create GeoJSON polygon coordinates."""
        return [[
            [x, y],
            [x + width, y],
            [x + width, y + height],
            [x, y + height],
            [x, y],  # Close polygon
        ]]
    
    def _create_feature(
        self,
        pred: Dict,
        include_all_probs: bool = True,
    ) -> Dict:
        """
        Create a GeoJSON feature from a prediction.
        
        Args:
            pred: Prediction dict
            include_all_probs: Include all class probabilities
            
        Returns:
            GeoJSON feature dict
        """
        class_name = pred["class_name"]
        color = self.colors.get(class_name, [128, 128, 128])
        
        properties = {
            "objectType": "annotation",
            "classification": {
                "name": class_name,
                "color": color,
            },
            "measurements": {
                "confidence": pred["confidence"],
            },
        }
        
        # Add all probabilities
        if include_all_probs:
            for name, prob in pred["probabilities"].items():
                properties["measurements"][f"prob_{name}"] = prob
        
        # Add activation map reference
        if "activation_map" in pred:
            properties["activation_map"] = pred["activation_map"]
        
        return {
            "type": "Feature",
            "geometry": {
                "type": "Polygon",
                "coordinates": self._create_polygon_coords(
                    pred["x"], pred["y"], pred["width"], pred["height"]
                ),
            },
            "properties": properties,
        }
    
    def _create_feature_collection(
        self,
        features: List[Dict],
    ) -> Dict:
        """Create GeoJSON FeatureCollection."""
        return {
            "type": "FeatureCollection",
            "features": features,
        }
    
    def export_all(
        self,
        output_dir: str,
        slide_id: str,
        threshold: float = 0.5,
    ) -> str:
        """
        Export all predictions to single GeoJSON.
        
        Args:
            output_dir: Output directory
            slide_id: Slide identifier
            threshold: Minimum confidence threshold
            
        Returns:
            Path to exported file
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Filter by threshold
        filtered = [p for p in self.predictions if p["confidence"] >= threshold]
        
        # Create features
        features = [self._create_feature(p) for p in filtered]
        
        # Create collection
        collection = self._create_feature_collection(features)
        
        # Save
        output_path = os.path.join(
            output_dir,
            f"{slide_id}_predictions_t{int(threshold*100)}.geojson"
        )
        
        with open(output_path, 'w') as f:
            json.dump(collection, f, indent=2)
        
        return output_path
    
    def export_by_class(
        self,
        output_dir: str,
        slide_id: str,
        threshold: float = 0.5,
    ) -> Dict[str, str]:
        """
        Export separate GeoJSON per class.
        
        Args:
            output_dir: Output directory
            slide_id: Slide identifier
            threshold: Minimum confidence threshold
            
        Returns:
            Dict mapping class name to output path
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Group predictions by class
        by_class = defaultdict(list)
        for pred in self.predictions:
            if pred["confidence"] >= threshold:
                by_class[pred["class_name"]].append(pred)
        
        # Export each class
        output_paths = {}
        
        for class_name in self.class_names:
            predictions = by_class.get(class_name, [])
            features = [self._create_feature(p) for p in predictions]
            
            collection = self._create_feature_collection(features)
            
            output_path = os.path.join(
                output_dir,
                f"{slide_id}_{class_name}_t{int(threshold*100)}.geojson"
            )
            
            with open(output_path, 'w') as f:
                json.dump(collection, f, indent=2)
            
            output_paths[class_name] = output_path
        
        return output_paths
    
    def export_multi_threshold(
        self,
        output_dir: str,
        slide_id: str,
        thresholds: Optional[List[float]] = None,
        by_class: bool = True,
    ) -> Dict[float, Any]:
        """
        Export at multiple thresholds for AUC assessment.
        
        Args:
            output_dir: Output directory
            slide_id: Slide identifier
            thresholds: List of thresholds (uses default if None)
            by_class: Also export per-class files
            
        Returns:
            Dict mapping threshold to output paths
        """
        thresholds = thresholds or self.thresholds
        results = {}
        
        for threshold in thresholds:
            threshold_dir = os.path.join(output_dir, f"threshold_{int(threshold*100)}")
            os.makedirs(threshold_dir, exist_ok=True)
            
            # Export all predictions
            all_path = self.export_all(threshold_dir, slide_id, threshold)
            
            result = {"all": all_path}
            
            # Export by class
            if by_class:
                class_paths = self.export_by_class(threshold_dir, slide_id, threshold)
                result["by_class"] = class_paths
            
            results[threshold] = result
        
        return results
    
    def export_raw_predictions(
        self,
        output_path: str,
    ):
        """
        Export raw predictions as CSV for offline analysis.
        
        Args:
            output_path: Output CSV path
        """
        import csv
        
        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Header
            header = ["x", "y", "width", "height", "predicted_class", "confidence"]
            header.extend([f"prob_{name}" for name in self.class_names])
            writer.writerow(header)
            
            # Data
            for pred in self.predictions:
                row = [
                    pred["x"],
                    pred["y"],
                    pred["width"],
                    pred["height"],
                    pred["class_name"],
                    pred["confidence"],
                ]
                row.extend([pred["probabilities"][name] for name in self.class_names])
                writer.writerow(row)
    
    def export_summary(
        self,
        output_path: str,
    ):
        """
        Export prediction summary statistics.
        
        Args:
            output_path: Output JSON path
        """
        # Count predictions by class and threshold
        summary = {
            "slide_info": self.slide_info,
            "total_patches": len(self.predictions),
            "class_distribution": {},
            "threshold_analysis": {},
        }
        
        # Class distribution
        for class_name in self.class_names:
            class_preds = [p for p in self.predictions if p["class_name"] == class_name]
            summary["class_distribution"][class_name] = {
                "count": len(class_preds),
                "mean_confidence": np.mean([p["confidence"] for p in class_preds]) if class_preds else 0,
                "std_confidence": np.std([p["confidence"] for p in class_preds]) if class_preds else 0,
            }
        
        # Threshold analysis
        for threshold in self.thresholds:
            summary["threshold_analysis"][str(threshold)] = {
                class_name: len([
                    p for p in self.predictions 
                    if p["class_name"] == class_name and p["confidence"] >= threshold
                ])
                for class_name in self.class_names
            }
        
        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)
    
    def get_class_heatmap_data(
        self,
        class_name: str,
        grid_size: Tuple[int, int],
    ) -> np.ndarray:
        """
        Get probability heatmap for a specific class.
        
        Args:
            class_name: Class to visualize
            grid_size: (cols, rows) of the patch grid
            
        Returns:
            2D array of probabilities
        """
        heatmap = np.zeros(grid_size[::-1])  # (rows, cols)
        
        # Get patch dimensions
        if not self.predictions:
            return heatmap
        
        first_pred = self.predictions[0]
        patch_width = first_pred["width"]
        patch_height = first_pred["height"]
        
        for pred in self.predictions:
            col = pred["x"] // patch_width
            row = pred["y"] // patch_height
            
            if 0 <= row < heatmap.shape[0] and 0 <= col < heatmap.shape[1]:
                heatmap[row, col] = pred["probabilities"].get(class_name, 0)
        
        return heatmap
    
    def clear(self):
        """Clear all predictions."""
        self.predictions = []
        self.slide_info = {}
