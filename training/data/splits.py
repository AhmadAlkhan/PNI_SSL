"""
Data split management for train/val/test partitioning.

Ensures consistent holdout test set across all model benchmarks.
"""

import os
import json
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict


class DataSplitter:
    """
    Manages data splits for training, validation, and testing.
    
    Key features:
    - Consistent holdout test set from config file
    - Stratified train/val split by organ type
    - Supports multiple dataset sources
    """
    
    def __init__(
        self,
        test_split_file: str,
        paip_train_root: str,
        wisepaip_root: str,
        validtest_root: Optional[str] = None,
        val_ratio: float = 0.15,
        seed: int = 42,
    ):
        """
        Args:
            test_split_file: Path to JSON with test slide IDs
            paip_train_root: Path to PAIP train patches
            wisepaip_root: Path to WisePAIP patches
            validtest_root: Path to validtest patches (optional)
            val_ratio: Fraction of training data for validation
            seed: Random seed for reproducibility
        """
        self.paip_train_root = paip_train_root
        self.wisepaip_root = wisepaip_root
        self.validtest_root = validtest_root
        self.val_ratio = val_ratio
        self.seed = seed
        
        # Load test split
        with open(test_split_file, "r") as f:
            test_config = json.load(f)
        self.test_wsis = set(test_config["test_wsis"])
        
        # Discover all available slides
        self.available_slides = self._discover_slides()
        
        # Create splits
        self._create_splits()
    
    def _discover_slides(self) -> Dict[str, List[str]]:
        """Discover all available slide IDs from each dataset."""
        slides = {
            "paip_train": [],
            "wisepaip": [],
            "validtest": [],
        }
        
        # PAIP train slides
        paip_path = Path(self.paip_train_root)
        if paip_path.exists():
            for slide_dir in paip_path.iterdir():
                if slide_dir.is_dir():
                    slides["paip_train"].append(slide_dir.name)
        
        # WisePAIP slides
        wisepaip_path = Path(self.wisepaip_root)
        if wisepaip_path.exists():
            for slide_dir in wisepaip_path.iterdir():
                if slide_dir.is_dir():
                    slides["wisepaip"].append(slide_dir.name)
        
        # ValidTest slides
        if self.validtest_root:
            validtest_path = Path(self.validtest_root)
            if validtest_path.exists():
                for slide_dir in validtest_path.iterdir():
                    if slide_dir.is_dir():
                        slides["validtest"].append(slide_dir.name)
        
        return slides
    
    def _get_organ(self, slide_id: str) -> str:
        """Extract organ type from slide ID."""
        if slide_id.startswith("Col"):
            return "colon"
        elif slide_id.startswith("Pan"):
            return "pancreas"
        elif slide_id.startswith("Pros"):
            return "prostate"
        elif slide_id.startswith("Bil"):
            return "biliary"
        else:
            return "unknown"
    
    def _create_splits(self):
        """Create train/val/test splits."""
        random.seed(self.seed)
        
        # Collect all training slides (excluding test set)
        train_candidates = []
        
        # PAIP train slides (excluding test)
        for slide_id in self.available_slides["paip_train"]:
            if slide_id not in self.test_wsis:
                train_candidates.append((slide_id, "paip_train"))
        
        # WisePAIP slides (all go to training, different naming convention)
        for slide_id in self.available_slides["wisepaip"]:
            # WisePAIP slides have different IDs (Pan_0051, etc.) - not in test set
            train_candidates.append((slide_id, "wisepaip"))
        
        # ValidTest slides (all go to training - they have different naming)
        for slide_id in self.available_slides["validtest"]:
            train_candidates.append((slide_id, "validtest"))
        
        # Group by organ for stratified split
        organ_slides = defaultdict(list)
        for slide_id, source in train_candidates:
            organ = self._get_organ(slide_id)
            organ_slides[organ].append((slide_id, source))
        
        # Stratified split
        self.train_slides = []
        self.val_slides = []
        
        for organ, slides in organ_slides.items():
            random.shuffle(slides)
            n_val = max(1, int(len(slides) * self.val_ratio))
            
            self.val_slides.extend(slides[:n_val])
            self.train_slides.extend(slides[n_val:])
        
        # Test slides (from PAIP train, in test set)
        self.test_slides = []
        for slide_id in self.available_slides["paip_train"]:
            if slide_id in self.test_wsis:
                self.test_slides.append((slide_id, "paip_train"))
        
        # Print summary
        print(f"\nData Split Summary:")
        print(f"  Train slides: {len(self.train_slides)}")
        print(f"  Val slides: {len(self.val_slides)}")
        print(f"  Test slides: {len(self.test_slides)}")
        print(f"  Total: {len(self.train_slides) + len(self.val_slides) + len(self.test_slides)}")
    
    def get_train_slide_ids(self) -> List[str]:
        """Get list of training slide IDs."""
        return [slide_id for slide_id, _ in self.train_slides]
    
    def get_val_slide_ids(self) -> List[str]:
        """Get list of validation slide IDs."""
        return [slide_id for slide_id, _ in self.val_slides]
    
    def get_test_slide_ids(self) -> List[str]:
        """Get list of test slide IDs."""
        return [slide_id for slide_id, _ in self.test_slides]
    
    def get_train_roots(self) -> List[str]:
        """Get dataset roots needed for training data."""
        roots = set()
        for _, source in self.train_slides:
            if source == "paip_train":
                roots.add(self.paip_train_root)
            elif source == "wisepaip":
                roots.add(self.wisepaip_root)
            elif source == "validtest" and self.validtest_root:
                roots.add(self.validtest_root)
        return list(roots)
    
    def get_val_roots(self) -> List[str]:
        """Get dataset roots needed for validation data."""
        roots = set()
        for _, source in self.val_slides:
            if source == "paip_train":
                roots.add(self.paip_train_root)
            elif source == "wisepaip":
                roots.add(self.wisepaip_root)
            elif source == "validtest" and self.validtest_root:
                roots.add(self.validtest_root)
        return list(roots)
    
    def get_test_roots(self) -> List[str]:
        """Get dataset roots needed for test data."""
        roots = set()
        for _, source in self.test_slides:
            if source == "paip_train":
                roots.add(self.paip_train_root)
        return list(roots)
    
    def get_split_info(self) -> Dict:
        """Get detailed split information."""
        def count_by_organ(slides):
            counts = defaultdict(int)
            for slide_id, _ in slides:
                counts[self._get_organ(slide_id)] += 1
            return dict(counts)
        
        return {
            "train": {
                "count": len(self.train_slides),
                "by_organ": count_by_organ(self.train_slides),
                "slide_ids": self.get_train_slide_ids(),
            },
            "val": {
                "count": len(self.val_slides),
                "by_organ": count_by_organ(self.val_slides),
                "slide_ids": self.get_val_slide_ids(),
            },
            "test": {
                "count": len(self.test_slides),
                "by_organ": count_by_organ(self.test_slides),
                "slide_ids": self.get_test_slide_ids(),
            },
        }
    
    def save_splits(self, output_path: str):
        """Save split information to JSON file."""
        split_info = self.get_split_info()
        split_info["seed"] = self.seed
        split_info["val_ratio"] = self.val_ratio
        
        with open(output_path, "w") as f:
            json.dump(split_info, f, indent=2)
        
        print(f"Saved split info to: {output_path}")
