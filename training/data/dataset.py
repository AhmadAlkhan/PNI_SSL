"""
PatchDataset for PNI Classification Training

Loads patches from the hierarchical directory structure:
    <dataset_root>/<slide_id>/level{0,1}/class{0,1,2,3}/{img,mask}/

Classes:
    - class0: PNI (Perineural Invasion)
    - class1: tumor
    - class2: nerve
    - class3: benign
"""

import os
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Callable, Union
from collections import defaultdict

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


CLASS_NAMES = ["PNI", "tumor", "nerve", "benign"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASS_NAMES)}


class PatchDataset(Dataset):
    """
    Dataset for loading pathology patches with class labels.
    
    Supports:
    - Multiple dataset roots (PAIP train, WisePAIP, etc.)
    - Filtering by slide IDs (train/val/test splits)
    - Multiple pyramid levels (0, 1)
    - On-the-fly augmentation
    - Class-balanced sampling info
    - Capping patches per class to handle extreme imbalance
    """
    
    def __init__(
        self,
        roots: Union[str, List[str]],
        slide_ids: Optional[List[str]] = None,
        levels: List[int] = [0, 1],
        classes: List[int] = [0, 1, 2, 3],
        transform: Optional[Callable] = None,
        include_mask: bool = False,
        return_metadata: bool = False,
        max_patches_per_class: Optional[int] = None,
        cap_all_classes: bool = False,
        seed: int = 42,
    ):
        """
        Args:
            roots: Dataset root(s) containing slide directories
            slide_ids: List of slide IDs to include (None = all slides)
            levels: Pyramid levels to include [0, 1]
            classes: Class indices to include [0, 1, 2, 3]
            transform: Albumentations or torchvision transforms
            include_mask: Whether to load and return mask
            return_metadata: Whether to return patch metadata
            max_patches_per_class: Maximum patches per class (None = no limit)
            cap_all_classes: If True, cap ALL classes. If False, only cap majority (tumor, benign)
            seed: Random seed for reproducible subsampling
        """
        if isinstance(roots, str):
            roots = [roots]
        
        self.roots = roots
        self.slide_ids = set(slide_ids) if slide_ids else None
        self.levels = levels
        self.classes = classes
        self.transform = transform
        self.include_mask = include_mask
        self.return_metadata = return_metadata
        self.max_patches_per_class = max_patches_per_class
        self.cap_all_classes = cap_all_classes
        self.seed = seed
        
        # Build index of all patches
        self.samples = []
        self.class_counts = defaultdict(int)
        self.slide_to_indices = defaultdict(list)
        self._original_class_counts = defaultdict(int)  # Before capping
        
        self._build_index()
        
        print(f"PatchDataset initialized:")
        print(f"  Total samples: {len(self.samples)}")
        if self.max_patches_per_class:
            cap_mode = "all classes" if self.cap_all_classes else "majority classes only"
            print(f"  Original class distribution: {dict(self._original_class_counts)}")
            print(f"  Capped class distribution ({cap_mode}, max {self.max_patches_per_class}): {dict(self.class_counts)}")
        else:
            print(f"  Class distribution: {dict(self.class_counts)}")
    
    def _build_index(self):
        """Build index of all patch files with optional class capping."""
        import random
        
        # First pass: collect all samples per class
        samples_by_class = defaultdict(list)
        
        for root in self.roots:
            root_path = Path(root)
            if not root_path.exists():
                print(f"Warning: Root path does not exist: {root}")
                continue
            
            # Iterate through slide directories
            for slide_dir in sorted(root_path.iterdir()):
                if not slide_dir.is_dir():
                    continue
                
                slide_id = slide_dir.name
                
                # Check if slide should be included
                if self.slide_ids is not None and slide_id not in self.slide_ids:
                    continue
                
                # Iterate through levels
                for level in self.levels:
                    level_dir = slide_dir / f"level{level}"
                    if not level_dir.exists():
                        continue
                    
                    # Iterate through classes
                    for class_idx in self.classes:
                        class_dir = level_dir / f"class{class_idx}"
                        img_dir = class_dir / "img"
                        mask_dir = class_dir / "mask"
                        
                        if not img_dir.exists():
                            continue
                        
                        # Get all image files
                        for img_path in sorted(img_dir.glob("*.png")):
                            # Corresponding mask
                            mask_path = mask_dir / img_path.name.replace(".png", ".tiff")
                            
                            sample = {
                                "img_path": str(img_path),
                                "mask_path": str(mask_path) if mask_path.exists() else None,
                                "class_idx": class_idx,
                                "level": level,
                                "slide_id": slide_id,
                                "filename": img_path.name,
                            }
                            
                            samples_by_class[class_idx].append(sample)
        
        # Store original counts
        for class_idx, samples in samples_by_class.items():
            self._original_class_counts[class_idx] = len(samples)
        
        # Second pass: apply capping if needed
        rng = random.Random(self.seed)
        
        for class_idx in sorted(samples_by_class.keys()):
            class_samples = samples_by_class[class_idx]
            
            # Determine if this class should be capped
            should_cap = False
            if self.max_patches_per_class is not None and len(class_samples) > self.max_patches_per_class:
                if self.cap_all_classes:
                    # Cap ALL classes (useful for validation)
                    should_cap = True
                else:
                    # Only cap majority classes (tumor=1, benign=3)
                    should_cap = class_idx in [1, 3]
            
            if should_cap:
                # Shuffle and take first max_patches
                rng.shuffle(class_samples)
                class_samples = class_samples[:self.max_patches_per_class]
            
            # Add to final samples
            for sample in class_samples:
                idx = len(self.samples)
                self.samples.append(sample)
                self.class_counts[sample["class_idx"]] += 1
                self.slide_to_indices[sample["slide_id"]].append(idx)
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]
        
        # Load image
        img = Image.open(sample["img_path"]).convert("RGB")
        img = np.array(img)
        
        # Load mask if needed
        mask = None
        if self.include_mask and sample["mask_path"]:
            import tifffile
            mask = tifffile.imread(sample["mask_path"])
        
        # Apply transforms
        if self.transform is not None:
            if mask is not None:
                transformed = self.transform(image=img, mask=mask)
                img = transformed["image"]
                mask = transformed["mask"]
            else:
                transformed = self.transform(image=img)
                img = transformed["image"]
        
        # Convert to tensor if not already
        if not isinstance(img, torch.Tensor):
            img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        
        result = {
            "image": img,
            "label": sample["class_idx"],
        }
        
        if self.include_mask and mask is not None:
            if not isinstance(mask, torch.Tensor):
                mask = torch.from_numpy(mask).long()
            result["mask"] = mask
        
        if self.return_metadata:
            result["metadata"] = {
                "slide_id": sample["slide_id"],
                "level": sample["level"],
                "filename": sample["filename"],
            }
        
        return result
    
    def get_class_weights(self, method: str = "inverse_freq", beta: float = 0.9999) -> torch.Tensor:
        """
        Compute class weights for imbalanced learning.
        
        Args:
            method: 'inverse_freq', 'effective_samples', or 'sqrt_inverse'
            beta: Beta parameter for effective samples method
            
        Returns:
            Tensor of class weights
        """
        counts = np.array([self.class_counts[i] for i in range(len(CLASS_NAMES))])
        
        if method == "inverse_freq":
            weights = 1.0 / (counts + 1e-6)
            weights = weights / weights.sum() * len(weights)
            
        elif method == "effective_samples":
            # Effective number of samples: (1 - beta^n) / (1 - beta)
            effective_num = (1.0 - np.power(beta, counts)) / (1.0 - beta)
            weights = 1.0 / (effective_num + 1e-6)
            weights = weights / weights.sum() * len(weights)
            
        elif method == "sqrt_inverse":
            weights = 1.0 / np.sqrt(counts + 1e-6)
            weights = weights / weights.sum() * len(weights)
            
        else:
            raise ValueError(f"Unknown method: {method}")
        
        return torch.FloatTensor(weights)
    
    def get_sample_weights(self, oversample_config: Optional[Dict[str, float]] = None) -> np.ndarray:
        """
        Get per-sample weights for weighted random sampling.
        
        Args:
            oversample_config: Dict mapping class names to oversample factors
                              e.g., {"PNI": 3.0, "nerve": 2.0}
        
        Returns:
            Array of sample weights
        """
        if oversample_config is None:
            oversample_config = {}
        
        # Convert class names to indices
        oversample_factors = {}
        for name, factor in oversample_config.items():
            if name in CLASS_TO_IDX:
                oversample_factors[CLASS_TO_IDX[name]] = factor
        
        # Compute base weights (inverse frequency)
        counts = np.array([self.class_counts[i] for i in range(len(CLASS_NAMES))])
        class_weights = 1.0 / (counts + 1e-6)
        class_weights = class_weights / class_weights.sum()
        
        # Apply oversample factors
        for class_idx, factor in oversample_factors.items():
            class_weights[class_idx] *= factor
        
        # Assign weights to samples
        sample_weights = np.zeros(len(self.samples))
        for idx, sample in enumerate(self.samples):
            sample_weights[idx] = class_weights[sample["class_idx"]]
        
        return sample_weights
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get class distribution as dict with class names."""
        return {CLASS_NAMES[i]: self.class_counts[i] for i in range(len(CLASS_NAMES))}
    
    def get_slides(self) -> List[str]:
        """Get list of unique slide IDs in dataset."""
        return list(self.slide_to_indices.keys())
    
    def filter_by_slides(self, slide_ids: List[str]) -> "PatchDataset":
        """Create a new dataset filtered by slide IDs."""
        return PatchDataset(
            roots=self.roots,
            slide_ids=slide_ids,
            levels=self.levels,
            classes=self.classes,
            transform=self.transform,
            include_mask=self.include_mask,
            return_metadata=self.return_metadata,
            max_patches_per_class=self.max_patches_per_class,
            cap_all_classes=self.cap_all_classes,
            seed=self.seed,
        )


def collate_fn(batch: List[Dict]) -> Dict:
    """Custom collate function for DataLoader."""
    images = torch.stack([item["image"] for item in batch])
    labels = torch.tensor([item["label"] for item in batch], dtype=torch.long)
    
    result = {
        "image": images,
        "label": labels,
    }
    
    if "mask" in batch[0]:
        masks = torch.stack([item["mask"] for item in batch])
        result["mask"] = masks
    
    if "metadata" in batch[0]:
        result["metadata"] = [item["metadata"] for item in batch]
    
    return result
