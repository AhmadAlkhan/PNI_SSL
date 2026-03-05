"""
Class-balanced sampling strategies for handling imbalanced datasets.

Implements sampling strategies optimized for rare classes like PNI.
"""

import numpy as np
from typing import Iterator, Optional, Dict
from collections import defaultdict

import torch
from torch.utils.data import Sampler, Dataset, WeightedRandomSampler


class ClassBalancedSampler(Sampler):
    """
    Sampler that balances class representation in each batch.
    
    Strategies:
    - "instance_balanced": Standard weighted sampling by inverse class frequency
    - "class_balanced": Equal samples from each class
    - "sqrt_balanced": Square root of inverse frequency (softer balancing)
    - "progressive": Gradually increases minority class weight during training
    """
    
    def __init__(
        self,
        dataset: Dataset,
        strategy: str = "instance_balanced",
        oversample_config: Optional[Dict[str, float]] = None,
        num_samples: Optional[int] = None,
        replacement: bool = True,
    ):
        """
        Args:
            dataset: Dataset with class_counts attribute
            strategy: Balancing strategy
            oversample_config: Extra oversample factors per class
            num_samples: Number of samples per epoch (None = len(dataset))
            replacement: Whether to sample with replacement
        """
        self.dataset = dataset
        self.strategy = strategy
        self.oversample_config = oversample_config or {}
        self.num_samples = num_samples or len(dataset)
        self.replacement = replacement
        
        # Compute sample weights
        self.weights = self._compute_weights()
    
    def _compute_weights(self) -> torch.Tensor:
        """Compute per-sample weights based on strategy."""
        class_counts = self.dataset.class_counts
        num_classes = len(class_counts)
        
        # Compute base class weights
        counts = np.array([class_counts[i] for i in range(num_classes)])
        
        if self.strategy == "instance_balanced":
            # Inverse frequency
            class_weights = 1.0 / (counts + 1e-6)
            
        elif self.strategy == "class_balanced":
            # Equal weight for each class
            class_weights = np.ones(num_classes) / (counts + 1e-6)
            
        elif self.strategy == "sqrt_balanced":
            # Square root of inverse frequency (softer)
            class_weights = 1.0 / np.sqrt(counts + 1e-6)
            
        elif self.strategy == "effective_samples":
            # Effective number of samples (better for long-tailed)
            beta = 0.9999
            effective_num = (1.0 - np.power(beta, counts)) / (1.0 - beta)
            class_weights = 1.0 / (effective_num + 1e-6)
            
        elif self.strategy == "fixed":
            # Fixed weights - just use inverse frequency with oversample factors
            # The oversample_config provides the actual weights
            class_weights = 1.0 / (counts + 1e-6)
            
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        
        # Normalize
        class_weights = class_weights / class_weights.sum()
        
        # Apply extra oversample factors
        class_names = ["PNI", "tumor", "nerve", "benign"]
        for name, factor in self.oversample_config.items():
            if name in class_names:
                idx = class_names.index(name)
                class_weights[idx] *= factor
        
        # Re-normalize
        class_weights = class_weights / class_weights.sum()
        
        # Assign weights to samples
        sample_weights = np.zeros(len(self.dataset))
        for idx, sample in enumerate(self.dataset.samples):
            sample_weights[idx] = class_weights[sample["class_idx"]]
        
        return torch.DoubleTensor(sample_weights)
    
    def __iter__(self) -> Iterator[int]:
        """Generate sample indices."""
        indices = torch.multinomial(
            self.weights,
            self.num_samples,
            replacement=self.replacement,
        )
        return iter(indices.tolist())
    
    def __len__(self) -> int:
        return self.num_samples


class ProgressiveBalancedSampler(Sampler):
    """
    Sampler that progressively increases minority class weight during training.
    
    Starts with less aggressive balancing and gradually increases PNI weight.
    This helps prevent overfitting to the minority class early in training.
    """
    
    def __init__(
        self,
        dataset: Dataset,
        start_ratio: float = 0.3,
        end_ratio: float = 1.0,
        num_epochs: int = 100,
        num_samples: Optional[int] = None,
    ):
        """
        Args:
            dataset: Dataset with class_counts attribute
            start_ratio: Initial balancing ratio (0 = no balancing, 1 = full)
            end_ratio: Final balancing ratio
            num_epochs: Total number of epochs
            num_samples: Number of samples per epoch
        """
        self.dataset = dataset
        self.start_ratio = start_ratio
        self.end_ratio = end_ratio
        self.num_epochs = num_epochs
        self.num_samples = num_samples or len(dataset)
        
        self.current_epoch = 0
        
        # Compute base weights
        self._compute_base_weights()
    
    def _compute_base_weights(self):
        """Compute uniform and balanced weights."""
        class_counts = self.dataset.class_counts
        num_classes = len(class_counts)
        
        # Uniform weights
        self.uniform_weights = np.ones(len(self.dataset)) / len(self.dataset)
        
        # Balanced weights
        counts = np.array([class_counts[i] for i in range(num_classes)])
        class_weights = 1.0 / (counts + 1e-6)
        class_weights = class_weights / class_weights.sum()
        
        self.balanced_weights = np.zeros(len(self.dataset))
        for idx, sample in enumerate(self.dataset.samples):
            self.balanced_weights[idx] = class_weights[sample["class_idx"]]
        self.balanced_weights = self.balanced_weights / self.balanced_weights.sum()
    
    def set_epoch(self, epoch: int):
        """Set current epoch for progressive scheduling."""
        self.current_epoch = epoch
    
    def _get_current_weights(self) -> torch.Tensor:
        """Get weights for current epoch."""
        # Linear interpolation between uniform and balanced
        progress = min(1.0, self.current_epoch / self.num_epochs)
        ratio = self.start_ratio + (self.end_ratio - self.start_ratio) * progress
        
        weights = (1 - ratio) * self.uniform_weights + ratio * self.balanced_weights
        return torch.DoubleTensor(weights)
    
    def __iter__(self) -> Iterator[int]:
        """Generate sample indices."""
        weights = self._get_current_weights()
        indices = torch.multinomial(
            weights,
            self.num_samples,
            replacement=True,
        )
        return iter(indices.tolist())
    
    def __len__(self) -> int:
        return self.num_samples


def get_sampler(
    dataset: Dataset,
    config: Dict,
    num_samples: Optional[int] = None,
    num_epochs: int = 50,
) -> Sampler:
    """
    Factory function to create appropriate sampler based on config.
    
    Args:
        dataset: Dataset with class information
        config: Configuration dict with balancing settings
        num_samples: Number of samples per epoch
        num_epochs: Total number of epochs (for progressive sampler)
        
    Returns:
        Sampler instance
    """
    balancing_config = config.get("balancing", {})
    strategy = balancing_config.get("strategy", "effective_samples")
    
    oversample_config = {}
    if balancing_config.get("oversample_minority", False):
        factors = balancing_config.get("oversample_factor", {})
        for class_name, factor in factors.items():
            oversample_config[class_name] = factor
    
    # Use progressive sampler if specified
    if strategy == "progressive":
        return ProgressiveBalancedSampler(
            dataset=dataset,
            start_ratio=balancing_config.get("start_ratio", 0.3),
            end_ratio=balancing_config.get("end_ratio", 1.0),
            num_epochs=num_epochs,
            num_samples=num_samples,
        )
    
    return ClassBalancedSampler(
        dataset=dataset,
        strategy=strategy,
        oversample_config=oversample_config,
        num_samples=num_samples,
    )
