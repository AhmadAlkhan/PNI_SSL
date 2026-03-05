"""
Base model class for PNI classification.

Provides common interface for all model implementations.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class BaseModel(nn.Module, ABC):
    """
    Abstract base class for classification models.
    
    All models must implement:
    - forward(): Forward pass
    - get_backbone_params(): Parameters for backbone (lower LR)
    - get_classifier_params(): Parameters for classifier head (higher LR)
    """
    
    def __init__(self, config: Dict, num_classes: int = 4):
        """
        Args:
            config: Model configuration dict
            num_classes: Number of output classes
        """
        super().__init__()
        self.config = config
        self.num_classes = num_classes
        self.model_name = config.get("name", "unknown")
    
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor [B, C, H, W]
            
        Returns:
            logits: Output logits [B, num_classes]
        """
        pass
    
    @abstractmethod
    def get_backbone_params(self) -> List[nn.Parameter]:
        """Get backbone parameters (for lower learning rate)."""
        pass
    
    @abstractmethod
    def get_classifier_params(self) -> List[nn.Parameter]:
        """Get classifier head parameters (for higher learning rate)."""
        pass
    
    def get_param_groups(self, lr: float, backbone_lr_mult: float = 0.1) -> List[Dict]:
        """
        Get parameter groups with differential learning rates.
        
        Args:
            lr: Base learning rate (for classifier)
            backbone_lr_mult: Multiplier for backbone LR
            
        Returns:
            List of param group dicts for optimizer
        """
        # Ensure lr and backbone_lr_mult are floats
        lr = float(lr)
        backbone_lr_mult = float(backbone_lr_mult)
        
        return [
            {
                "params": self.get_backbone_params(),
                "lr": float(lr * backbone_lr_mult),
                "name": "backbone",
            },
            {
                "params": self.get_classifier_params(),
                "lr": float(lr),
                "name": "classifier",
            },
        ]
    
    def freeze_backbone(self):
        """Freeze backbone parameters."""
        for param in self.get_backbone_params():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """Unfreeze backbone parameters."""
        for param in self.get_backbone_params():
            param.requires_grad = True
    
    def count_parameters(self) -> Dict[str, int]:
        """Count trainable and total parameters."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        backbone = sum(p.numel() for p in self.get_backbone_params())
        classifier = sum(p.numel() for p in self.get_classifier_params())
        
        return {
            "total": total,
            "trainable": trainable,
            "backbone": backbone,
            "classifier": classifier,
        }
    
    def __str__(self) -> str:
        param_counts = self.count_parameters()
        return (
            f"{self.__class__.__name__}(\n"
            f"  model_name={self.model_name},\n"
            f"  num_classes={self.num_classes},\n"
            f"  params: total={param_counts['total']:,}, "
            f"trainable={param_counts['trainable']:,}\n"
            f")"
        )


class ClassifierHead(nn.Module):
    """
    Configurable classifier head.
    
    Supports multiple hidden layers, dropout, and different activations.
    """
    
    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dims: Optional[List[int]] = None,
        dropout: float = 0.2,
        activation: str = "relu",
    ):
        """
        Args:
            in_features: Input feature dimension
            num_classes: Number of output classes
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout probability
            activation: Activation function name
        """
        super().__init__()
        
        self.in_features = in_features
        self.num_classes = num_classes
        
        # Activation function
        activations = {
            "relu": nn.ReLU,
            "gelu": nn.GELU,
            "silu": nn.SiLU,
            "leaky_relu": nn.LeakyReLU,
        }
        act_fn = activations.get(activation, nn.ReLU)
        
        # Build layers
        layers = []
        prev_dim = in_features
        
        if hidden_dims:
            for hidden_dim in hidden_dims:
                layers.extend([
                    nn.Linear(prev_dim, hidden_dim),
                    act_fn(),
                    nn.Dropout(dropout),
                ])
                prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.classifier = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)
