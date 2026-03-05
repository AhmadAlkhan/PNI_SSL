"""
EfficientNet-B3 model for PNI classification.

Efficient and effective baseline model using timm.
"""

from typing import Dict, List

import torch
import torch.nn as nn

try:
    import timm
except ImportError:
    raise ImportError("Please install timm: pip install timm")

from .base_model import BaseModel, ClassifierHead


class EfficientNetB3Model(BaseModel):
    """
    EfficientNet-B3 model for pathology classification.
    
    Uses pretrained weights from timm with a custom classifier head.
    """
    
    def __init__(self, config: Dict, num_classes: int = 4):
        """
        Args:
            config: Model configuration dict
            num_classes: Number of output classes
        """
        super().__init__(config, num_classes)
        
        # Model configuration
        model_config = config.get("model", {})
        classifier_config = model_config.get("classifier", {})
        
        model_id = model_config.get("model_id", "efficientnet_b3.ra2_in1k")
        drop_connect_rate = model_config.get("drop_connect_rate", 0.2)
        
        # Create backbone (without classifier)
        self.backbone = timm.create_model(
            model_id,
            pretrained=True,
            num_classes=0,  # Remove classifier
            drop_rate=0.0,
            drop_path_rate=drop_connect_rate,
        )
        
        # Get feature dimension
        self.feature_dim = self.backbone.num_features
        
        # Create classifier head
        self.classifier = ClassifierHead(
            in_features=self.feature_dim,
            num_classes=num_classes,
            hidden_dims=classifier_config.get("hidden_dims", [256]),
            dropout=classifier_config.get("dropout", 0.3),
            activation=classifier_config.get("activation", "silu"),
        )
        
        print(f"Created EfficientNet-B3: {model_id}")
        print(f"  Feature dim: {self.feature_dim}")
        print(f"  Classifier: {classifier_config}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        # Extract features
        features = self.backbone(x)
        
        # Classify
        logits = self.classifier(features)
        
        return logits
    
    def get_backbone_params(self) -> List[nn.Parameter]:
        """Get backbone parameters."""
        return list(self.backbone.parameters())
    
    def get_classifier_params(self) -> List[nn.Parameter]:
        """Get classifier parameters."""
        return list(self.classifier.parameters())
