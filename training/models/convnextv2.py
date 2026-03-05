"""
ConvNeXtV2 model for PNI classification.

Modern CNN architecture with competitive performance to ViTs.
"""

from typing import Dict, List

import torch
import torch.nn as nn

try:
    import timm
except ImportError:
    raise ImportError("Please install timm: pip install timm")

from .base_model import BaseModel, ClassifierHead


class ConvNeXtV2Model(BaseModel):
    """
    ConvNeXtV2 model for pathology classification.
    
    Uses pretrained weights from timm with a custom classifier head.
    Supports layer-wise learning rate decay.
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
        
        model_id = model_config.get("model_id", "convnextv2_base.fcmae_ft_in22k_in1k")
        drop_path_rate = model_config.get("drop_path_rate", 0.2)
        
        # Create backbone (without classifier)
        self.backbone = timm.create_model(
            model_id,
            pretrained=True,
            num_classes=0,  # Remove classifier
            drop_rate=0.0,
            drop_path_rate=drop_path_rate,
        )
        
        # Get feature dimension
        self.feature_dim = self.backbone.num_features
        
        # Create classifier head
        self.classifier = ClassifierHead(
            in_features=self.feature_dim,
            num_classes=num_classes,
            hidden_dims=classifier_config.get("hidden_dims", [512]),
            dropout=classifier_config.get("dropout", 0.2),
            activation=classifier_config.get("activation", "gelu"),
        )
        
        print(f"Created ConvNeXtV2: {model_id}")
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
    
    def get_layerwise_param_groups(
        self,
        lr: float,
        layer_decay: float = 0.8,
        weight_decay: float = 0.05,
    ) -> List[Dict]:
        """
        Get parameter groups with layer-wise learning rate decay.
        
        Earlier layers get lower LR, later layers get higher LR.
        
        Args:
            lr: Base learning rate
            layer_decay: Decay factor per layer
            weight_decay: Weight decay
            
        Returns:
            List of param group dicts
        """
        # Group parameters by stage/depth
        # ConvNeXtV2 has 4 stages (downsample_layers + stages)
        num_layers = 4 + 1  # 4 stages + classifier
        
        param_groups = []
        
        # Stem (earliest, lowest LR)
        stem_lr = lr * (layer_decay ** (num_layers - 1))
        stem_params = []
        for name, param in self.backbone.stem.named_parameters():
            stem_params.append(param)
        
        if stem_params:
            param_groups.append({
                "params": stem_params,
                "lr": stem_lr,
                "weight_decay": weight_decay,
                "name": "stem",
            })
        
        # Stages (progressive LR increase)
        for i, stage in enumerate(self.backbone.stages):
            stage_lr = lr * (layer_decay ** (num_layers - 2 - i))
            stage_params = list(stage.parameters())
            
            if stage_params:
                param_groups.append({
                    "params": stage_params,
                    "lr": stage_lr,
                    "weight_decay": weight_decay,
                    "name": f"stage_{i}",
                })
        
        # Norm layer
        if hasattr(self.backbone, "norm_pre"):
            norm_params = list(self.backbone.norm_pre.parameters())
            if norm_params:
                param_groups.append({
                    "params": norm_params,
                    "lr": lr * layer_decay,
                    "weight_decay": 0.0,  # No weight decay for norm
                    "name": "norm",
                })
        
        # Classifier (highest LR)
        param_groups.append({
            "params": list(self.classifier.parameters()),
            "lr": lr,
            "weight_decay": weight_decay,
            "name": "classifier",
        })
        
        return param_groups
