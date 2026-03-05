"""
Model registry for PNI classification.

Supported models:
- Virchow2: Foundation model from Paige AI (HuggingFace)
- ConvNeXtV2: Modern CNN architecture (timm)
- EfficientNet-B3: Efficient baseline (timm)
"""

from .base_model import BaseModel
from .efficientnet import EfficientNetB3Model
from .convnextv2 import ConvNeXtV2Model
from .virchow2 import Virchow2Model


# Model registry
MODEL_REGISTRY = {
    "efficientnet_b3": EfficientNetB3Model,
    "convnextv2": ConvNeXtV2Model,
    "virchow2": Virchow2Model,
}


def get_model(name: str, config: dict, num_classes: int = 4):
    """
    Factory function to create model by name.
    
    Args:
        name: Model name (must be in MODEL_REGISTRY)
        config: Model configuration dict
        num_classes: Number of output classes
        
    Returns:
        Model instance
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {name}. Available: {list(MODEL_REGISTRY.keys())}")
    
    model_class = MODEL_REGISTRY[name]
    return model_class(config=config, num_classes=num_classes)


def list_models():
    """List available model names."""
    return list(MODEL_REGISTRY.keys())


__all__ = [
    "BaseModel",
    "EfficientNetB3Model",
    "ConvNeXtV2Model",
    "Virchow2Model",
    "get_model",
    "list_models",
    "MODEL_REGISTRY",
]
