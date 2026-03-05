"""
Universal model loader for inference from training checkpoints.
"""

import os
import json
from typing import Tuple, Dict, Optional

import torch
import torch.nn as nn

# Import model registry
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import get_model


def load_model_from_checkpoint(
    checkpoint_path: str,
    config_path: Optional[str] = None,
    device: str = "cuda",
    eval_mode: bool = True,
) -> Tuple[nn.Module, Dict]:
    """
    Load a trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to .pth checkpoint file
        config_path: Path to config.json (auto-detected if None)
        device: Device to load model on
        eval_mode: Set model to eval mode
        
    Returns:
        Tuple of (model, config_dict)
    """
    # Auto-detect config path
    if config_path is None:
        checkpoint_dir = os.path.dirname(checkpoint_path)
        config_path = os.path.join(checkpoint_dir, "config.json")
    
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config not found: {config_path}")
    
    # Load config
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Determine model type from checkpoint directory name or config
    model_name = _detect_model_name(checkpoint_path, config)
    
    # Get number of classes
    num_classes = config.get("classes", {}).get("num_classes", 4)
    class_names = config.get("classes", {}).get("names", ["PNI", "tumor", "nerve", "benign"])
    
    # Create model - pass full config (model class will extract what it needs)
    model = get_model(model_name, config=config, num_classes=num_classes)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Handle different checkpoint formats
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    
    # Load weights
    model.load_state_dict(state_dict, strict=True)
    
    # Move to device
    model = model.to(device)
    
    # Set eval mode
    if eval_mode:
        model.eval()
    
    # Add metadata to config
    config["_inference"] = {
        "model_name": model_name,
        "num_classes": num_classes,
        "class_names": class_names,
        "checkpoint_path": checkpoint_path,
        "device": device,
    }
    
    if "epoch" in checkpoint:
        config["_inference"]["checkpoint_epoch"] = checkpoint["epoch"]
    if "metrics" in checkpoint:
        config["_inference"]["checkpoint_metrics"] = checkpoint["metrics"]
    
    return model, config


def _detect_model_name(checkpoint_path: str, config: Dict) -> str:
    """
    Detect model name from checkpoint path or config.
    
    Args:
        checkpoint_path: Path to checkpoint
        config: Loaded config dict
        
    Returns:
        Model name string
    """
    # Check config first
    if "model" in config and "name" in config["model"]:
        return config["model"]["name"]
    
    # Try to detect from path
    path_lower = checkpoint_path.lower()
    
    if "virchow" in path_lower:
        return "virchow2"
    elif "convnext" in path_lower:
        return "convnextv2"
    elif "efficientnet" in path_lower:
        if "b0" in path_lower:
            return "efficientnet_b0"
        elif "b1" in path_lower:
            return "efficientnet_b1"
        elif "b2" in path_lower:
            return "efficientnet_b2"
        elif "b3" in path_lower:
            return "efficientnet_b3"
        else:
            return "efficientnet_b3"  # Default
    
    # Check directory name
    dir_name = os.path.basename(os.path.dirname(checkpoint_path))
    
    if "virchow" in dir_name.lower():
        return "virchow2"
    elif "convnext" in dir_name.lower():
        return "convnextv2"
    elif "efficientnet" in dir_name.lower():
        # Extract variant from name like "efficientnet_b3_20260111"
        parts = dir_name.split("_")
        for i, part in enumerate(parts):
            if part == "efficientnet" and i + 1 < len(parts):
                return f"efficientnet_{parts[i+1]}"
        return "efficientnet_b3"
    
    raise ValueError(
        f"Could not detect model name from path: {checkpoint_path}. "
        "Please ensure config.json contains 'model.name'"
    )


def get_preprocessing_config(config: Dict) -> Dict:
    """
    Get preprocessing configuration for inference.
    
    Args:
        config: Model config dict
        
    Returns:
        Dict with mean, std, and input size
    """
    preprocessing = config.get("preprocessing", {})
    
    # Default ImageNet normalization
    mean = preprocessing.get("mean", [0.485, 0.456, 0.406])
    std = preprocessing.get("std", [0.229, 0.224, 0.225])
    
    # Patch size
    patch_size = config.get("data", {}).get("patch_size", 224)
    
    return {
        "mean": mean,
        "std": std,
        "patch_size": patch_size,
    }


def create_inference_transform(config: Dict):
    """
    Create preprocessing transform for inference.
    
    Args:
        config: Model config dict
        
    Returns:
        Callable transform
    """
    import torchvision.transforms as T
    
    preproc = get_preprocessing_config(config)
    
    transform = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=preproc["mean"], std=preproc["std"]),
    ])
    
    return transform
