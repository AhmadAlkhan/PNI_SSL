"""
Activation map generation for model interpretability.
Supports Grad-CAM for CNNs and Attention Rollout for Vision Transformers.
"""

import os
from typing import Optional, List, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for CNNs.
    
    Works with EfficientNet, ConvNeXt, and similar architectures.
    """
    
    def __init__(
        self,
        model: nn.Module,
        target_layer: Optional[nn.Module] = None,
        target_layer_name: Optional[str] = None,
    ):
        """
        Initialize Grad-CAM.
        
        Args:
            model: The CNN model
            target_layer: Target layer for CAM (typically last conv layer)
            target_layer_name: Name of target layer (alternative to target_layer)
        """
        self.model = model
        self.model.eval()
        
        # Find target layer
        if target_layer is not None:
            self.target_layer = target_layer
        elif target_layer_name is not None:
            self.target_layer = self._find_layer_by_name(target_layer_name)
        else:
            self.target_layer = self._find_last_conv_layer()
        
        # Storage for gradients and activations
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _find_layer_by_name(self, name: str) -> nn.Module:
        """Find layer by name."""
        for n, module in self.model.named_modules():
            if n == name:
                return module
        raise ValueError(f"Layer '{name}' not found in model")
    
    def _find_last_conv_layer(self) -> nn.Module:
        """Find the last convolutional layer in the model."""
        last_conv = None
        
        # For EfficientNet models
        if hasattr(self.model, 'backbone'):
            backbone = self.model.backbone
            for module in backbone.modules():
                if isinstance(module, nn.Conv2d):
                    last_conv = module
        else:
            for module in self.model.modules():
                if isinstance(module, nn.Conv2d):
                    last_conv = module
        
        if last_conv is None:
            raise ValueError("Could not find convolutional layer in model")
        
        return last_conv
    
    def _register_hooks(self):
        """Register forward and backward hooks."""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
    
    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
        normalize: bool = True,
    ) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class: Target class index (uses predicted class if None)
            normalize: Normalize output to [0, 1]
            
        Returns:
            Heatmap as numpy array (H, W)
        """
        # Ensure model is in eval mode
        self.model.eval()
        
        # Enable gradients
        input_tensor.requires_grad_(True)
        
        # Forward pass
        output = self.model(input_tensor)
        
        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass for target class
        self.model.zero_grad()
        target_score = output[0, target_class]
        target_score.backward()
        
        # Compute Grad-CAM
        # Global average pooling of gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        
        # Weighted combination of activations
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        
        # ReLU
        cam = F.relu(cam)
        
        # Resize to input size
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode='bilinear',
            align_corners=False
        )
        
        # Convert to numpy
        cam = cam.squeeze().cpu().numpy()
        
        # Normalize
        if normalize:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam


class AttentionRollout:
    """
    Attention Rollout for Vision Transformers.
    
    Aggregates attention across all transformer layers to visualize
    which parts of the image the model attends to.
    """
    
    def __init__(
        self,
        model: nn.Module,
        head_fusion: str = "mean",
        discard_ratio: float = 0.1,
    ):
        """
        Initialize Attention Rollout.
        
        Args:
            model: Vision Transformer model
            head_fusion: How to fuse attention heads ("mean", "max", "min")
            discard_ratio: Ratio of lowest attention to discard
        """
        self.model = model
        self.head_fusion = head_fusion
        self.discard_ratio = discard_ratio
        
        # Storage for attention weights
        self.attention_weights = []
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register hooks to capture attention weights."""
        def hook(module, input, output):
            # For standard attention: output is (attn_output, attn_weights)
            if isinstance(output, tuple) and len(output) > 1:
                attn = output[1]
                if attn is not None:
                    self.attention_weights.append(attn.detach())
        
        # Find attention layers
        for name, module in self.model.named_modules():
            if 'attn' in name.lower() and hasattr(module, 'forward'):
                # Try to hook into attention dropout or attention itself
                if 'drop' not in name.lower():
                    module.register_forward_hook(hook)
    
    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate attention rollout visualization.
        
        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class: Not used, kept for API compatibility
            
        Returns:
            Attention map as numpy array (H, W)
        """
        self.attention_weights = []
        self.model.eval()
        
        with torch.no_grad():
            output = self.model(input_tensor)
        
        if not self.attention_weights:
            # Fallback to gradient-based if no attention captured
            return self._gradient_fallback(input_tensor, target_class)
        
        # Process attention weights
        result = self._compute_rollout()
        
        # Get patch grid size (assuming square patches)
        num_patches = result.shape[-1] - 1  # Exclude CLS token
        grid_size = int(np.sqrt(num_patches))
        
        # Extract attention to patches (excluding CLS token)
        # Shape: (num_heads, 1 + num_patches, 1 + num_patches)
        # We want CLS token's attention to patches: [0, 1:]
        mask = result[0, 1:]  # Attention from CLS to patches
        
        # Reshape to grid
        mask = mask.reshape(grid_size, grid_size).cpu().numpy()
        
        # Resize to input size
        h, w = input_tensor.shape[2:]
        mask = np.array(Image.fromarray(mask).resize((w, h), Image.BILINEAR))
        
        # Normalize
        mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
        
        return mask
    
    def _compute_rollout(self) -> torch.Tensor:
        """Compute attention rollout across layers."""
        result = None
        
        for attention in self.attention_weights:
            # Fuse heads
            if self.head_fusion == "mean":
                attention = attention.mean(dim=1)
            elif self.head_fusion == "max":
                attention = attention.max(dim=1)[0]
            elif self.head_fusion == "min":
                attention = attention.min(dim=1)[0]
            
            # Add identity matrix (residual connection)
            attention = attention + torch.eye(attention.size(-1), device=attention.device)
            
            # Normalize
            attention = attention / attention.sum(dim=-1, keepdim=True)
            
            # Rollout
            if result is None:
                result = attention
            else:
                result = torch.matmul(attention, result)
        
        return result
    
    def _gradient_fallback(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Fallback to gradient-based visualization if attention not captured.
        """
        input_tensor = input_tensor.requires_grad_(True)
        
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        self.model.zero_grad()
        output[0, target_class].backward()
        
        # Gradient-based saliency
        gradients = input_tensor.grad.abs()
        saliency = gradients.mean(dim=1).squeeze().cpu().numpy()
        
        # Normalize
        saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
        
        return saliency


class ActivationMapGenerator:
    """
    Universal activation map generator supporting multiple architectures.
    """
    
    def __init__(
        self,
        model: nn.Module,
        model_type: str,
        target_layer: Optional[nn.Module] = None,
    ):
        """
        Initialize activation map generator.
        
        Args:
            model: The model
            model_type: Type of model ("efficientnet", "convnext", "virchow2", etc.)
            target_layer: Optional target layer for Grad-CAM
        """
        self.model = model
        self.model_type = model_type.lower()
        
        # Choose appropriate method
        if "virchow" in self.model_type or "vit" in self.model_type:
            self.generator = AttentionRollout(model)
            self.method = "attention_rollout"
        else:
            self.generator = GradCAM(model, target_layer=target_layer)
            self.method = "grad_cam"
    
    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate activation map.
        
        Args:
            input_tensor: Input image tensor (1, C, H, W)
            target_class: Target class for visualization
            
        Returns:
            Activation map as numpy array (H, W) in range [0, 1]
        """
        return self.generator.generate(input_tensor, target_class)
    
    def generate_overlay(
        self,
        image: np.ndarray,
        activation_map: np.ndarray,
        colormap: str = "jet",
        alpha: float = 0.5,
    ) -> np.ndarray:
        """
        Create overlay of activation map on original image.
        
        Args:
            image: Original RGB image (H, W, 3)
            activation_map: Activation map (H, W)
            colormap: Matplotlib colormap name
            alpha: Blend factor for overlay
            
        Returns:
            Overlay image (H, W, 3)
        """
        import matplotlib.pyplot as plt
        
        # Apply colormap
        cmap = plt.get_cmap(colormap)
        heatmap = cmap(activation_map)[:, :, :3]  # Remove alpha channel
        heatmap = (heatmap * 255).astype(np.uint8)
        
        # Resize heatmap to image size if needed
        if heatmap.shape[:2] != image.shape[:2]:
            heatmap = np.array(Image.fromarray(heatmap).resize(
                (image.shape[1], image.shape[0]),
                Image.BILINEAR
            ))
        
        # Blend
        overlay = (alpha * heatmap + (1 - alpha) * image).astype(np.uint8)
        
        return overlay
    
    def save_activation_map(
        self,
        activation_map: np.ndarray,
        output_path: str,
        image: Optional[np.ndarray] = None,
        include_overlay: bool = True,
    ):
        """
        Save activation map to file.
        
        Args:
            activation_map: Activation map (H, W)
            output_path: Output file path
            image: Original image for overlay
            include_overlay: Create overlay if image provided
        """
        import matplotlib.pyplot as plt
        
        if include_overlay and image is not None:
            overlay = self.generate_overlay(image, activation_map)
            Image.fromarray(overlay).save(output_path)
        else:
            # Save as heatmap
            plt.figure(figsize=(6, 6))
            plt.imshow(activation_map, cmap='jet')
            plt.colorbar()
            plt.axis('off')
            plt.tight_layout()
            plt.savefig(output_path, dpi=100, bbox_inches='tight', pad_inches=0)
            plt.close()
