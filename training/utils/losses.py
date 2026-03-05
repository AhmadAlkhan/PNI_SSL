"""
Loss functions for handling class imbalance in PNI classification.

Includes:
- Focal Loss: Down-weights easy examples to focus on hard ones
- Class-Balanced Focal Loss: Combines focal loss with class-balanced weighting
- Label Smoothing Cross Entropy: Regularization to prevent overconfidence
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union
import numpy as np


class FocalLoss(nn.Module):
    """
    Focal Loss for handling class imbalance.
    
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    Where:
    - p_t is the probability of the correct class
    - gamma focuses on hard examples (higher = more focus on hard)
    - alpha is class weight
    
    Reference: "Focal Loss for Dense Object Detection" (Lin et al., 2017)
    """
    
    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[torch.Tensor] = None,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ):
        """
        Args:
            gamma: Focusing parameter (0 = CE, higher = more focus on hard examples)
            alpha: Class weights tensor [num_classes]
            reduction: 'mean', 'sum', or 'none'
            label_smoothing: Label smoothing factor
        """
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction
        self.label_smoothing = label_smoothing
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Predictions [batch_size, num_classes] (logits)
            targets: Ground truth [batch_size] (class indices)
            
        Returns:
            Loss value
        """
        # Apply label smoothing if specified
        num_classes = inputs.size(1)
        
        # Compute softmax probabilities
        p = F.softmax(inputs, dim=1)
        
        # Get probability of target class
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', label_smoothing=self.label_smoothing)
        p_t = torch.exp(-ce_loss)  # p_t = probability of correct class
        
        # Compute focal weight
        focal_weight = (1 - p_t) ** self.gamma
        
        # Apply alpha if provided
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_t = self.alpha[targets]
            focal_loss = alpha_t * focal_weight * ce_loss
        else:
            focal_loss = focal_weight * ce_loss
        
        # Apply reduction
        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


class ClassBalancedFocalLoss(nn.Module):
    """
    Class-Balanced Focal Loss.
    
    Combines the effective number of samples weighting with focal loss.
    
    The effective number of samples is: (1 - beta^n) / (1 - beta)
    where n is the number of samples and beta is typically 0.9999.
    
    Reference: "Class-Balanced Loss Based on Effective Number of Samples" (Cui et al., 2019)
    """
    
    def __init__(
        self,
        class_counts: torch.Tensor,
        beta: float = 0.9999,
        gamma: float = 2.0,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ):
        """
        Args:
            class_counts: Number of samples per class [num_classes]
            beta: Hyperparameter for effective number (0.9-0.9999)
            gamma: Focal loss focusing parameter
            reduction: 'mean', 'sum', or 'none'
            label_smoothing: Label smoothing factor
        """
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        
        # Compute effective number of samples
        effective_num = 1.0 - torch.pow(beta, class_counts)
        effective_num = effective_num / (1.0 - beta)
        
        # Compute class weights (inverse of effective number, normalized)
        weights = 1.0 / (effective_num + 1e-6)
        weights = weights / weights.sum() * len(weights)  # Normalize to sum = num_classes
        
        self.register_buffer('weights', weights)
        
        print(f"Class-Balanced Focal Loss initialized:")
        print(f"  Class counts: {class_counts.tolist()}")
        print(f"  Effective weights: {weights.tolist()}")
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Predictions [batch_size, num_classes] (logits)
            targets: Ground truth [batch_size] (class indices)
            
        Returns:
            Loss value
        """
        # Compute cross-entropy loss
        ce_loss = F.cross_entropy(
            inputs, targets, 
            reduction='none', 
            label_smoothing=self.label_smoothing
        )
        
        # Compute focal weight
        p_t = torch.exp(-ce_loss)
        focal_weight = (1 - p_t) ** self.gamma
        
        # Apply class-balanced weight
        cb_weight = self.weights[targets]
        
        # Combined loss
        loss = cb_weight * focal_weight * ce_loss
        
        # Apply reduction
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross-entropy with label smoothing.
    
    Smoother probability distribution helps prevent overconfidence
    and improves generalization.
    """
    
    def __init__(
        self,
        smoothing: float = 0.1,
        weight: Optional[torch.Tensor] = None,
        reduction: str = "mean",
    ):
        super().__init__()
        self.smoothing = smoothing
        self.weight = weight
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            inputs, targets,
            weight=self.weight,
            label_smoothing=self.smoothing,
            reduction=self.reduction,
        )


class PNIFocusedLoss(nn.Module):
    """
    Custom loss that gives extra attention to PNI class (class 0).
    
    Combines:
    1. Class-balanced focal loss for all classes
    2. Extra penalty for PNI false negatives (missing PNI is worse than false alarm)
    """
    
    def __init__(
        self,
        class_counts: torch.Tensor,
        beta: float = 0.9999,
        gamma: float = 2.0,
        pni_fn_penalty: float = 2.0,  # Extra penalty for PNI false negatives
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ):
        """
        Args:
            class_counts: Number of samples per class
            beta: Effective number beta
            gamma: Focal loss gamma
            pni_fn_penalty: Extra weight for PNI samples (to reduce false negatives)
            reduction: Reduction method
            label_smoothing: Label smoothing
        """
        super().__init__()
        self.gamma = gamma
        self.pni_fn_penalty = pni_fn_penalty
        self.reduction = reduction
        self.label_smoothing = label_smoothing
        
        # Compute effective number weights
        effective_num = 1.0 - torch.pow(beta, class_counts)
        effective_num = effective_num / (1.0 - beta)
        weights = 1.0 / (effective_num + 1e-6)
        weights = weights / weights.sum() * len(weights)
        
        # Extra weight for PNI class
        weights[0] *= pni_fn_penalty
        weights = weights / weights.sum() * len(weights)  # Re-normalize
        
        self.register_buffer('weights', weights)
        
        print(f"PNI-Focused Loss initialized:")
        print(f"  Weights (with PNI penalty {pni_fn_penalty}x): {weights.tolist()}")
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(
            inputs, targets,
            reduction='none',
            label_smoothing=self.label_smoothing,
        )
        
        p_t = torch.exp(-ce_loss)
        focal_weight = (1 - p_t) ** self.gamma
        cb_weight = self.weights[targets]
        
        loss = cb_weight * focal_weight * ce_loss
        
        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss


def get_loss_function(
    loss_type: str = "class_balanced_focal",
    class_counts: Optional[torch.Tensor] = None,
    class_weights: Optional[torch.Tensor] = None,
    gamma: float = 2.0,
    beta: float = 0.9999,
    pni_fn_penalty: float = 2.0,
    label_smoothing: float = 0.0,
    device: torch.device = None,
) -> nn.Module:
    """
    Factory function to create loss function.
    
    Args:
        loss_type: Type of loss function
            - 'cross_entropy': Standard CE with class weights
            - 'focal': Focal loss with class weights
            - 'class_balanced_focal': CB-Focal (recommended)
            - 'pni_focused': CB-Focal with extra PNI weight
        class_counts: Number of samples per class
        class_weights: Pre-computed class weights
        gamma: Focal loss focusing parameter
        beta: Effective number beta
        pni_fn_penalty: Extra PNI weight for pni_focused loss
        label_smoothing: Label smoothing factor
        device: Device to place tensors on
        
    Returns:
        Loss function module
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if loss_type == "cross_entropy":
        if class_weights is not None:
            return nn.CrossEntropyLoss(
                weight=class_weights.to(device),
                label_smoothing=label_smoothing,
            )
        return nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    elif loss_type == "focal":
        # Standard focal loss - can optionally use class weights, but recommended
        # to use sampler-based balancing instead for better stability
        print(f"Focal Loss initialized:")
        print(f"  Gamma: {gamma}")
        print(f"  Label smoothing: {label_smoothing}")
        if class_weights is not None:
            print(f"  Class weights: {class_weights.tolist()}")
        else:
            print(f"  Class weights: None (uniform)")
        return FocalLoss(
            gamma=gamma,
            alpha=class_weights.to(device) if class_weights is not None else None,
            label_smoothing=label_smoothing,
        )
    
    elif loss_type == "class_balanced_focal":
        if class_counts is None:
            raise ValueError("class_counts required for class_balanced_focal loss")
        return ClassBalancedFocalLoss(
            class_counts=class_counts.to(device),
            beta=beta,
            gamma=gamma,
            label_smoothing=label_smoothing,
        )
    
    elif loss_type == "pni_focused":
        if class_counts is None:
            raise ValueError("class_counts required for pni_focused loss")
        return PNIFocusedLoss(
            class_counts=class_counts.to(device),
            beta=beta,
            gamma=gamma,
            pni_fn_penalty=pni_fn_penalty,
            label_smoothing=label_smoothing,
        )
    
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")
