"""
Metrics computation for PNI classification evaluation.
"""

from typing import Dict, List, Optional, Tuple
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)


CLASS_NAMES = ["PNI", "tumor", "nerve", "benign"]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray] = None,
    class_names: List[str] = CLASS_NAMES,
) -> Dict[str, float]:
    """
    Compute classification metrics.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        y_prob: Predicted probabilities (optional, for AUC)
        class_names: List of class names
        
    Returns:
        Dictionary of metrics
    """
    metrics = {}
    
    # Accuracy
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    
    # F1 scores
    metrics["f1_macro"] = f1_score(y_true, y_pred, average="macro", zero_division=0)
    metrics["f1_weighted"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    
    # Per-class F1
    f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
    for i, name in enumerate(class_names):
        if i < len(f1_per_class):
            metrics[f"f1_{name}"] = f1_per_class[i]
    
    # Precision and Recall
    metrics["precision_macro"] = precision_score(y_true, y_pred, average="macro", zero_division=0)
    metrics["recall_macro"] = recall_score(y_true, y_pred, average="macro", zero_division=0)
    
    # Per-class precision and recall
    precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
    recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
    
    for i, name in enumerate(class_names):
        if i < len(precision_per_class):
            metrics[f"precision_{name}"] = precision_per_class[i]
            metrics[f"recall_{name}"] = recall_per_class[i]
    
    # AUC-ROC (if probabilities provided)
    if y_prob is not None:
        try:
            # Multi-class AUC (one-vs-rest)
            metrics["auc_macro"] = roc_auc_score(
                y_true, y_prob, average="macro", multi_class="ovr"
            )
            metrics["auc_weighted"] = roc_auc_score(
                y_true, y_prob, average="weighted", multi_class="ovr"
            )
        except ValueError:
            # May fail if some classes not present in y_true
            metrics["auc_macro"] = 0.0
            metrics["auc_weighted"] = 0.0
    
    return metrics


def get_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = CLASS_NAMES,
) -> Tuple[np.ndarray, List[str]]:
    """
    Compute confusion matrix.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of class names
        
    Returns:
        Confusion matrix array and class names
    """
    cm = confusion_matrix(y_true, y_pred)
    return cm, class_names


def get_classification_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = CLASS_NAMES,
) -> str:
    """
    Get detailed classification report.
    
    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        class_names: List of class names
        
    Returns:
        Classification report string
    """
    return classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    )


class MetricsTracker:
    """
    Track metrics across epochs for early stopping and checkpointing.
    """
    
    def __init__(
        self,
        monitor: str = "val_f1_macro",
        mode: str = "max",
        patience: int = 10,
        min_delta: float = 0.001,
    ):
        """
        Args:
            monitor: Metric to monitor
            mode: 'max' or 'min'
            patience: Epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
        """
        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        
        self.best_value = float("-inf") if mode == "max" else float("inf")
        self.best_epoch = 0
        self.epochs_without_improvement = 0
        
        self.history = defaultdict(list)
    
    def update(self, epoch: int, metrics: Dict[str, float]) -> bool:
        """
        Update tracker with new metrics.
        
        Args:
            epoch: Current epoch
            metrics: Dictionary of metrics
            
        Returns:
            True if this is the best epoch so far
        """
        # Store history
        for key, value in metrics.items():
            self.history[key].append(value)
        
        # Check monitored metric
        current_value = metrics.get(self.monitor, 0.0)
        
        is_best = False
        if self.mode == "max":
            if current_value > self.best_value + self.min_delta:
                is_best = True
        else:
            if current_value < self.best_value - self.min_delta:
                is_best = True
        
        if is_best:
            self.best_value = current_value
            self.best_epoch = epoch
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        
        return is_best
    
    def should_stop(self) -> bool:
        """Check if training should stop (early stopping)."""
        return self.epochs_without_improvement >= self.patience
    
    def get_summary(self) -> Dict:
        """Get summary of tracked metrics."""
        return {
            "best_epoch": self.best_epoch,
            "best_value": self.best_value,
            "monitor": self.monitor,
            "epochs_without_improvement": self.epochs_without_improvement,
        }
