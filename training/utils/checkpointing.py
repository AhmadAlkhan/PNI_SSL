"""
Model checkpointing utilities.
"""

import os
import glob
from typing import Dict, Optional

import torch
import torch.nn as nn


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    epoch: int,
    metrics: Dict,
    output_dir: str,
    filename: str = "checkpoint.pth",
    is_best: bool = False,
    save_top_k: int = 3,
):
    """
    Save model checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        scheduler: Scheduler state
        epoch: Current epoch
        metrics: Current metrics
        output_dir: Output directory
        filename: Checkpoint filename
        is_best: Whether this is the best model
        save_top_k: Keep top k checkpoints
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Prepare checkpoint
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "metrics": metrics,
    }
    
    # Save checkpoint
    checkpoint_path = os.path.join(output_dir, filename)
    torch.save(checkpoint, checkpoint_path)
    
    # Save as best if applicable
    if is_best:
        best_path = os.path.join(output_dir, "best_model.pth")
        torch.save(checkpoint, best_path)
    
    # Keep only top k checkpoints
    if save_top_k > 0:
        _cleanup_checkpoints(output_dir, save_top_k)


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler=None,
    device: str = "cpu",
) -> Dict:
    """
    Load model checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint
        model: Model to load weights into
        optimizer: Optimizer to load state (optional)
        scheduler: Scheduler to load state (optional)
        device: Device to load to
        
    Returns:
        Checkpoint dict with epoch and metrics
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load model weights
    model.load_state_dict(checkpoint["model_state_dict"])
    
    # Load optimizer state
    if optimizer and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    # Load scheduler state
    if scheduler and checkpoint.get("scheduler_state_dict"):
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    
    return {
        "epoch": checkpoint.get("epoch", 0),
        "metrics": checkpoint.get("metrics", {}),
    }


def _cleanup_checkpoints(output_dir: str, keep_top_k: int):
    """Remove old checkpoints, keeping only top k."""
    pattern = os.path.join(output_dir, "checkpoint_epoch*.pth")
    checkpoints = glob.glob(pattern)
    
    if len(checkpoints) > keep_top_k:
        # Sort by modification time (oldest first)
        checkpoints.sort(key=os.path.getmtime)
        
        # Remove oldest checkpoints
        for checkpoint in checkpoints[:-keep_top_k]:
            os.remove(checkpoint)


def get_latest_checkpoint(output_dir: str) -> Optional[str]:
    """
    Get path to latest checkpoint in directory.
    
    Args:
        output_dir: Directory to search
        
    Returns:
        Path to latest checkpoint or None
    """
    # Check for best model first
    best_path = os.path.join(output_dir, "best_model.pth")
    if os.path.exists(best_path):
        return best_path
    
    # Otherwise get latest checkpoint
    pattern = os.path.join(output_dir, "checkpoint*.pth")
    checkpoints = glob.glob(pattern)
    
    if not checkpoints:
        return None
    
    # Return most recent
    return max(checkpoints, key=os.path.getmtime)
