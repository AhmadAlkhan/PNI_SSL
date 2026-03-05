"""
Logging utilities for training experiments.
"""

import os
import sys
import logging
from datetime import datetime
from typing import Dict, Optional

import json


def setup_logging(
    output_dir: str,
    experiment_name: str,
    use_wandb: bool = False,
    use_tensorboard: bool = True,
    config: Optional[Dict] = None,
):
    """
    Setup logging for training experiment.
    
    Args:
        output_dir: Output directory for logs
        experiment_name: Name of the experiment
        use_wandb: Whether to use Weights & Biases
        use_tensorboard: Whether to use TensorBoard
        config: Configuration dict to log
        
    Returns:
        Logger instances
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Setup Python logging
    log_file = os.path.join(output_dir, "training.log")
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logger = logging.getLogger(__name__)
    
    # Save config
    if config:
        config_file = os.path.join(output_dir, "config.json")
        with open(config_file, "w") as f:
            json.dump(config, f, indent=2)
        logger.info(f"Saved config to: {config_file}")
    
    # Setup TensorBoard
    tb_writer = None
    if use_tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb_dir = os.path.join(output_dir, "tensorboard")
            tb_writer = SummaryWriter(tb_dir)
            logger.info(f"TensorBoard logging to: {tb_dir}")
        except ImportError:
            logger.warning("TensorBoard not available")
    
    # Setup Weights & Biases
    wandb_run = None
    if use_wandb:
        try:
            import wandb
            wandb_run = wandb.init(
                project="pni_classification",
                name=experiment_name,
                config=config,
                dir=output_dir,
            )
            logger.info(f"W&B run: {wandb_run.url}")
        except ImportError:
            logger.warning("wandb not available")
        except Exception as e:
            logger.warning(f"Failed to init wandb: {e}")
    
    return {
        "logger": logger,
        "tb_writer": tb_writer,
        "wandb_run": wandb_run,
        "output_dir": output_dir,
    }


def log_metrics(
    metrics: Dict[str, float],
    step: int,
    prefix: str = "",
    logger: Optional[logging.Logger] = None,
    tb_writer=None,
    wandb_run=None,
):
    """
    Log metrics to all configured destinations.
    
    Args:
        metrics: Dictionary of metrics
        step: Current step/epoch
        prefix: Prefix for metric names (e.g., 'train/', 'val/')
        logger: Python logger
        tb_writer: TensorBoard SummaryWriter
        wandb_run: Weights & Biases run
    """
    # Add prefix to metric names
    prefixed_metrics = {f"{prefix}{k}": v for k, v in metrics.items()}
    
    # Log to Python logger
    if logger:
        metrics_str = ", ".join([f"{k}={v:.4f}" for k, v in prefixed_metrics.items()])
        logger.info(f"Step {step}: {metrics_str}")
    
    # Log to TensorBoard
    if tb_writer:
        for name, value in prefixed_metrics.items():
            tb_writer.add_scalar(name, value, step)
    
    # Log to Weights & Biases
    if wandb_run:
        import wandb
        wandb.log(prefixed_metrics, step=step)


def log_confusion_matrix(
    cm,
    class_names,
    step: int,
    tb_writer=None,
    wandb_run=None,
    output_dir: Optional[str] = None,
):
    """
    Log confusion matrix visualization.
    
    Args:
        cm: Confusion matrix array
        class_names: List of class names
        step: Current step/epoch
        tb_writer: TensorBoard SummaryWriter
        wandb_run: Weights & Biases run
        output_dir: Output directory to save figure
    """
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix (Step {step})")
        
        # Save to file
        if output_dir:
            fig_path = os.path.join(output_dir, f"confusion_matrix_step{step}.png")
            fig.savefig(fig_path, dpi=150, bbox_inches="tight")
        
        # Log to TensorBoard
        if tb_writer:
            tb_writer.add_figure("confusion_matrix", fig, step)
        
        # Log to Weights & Biases
        if wandb_run:
            import wandb
            wandb.log({"confusion_matrix": wandb.Image(fig)}, step=step)
        
        plt.close(fig)
        
    except ImportError:
        pass  # Matplotlib not available
