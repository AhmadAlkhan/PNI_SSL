#!/usr/bin/env python3
"""
Training script for PAIP-only experiment (150 WSIs, 105 train+val, 45 test).

Based on train.py with one addition: --model_config argument to explicitly
specify the model config file, overriding the auto-detected path. This allows
using optimized configs without modifying existing config files.

Usage:
    python train_paip_only.py --model efficientnet_b3 \
        --config configs/base_config_paip_only.yaml \
        --model_config configs/efficientnet_paip_only.yaml \
        --output_dir outputs_paip_only

    python train_paip_only.py --model convnextv2 \
        --config configs/base_config_paip_only.yaml \
        --model_config configs/convnextv2_paip_only.yaml \
        --output_dir outputs_paip_only
"""

import os
import sys
import argparse
import random
from datetime import datetime
from typing import Dict, Optional

import numpy as np
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import PatchDataset, DataSplitter, get_train_transforms, get_val_transforms
from data.sampler import get_sampler
from data.dataset import collate_fn
from models import get_model
from utils import (
    compute_metrics,
    MetricsTracker,
    setup_logging,
    log_metrics,
    save_checkpoint,
    load_checkpoint,
)
from utils.metrics import get_confusion_matrix, get_classification_report
from utils.logging import log_confusion_matrix
from utils.losses import get_loss_function


def set_seed(seed: int):
    """Set random seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(config_path: str, model_config_path: Optional[str] = None) -> Dict:
    """Load and merge configuration files."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    # Merge model-specific config
    if model_config_path and os.path.exists(model_config_path):
        with open(model_config_path, "r") as f:
            model_config = yaml.safe_load(f)
        
        # Deep merge
        for key, value in model_config.items():
            if key in config and isinstance(value, dict):
                config[key].update(value)
            else:
                config[key] = value
    
    return config


def create_dataloaders(config: Dict, splitter: DataSplitter) -> Dict[str, DataLoader]:
    """Create train, val, and test dataloaders."""
    data_config = config["data"]
    class_config = config.get("classes", {})
    aug_config = config.get("augmentation", {})
    training_config = config.get("training", {})
    
    # Get transforms
    train_transform = get_train_transforms(
        img_size=data_config.get("patch_size", 224),
        config=aug_config,
    )
    val_transform = get_val_transforms(
        img_size=data_config.get("patch_size", 224),
    )
    
    # Get dataset roots and slide IDs
    train_roots = splitter.get_train_roots()
    val_roots = splitter.get_val_roots()
    test_roots = splitter.get_test_roots()
    
    train_ids = splitter.get_train_slide_ids()
    val_ids = splitter.get_val_slide_ids()
    test_ids = splitter.get_test_slide_ids()
    
    levels = data_config.get("levels", [0, 1])
    max_patches = data_config.get("max_patches_per_class", None)
    seed = config.get("seed", 42)
    
    # Create datasets with optional class capping
    train_dataset = PatchDataset(
        roots=train_roots,
        slide_ids=train_ids,
        levels=levels,
        transform=train_transform,
        max_patches_per_class=max_patches,
        seed=seed,
    )
    
    max_val_patches = data_config.get("max_val_patches_per_class", None)
    val_dataset = PatchDataset(
        roots=val_roots,
        slide_ids=val_ids,
        levels=levels,
        transform=val_transform,
        max_patches_per_class=max_val_patches,
        seed=seed,
    )
    
    test_dataset = PatchDataset(
        roots=test_roots,
        slide_ids=test_ids,
        levels=levels,
        transform=val_transform,
        return_metadata=True,
        # No capping for test - evaluate on all data
    )
    
    # Create sampler for training (class balanced)
    num_epochs = training_config.get("epochs", 50)
    train_sampler = get_sampler(train_dataset, class_config, num_epochs=num_epochs)
    
    # Create dataloaders
    batch_size = config.get("training", {}).get("batch_size", data_config.get("batch_size", 32))
    num_workers = data_config.get("num_workers", 8)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        pin_memory=data_config.get("pin_memory", True),
        collate_fn=collate_fn,
        drop_last=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=data_config.get("pin_memory", True),
        collate_fn=collate_fn,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=data_config.get("pin_memory", True),
        collate_fn=collate_fn,
    )
    
    return {
        "train": train_loader,
        "val": val_loader,
        "test": test_loader,
        "train_dataset": train_dataset,
    }


def create_optimizer(model, config: Dict):
    """Create optimizer with optional differential learning rates."""
    training_config = config.get("training", {})
    
    lr = training_config.get("lr", 1e-4)
    # Ensure lr is a float (not a list)
    if isinstance(lr, (list, tuple)):
        lr = float(lr[0])
    else:
        lr = float(lr)
    
    weight_decay = training_config.get("weight_decay", 0.01)
    optimizer_name = training_config.get("optimizer", "adamw")
    
    # Check for layer-wise LR decay
    layer_decay = training_config.get("layer_decay", None)
    backbone_lr_mult = training_config.get("backbone_lr_mult", 0.1)
    if isinstance(backbone_lr_mult, (list, tuple)):
        backbone_lr_mult = float(backbone_lr_mult[0])
    else:
        backbone_lr_mult = float(backbone_lr_mult)
    
    # Get parameter groups
    if layer_decay and hasattr(model, "get_layerwise_param_groups"):
        param_groups = model.get_layerwise_param_groups(
            lr=lr,
            layer_decay=layer_decay,
            weight_decay=weight_decay,
        )
    else:
        param_groups = model.get_param_groups(lr, backbone_lr_mult)
    
    # Create optimizer
    if optimizer_name.lower() == "adamw":
        optimizer = torch.optim.AdamW(
            param_groups,
            lr=lr,
            weight_decay=weight_decay,
        )
    elif optimizer_name.lower() == "adam":
        optimizer = torch.optim.Adam(
            param_groups,
            lr=lr,
            weight_decay=weight_decay,
        )
    elif optimizer_name.lower() == "sgd":
        optimizer = torch.optim.SGD(
            param_groups,
            lr=lr,
            weight_decay=weight_decay,
            momentum=0.9,
        )
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    return optimizer


def create_scheduler(optimizer, config: Dict, num_training_steps: int):
    """Create learning rate scheduler."""
    training_config = config.get("training", {})
    
    scheduler_name = training_config.get("scheduler", "cosine")
    warmup_epochs = int(training_config.get("warmup_epochs", 5))
    min_lr = float(training_config.get("min_lr", 1e-6))
    epochs = int(training_config.get("epochs", 100))
    
    # Ensure all param group learning rates are floats (fix for scheduler compatibility)
    for param_group in optimizer.param_groups:
        if isinstance(param_group.get('lr'), str):
            param_group['lr'] = float(param_group['lr'])
    
    if scheduler_name == "cosine":
        from torch.optim.lr_scheduler import CosineAnnealingLR
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=epochs - warmup_epochs,
            eta_min=min_lr,
        )
    elif scheduler_name == "step":
        from torch.optim.lr_scheduler import StepLR
        scheduler = StepLR(optimizer, step_size=30, gamma=0.1)
    else:
        scheduler = None
    
    return scheduler


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[GradScaler] = None,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """Train for one epoch."""
    model.train()
    
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass with mixed precision
        if scaler:
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            scaler.scale(loss).backward()
            
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            
            optimizer.step()
        
        total_loss += loss.item()
        
        # Collect predictions
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})
    
    # Compute metrics
    metrics = compute_metrics(
        np.array(all_labels),
        np.array(all_preds),
    )
    metrics["loss"] = total_loss / len(dataloader)
    
    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate model on validation/test set."""
    model.eval()
    
    total_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
    for batch in tqdm(dataloader, desc="Evaluating"):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        total_loss += loss.item()
        
        probs = torch.softmax(outputs, dim=1).cpu().numpy()
        preds = outputs.argmax(dim=1).cpu().numpy()
        
        all_probs.extend(probs)
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
    
    # Compute metrics
    metrics = compute_metrics(
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )
    metrics["loss"] = total_loss / len(dataloader)
    
    return metrics, np.array(all_labels), np.array(all_preds)


def main():
    parser = argparse.ArgumentParser(description="Train PNI classification model (PAIP-only experiment)")
    parser.add_argument("--model", type=str, required=True,
                        choices=["efficientnet_b3", "convnextv2", "virchow2"],
                        help="Model architecture")
    parser.add_argument("--config", type=str, default="configs/base_config_paip_only.yaml",
                        help="Base configuration file")
    parser.add_argument("--model_config", type=str, default=None,
                        help="Model config file (overrides auto-detected configs/{model}_config.yaml)")
    parser.add_argument("--output_dir", type=str, default="outputs_paip_only",
                        help="Output directory")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed (overrides config)")
    
    args = parser.parse_args()
    
    # Load configuration -- use explicit model_config if provided, else auto-detect
    model_config_path = args.model_config or f"configs/{args.model}_config.yaml"
    config = load_config(args.config, model_config_path)
    
    # Override seed if provided
    if args.seed is not None:
        config["seed"] = args.seed
    
    # Set seed
    seed = config.get("seed", 42)
    set_seed(seed)
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"{args.model}_{timestamp}"
    output_dir = os.path.join(args.output_dir, experiment_name)
    
    # Setup logging
    logging_dict = setup_logging(
        output_dir=output_dir,
        experiment_name=experiment_name,
        use_wandb=config.get("logging", {}).get("use_wandb", False),
        use_tensorboard=config.get("logging", {}).get("use_tensorboard", True),
        config=config,
    )
    logger = logging_dict["logger"]
    tb_writer = logging_dict["tb_writer"]
    wandb_run = logging_dict["wandb_run"]
    
    logger.info(f"Starting training: {experiment_name}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Base config: {args.config}")
    logger.info(f"Model config: {model_config_path}")
    logger.info(f"Output directory: {output_dir}")
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Create data splitter
    data_config = config["data"]
    splitter = DataSplitter(
        test_split_file=data_config["test_split_file"],
        paip_train_root=data_config["paip_train_root"],
        wisepaip_root=data_config["wisepaip_root"],
        validtest_root=data_config.get("validtest_root"),
        val_ratio=data_config.get("val_ratio", 0.15),
        seed=seed,
    )
    
    # Save split info
    splitter.save_splits(os.path.join(output_dir, "data_splits.json"))
    
    # Create dataloaders
    dataloaders = create_dataloaders(config, splitter)
    train_loader = dataloaders["train"]
    val_loader = dataloaders["val"]
    train_dataset = dataloaders["train_dataset"]
    
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Train class distribution: {train_dataset.get_class_distribution()}")
    
    # Create model
    num_classes = config.get("classes", {}).get("num_classes", 4)
    model = get_model(args.model, config, num_classes)
    model = model.to(device)
    logger.info(f"Model:\n{model}")
    
    # Create optimizer and scheduler
    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config, len(train_loader))
    
    # Loss function - use focal loss for better handling of class imbalance
    loss_config = config.get("training", {}).get("loss", {})
    loss_type = loss_config.get("type", "class_balanced_focal")
    gamma = loss_config.get("gamma", 2.0)
    beta = loss_config.get("beta", 0.9999)
    pni_fn_penalty = loss_config.get("pni_fn_penalty", 2.0)
    label_smoothing = config.get("training", {}).get("label_smoothing", 0.1)
    
    # Get class counts for class-balanced focal loss
    class_counts = torch.tensor([
        train_dataset.class_counts[i] for i in range(num_classes)
    ], dtype=torch.float32)
    
    # Get class weights for loss types that need them
    # NOTE: When using "focal" loss with sampler-based balancing, we DON'T want
    # class weights in the loss (to avoid double-balancing)
    use_loss_weights = loss_type in ["cross_entropy", "class_balanced_focal", "pni_focused"]
    
    if use_loss_weights:
        class_weights = train_dataset.get_class_weights(
            method="effective_samples",
            beta=beta,
        ).to(device)
        logger.info(f"Using class weights in loss function: {class_weights.tolist()}")
    else:
        class_weights = None
        logger.info("NOT using class weights in loss (sampler handles balancing)")
    
    criterion = get_loss_function(
        loss_type=loss_type,
        class_counts=class_counts,
        class_weights=class_weights,
        gamma=gamma,
        beta=beta,
        pni_fn_penalty=pni_fn_penalty,
        label_smoothing=label_smoothing,
        device=device,
    )
    
    logger.info(f"Loss function: {loss_type}")
    logger.info(f"Gamma: {gamma}, Label smoothing: {label_smoothing}")
    logger.info(f"Class counts: {class_counts.tolist()}")
    
    # Mixed precision
    use_amp = config.get("training", {}).get("use_amp", True)
    scaler = GradScaler() if use_amp and device.type == "cuda" else None
    
    # Metrics tracker
    early_stopping_config = config.get("training", {}).get("early_stopping", {})
    tracker = MetricsTracker(
        monitor=early_stopping_config.get("monitor", "val_f1_macro"),
        mode=early_stopping_config.get("mode", "max"),
        patience=early_stopping_config.get("patience", 15),
        min_delta=early_stopping_config.get("min_delta", 0.001),
    )
    
    # Resume from checkpoint
    start_epoch = 0
    if args.resume:
        checkpoint_info = load_checkpoint(args.resume, model, optimizer, scheduler, device)
        start_epoch = checkpoint_info["epoch"] + 1
        logger.info(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    epochs = config.get("training", {}).get("epochs", 100)
    grad_clip = config.get("training", {}).get("grad_clip", 1.0)
    
    logger.info(f"Starting training for {epochs} epochs")
    
    for epoch in range(start_epoch, epochs):
        logger.info(f"\nEpoch {epoch + 1}/{epochs}")
        
        # Update progressive sampler if used
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device, scaler, grad_clip
        )
        
        # Validate
        val_metrics, val_labels, val_preds = evaluate(
            model, val_loader, criterion, device
        )
        
        # Update scheduler
        if scheduler:
            scheduler.step()
        
        # Log metrics
        log_metrics(train_metrics, epoch, "train/", logger, tb_writer, wandb_run)
        log_metrics(val_metrics, epoch, "val/", logger, tb_writer, wandb_run)
        
        # Track metrics for early stopping
        is_best = tracker.update(epoch, {"val_" + k: v for k, v in val_metrics.items()})
        
        # Save checkpoint
        save_checkpoint(
            model, optimizer, scheduler, epoch, val_metrics,
            output_dir,
            filename=f"checkpoint_epoch{epoch:03d}.pth",
            is_best=is_best,
            save_top_k=config.get("logging", {}).get("save_top_k", 3),
        )
        
        if is_best:
            logger.info(f"New best model! {tracker.monitor}: {tracker.best_value:.4f}")
            
            # Log confusion matrix for best model
            cm, class_names = get_confusion_matrix(val_labels, val_preds)
            log_confusion_matrix(cm, class_names, epoch, tb_writer, wandb_run, output_dir)
        
        # Early stopping
        if tracker.should_stop():
            logger.info(f"Early stopping at epoch {epoch + 1}")
            break
    
    # Final evaluation on test set
    logger.info("\nFinal evaluation on test set...")
    test_loader = dataloaders["test"]
    
    # Load best model
    best_checkpoint = os.path.join(output_dir, "best_model.pth")
    if os.path.exists(best_checkpoint):
        load_checkpoint(best_checkpoint, model, device=device)
    
    test_metrics, test_labels, test_preds = evaluate(
        model, test_loader, criterion, device
    )
    
    log_metrics(test_metrics, epochs, "test/", logger, tb_writer, wandb_run)
    
    # Print classification report
    report = get_classification_report(test_labels, test_preds)
    logger.info(f"\nTest Classification Report:\n{report}")
    
    # Save final results
    import json
    results = {
        "model": args.model,
        "config": config,
        "best_epoch": tracker.best_epoch,
        "best_val_metric": tracker.best_value,
        "test_metrics": test_metrics,
    }
    
    with open(os.path.join(output_dir, "final_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nTraining complete! Results saved to: {output_dir}")
    
    # Cleanup
    if tb_writer:
        tb_writer.close()
    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    main()
