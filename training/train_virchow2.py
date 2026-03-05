#!/usr/bin/env python3
"""
Dedicated training script for Virchow2 model.

This script is separate from train.py to allow Virchow2-specific modifications
without affecting other model training pipelines.

Usage:
    python train_virchow2.py --config configs/virchow2_config.yaml --output_dir outputs/
    python train_virchow2.py --config configs/virchow2_config.yaml --output_dir outputs/ --resume outputs/virchow2_xxx/checkpoint.pth
"""

import os
import sys
import argparse
import random
import json
from datetime import datetime
from typing import Dict, Optional, List
from pathlib import Path

import numpy as np
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import PatchDataset, DataSplitter, get_train_transforms, get_val_transforms
from data.sampler import get_sampler
from data.dataset import collate_fn
from models.virchow2 import Virchow2Model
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


def load_virchow2_config(config_path: str) -> Dict:
    """Load Virchow2 configuration file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def create_dataloaders(config: Dict, splitter: DataSplitter) -> Dict[str, DataLoader]:
    """Create train, val, and test dataloaders with optional class capping."""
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
    # IMPORTANT: Validation capping for faster evaluation
    val_max_patches = data_config.get("val_max_patches_per_class", None)
    seed = config.get("seed", 42)
    
    print(f"\n{'='*60}")
    print("Creating Datasets")
    print(f"{'='*60}")
    print(f"  Levels: {levels}")
    print(f"  Train max patches/class: {max_patches}")
    print(f"  Val max patches/class: {val_max_patches}")
    
    # Create datasets with optional class capping
    train_dataset = PatchDataset(
        roots=train_roots,
        slide_ids=train_ids,
        levels=levels,
        transform=train_transform,
        max_patches_per_class=max_patches,
        seed=seed,
    )
    
    # Apply capping to validation set for faster evaluation
    # Use cap_all_classes=True to cap ALL classes evenly (not just majority)
    val_dataset = PatchDataset(
        roots=val_roots,
        slide_ids=val_ids,
        levels=levels,
        transform=val_transform,
        max_patches_per_class=val_max_patches,
        cap_all_classes=True,  # Cap ALL classes for balanced validation
        seed=seed + 1,  # Different seed for reproducibility
    )
    
    test_dataset = PatchDataset(
        roots=test_roots,
        slide_ids=test_ids,
        levels=levels,
        transform=val_transform,
        return_metadata=True,
        # No capping on test set - evaluate on all data
    )
    
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples: {len(val_dataset)}")
    print(f"  Test samples: {len(test_dataset)}")
    
    # Create sampler for training
    num_epochs = training_config.get("epochs", 50)
    train_sampler = get_sampler(train_dataset, class_config, num_epochs=num_epochs)
    
    # Create dataloaders
    batch_size = data_config.get("batch_size", 16)
    val_batch_size = data_config.get("val_batch_size", batch_size * 2)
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
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=data_config.get("pin_memory", True),
        collate_fn=collate_fn,
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=val_batch_size,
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
        "val_dataset": val_dataset,
    }


def create_optimizer(model: Virchow2Model, config: Dict):
    """Create optimizer with optional layer-wise learning rate decay for Virchow2."""
    training_config = config.get("training", {})
    model_config = config.get("model", {})
    
    lr = float(training_config.get("lr", 2e-5))
    weight_decay = float(training_config.get("weight_decay", 0.05))
    optimizer_name = training_config.get("optimizer", "adamw")
    layer_decay = training_config.get("layer_decay")
    training_mode = model_config.get("training_mode", "fine_tune")
    
    print(f"\n{'='*60}")
    print("Optimizer Configuration")
    print(f"{'='*60}")
    print(f"  Training mode: {training_mode}")
    print(f"  Learning rate: {lr}")
    print(f"  Weight decay: {weight_decay}")
    
    # For feature extraction mode, only train classifier params
    if training_mode == "feature_extract":
        # Get only trainable parameters (classifier head)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        num_trainable = sum(p.numel() for p in trainable_params)
        num_total = sum(p.numel() for p in model.parameters())
        
        print(f"  Feature extraction mode: training {num_trainable:,} / {num_total:,} params ({100*num_trainable/num_total:.2f}%)")
        
        param_groups = [{"params": trainable_params, "lr": lr, "weight_decay": weight_decay}]
    
    # Use layer-wise LR decay for fine-tuning ViT
    elif layer_decay and hasattr(model, "get_layerwise_param_groups"):
        param_groups = model.get_layerwise_param_groups(
            lr=lr,
            layer_decay=float(layer_decay),
            weight_decay=weight_decay,
        )
        print(f"  Using layer-wise LR decay with {len(param_groups)} param groups")
    
    else:
        backbone_lr_mult = float(training_config.get("backbone_lr_mult", 0.1))
        param_groups = model.get_param_groups(lr, backbone_lr_mult)
        print(f"  Using backbone LR multiplier: {backbone_lr_mult}")
    
    # Create optimizer
    if optimizer_name.lower() == "adamw":
        optimizer = torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
    elif optimizer_name.lower() == "adam":
        optimizer = torch.optim.Adam(param_groups, lr=lr, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")
    
    return optimizer


def create_scheduler(optimizer, config: Dict, steps_per_epoch: int):
    """Create learning rate scheduler."""
    training_config = config.get("training", {})
    
    scheduler_name = training_config.get("scheduler", "cosine")
    warmup_epochs = int(training_config.get("warmup_epochs", 5))
    min_lr = float(training_config.get("min_lr", 1e-7))
    epochs = int(training_config.get("epochs", 50))
    
    if scheduler_name == "cosine":
        from torch.optim.lr_scheduler import CosineAnnealingLR
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=epochs - warmup_epochs,
            eta_min=min_lr,
        )
    else:
        scheduler = None
    
    return scheduler, warmup_epochs


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[GradScaler] = None,
    grad_clip: float = 1.0,
    accumulate_steps: int = 1,
) -> Dict[str, float]:
    """Train for one epoch with gradient accumulation."""
    model.train()
    
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    optimizer.zero_grad()
    
    pbar = tqdm(dataloader, desc="Training")
    for batch_idx, batch in enumerate(pbar):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        
        # Forward pass with mixed precision
        if scaler:
            with autocast():
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss = loss / accumulate_steps
            
            scaler.scale(loss).backward()
            
            if (batch_idx + 1) % accumulate_steps == 0:
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                # Clear cache periodically to reduce fragmentation
                if (batch_idx + 1) % (accumulate_steps * 10) == 0:
                    torch.cuda.empty_cache()
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss = loss / accumulate_steps
            loss.backward()
            
            if (batch_idx + 1) % accumulate_steps == 0:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
                optimizer.zero_grad()
                # Clear cache periodically to reduce fragmentation
                if (batch_idx + 1) % (accumulate_steps * 10) == 0:
                    torch.cuda.empty_cache()
        
        total_loss += loss.item() * accumulate_steps
        
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({"loss": f"{loss.item() * accumulate_steps:.4f}"})
    
    # Compute metrics
    metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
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
    parser = argparse.ArgumentParser(description="Train Virchow2 model for PNI classification")
    parser.add_argument("--config", type=str, default="configs/virchow2_config.yaml",
                        help="Path to Virchow2 configuration file")
    parser.add_argument("--output_dir", type=str, default="outputs",
                        help="Output directory for checkpoints and logs")
    parser.add_argument("--resume", type=str, default=None,
                        help="Resume from checkpoint")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed (overrides config)")
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_virchow2_config(args.config)
    
    # Override seed if provided
    if args.seed is not None:
        config["seed"] = args.seed
    
    seed = config.get("seed", 42)
    set_seed(seed)
    
    # Memory optimization: set before any CUDA operations
    if torch.cuda.is_available():
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
        torch.cuda.empty_cache()
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"virchow2_{timestamp}"
    output_dir = os.path.join(args.output_dir, experiment_name)
    
    # Setup logging
    logging_config = config.get("logging", {})
    logging_dict = setup_logging(
        output_dir=output_dir,
        experiment_name=experiment_name,
        use_wandb=logging_config.get("use_wandb", False),
        use_tensorboard=logging_config.get("use_tensorboard", True),
        config=config,
    )
    logger = logging_dict["logger"]
    tb_writer = logging_dict["tb_writer"]
    wandb_run = logging_dict["wandb_run"]
    
    logger.info(f"=" * 60)
    logger.info(f"Virchow2 Training for PNI Classification")
    logger.info(f"=" * 60)
    logger.info(f"Output directory: {output_dir}")
    
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        logger.info(f"Memory optimization: expandable_segments enabled")
    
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
    val_dataset = dataloaders["val_dataset"]
    
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Train class distribution: {train_dataset.get_class_distribution()}")
    logger.info(f"Val samples: {len(val_dataset)}")
    logger.info(f"Val class distribution: {val_dataset.get_class_distribution()}")
    logger.info(f"Train iterations/epoch: {len(train_loader)}")
    logger.info(f"Val iterations/epoch: {len(val_loader)}")
    
    # Create model
    num_classes = config.get("classes", {}).get("num_classes", 4)
    model = Virchow2Model(config, num_classes)
    model = model.to(device)
    logger.info(f"Model created: Virchow2")
    
    # Create optimizer and scheduler
    optimizer = create_optimizer(model, config)
    training_config = config.get("training", {})
    scheduler, warmup_epochs = create_scheduler(
        optimizer, config, len(train_loader)
    )
    
    # Loss function
    loss_config = training_config.get("loss", {})
    loss_type = loss_config.get("type", "pni_focused")
    gamma = loss_config.get("gamma", 2.0)
    beta = loss_config.get("beta", 0.9999)
    pni_fn_penalty = loss_config.get("pni_fn_penalty", 3.0)
    label_smoothing = training_config.get("label_smoothing", 0.1)
    
    class_counts = torch.tensor([
        train_dataset.class_counts[i] for i in range(num_classes)
    ], dtype=torch.float32)
    
    class_weights = train_dataset.get_class_weights(
        method="effective_samples", beta=beta
    ).to(device)
    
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
    logger.info(f"Class counts: {class_counts.tolist()}")
    
    # Mixed precision
    use_amp = training_config.get("use_amp", True)
    scaler = GradScaler() if use_amp and device.type == "cuda" else None
    
    # Gradient accumulation
    accumulate_steps = training_config.get("accumulate_grad_batches", 4)
    
    # Metrics tracker
    early_stopping_config = training_config.get("early_stopping", {})
    tracker = MetricsTracker(
        monitor=early_stopping_config.get("monitor", "val_f1_macro"),
        mode=early_stopping_config.get("mode", "max"),
        patience=early_stopping_config.get("patience", 12),
        min_delta=early_stopping_config.get("min_delta", 0.001),
    )
    
    # Resume from checkpoint
    start_epoch = 0
    if args.resume:
        checkpoint_info = load_checkpoint(args.resume, model, optimizer, scheduler, device)
        start_epoch = checkpoint_info["epoch"] + 1
        logger.info(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    epochs = training_config.get("epochs", 50)
    grad_clip = training_config.get("grad_clip", 1.0)
    
    batch_size = data_config.get("batch_size", 16)
    logger.info(f"Starting training for {epochs} epochs")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Gradient accumulation: {accumulate_steps}")
    logger.info(f"Effective batch size: {batch_size * accumulate_steps}")
    
    # Save config
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    
    for epoch in range(start_epoch, epochs):
        logger.info(f"\n{'='*60}")
        logger.info(f"Epoch {epoch + 1}/{epochs}")
        logger.info(f"{'='*60}")
        
        # Update progressive sampler if used
        if hasattr(train_loader.sampler, 'set_epoch'):
            train_loader.sampler.set_epoch(epoch)
        
        # Learning rate warmup
        if epoch < warmup_epochs:
            warmup_factor = (epoch + 1) / warmup_epochs
            for param_group in optimizer.param_groups:
                param_group['lr'] = param_group['lr'] * warmup_factor
        
        # Train
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, device,
            scaler, grad_clip, accumulate_steps
        )
        
        # Validate
        val_metrics, val_labels, val_preds = evaluate(
            model, val_loader, criterion, device
        )
        
        # Update scheduler (after warmup)
        if scheduler and epoch >= warmup_epochs:
            scheduler.step()
        
        # Log metrics
        current_lr = optimizer.param_groups[-1]['lr']
        logger.info(f"Learning rate: {current_lr:.2e}")
        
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
            save_top_k=logging_config.get("save_top_k", 3),
        )
        
        if is_best:
            logger.info(f"*** New best model! {tracker.monitor}: {tracker.best_value:.4f} ***")
            
            # Log confusion matrix
            cm, class_names = get_confusion_matrix(val_labels, val_preds)
            log_confusion_matrix(cm, class_names, epoch, tb_writer, wandb_run, output_dir)
        
        # Early stopping
        if tracker.should_stop():
            logger.info(f"Early stopping at epoch {epoch + 1}")
            break
    
    # Final evaluation on test set
    logger.info(f"\n{'='*60}")
    logger.info("Final evaluation on test set...")
    logger.info(f"{'='*60}")
    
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
    results = {
        "model": "virchow2",
        "best_epoch": tracker.best_epoch,
        "best_val_metric": float(tracker.best_value),
        "test_metrics": {k: float(v) if isinstance(v, (np.floating, float)) else v 
                        for k, v in test_metrics.items()},
    }
    
    with open(os.path.join(output_dir, "final_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Training complete!")
    logger.info(f"Best epoch: {tracker.best_epoch}")
    logger.info(f"Best {tracker.monitor}: {tracker.best_value:.4f}")
    logger.info(f"Results saved to: {output_dir}")
    logger.info(f"{'='*60}")
    
    # Cleanup
    if tb_writer:
        tb_writer.close()
    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    main()
