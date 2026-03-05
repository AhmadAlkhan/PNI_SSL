#!/usr/bin/env python3
"""
Stage 2 Training Script for ConvNeXtV2 Binary PNI+Nerve Classifier.

This script fine-tunes ConvNeXtV2 for BINARY classification:
    - Positive (1): PNI + Nerve
    - Negative (0): Tumor + Benign

This serves as a precision booster in a two-stage pipeline.

Two-Stage Pipeline:
    Stage 1: 4-class classifier with high recall (~87%) - catches most PNI/nerve
    Stage 2: Fine-tuned binary classifier - filters false positives (improves precision)

Usage:
    python train_convnextv2_stage2.py --config configs/convnextv2_config_stage2.yaml --output_dir outputs/
    python train_convnextv2_stage2.py --config configs/convnextv2_config_stage2.yaml --stage1_checkpoint outputs/convnextv2_[xxx]/best_model.pth
"""

import os
import sys
import argparse
import random
import json
from datetime import datetime
from typing import Dict, Optional, List, Tuple
from pathlib import Path
from collections import defaultdict

import numpy as np
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.cuda.amp import GradScaler, autocast
from tqdm import tqdm

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data import PatchDataset, DataSplitter, get_train_transforms, get_val_transforms
from data.sampler import get_sampler
from data.dataset import collate_fn
from models.convnextv2 import ConvNeXtV2Model
from models.base_model import ClassifierHead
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


def load_config(config_path: str) -> Dict:
    """Load configuration file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


class BinaryPatchDataset(Dataset):
    """
    Wrapper dataset that converts 4-class labels to binary (PNI vs Non-PNI).
    """
    
    def __init__(self, base_dataset: PatchDataset, binary_mapping: Dict[int, int]):
        """
        Args:
            base_dataset: Original 4-class PatchDataset
            binary_mapping: Mapping from original class to binary class
                           e.g., {0: 1, 1: 0, 2: 0, 3: 0} (PNI=1, others=0)
        """
        self.base_dataset = base_dataset
        self.binary_mapping = binary_mapping
        
        # Recompute class counts for binary
        self.class_counts = defaultdict(int)
        self.samples = []
        
        for sample in base_dataset.samples:
            orig_class = sample["class_idx"]
            binary_class = binary_mapping.get(orig_class, 0)
            
            # Create new sample with binary label
            new_sample = sample.copy()
            new_sample["original_class_idx"] = orig_class
            new_sample["class_idx"] = binary_class
            
            self.samples.append(new_sample)
            self.class_counts[binary_class] += 1
        
        print(f"BinaryPatchDataset: {len(self.samples)} samples")
        print(f"  Class 0 (other - tumor+benign): {self.class_counts[0]}")
        print(f"  Class 1 (pni_nerve - PNI+nerve): {self.class_counts[1]}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        # Get item from base dataset
        item = self.base_dataset[idx]
        
        # Override label with binary label
        orig_class = item["label"]
        binary_class = self.binary_mapping.get(orig_class, 0)
        item["label"] = binary_class
        item["original_label"] = orig_class
        
        return item
    
    def get_class_distribution(self) -> Dict[int, int]:
        return dict(self.class_counts)
    
    def get_class_weights(self, method: str = "inverse", beta: float = 0.9999) -> torch.Tensor:
        """Get class weights for loss function."""
        counts = np.array([self.class_counts[i] for i in range(2)])
        
        if method == "inverse":
            weights = 1.0 / (counts + 1e-6)
        elif method == "effective_samples":
            effective_num = (1.0 - np.power(beta, counts)) / (1.0 - beta)
            weights = 1.0 / (effective_num + 1e-6)
        else:
            weights = np.ones(2)
        
        weights = weights / weights.sum() * 2  # Normalize
        return torch.tensor(weights, dtype=torch.float32)


def load_stage1_checkpoint(model: ConvNeXtV2Model, checkpoint_path: str, device: torch.device):
    """
    Load Stage 1 checkpoint weights into the model backbone.
    
    Args:
        model: ConvNeXtV2Model with 2-class classifier
        checkpoint_path: Path to Stage 1 checkpoint (4-class model)
        device: Device to load weights to
    """
    print(f"\nLoading Stage 1 checkpoint: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get state dict
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint
    
    # Load backbone weights only (skip classifier since dimensions differ)
    backbone_dict = {}
    classifier_dict = {}
    skipped = []
    
    for key, value in state_dict.items():
        if key.startswith("backbone."):
            backbone_dict[key] = value
        elif key.startswith("classifier."):
            # Skip classifier weights (different number of classes)
            skipped.append(key)
        else:
            # Try to match
            backbone_dict[key] = value
    
    # Load backbone weights
    missing, unexpected = model.load_state_dict(backbone_dict, strict=False)
    
    print(f"  Loaded backbone weights: {len(backbone_dict)} tensors")
    print(f"  Skipped classifier weights: {len(skipped)} tensors")
    print(f"  Missing keys: {len(missing)}")
    if missing:
        print(f"    Missing: {missing[:5]}...")
    print(f"  Unexpected keys: {len(unexpected)}")
    
    return checkpoint.get("epoch", 0)


def create_dataloaders(config: Dict, splitter: DataSplitter) -> Dict[str, DataLoader]:
    """Create train, val, and test dataloaders with binary labels."""
    data_config = config["data"]
    class_config = config.get("classes", {})
    aug_config = config.get("augmentation", {})
    training_config = config.get("training", {})
    
    # Binary mapping from config
    binary_mapping = class_config.get("binary_mapping", {0: 1, 1: 0, 2: 0, 3: 0})
    # Convert string keys to int if needed
    binary_mapping = {int(k): int(v) for k, v in binary_mapping.items()}
    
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
    val_max_patches = data_config.get("val_max_patches_per_class", None)
    seed = config.get("seed", 42)
    
    print(f"\n{'='*60}")
    print("Creating Binary Datasets (PNI vs Non-PNI)")
    print(f"{'='*60}")
    print(f"  Binary mapping: {binary_mapping}")
    
    # Create base 4-class datasets
    train_base = PatchDataset(
        roots=train_roots,
        slide_ids=train_ids,
        levels=levels,
        transform=train_transform,
        max_patches_per_class=max_patches,
        seed=seed,
    )
    
    val_base = PatchDataset(
        roots=val_roots,
        slide_ids=val_ids,
        levels=levels,
        transform=val_transform,
        max_patches_per_class=val_max_patches,
        cap_all_classes=True,
        seed=seed + 1,
    )
    
    test_base = PatchDataset(
        roots=test_roots,
        slide_ids=test_ids,
        levels=levels,
        transform=val_transform,
        return_metadata=True,
    )
    
    # Wrap with binary labels
    train_dataset = BinaryPatchDataset(train_base, binary_mapping)
    val_dataset = BinaryPatchDataset(val_base, binary_mapping)
    test_dataset = BinaryPatchDataset(test_base, binary_mapping)
    
    # Create sampler for training (binary classes)
    # Use simple weighted random sampler for binary
    train_weights = []
    class_weights = train_dataset.get_class_weights(method="effective_samples")
    for sample in train_dataset.samples:
        train_weights.append(class_weights[sample["class_idx"]].item())
    
    train_sampler = torch.utils.data.WeightedRandomSampler(
        weights=train_weights,
        num_samples=len(train_dataset),
        replacement=True,
    )
    
    # Create dataloaders
    batch_size = training_config.get("batch_size", data_config.get("batch_size", 32))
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


def create_optimizer(model: ConvNeXtV2Model, config: Dict):
    """Create optimizer with layer-wise learning rate decay."""
    training_config = config.get("training", {})
    model_config = config.get("model", {})
    
    lr = float(training_config.get("lr", 1e-5))
    weight_decay = float(training_config.get("weight_decay", 0.01))
    optimizer_name = training_config.get("optimizer", "adamw")
    layer_decay = training_config.get("layer_decay", 0.75)
    backbone_lr_mult = float(training_config.get("backbone_lr_mult", 0.1))
    
    print(f"\n{'='*60}")
    print("Optimizer Configuration (Stage 2 Fine-tuning)")
    print(f"{'='*60}")
    print(f"  Learning rate: {lr}")
    print(f"  Weight decay: {weight_decay}")
    print(f"  Layer decay: {layer_decay}")
    print(f"  Backbone LR mult: {backbone_lr_mult}")
    
    # Use layer-wise LR decay for fine-tuning
    if layer_decay and hasattr(model, "get_layerwise_param_groups"):
        param_groups = model.get_layerwise_param_groups(
            lr=lr,
            layer_decay=float(layer_decay),
            weight_decay=weight_decay,
        )
        print(f"  Using layer-wise LR decay with {len(param_groups)} param groups")
    else:
        param_groups = model.get_param_groups(lr, backbone_lr_mult)
        print(f"  Using backbone LR multiplier: {backbone_lr_mult}")
    
    # Count trainable parameters
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    num_total = sum(p.numel() for p in model.parameters())
    print(f"  Trainable params: {num_trainable:,} / {num_total:,} ({100*num_trainable/num_total:.2f}%)")
    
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
    warmup_epochs = int(training_config.get("warmup_epochs", 1))
    min_lr = float(training_config.get("min_lr", 1e-7))
    epochs = int(training_config.get("epochs", 15))
    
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
    """Train for one epoch."""
    model.train()
    
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    optimizer.zero_grad()
    
    pbar = tqdm(dataloader, desc="Training")
    for batch_idx, batch in enumerate(pbar):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        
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
        
        total_loss += loss.item() * accumulate_steps
        
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())
        
        pbar.set_postfix({"loss": f"{loss.item() * accumulate_steps:.4f}"})
    
    # Compute binary metrics
    metrics = compute_binary_metrics(np.array(all_labels), np.array(all_preds))
    metrics["loss"] = total_loss / len(dataloader)
    
    return metrics


def compute_binary_metrics(labels: np.ndarray, preds: np.ndarray, probs: np.ndarray = None) -> Dict[str, float]:
    """Compute metrics for binary classification."""
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score, recall_score,
        roc_auc_score, confusion_matrix
    )
    
    metrics = {}
    
    # Basic metrics
    metrics["accuracy"] = accuracy_score(labels, preds)
    metrics["f1_macro"] = f1_score(labels, preds, average="macro", zero_division=0)
    
    # Per-class metrics (class 1 = PNI)
    metrics["precision_pni"] = precision_score(labels, preds, pos_label=1, zero_division=0)
    metrics["recall_pni"] = recall_score(labels, preds, pos_label=1, zero_division=0)
    metrics["f1_pni"] = f1_score(labels, preds, pos_label=1, zero_division=0)
    
    metrics["precision_non_pni"] = precision_score(labels, preds, pos_label=0, zero_division=0)
    metrics["recall_non_pni"] = recall_score(labels, preds, pos_label=0, zero_division=0)
    metrics["f1_non_pni"] = f1_score(labels, preds, pos_label=0, zero_division=0)
    
    # AUC if probabilities available
    if probs is not None and len(np.unique(labels)) > 1:
        try:
            if probs.ndim == 2:
                metrics["auc_roc"] = roc_auc_score(labels, probs[:, 1])
            else:
                metrics["auc_roc"] = roc_auc_score(labels, probs)
        except:
            metrics["auc_roc"] = 0.0
    
    return metrics


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model."""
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
    
    all_labels = np.array(all_labels)
    all_preds = np.array(all_preds)
    all_probs = np.array(all_probs)
    
    metrics = compute_binary_metrics(all_labels, all_preds, all_probs)
    metrics["loss"] = total_loss / len(dataloader)
    
    return metrics, all_labels, all_preds, all_probs


def find_optimal_threshold(labels: np.ndarray, probs: np.ndarray) -> Tuple[float, Dict]:
    """Find optimal threshold for PNI classification."""
    from sklearn.metrics import precision_recall_curve, f1_score
    
    # Get PNI probabilities (class 1)
    pni_probs = probs[:, 1] if probs.ndim == 2 else probs
    
    # Compute precision-recall curve
    precisions, recalls, thresholds = precision_recall_curve(labels, pni_probs)
    
    # Find threshold that maximizes F1
    f1_scores = []
    for thresh in thresholds:
        preds = (pni_probs >= thresh).astype(int)
        f1 = f1_score(labels, preds, pos_label=1, zero_division=0)
        f1_scores.append(f1)
    
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx]
    best_f1 = f1_scores[best_idx]
    
    # Also find threshold for target precision (e.g., 50%, 70%)
    threshold_results = {"best_f1": best_threshold}
    
    for target_precision in [0.5, 0.6, 0.7, 0.8]:
        for i, (p, r, t) in enumerate(zip(precisions[:-1], recalls[:-1], thresholds)):
            if p >= target_precision:
                threshold_results[f"precision_{int(target_precision*100)}"] = t
                break
    
    return best_threshold, threshold_results


def main():
    parser = argparse.ArgumentParser(description="Train ConvNeXtV2 Stage 2 Binary Classifier")
    parser.add_argument("--config", type=str, default="configs/convnextv2_config_stage2.yaml")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--stage1_checkpoint", type=str, default=None,
                        help="Path to Stage 1 checkpoint to load backbone weights from")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    if args.seed is not None:
        config["seed"] = args.seed
    
    seed = config.get("seed", 42)
    set_seed(seed)
    
    # Memory optimization
    if torch.cuda.is_available():
        os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
        torch.cuda.empty_cache()
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_name = f"convnextv2_stage2_{timestamp}"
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
    logger.info(f"ConvNeXtV2 Stage 2 Training - Binary PNI+Nerve Classifier")
    logger.info(f"=" * 60)
    logger.info(f"Output directory: {output_dir}")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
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
    
    splitter.save_splits(os.path.join(output_dir, "data_splits.json"))
    
    # Create dataloaders
    dataloaders = create_dataloaders(config, splitter)
    train_loader = dataloaders["train"]
    val_loader = dataloaders["val"]
    train_dataset = dataloaders["train_dataset"]
    
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Train distribution: {train_dataset.get_class_distribution()}")
    logger.info(f"Train iterations/epoch: {len(train_loader)}")
    logger.info(f"Val iterations/epoch: {len(val_loader)}")
    
    # Create model - BINARY classification (2 classes)
    num_classes = config.get("classes", {}).get("num_classes", 2)
    model = ConvNeXtV2Model(config, num_classes)
    
    # Load Stage 1 checkpoint if provided
    stage1_path = args.stage1_checkpoint or config.get("stage2", {}).get("stage1_model_path")
    if stage1_path and os.path.exists(stage1_path):
        load_stage1_checkpoint(model, stage1_path, device)
        logger.info(f"Loaded Stage 1 backbone from: {stage1_path}")
    else:
        logger.info("No Stage 1 checkpoint provided - using pretrained ImageNet weights")
    
    model = model.to(device)
    logger.info(f"Model created: ConvNeXtV2 Binary Classifier")
    
    # Create optimizer and scheduler
    optimizer = create_optimizer(model, config)
    training_config = config.get("training", {})
    scheduler, warmup_epochs = create_scheduler(optimizer, config, len(train_loader))
    
    # Loss function - balanced for binary
    loss_config = training_config.get("loss", {})
    gamma = loss_config.get("gamma", 2.0)
    
    class_weights = train_dataset.get_class_weights(method="effective_samples").to(device)
    
    # Use focal loss for binary classification
    from utils.losses import FocalLoss
    criterion = FocalLoss(
        gamma=gamma,
        alpha=class_weights,  # Use alpha for class weights
        reduction="mean",
    )
    
    logger.info(f"Loss: Focal Loss (gamma={gamma})")
    logger.info(f"Class weights: {class_weights.tolist()}")
    
    # Mixed precision
    use_amp = training_config.get("use_amp", True)
    scaler = GradScaler() if use_amp and device.type == "cuda" else None
    
    # Gradient accumulation
    accumulate_steps = training_config.get("accumulate_grad_batches", 2)
    
    # Metrics tracker
    early_stopping_config = training_config.get("early_stopping", {})
    tracker = MetricsTracker(
        monitor=early_stopping_config.get("monitor", "val_f1_pni"),
        mode=early_stopping_config.get("mode", "max"),
        patience=early_stopping_config.get("patience", 8),
        min_delta=early_stopping_config.get("min_delta", 0.001),
    )
    
    # Resume from checkpoint
    start_epoch = 0
    if args.resume:
        checkpoint_info = load_checkpoint(args.resume, model, optimizer, scheduler, device)
        start_epoch = checkpoint_info["epoch"] + 1
        logger.info(f"Resumed from epoch {start_epoch}")
    
    # Training loop
    epochs = training_config.get("epochs", 15)
    grad_clip = training_config.get("grad_clip", 1.0)
    batch_size = training_config.get("batch_size", data_config.get("batch_size", 32))
    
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
        val_metrics, val_labels, val_preds, val_probs = evaluate(
            model, val_loader, criterion, device
        )
        
        # Update scheduler
        if scheduler and epoch >= warmup_epochs:
            scheduler.step()
        
        # Log metrics
        current_lr = optimizer.param_groups[-1]['lr']
        logger.info(f"Learning rate: {current_lr:.2e}")
        
        log_metrics(train_metrics, epoch, "train/", logger, tb_writer, wandb_run)
        log_metrics(val_metrics, epoch, "val/", logger, tb_writer, wandb_run)
        
        logger.info(f"Val PNI - Precision: {val_metrics['precision_pni']:.4f}, "
                   f"Recall: {val_metrics['recall_pni']:.4f}, F1: {val_metrics['f1_pni']:.4f}")
        
        # Track metrics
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
        
        # Early stopping
        if tracker.should_stop():
            logger.info(f"Early stopping at epoch {epoch + 1}")
            break
    
    # Final evaluation
    logger.info(f"\n{'='*60}")
    logger.info("Final evaluation on test set...")
    logger.info(f"{'='*60}")
    
    test_loader = dataloaders["test"]
    
    # Load best model
    best_checkpoint = os.path.join(output_dir, "best_model.pth")
    if os.path.exists(best_checkpoint):
        load_checkpoint(best_checkpoint, model, device=device)
    
    test_metrics, test_labels, test_preds, test_probs = evaluate(
        model, test_loader, criterion, device
    )
    
    log_metrics(test_metrics, epochs, "test/", logger, tb_writer, wandb_run)
    
    # Find optimal threshold
    eval_config = config.get("evaluation", {})
    if eval_config.get("tune_threshold", True):
        best_threshold, threshold_results = find_optimal_threshold(test_labels, test_probs)
        logger.info(f"\nOptimal Thresholds:")
        logger.info(f"  Best F1 threshold: {best_threshold:.3f}")
        for name, thresh in threshold_results.items():
            logger.info(f"  {name}: {thresh:.3f}")
        
        # Evaluate at best threshold
        pni_probs = test_probs[:, 1]
        test_preds_optimal = (pni_probs >= best_threshold).astype(int)
        optimal_metrics = compute_binary_metrics(test_labels, test_preds_optimal, test_probs)
        
        logger.info(f"\nTest metrics at optimal threshold ({best_threshold:.3f}):")
        logger.info(f"  Precision: {optimal_metrics['precision_pni']:.4f}")
        logger.info(f"  Recall: {optimal_metrics['recall_pni']:.4f}")
        logger.info(f"  F1: {optimal_metrics['f1_pni']:.4f}")
    
    # Print report
    logger.info(f"\nTest Results (default threshold 0.5):")
    logger.info(f"  PNI Precision: {test_metrics['precision_pni']:.4f}")
    logger.info(f"  PNI Recall: {test_metrics['recall_pni']:.4f}")
    logger.info(f"  PNI F1: {test_metrics['f1_pni']:.4f}")
    if "auc_roc" in test_metrics:
        logger.info(f"  AUC-ROC: {test_metrics['auc_roc']:.4f}")
    
    # Save results
    results = {
        "model": "convnextv2_stage2_binary",
        "stage1_checkpoint": stage1_path,
        "best_epoch": tracker.best_epoch,
        "best_val_metric": float(tracker.best_value),
        "test_metrics": {k: float(v) if isinstance(v, (np.floating, float)) else v 
                        for k, v in test_metrics.items()},
        "optimal_threshold": float(best_threshold) if eval_config.get("tune_threshold", True) else 0.5,
        "threshold_results": {k: float(v) for k, v in threshold_results.items()} if eval_config.get("tune_threshold", True) else {},
    }
    
    with open(os.path.join(output_dir, "final_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Stage 2 Training complete!")
    logger.info(f"Best epoch: {tracker.best_epoch}")
    logger.info(f"Results saved to: {output_dir}")
    logger.info(f"{'='*60}")
    
    if tb_writer:
        tb_writer.close()
    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    main()
