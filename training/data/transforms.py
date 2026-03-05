"""
Pathology-specific image transformations and augmentations.

Implements augmentations optimized for H&E stained histopathology images,
with special handling for the rare PNI class.
"""

import random
import numpy as np
import cv2
from typing import Dict, Optional, Tuple, List

import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(
    img_size: int = 224,
    config: Optional[Dict] = None,
) -> A.Compose:
    """
    Get training augmentation pipeline for pathology images.
    
    Includes:
    - Geometric: flips, rotations, elastic deformation
    - Color: brightness, contrast, saturation, hue jitter
    - Stain: H&E-specific color augmentation
    - Noise: Gaussian noise, blur
    - Cutout: Coarse dropout for regularization
    
    Args:
        img_size: Output image size
        config: Augmentation configuration dict
        
    Returns:
        Albumentations Compose transform
    """
    if config is None:
        config = {}
    
    # Extract config values with defaults
    geo_config = config.get("geometric", {})
    color_config = config.get("color", {})
    stain_config = config.get("stain", {})
    advanced_config = config.get("advanced", {})
    
    transforms = []
    
    # ========== Geometric Augmentations ==========
    # Flips (very important for pathology - no orientation bias)
    transforms.append(A.HorizontalFlip(p=geo_config.get("horizontal_flip", 0.5)))
    transforms.append(A.VerticalFlip(p=geo_config.get("vertical_flip", 0.5)))
    
    # 90-degree rotations (pathology images have no preferred orientation)
    if geo_config.get("rotation_90", True):
        transforms.append(A.RandomRotate90(p=1.0))
    
    # Small affine transformations
    transforms.append(A.ShiftScaleRotate(
        shift_limit=0.1,
        scale_limit=0.15,
        rotate_limit=15,
        border_mode=cv2.BORDER_REFLECT_101,
        p=0.5,
    ))
    
    # Elastic deformation (mimics tissue variation)
    if advanced_config.get("elastic_transform", 0.1) > 0:
        transforms.append(A.ElasticTransform(
            alpha=50,
            sigma=10,
            border_mode=cv2.BORDER_REFLECT_101,
            p=advanced_config.get("elastic_transform", 0.1),
        ))
    
    # ========== Color/Stain Augmentations ==========
    # Standard color jitter
    transforms.append(A.ColorJitter(
        brightness=color_config.get("brightness", 0.2),
        contrast=color_config.get("contrast", 0.2),
        saturation=color_config.get("saturation", 0.2),
        hue=color_config.get("hue", 0.1),
        p=0.8,
    ))
    
    # H&E-specific stain augmentation
    if stain_config.get("enabled", True):
        transforms.append(HEDJitter(
            theta=0.05,  # Rotation in HED color space
            p=0.5,
        ))
    
    # RGB shift (simulates staining variation)
    transforms.append(A.RGBShift(
        r_shift_limit=20,
        g_shift_limit=20,
        b_shift_limit=20,
        p=0.3,
    ))
    
    # ========== Noise/Blur Augmentations ==========
    # Gaussian blur (simulates focus variation)
    if advanced_config.get("gaussian_blur", 0.1) > 0:
        transforms.append(A.GaussianBlur(
            blur_limit=(3, 5),
            p=advanced_config.get("gaussian_blur", 0.1),
        ))
    
    # Gaussian noise (simulates acquisition noise)
    if advanced_config.get("gaussian_noise", 0.1) > 0:
        # New albumentations 2.0+ API: std_range instead of var_limit
        # std_range is fraction of max value (0.04-0.12 for uint8 images)
        transforms.append(A.GaussNoise(
            std_range=(0.04, 0.12),  # Equivalent to var_limit=(10, 30) for uint8
            p=advanced_config.get("gaussian_noise", 0.1),
        ))
    
    # ========== Cutout/Dropout Augmentation ==========
    if advanced_config.get("coarse_dropout", 0.1) > 0:
        # New albumentations 2.0+ API: uses ranges instead of min/max
        transforms.append(A.CoarseDropout(
            num_holes_range=(2, 8),  # (min_holes, max_holes)
            hole_height_range=(img_size // 16, img_size // 8),  # (min, max) in pixels
            hole_width_range=(img_size // 16, img_size // 8),   # (min, max) in pixels
            fill=0,  # fill_value renamed to fill
            p=advanced_config.get("coarse_dropout", 0.1),
        ))
    
    # ========== Final Processing ==========
    # Ensure correct size
    transforms.append(A.Resize(img_size, img_size))
    
    # Normalize and convert to tensor
    transforms.append(A.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ))
    transforms.append(ToTensorV2())
    
    return A.Compose(transforms)


def get_val_transforms(
    img_size: int = 224,
    config: Optional[Dict] = None,
) -> A.Compose:
    """
    Get validation/test transform pipeline.
    
    Only includes resize and normalization (no augmentation).
    
    Args:
        img_size: Output image size
        config: Transform configuration dict
        
    Returns:
        Albumentations Compose transform
    """
    transforms = [
        A.Resize(img_size, img_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ]
    
    return A.Compose(transforms)


def get_pni_augments(
    img_size: int = 224,
    config: Optional[Dict] = None,
) -> A.Compose:
    """
    Get extra aggressive augmentations for PNI class.
    
    Used for oversampled PNI patches to increase diversity.
    
    Args:
        img_size: Output image size
        config: Augmentation configuration dict
        
    Returns:
        Albumentations Compose transform
    """
    if config is None:
        config = {}
    
    transforms = [
        # More aggressive geometric
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=1.0),
        A.ShiftScaleRotate(
            shift_limit=0.15,
            scale_limit=0.2,
            rotate_limit=30,
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.7,
        ),
        
        # More aggressive color
        A.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.3,
            hue=0.15,
            p=0.9,
        ),
        
        # H&E stain augmentation
        HEDJitter(theta=0.08, p=0.7),
        
        # More coarse dropout
        A.CoarseDropout(
            num_holes_range=(4, 12),  # (min_holes, max_holes)
            hole_height_range=(img_size // 12, img_size // 6),  # (min, max) in pixels
            hole_width_range=(img_size // 12, img_size // 6),   # (min, max) in pixels
            fill=0,  # fill_value renamed to fill
            p=0.3,
        ),
        
        # Random erasing
        A.OneOf([
            A.GridDistortion(p=1.0, distort_limit=0.3),
            A.OpticalDistortion(p=1.0, distort_limit=0.3),
        ], p=0.2),
        
        # Final processing
        A.Resize(img_size, img_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
        ToTensorV2(),
    ]
    
    return A.Compose(transforms)


class HEDJitter(A.ImageOnlyTransform):
    """
    H&E-specific color augmentation in HED color space.
    
    Hematoxylin-Eosin-DAB (HED) stain is used in pathology.
    This augmentation rotates colors in HED space to simulate
    staining variation between labs/scanners.
    """
    
    def __init__(self, theta: float = 0.05, p: float = 0.5):
        """
        Args:
            theta: Maximum rotation angle in HED space
            p: Probability of applying
        """
        super().__init__(p=p)
        self.theta = theta
    
    def apply(self, img: np.ndarray, **params) -> np.ndarray:
        # RGB to HED conversion matrix
        rgb_to_hed = np.array([
            [0.65, 0.70, 0.29],
            [0.07, 0.99, 0.11],
            [0.27, 0.57, 0.78],
        ])
        
        # Avoid log of zero
        img_float = img.astype(np.float32) / 255.0 + 1e-6
        
        # Convert to optical density
        od = -np.log(img_float)
        
        # Convert to HED
        try:
            hed_from_rgb = np.linalg.inv(rgb_to_hed)
            hed = np.dot(od.reshape(-1, 3), hed_from_rgb.T).reshape(img.shape)
        except np.linalg.LinAlgError:
            return img
        
        # Random perturbation
        alpha = 1.0 + random.uniform(-self.theta, self.theta)
        beta = random.uniform(-self.theta, self.theta)
        
        hed[:, :, 0] = hed[:, :, 0] * alpha + beta  # Hematoxylin
        hed[:, :, 1] = hed[:, :, 1] * alpha + beta  # Eosin
        
        # Convert back to OD
        od_aug = np.dot(hed.reshape(-1, 3), rgb_to_hed.T).reshape(img.shape)
        
        # Convert back to RGB
        rgb_aug = np.exp(-od_aug) - 1e-6
        rgb_aug = np.clip(rgb_aug * 255, 0, 255).astype(np.uint8)
        
        return rgb_aug
    
    def get_transform_init_args_names(self) -> Tuple[str, ...]:
        return ("theta",)


class MixUp:
    """
    MixUp augmentation for patch classification.
    
    Mixes two images and their labels with a random weight.
    Particularly useful for rare classes like PNI.
    """
    
    def __init__(self, alpha: float = 0.2):
        """
        Args:
            alpha: Beta distribution parameter
        """
        self.alpha = alpha
    
    def __call__(
        self,
        img1: np.ndarray,
        label1: int,
        img2: np.ndarray,
        label2: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Mix two images and labels.
        
        Returns:
            mixed_img: Mixed image
            mixed_label: Soft label [num_classes] with mix weights
        """
        lam = np.random.beta(self.alpha, self.alpha)
        
        mixed_img = (lam * img1 + (1 - lam) * img2).astype(np.uint8)
        
        # Soft labels
        mixed_label = np.zeros(4)  # 4 classes
        mixed_label[label1] = lam
        mixed_label[label2] = 1 - lam
        
        return mixed_img, mixed_label


class CutMix:
    """
    CutMix augmentation for patch classification.
    
    Cuts a region from one image and pastes it onto another.
    """
    
    def __init__(self, alpha: float = 1.0):
        """
        Args:
            alpha: Beta distribution parameter
        """
        self.alpha = alpha
    
    def __call__(
        self,
        img1: np.ndarray,
        label1: int,
        img2: np.ndarray,
        label2: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply CutMix to two images.
        
        Returns:
            mixed_img: Mixed image
            mixed_label: Soft label [num_classes] with mix weights
        """
        h, w = img1.shape[:2]
        lam = np.random.beta(self.alpha, self.alpha)
        
        # Get random box
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(w * cut_rat)
        cut_h = int(h * cut_rat)
        
        cx = np.random.randint(w)
        cy = np.random.randint(h)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, w)
        bby1 = np.clip(cy - cut_h // 2, 0, h)
        bbx2 = np.clip(cx + cut_w // 2, 0, w)
        bby2 = np.clip(cy + cut_h // 2, 0, h)
        
        # Apply cutmix
        mixed_img = img1.copy()
        mixed_img[bby1:bby2, bbx1:bbx2] = img2[bby1:bby2, bbx1:bbx2]
        
        # Adjust lambda based on actual box size
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (w * h))
        
        # Soft labels
        mixed_label = np.zeros(4)  # 4 classes
        mixed_label[label1] = lam
        mixed_label[label2] = 1 - lam
        
        return mixed_img, mixed_label
