"""
Whole Slide Image processor for patch extraction.
"""

import os
from typing import Iterator, Tuple, Optional, List
import numpy as np
from PIL import Image

try:
    import openslide
    HAS_OPENSLIDE = True
except ImportError:
    HAS_OPENSLIDE = False


class WSIProcessor:
    """
    Process whole slide images for patch-based inference.
    
    Extracts patches using a sliding window approach and tracks
    coordinates for GeoJSON export.
    """
    
    def __init__(
        self,
        wsi_path: str,
        patch_size: int = 224,
        level: int = 0,
        stride: Optional[int] = None,
        tissue_threshold: float = 0.1,
        background_value: int = 220,
    ):
        """
        Initialize WSI processor.
        
        Args:
            wsi_path: Path to whole slide image file
            patch_size: Size of patches to extract (in level coordinates)
            level: Pyramid level to extract from
            stride: Stride between patches (default: patch_size, no overlap)
            tissue_threshold: Minimum tissue fraction to consider a patch
            background_value: Pixel value threshold for background detection
        """
        if not HAS_OPENSLIDE:
            raise ImportError("openslide-python is required for WSI processing")
        
        self.wsi_path = wsi_path
        self.patch_size = patch_size
        self.level = level
        self.stride = stride if stride is not None else patch_size
        self.tissue_threshold = tissue_threshold
        self.background_value = background_value
        
        # Open slide
        self.slide = openslide.OpenSlide(wsi_path)
        
        # Get dimensions
        self.level_dims = self.slide.level_dimensions[level]
        self.level0_dims = self.slide.level_dimensions[0]
        self.downsample = self.slide.level_downsamples[level]
        
        # Calculate patch size in level 0 coordinates
        self.patch_size_level0 = int(patch_size * self.downsample)
        self.stride_level0 = int(self.stride * self.downsample)
        
        # Calculate grid
        self.n_cols = (self.level_dims[0] - patch_size) // self.stride + 1
        self.n_rows = (self.level_dims[1] - patch_size) // self.stride + 1
        self.total_patches = self.n_cols * self.n_rows
        
        # Slide ID from filename
        self.slide_id = os.path.splitext(os.path.basename(wsi_path))[0]
    
    def get_slide_info(self) -> dict:
        """Get slide metadata."""
        return {
            "slide_id": self.slide_id,
            "wsi_path": self.wsi_path,
            "level0_dimensions": self.level0_dims,
            "level_dimensions": self.level_dims,
            "extraction_level": self.level,
            "downsample_factor": self.downsample,
            "patch_size": self.patch_size,
            "patch_size_level0": self.patch_size_level0,
            "stride": self.stride,
            "stride_level0": self.stride_level0,
            "grid_size": (self.n_cols, self.n_rows),
            "total_patches": self.total_patches,
        }
    
    def _is_tissue(self, patch: np.ndarray) -> bool:
        """
        Check if patch contains sufficient tissue.
        
        Args:
            patch: RGB patch as numpy array
            
        Returns:
            True if patch contains tissue above threshold
        """
        # Convert to grayscale
        gray = np.mean(patch, axis=2)
        
        # Count non-background pixels
        tissue_pixels = np.sum(gray < self.background_value)
        tissue_fraction = tissue_pixels / (patch.shape[0] * patch.shape[1])
        
        return tissue_fraction >= self.tissue_threshold
    
    def extract_patch(self, x_level0: int, y_level0: int) -> Optional[np.ndarray]:
        """
        Extract a single patch at level 0 coordinates.
        
        Args:
            x_level0: X coordinate in level 0
            y_level0: Y coordinate in level 0
            
        Returns:
            RGB patch as numpy array or None if out of bounds
        """
        try:
            region = self.slide.read_region(
                (x_level0, y_level0),
                self.level,
                (self.patch_size, self.patch_size)
            )
            # Convert RGBA to RGB
            patch = np.array(region.convert("RGB"))
            return patch
        except Exception as e:
            print(f"Error extracting patch at ({x_level0}, {y_level0}): {e}")
            return None
    
    def extract_patches(
        self,
        filter_tissue: bool = True,
        return_coords: bool = True,
    ) -> Iterator[Tuple[np.ndarray, Tuple[int, int]]]:
        """
        Extract all patches from the slide.
        
        Args:
            filter_tissue: Skip patches without tissue
            return_coords: Return level 0 coordinates with patches
            
        Yields:
            Tuple of (patch, (x_level0, y_level0))
        """
        for row in range(self.n_rows):
            for col in range(self.n_cols):
                # Calculate coordinates in level space
                x_level = col * self.stride
                y_level = row * self.stride
                
                # Convert to level 0 coordinates
                x_level0 = int(x_level * self.downsample)
                y_level0 = int(y_level * self.downsample)
                
                # Extract patch
                patch = self.extract_patch(x_level0, y_level0)
                
                if patch is None:
                    continue
                
                # Check for tissue
                if filter_tissue and not self._is_tissue(patch):
                    continue
                
                if return_coords:
                    yield patch, (x_level0, y_level0)
                else:
                    yield patch
    
    def get_patch_coordinates(
        self,
        filter_tissue: bool = False
    ) -> List[Tuple[int, int]]:
        """
        Get all patch coordinates without extracting images.
        
        Args:
            filter_tissue: Filter out background patches (slower, requires reading)
            
        Returns:
            List of (x_level0, y_level0) coordinates
        """
        coords = []
        
        for row in range(self.n_rows):
            for col in range(self.n_cols):
                x_level = col * self.stride
                y_level = row * self.stride
                x_level0 = int(x_level * self.downsample)
                y_level0 = int(y_level * self.downsample)
                
                if filter_tissue:
                    patch = self.extract_patch(x_level0, y_level0)
                    if patch is None or not self._is_tissue(patch):
                        continue
                
                coords.append((x_level0, y_level0))
        
        return coords
    
    def create_thumbnail(self, max_size: int = 1024) -> np.ndarray:
        """
        Create a thumbnail of the slide.
        
        Args:
            max_size: Maximum dimension of thumbnail
            
        Returns:
            RGB thumbnail as numpy array
        """
        # Get appropriate level for thumbnail
        thumb_level = self.slide.get_best_level_for_downsample(
            max(self.level0_dims) / max_size
        )
        thumb_dims = self.slide.level_dimensions[thumb_level]
        
        # Read thumbnail
        thumbnail = self.slide.read_region((0, 0), thumb_level, thumb_dims)
        thumbnail = np.array(thumbnail.convert("RGB"))
        
        # Resize if needed
        if max(thumbnail.shape[:2]) > max_size:
            scale = max_size / max(thumbnail.shape[:2])
            new_size = (int(thumbnail.shape[1] * scale), int(thumbnail.shape[0] * scale))
            thumbnail = np.array(Image.fromarray(thumbnail).resize(new_size, Image.LANCZOS))
        
        return thumbnail
    
    def close(self):
        """Close the slide."""
        if hasattr(self, 'slide') and self.slide:
            try:
                self.slide.close()
            except Exception:
                pass  # Already closed
            self.slide = None
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False
    
    def __del__(self):
        self.close()
