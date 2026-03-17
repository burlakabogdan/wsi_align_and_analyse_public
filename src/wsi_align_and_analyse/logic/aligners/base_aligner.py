"""Base class for WSI alignment plugins."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Tuple, Optional
import numpy as np

from ..warp_field import WarpField


class BaseAligner(ABC):
    """Abstract base class for all alignment methods.
    
    Each aligner plugin must inherit from this class and implement
    the required methods and properties.
    """
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name shown in GUI dropdown.
        
        Example: "SIFT Affine (Phase-Corr)"
        """
        pass
    
    @property
    @abstractmethod
    def identifier(self) -> str:
        """Unique identifier for database storage.
        
        Should be stable across versions. Use snake_case.
        Example: "phase_sift_affine"
        """
        pass
    
    @property
    def description(self) -> str:
        """Optional description of the alignment method.
        
        Returns:
            Description text or empty string.
        """
        return ""

    @property
    def requires_landmarks(self) -> bool:
        """True if this aligner needs pre-set landmarks (e.g. SmartLandmarkAligner).

        Aligners that return True are excluded from the Auto-Alignment dialog
        and must be invoked via the dedicated Landmark dialog instead.
        """
        return False
    
    @abstractmethod
    def align(
        self, 
        ref_wsi_path: Path, 
        mov_wsi_path: Path,
        thumbnail_size: int = 8192,
        *,
        ref_cache_dir: Optional[Path] = None,
        mov_cache_dir: Optional[Path] = None,
    ) -> Tuple[WarpField, float]:
        """Perform alignment between reference and moving WSI.
        
        Args:
            ref_wsi_path: Path to reference WSI file
            mov_wsi_path: Path to moving WSI file  
            thumbnail_size: Maximum thumbnail dimension for alignment
            ref_cache_dir: Optional cache dir for reference WSI (for mask caching)
            mov_cache_dir: Optional cache dir for moving WSI (for mask caching)
            
        Returns:
            Tuple of (warp_field, dice_coefficient) where:
            - warp_field: WarpField object representing the transform at full resolution
            - dice_coefficient: Overlap metric (0.0 to 1.0)
        """
        pass
