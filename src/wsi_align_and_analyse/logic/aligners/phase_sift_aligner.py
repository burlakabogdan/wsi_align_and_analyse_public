"""SIFT Affine alignment with phase correlation rough alignment."""

from pathlib import Path
from typing import Tuple, Optional
import numpy as np

from .base_aligner import BaseAligner
from ..warp_field import AffineWarpField, WarpField


class PhaseSIFTAligner(BaseAligner):
    """Two-step alignment using phase correlation + SIFT feature matching.
    
    Steps:
    1. Rough alignment via phase correlation on tissue mask borders
    2. Fine affine alignment using SIFT keypoint matching with RANSAC
    """
    
    @property
    def name(self) -> str:
        return "SIFT Affine (Phase-Corr)"
    
    @property
    def identifier(self) -> str:
        return "phase_sift_affine"
    
    @property
    def description(self) -> str:
        return (
            "Two-step alignment:\n"
            "1. Rough translation via phase correlation on tissue borders\n"
            "2. Fine affine transform using SIFT feature matching"
        )
    
    def align(
        self,
        ref_wsi_path: Path,
        mov_wsi_path: Path,
        thumbnail_size: int = 8192,
        *,
        ref_cache_dir: Optional[Path] = None,
        mov_cache_dir: Optional[Path] = None,
    ) -> Tuple[WarpField, float]:
        """Execute two-step alignment.
        
        Args:
            ref_wsi_path: Reference WSI path
            mov_wsi_path: Moving WSI path
            thumbnail_size: Thumbnail size for alignment
            ref_cache_dir: Optional cache dir for reference WSI
            mov_cache_dir: Optional cache dir for moving WSI
            
        Returns:
            (warp_field, dice_score)
        """
        # Lazy import to avoid loading WSI dependencies during plugin discovery
        from ..two_step_align import run_two_step_alignment
        
        matrix, dice = run_two_step_alignment(
            ref_wsi_path, 
            mov_wsi_path, 
            thumbnail_size=thumbnail_size,
            ref_cache_dir=ref_cache_dir,
            mov_cache_dir=mov_cache_dir,
        )
        return AffineWarpField(matrix=matrix), dice
