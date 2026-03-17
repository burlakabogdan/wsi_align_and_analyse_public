"""Two-step WSI alignment combining rough and fine registration."""

from pathlib import Path
from typing import Optional, Tuple
import logging

import cv2
import numpy as np

from .config_loader import get_config
from .fine_align import fine_affine
from .mask_tools import bbox_shift_by_masks, border_shift_by_masks
from .thumbnail_loader import ThumbnailLoader
from .tissue_mask_cache import get_tissue_mask
from ..wsi.importer import WSIImporter

log = logging.getLogger(__name__)


def dice_coeff(a: np.ndarray, b: np.ndarray) -> float:
    """Calculates the Dice similarity coefficient between two boolean masks."""
    return 2 * np.sum(a * b) / (np.sum(a) + np.sum(b) + 1e-6)



def _load_thumbnail_and_mask(
    wsi_path: Path,
    size: int,
    cache_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Load thumbnail, mask, and downsample factor."""
    img = ThumbnailLoader.get(wsi_path, size=size)
    mask = get_tissue_mask(wsi_path, img, cache_dir=cache_dir)

    importer = WSIImporter(wsi_path)
    try:
        full_w = importer.metadata.width
        thumb_w = img.shape[1]
        downsample_factor = full_w / thumb_w
    finally:
        close = getattr(importer, "close", None)
        if callable(close):
            close()

    return img, mask, downsample_factor



def run_two_step_alignment(
    ref_wsi_path: Path,
    mov_wsi_path: Path,
    *,
    thumbnail_size: int = 8192,
    ref_cache_dir: Optional[Path] = None,
    mov_cache_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, float]:
    """
    Performs a two-step alignment and returns the final transformation matrix and Dice score.

    Args:
        ref_wsi_path: Path to the reference WSI file.
        mov_wsi_path: Path to the moving WSI file.
        thumbnail_size: The maximum size of the thumbnail side for alignment.
        ref_cache_dir: Optional central cache directory for ref slide.
        mov_cache_dir: Optional central cache directory for mov slide.

    Returns:
        A tuple containing:
        - M_full_res (np.ndarray): The 2x3 affine transformation matrix for full-resolution images.
        - dice (float): The Dice similarity coefficient.
    """
    try:
        log.info("\n--- Starting Two-Step Alignment ---")
        log.info(f"Reference WSI: {ref_wsi_path.name}")
        log.info(f"Moving WSI: {mov_wsi_path.name}")
        log.info(f"Thumbnail size: {thumbnail_size}")

        log.info("\nStep 1: Loading thumbnails and masks...")
        ref_img, ref_mask, ref_downsample = _load_thumbnail_and_mask(ref_wsi_path, thumbnail_size, cache_dir=ref_cache_dir)
        mov_img, mov_mask, mov_downsample = _load_thumbnail_and_mask(mov_wsi_path, thumbnail_size, cache_dir=mov_cache_dir)
        log.info(f"  - Reference thumbnail shape: {ref_img.shape}, Mask sum: {np.sum(ref_mask > 0)}")
        log.info(f"  - Moving thumbnail shape: {mov_img.shape}, Mask sum: {np.sum(mov_mask > 0)}")

        if ref_img.shape != mov_img.shape:
            log.info(f"  - Resizing moving thumbnail from {mov_img.shape} to {ref_img.shape}")
            mov_img = cv2.resize(mov_img, (ref_img.shape[1], ref_img.shape[0]))
            mov_mask = cv2.resize(mov_mask.astype(np.uint8), (ref_img.shape[1], ref_img.shape[0]), interpolation=cv2.INTER_NEAREST)

        log.info("\nStep 2: Rough alignment (phase correlation on borders)...")
        dx_centroid, dy_centroid = bbox_shift_by_masks(ref_mask, mov_mask)
        log.debug(f"Centroid method: dx={dx_centroid}, dy={dy_centroid}")

        try:
            dx_phase, dy_phase = border_shift_by_masks(ref_mask, mov_mask, width=8)
            log.debug(f"Phase correlation method: dx={dx_phase:.1f}, dy={dy_phase:.1f}")
            dx_rough, dy_rough = dx_phase, dy_phase
        except Exception as exc:
            log.warning(f"Phase correlation failed: {exc}, falling back to centroid")
            dx_rough, dy_rough = dx_centroid, dy_centroid

        M_bbox = np.array([[1, 0, dx_rough], [0, 1, dy_rough]], dtype=np.float32)
        log.info(f"  - Calculated rough transform:\n{M_bbox}")
        mov_img_warped = cv2.warpAffine(mov_img, M_bbox, (ref_img.shape[1], ref_img.shape[0]))
        mov_mask_warped = cv2.warpAffine(mov_mask, M_bbox, (ref_img.shape[1], ref_img.shape[0]), flags=cv2.INTER_NEAREST)

        log.info("\nStep 3: Fine alignment (affine transform)...")
        fine_cfg = get_config().alignment.fine
        M_flat = fine_affine(
            ref_img,
            mov_img_warped,
            mask_ref=ref_mask,
            mask_mov=mov_mask_warped,
            detector=fine_cfg.detector,
            max_features=25000,
            ransac_thresh=2.5,
            ransac_iters=10000,
            remove_scale=True,
        )
        M_residual = np.array(M_flat).reshape(2, 3)
        log.info(f"  - Calculated fine transform:\n{M_residual}")

        log.info("\nStep 4: Composing and scaling transforms...")
        M_bbox_3x3 = np.vstack([M_bbox, [0, 0, 1]])
        M_residual_3x3 = np.vstack([M_residual, [0, 0, 1]])
        M_final_3x3 = M_residual_3x3 @ M_bbox_3x3
        M_final_thumb = M_final_3x3[:2, :]

        M_full_res = M_final_thumb.copy()
        M_full_res[0, 2] = M_final_thumb[0, 2] * ref_downsample
        M_full_res[1, 2] = M_final_thumb[1, 2] * ref_downsample

        log.debug("=" * 80)
        log.debug("AUTO-ALIGNMENT VALUES:")
        log.debug("  Transform matrix (will be split into pos + matrix):")
        log.debug(f"    m00={M_full_res[0,0]:.6f}, m01={M_full_res[0,1]:.6f}, m02={M_full_res[0,2]:.1f}")
        log.debug(f"    m10={M_full_res[1,0]:.6f}, m11={M_full_res[1,1]:.6f}, m12={M_full_res[1,2]:.1f}")
        log.debug("  (After save: pos_x=m02, pos_y=m12, matrix m02/m12 will be 0)")
        log.debug("=" * 80)

        log.info("\nStep 5: Calculating Dice coefficient...")
        dice = calculate_dice_for_transform(
            ref_wsi_path,
            mov_wsi_path,
            M_full_res,
            thumbnail_size=thumbnail_size,
            ref_cache_dir=ref_cache_dir,
            mov_cache_dir=mov_cache_dir,
        )
        log.info(f"  - Dice coefficient: {dice:.4f}")

        return M_full_res, dice

    except Exception as exc:
        log.error(f"ERROR during alignment: {exc}")
        import traceback

        traceback.print_exc()
        return np.eye(2, 3), 0.0



def calculate_dice_for_transform(
    ref_wsi_path: Path,
    mov_wsi_path: Path,
    transform_matrix: np.ndarray,
    thumbnail_size: int = 8192,
    ref_cache_dir: Optional[Path] = None,
    mov_cache_dir: Optional[Path] = None,
) -> float:
    """
    Calculates the Dice coefficient for a given transform between two WSIs.

    Args:
        ref_wsi_path: Path to reference WSI
        mov_wsi_path: Path to moving WSI
        transform_matrix: 2x3 affine transform matrix (full resolution)
        thumbnail_size: Size to load thumbnails for calculation
        ref_cache_dir: Optional cache dir for reference WSI
        mov_cache_dir: Optional cache dir for moving WSI

    Returns:
        float: Dice coefficient (0.0 to 1.0)
    """
    try:
        log.debug(f"Calculating Dice for transform between {ref_wsi_path.name} and {mov_wsi_path.name}")
        log.debug(f"Transform matrix:\n{transform_matrix}")

        ref_img, ref_mask, ref_downsample = _load_thumbnail_and_mask(ref_wsi_path, thumbnail_size)
        log.debug(f"Ref mask: shape={ref_mask.shape}, sum={np.sum(ref_mask > 0)}, downsample={ref_downsample}")

        mov_img, mov_mask, mov_downsample = _load_thumbnail_and_mask(mov_wsi_path, thumbnail_size)
        log.debug(f"Mov mask: shape={mov_mask.shape}, sum={np.sum(mov_mask > 0)}, downsample={mov_downsample}")

        if ref_mask.shape != mov_mask.shape:
            log.debug(f"Resizing mov_mask from {mov_mask.shape} to {ref_mask.shape}")
            mov_mask = cv2.resize(mov_mask.astype(np.uint8), (ref_mask.shape[1], ref_mask.shape[0]), interpolation=cv2.INTER_NEAREST)

        M_thumb = transform_matrix.copy()
        M_thumb[0, 2] = transform_matrix[0, 2] / ref_downsample
        M_thumb[1, 2] = transform_matrix[1, 2] / ref_downsample
        log.debug(f"Thumbnail transform matrix:\n{M_thumb}")

        mov_mask_aligned = cv2.warpAffine(
            mov_mask, M_thumb, (ref_mask.shape[1], ref_mask.shape[0]), flags=cv2.INTER_NEAREST
        )
        log.debug(f"Aligned mov_mask: sum={np.sum(mov_mask_aligned > 0)}")

        dice = dice_coeff((ref_mask > 0), (mov_mask_aligned > 0))
        log.debug(f"Calculated Dice: {dice:.4f}")
        return dice

    except Exception as exc:
        log.error(f"Error calculating Dice: {exc}", exc_info=True)
        import traceback

        traceback.print_exc()
        return 0.0
