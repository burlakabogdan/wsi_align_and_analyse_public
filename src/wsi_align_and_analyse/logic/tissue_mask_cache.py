import os
from pathlib import Path
from typing import Union, Tuple, Optional

import cv2  # type: ignore
import numpy as np
from skimage.morphology import remove_small_holes  # type: ignore

# Entropy-based masking requires scikit-image
try:
    from skimage.filters.rank import entropy as _entropy
    from skimage.morphology import disk as _disk
except ImportError:  # graceful degradation
    _entropy = None  # type: ignore
    _disk = None  # type: ignore

__all__ = ["get_tissue_mask"]


_CACHE_DIR_NAME = ".cache"


def _ensure_cache_dir(wsi_path: Path) -> Path:
    cache_dir = wsi_path.parent / _CACHE_DIR_NAME
    cache_dir.mkdir(exist_ok=True)
    return cache_dir


def _mask_path(wsi_path: Path) -> Path:
    cache_dir = _ensure_cache_dir(wsi_path)
    return cache_dir / f"{wsi_path.stem}_mask.npy"


def _build_tissue_mask(img_rgb: np.ndarray) -> np.ndarray:
    """Build binary mask of tissue regions using HSV thresholding.

    Heuristic:
    1. Convert to HSV – background (glass / paper) is nearly white → very low
       saturation or very high value.
    2. Keep pixels with *saturation ≥ 5* **and** *value ≥ 50*.
    3. Median-blur and morphological closing clean up small holes / speckles.
    """

    if img_rgb.ndim == 2:
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_GRAY2BGR)
        hsv = cv2.cvtColor(hsv, cv2.COLOR_BGR2HSV)
    else:
        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2HSV)

    # Threshold: ignore very pale / background pixels (low S or V)
    fg = cv2.inRange(hsv, (0, 15, 40), (179, 255, 255))  # binary 0/255

    # Remove speckle noise
    fg = cv2.medianBlur(fg, 5)

    # Close gaps inside tissue
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)

    # Fill internal holes (flood-fill from border)
    h, w = fg.shape
    mask_ff = np.zeros((h + 2, w + 2), np.uint8)
    fg_flood = fg.copy()
    cv2.floodFill(fg_flood, mask_ff, (0, 0), 255)  # background -> 255
    fg_inv = cv2.bitwise_not(fg_flood)
    fg_filled = cv2.bitwise_or(fg, fg_inv)  # tissue plus filled holes

    return (fg_filled > 0)


# ----------------------------------------------------------------------------- #
# Alternative, more robust flood-fill based mask generator
# ----------------------------------------------------------------------------- #

def tissue_mask_floodfill(img_rgb: np.ndarray, blur: int = 3, tol: int = 2) -> np.ndarray:
    """Return binary mask of tissue using flood-fill from slide corners.

    Parameters
    ----------
    img_rgb : np.ndarray
        RGB thumbnail (uint8).
    blur : int, optional
        Gaussian blur kernel size (odd). Reduces scanner stripes / noise.
    tol : int, optional
        Flood-fill color tolerance in 0-255 range. Larger → more background eaten.
    """
    img = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2GRAY) if img_rgb.ndim == 3 else img_rgb
    img = cv2.GaussianBlur(img, (blur, blur), 0)

    h, w = img.shape
    mask = np.zeros((h + 2, w + 2), np.uint8)  # OpenCV floodFill needs padding

    # flood-fill from 4 corners to mark background (value 255)
    for seed in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        cv2.floodFill(img, mask, seed, 255, loDiff=tol, upDiff=tol)

    bg = (img == 255)
    tissue = np.logical_not(bg)

    # --- Morphological post-processing ---
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    # 1) Close to bridge small gaps
    tissue = cv2.morphologyEx(tissue.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel)
    # 2) Open to remove isolated foreground speckles
    tissue = cv2.morphologyEx(tissue, cv2.MORPH_OPEN, kernel)
    tissue = tissue > 0

    # Keep the largest connected component – removes debris
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(tissue.astype(np.uint8), 8)
    if num_labels > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])  # ignore background idx 0
        tissue = labels == largest

    # 3) Fill internal holes that remain inside the largest component
    h, w = tissue.shape
    holes = (~tissue).astype(np.uint8) * 255
    mask2 = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(holes, mask2, (0, 0), 0)  # flood background with 0; holes remain 255
    tissue |= (holes > 0)

    return tissue


# ----------------------------------------------------------------------------- #
# Entropy-based tissue mask (stain-agnostic, texture-dependent)
# ----------------------------------------------------------------------------- #

def tissue_mask_entropy(img_rgb: np.ndarray, *, radius: int = 9, thr: float = 3.0) -> np.ndarray:
    """Return binary tissue mask using local entropy of grayscale image.

    Parameters
    ----------
    img_rgb : np.ndarray
        RGB thumbnail (uint8).
    radius : int, default 9
        Radius of the circular neighbourhood for entropy filter.
    thr : float, default 3.0
        Threshold on entropy value – pixels with entropy > thr are kept as tissue.
    """

    if _entropy is None:
        # Fallback to floodfill if skimage not installed
        return tissue_mask_floodfill(img_rgb)

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2GRAY)
    ent_map = _entropy(gray, _disk(radius)).astype(np.float32)

    mask = ent_map > thr

    # Morphological smoothing
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask.astype(np.uint8) * 255, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = mask > 0

    # Keep largest connected component & fill holes (reuse logic from floodfill)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if num_labels > 1:
        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = labels == largest

    h, w = mask.shape
    holes = (~mask).astype(np.uint8) * 255
    mask2 = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(holes, mask2, (0, 0), 0)
    mask |= (holes > 0)

    return mask


# --------------------------------------------------------------------- #
# New CLAHE + adaptive threshold masker (stain-agnostic, blue-friendly)
# --------------------------------------------------------------------- #

def _mask_clahe_adaptive(img: np.ndarray) -> np.ndarray:
    """Return binary tissue mask using CLAHE & adaptive threshold.

    Works robustly on various blue chromogens. Steps:
        1. Convert RGB thumbnail to LAB and take L channel (intensity).
        2. Apply CLAHE (clipLimit=2.0, tileGrid=8×8) to enhance contrast.
        3. AdaptiveMean threshold (block 35, C=-4) → binary.
        4. Morphological closing (ellipse 7×7) to fill small gaps.
        5. remove_small_holes(area_threshold=5_000) for internal holes.
        6. Keep largest connected component.
    """

    # Step1: L channel
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0]

    # Step2: CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L_eq = clahe.apply(L)

    # Step3: adaptive threshold (invert so tissue=1)
    bin_img = cv2.adaptiveThreshold(
        L_eq,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        -2,
    )

    # Step4: closing
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bin_img = cv2.morphologyEx(bin_img, cv2.MORPH_CLOSE, kernel)

    # Step5: fill holes
    bin_bool = bin_img.astype(bool)
    bin_bool = remove_small_holes(bin_bool, area_threshold=5000)

    # Step6: largest CC
    bin_uint8 = (bin_bool * 255).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_uint8, connectivity=8)
    if num_labels <= 1:
        return bin_uint8  # nothing found
    # skip label 0 (background)
    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_id = 1 + int(np.argmax(areas))
    tissue_mask = np.where(labels == largest_id, 255, 0).astype(np.uint8)

    # Post-processing: convex hull of largest contour to fill gaps and unify border
    contours, _ = cv2.findContours(tissue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        hull = cv2.convexHull(np.vstack(contours))
        tissue_mask[:] = 0
        cv2.drawContours(tissue_mask, [hull], -1, 255, thickness=-1)

    # Validate mask area (must be between 1% and 95% of image)
    f = tissue_mask.mean()
    if f < 0.01 or f > 0.95:
        # fallback to entropy-based (legacy) if available
        if _entropy is not None:
            return tissue_mask_entropy(img)
        else:
            return tissue_mask  # return as-is; caller may handle
    return tissue_mask


def get_tissue_mask(
    wsi_path: Union[str, Path], 
    thumbnail: np.ndarray,
    cache_dir: Optional[Path] = None
) -> np.ndarray:
    """Return cached tissue mask for given WSI thumbnail, building it if necessary.

    Parameters
    ----------
    wsi_path : Union[str, Path]
        Absolute path to the source WSI file.
    thumbnail : np.ndarray
        RGB or grayscale thumbnail (NumPy array) used to build mask if not cached.
    cache_dir : Optional[Path], optional
        Directory where masks should be stored. If None, uses local .cache logic.
    """
    wsi_path = Path(wsi_path)
    
    if cache_dir:
        # User-specified central cache
        mask_dir = cache_dir / "masks"
        mask_dir.mkdir(parents=True, exist_ok=True)
        mask_file = mask_dir / "tissue_mask.npy"
    else:
        # Legacy/Fallback behavior
        mask_file = _mask_path(wsi_path)

    if mask_file.exists():
        try:
            return np.load(mask_file)
        except Exception:
            mask_file.unlink(missing_ok=True)  # rebuild on failure

    # --- choose algorithm: entropy-based preferred; fallback to floodfill
    mask = _mask_clahe_adaptive(thumbnail)
    try:
        np.save(mask_file, mask)
    except Exception:
        pass  # caching shouldn't break main workflow
    return mask
