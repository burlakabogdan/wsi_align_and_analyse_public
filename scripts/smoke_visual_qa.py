"""Smoke test for Visual QA backend: blend_overlay and build_checkerboard.

Run:
    .venv\Scripts\python.exe scripts\smoke_visual_qa.py

Creates two PNG images in the project root:
  - smoke_overlay.png     — should look yellow in aligned areas
  - smoke_checkerboard.png — red/blue checker pattern
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

import numpy as np
from PIL import Image

from wsi_align_and_analyse.logic.visual_qa import blend_overlay, build_checkerboard

# ---------------------------------------------------------------------------
# 1.  Create synthetic tiles
# ---------------------------------------------------------------------------
H, W = 512, 512

# Reference tile: uniform gray 128
ref = np.full((H, W, 3), 128, dtype=np.uint8)

# Moving tile: same as ref but with a 50px vertical shift (simulated misalignment)
mov = np.full((H, W, 3), 128, dtype=np.uint8)
# Add a bright rectangle SHIFTED 50px down in mov (simulates a nucleus shifted)
ref[100:150, 200:300, :] = 220   # bright spot in ref
mov[150:200, 200:300, :] = 220   # same spot shifted down by 50px in mov

# ---------------------------------------------------------------------------
# 2.  RGB Overlay — full opacity
# ---------------------------------------------------------------------------
overlay = blend_overlay(ref, mov, opacity_ref=1.0, opacity_mov=1.0)
img_overlay = Image.fromarray(overlay, "RGB")
out_overlay = ROOT / "smoke_overlay.png"
img_overlay.save(out_overlay)
print(f"[OK] Overlay saved: {out_overlay}")
print(f"     Aligned region (rows 200-250, cols 200-300) should look neutral gray.")
print(f"     Misaligned spots: rows 100-150 → pure red (ref only);")
print(f"                       rows 150-200 → pure green (mov only).")

# Verify: in the aligned gray region (far from the spots), R == G
aligned_region = overlay[300:400, 300:400]
assert np.all(aligned_region[:, :, 0] == aligned_region[:, :, 1]), \
    "FAIL: R != G in aligned gray region"
assert np.all(aligned_region[:, :, 2] == 0), \
    "FAIL: B channel not zero in aligned region"
print("[OK] Assertion: aligned region R==G, B==0 ✓")

# Verify misalignment: ref-only spot (rows 100-149) → R > 0, G == 0 
ref_spot = overlay[100:150, 200:300]
assert ref_spot[:, :, 0].mean() > 100, "FAIL: ref spot not visible in R channel"
assert ref_spot[:, :, 1].mean() < ref_spot[:, :, 0].mean(), \
    "FAIL: G should be lower than R in ref-only spot"
print("[OK] Assertion: ref-only spot visible in R channel ✓")

# ---------------------------------------------------------------------------
# 3.  RGB Overlay — opacity test (ref=0.5)
# ---------------------------------------------------------------------------
overlay_half = blend_overlay(ref, mov, opacity_ref=0.5, opacity_mov=1.0)
# Gray region: R should be ~64 (128*0.5), G should be ~128
gray_r = overlay_half[300:400, 300:400, 0].mean()
gray_g = overlay_half[300:400, 300:400, 1].mean()
assert abs(gray_r - 64) < 5, f"FAIL: expected R~64, got {gray_r:.1f}"
assert abs(gray_g - 128) < 5, f"FAIL: expected G~128, got {gray_g:.1f}"
print(f"[OK] Assertion: opacity_ref=0.5 → R≈64 ({gray_r:.1f}), G≈128 ({gray_g:.1f}) ✓")

# ---------------------------------------------------------------------------
# 4.  Checkerboard
# ---------------------------------------------------------------------------
ref_red  = np.zeros((H, W, 3), dtype=np.uint8); ref_red[:, :, 0] = 255
mov_blue = np.zeros((H, W, 3), dtype=np.uint8); mov_blue[:, :, 2] = 255

checker = build_checkerboard(ref_red, mov_blue, cell_size_px=64)
img_checker = Image.fromarray(checker, "RGB")
out_checker = ROOT / "smoke_checkerboard.png"
img_checker.save(out_checker)
print(f"[OK] Checkerboard saved: {out_checker}")
print( "     Should show alternating red/blue 64×64 squares.")

# Top-left cell (0,0) → even → ref (red)
assert checker[0, 0, 0] == 255 and checker[0, 0, 2] == 0, \
    "FAIL: top-left cell should be red (ref)"
# Cell (0,1) → odd → mov (blue)
assert checker[0, 64, 2] == 255 and checker[0, 64, 0] == 0, \
    "FAIL: second cell should be blue (mov)"
print("[OK] Assertion: checkerboard cells correct ✓")

# Grid shift by one cell → flip colors
checker_shifted = build_checkerboard(
    ref_red, mov_blue, cell_size_px=64, offset_x=64, offset_y=0
)
assert checker_shifted[0, 0, 2] == 255, \
    "FAIL: after 1-cell shift, top-left should be blue (mov)"
print("[OK] Assertion: grid shift flips cells ✓")

print()
print("=" * 50)
print("ALL SMOKE TESTS PASSED")
print(f"Open {out_overlay.name} and {out_checker.name} in the project root to inspect visually.")
