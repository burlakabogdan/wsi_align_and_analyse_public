# Alignment Plugins System

This directory contains the plugin-based alignment system for WSI (Whole Slide Image) registration.

## Architecture

The system uses automatic plugin discovery to load alignment methods dynamically. All alignment plugins must inherit from `BaseAligner` and implement its abstract interface.

## Current Plugins

- **SIFT Affine (Phase-Corr)** (`phase_sift_affine`) - Two-step alignment using phase correlation for rough alignment followed by SIFT feature matching for fine affine registration.

## Creating a New Alignment Plugin

### Step 1: Create Plugin File

Create a new Python file in this directory (e.g., `my_aligner.py`):

```python
"""My custom alignment method."""

from pathlib import Path
from typing import Tuple
import numpy as np

from .base_aligner import BaseAligner


class MyCustomAligner(BaseAligner):
    """Description of your alignment method."""
    
    @property
    def name(self) -> str:
        """Display name shown in GUI dropdown."""
        return "My Custom Method"
    
    @property
    def identifier(self) -> str:
        """Unique identifier for database storage (use snake_case)."""
        return "my_custom_aligner"
    
    @property
    def description(self) -> str:
        """Optional detailed description."""
        return "Detailed explanation of the alignment approach"
    
    def align(
        self,
        ref_wsi_path: Path,
        mov_wsi_path: Path,
        thumbnail_size: int = 8192
    ) -> Tuple[np.ndarray, float]:
        """Perform alignment between reference and moving WSI.
        
        Args:
            ref_wsi_path: Path to reference WSI file
            mov_wsi_path: Path to moving WSI file
            thumbnail_size: Maximum thumbnail dimension
            
        Returns:
            Tuple of:
            - transform_matrix: 2x3 affine matrix at full resolution
            - dice_coefficient: Overlap score (0.0 to 1.0)
        """
        # Your alignment implementation here
        
        # Example return (identity transform with 0 Dice)
        transform = np.eye(2, 3, dtype=np.float32)
        dice_score = 0.0
        
        return transform, dice_score
```

### Step 2: Import Heavy Dependencies Inside Methods

To avoid loading unnecessary dependencies during plugin discovery, use lazy imports inside the `align()` method:

```python
def align(self, ref_wsi_path: Path, mov_wsi_path: Path, thumbnail_size: int = 8192):
    # Lazy import to avoid loading during discovery
    from ..some_heavy_module import heavy_function
    
    return heavy_function(ref_wsi_path, mov_wsi_path)
```

### Step 3: Auto-Discovery

**No registration needed!** The plugin will be automatically discovered when:

1. The file is placed in `logic/aligners/`
2. The class inherits from `BaseAligner`
3. The application is restarted

### Step 4: Test Your Plugin

Run the test script to verify discovery:

```bash
.\test_plugins.bat
```

Or from code:

```python
from wsi_align_and_analyse.logic.aligners import discover_aligners

aligners = discover_aligners()
print(aligners.keys())  # Should include your identifier
```

## Plugin Interface Details

### Required Properties

- **`name`** - Human-readable name for GUI display
- **`identifier`** - Unique key for database (use snake_case, should be stable)

### Optional Properties

- **`description`** - Detailed explanation of the method

### Required Methods

- **`align(ref_wsi_path, mov_wsi_path, thumbnail_size)`** - Main alignment logic
  - Must return `(transform_matrix, dice_score)`
  - `transform_matrix`: 2×3 NumPy array (affine transform at full resolution)
  - `dice_score`: Float between 0.0 and 1.0

## Database Storage

When alignment is saved, the following is stored:

- `ProcessingStatWSI.alignment_type` = `aligner.name`
- Transform matrix components (m00, m01, m02, m10, m11, m12)
- Dice coefficient
- Reference and moving WSI IDs

## GUI Integration

The `AlignmentDialog` automatically:

1. Discovers all plugins via `discover_aligners()`
2. Populates dropdown with plugin names
3. Executes selected plugin's `align()` method
4. Saves results with the plugin's name

## Best Practices

1. **Lazy Imports** - Import heavy dependencies inside `align()` method
2. **Stable Identifiers** - Never change `identifier` after production use
3. **Error Handling** - Handle exceptions gracefully in `align()`
4. **Logging** - Use Python logging for debugging
5. **Documentation** - Add clear docstrings and description
6. **Validation** - Validate inputs and return valid transform matrices

## Example: Adding ORB-based Aligner

```python
# File: orb_aligner.py
from pathlib import Path
from typing import Tuple
import numpy as np
from .base_aligner import BaseAligner

class ORBAligner(BaseAligner):
    @property
    def name(self) -> str:
        return "ORB Feature Matching"
    
    @property
    def identifier(self) -> str:
        return "orb_matcher"
    
    def align(self, ref_wsi_path: Path, mov_wsi_path: Path, thumbnail_size: int = 8192):
        # Lazy imports
        import cv2
        from ..thumbnail_loader import ThumbnailLoader
        
        # Load thumbnails
        ref_img = ThumbnailLoader.get(ref_wsi_path, size=thumbnail_size)
        mov_img = ThumbnailLoader.get(mov_wsi_path, size=thumbnail_size)
        
        # ORB detection
        orb = cv2.ORB_create(nfeatures=5000)
        kp1, des1 = orb.detectAndCompute(ref_img, None)
        kp2, des2 = orb.detectAndCompute(mov_img, None)
        
        # Match and estimate transform
        # ... implementation ...
        
        return transform_matrix, dice_score
```

## Troubleshooting

**Plugin not discovered:**
- Check class inherits from `BaseAligner`
- Ensure file is in `logic/aligners/` directory
- Verify no import errors in plugin file
- Check logs for discovery errors

**Import errors during discovery:**
- Use lazy imports inside `align()` method
- Don't import WSI/heavy modules at module level

**GUI not showing plugin:**
- Restart application after adding plugin
- Check `discover_aligners()` returns your plugin
- Verify `identifier` and `name` properties work
