"""Auto-discovery and registration of alignment plugins."""

import importlib
import inspect
import logging
from pathlib import Path
from typing import Dict

from .base_aligner import BaseAligner

log = logging.getLogger(__name__)

__all__ = ["BaseAligner", "discover_aligners", "get_aligner"]


def discover_aligners() -> Dict[str, BaseAligner]:
    """Automatically discover and instantiate all aligner plugins.
    
    Scans the aligners directory for Python modules and loads all
    classes that inherit from BaseAligner (excluding the base class itself).
    
    Returns:
        Dictionary mapping aligner identifiers to aligner instances.
        Example: {"phase_sift_affine": PhaseSIFTAligner()}
    """
    aligners = {}
    
    # Get the directory containing aligner modules
    aligners_dir = Path(__file__).parent
    
    # Scan all .py files in the aligners directory
    for module_file in aligners_dir.glob("*.py"):
        # Skip __init__.py and base_aligner.py
        if module_file.stem in ("__init__", "base_aligner"):
            continue
        
        try:
            # Import the module
            module_name = f"wsi_align_and_analyse.logic.aligners.{module_file.stem}"
            module = importlib.import_module(module_name)
            
            # Find all classes that inherit from BaseAligner
            for name, obj in inspect.getmembers(module, inspect.isclass):
                # Skip the base class itself
                if obj is BaseAligner:
                    continue
                
                # Check if it's a subclass of BaseAligner
                if issubclass(obj, BaseAligner) and obj != BaseAligner:
                    try:
                        # Instantiate the aligner
                        aligner_instance = obj()
                        identifier = aligner_instance.identifier
                        
                        # Check for duplicate identifiers
                        if identifier in aligners:
                            log.warning(
                                f"Duplicate aligner identifier '{identifier}' "
                                f"found in {module_file.stem}. Skipping."
                            )
                            continue
                        
                        aligners[identifier] = aligner_instance
                        log.debug(
                            f"Discovered aligner: {aligner_instance.name} "
                            f"[{identifier}] from {module_file.stem}"
                        )
                        
                    except Exception as e:
                        log.error(
                            f"Failed to instantiate aligner {name} "
                            f"from {module_file.stem}: {e}"
                        )
        
        except Exception as e:
            log.error(f"Failed to load aligner module {module_file.stem}: {e}")
    
    if not aligners:
        log.warning("No alignment plugins discovered!")
    else:
        log.info(f"Discovered {len(aligners)} alignment plugin(s): {list(aligners.keys())}")
    
    return aligners


def get_aligner(identifier: str) -> BaseAligner:
    """Get a specific aligner by its identifier.
    
    Args:
        identifier: The unique identifier of the aligner
        
    Returns:
        The aligner instance
        
    Raises:
        KeyError: If the aligner identifier is not found
    """
    aligners = discover_aligners()
    if identifier not in aligners:
        available = list(aligners.keys())
        raise KeyError(
            f"Aligner '{identifier}' not found. "
            f"Available aligners: {available}"
        )
    return aligners[identifier]
