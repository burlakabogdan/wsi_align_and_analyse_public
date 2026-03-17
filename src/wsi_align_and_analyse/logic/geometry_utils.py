"""Geometry utilities for overlap detection and spatial operations."""
from __future__ import annotations

import json
import logging
from typing import Optional
from functools import lru_cache

from shapely.geometry import Polygon, MultiPolygon, Point, shape
from shapely.errors import ShapelyError
from .geojson_guard import sanitize_geojson_geometry

log = logging.getLogger(__name__)


# OPTIMIZATION: Cache parsed geometries to avoid repeated JSON parsing
@lru_cache(maxsize=10000)
def parse_geojson_to_shapely(geojson_str: Optional[str]) -> Optional[Polygon | MultiPolygon | Point]:
    """Convert GeoJSON string to Shapely geometry object.
    
    This function is cached to avoid re-parsing the same geometries.
    
    Parameters
    ----------
    geojson_str : str | None
        GeoJSON string representation of geometry
        
    Returns
    -------
    Polygon | MultiPolygon | Point | None
        Shapely geometry object, or None if parsing fails or input is None
    """
    if not geojson_str:
        return None
        
    try:
        data = json.loads(geojson_str) if isinstance(geojson_str, str) else geojson_str
        norm = sanitize_geojson_geometry(data)
        data = norm.geometry
        if data is None:
            return None
        
        # Handle different GeoJSON structures
        if "type" in data:
            geom_type = data["type"]
            
            # Direct geometry object
            if geom_type in ("Polygon", "MultiPolygon", "Point"):
                return shape(data)
            
            # Feature with geometry
            elif geom_type == "Feature":
                if "geometry" in data:
                    return shape(data["geometry"])
            
            # FeatureCollection - use first feature
            elif geom_type == "FeatureCollection":
                features = data.get("features", [])
                if features and "geometry" in features[0]:
                    return shape(features[0]["geometry"])
        
        return None
        
    except (json.JSONDecodeError, ShapelyError, KeyError, TypeError) as e:
        log.warning(f"Failed to parse GeoJSON to Shapely: {e}")
        return None


def check_overlap(geom1: Optional[Polygon | MultiPolygon | Point],
                  geom2: Optional[Polygon | MultiPolygon | Point]) -> bool:
    """Check if two geometries overlap.
    
    Uses Shapely's `.intersects()` method which returns True if geometries
    share any boundary or interior points.
    
    Parameters
    ----------
    geom1 : Polygon | MultiPolygon | Point | None
        First geometry
    geom2 : Polygon | MultiPolygon | Point | None
        Second geometry
        
    Returns
    -------
    bool
        True if geometries intersect, False otherwise or if either is None
    """
    if geom1 is None or geom2 is None:
        return False
        
    try:
        # Ensure geometries are valid
        if not geom1.is_valid:
            log.warning("geom1 is not valid, attempting to fix")
            geom1 = geom1.buffer(0)
        if not geom2.is_valid:
            log.warning("geom2 is not valid, attempting to fix")
            geom2 = geom2.buffer(0)
            
        return geom1.intersects(geom2)
    except (ShapelyError, AttributeError) as e:
        log.warning(f"Error checking overlap: {e}")
        return False


def check_cell_annotation_overlap(
    cell_geometry_json: Optional[str],
    cell_nucleus_json: Optional[str],
    annotation_geometry_json: Optional[str]
) -> bool:
    """Check if a cell overlaps with an annotation.
    
    Checks both cell's geometry_json and nucleus_json against the annotation.
    Returns True if EITHER cell geometry overlaps with annotation.
    
    Parameters
    ----------
    cell_geometry_json : str | None
        Cell's outer boundary GeoJSON
    cell_nucleus_json : str | None
        Cell's nucleus GeoJSON
    annotation_geometry_json : str | None
        Annotation's geometry GeoJSON
        
    Returns
    -------
    bool
        True if cell overlaps with annotation, False otherwise
        
    Notes
    -----
    - If both cell geometries are missing, returns False (transfer the cell)
    - If annotation geometry is missing, returns False
    - Checks both cell boundary and nucleus for overlap
    """
    # Parse annotation geometry
    ann_geom = parse_geojson_to_shapely(annotation_geometry_json)
    if ann_geom is None:
        return False
    
    # Parse cell geometries
    cell_geom = parse_geojson_to_shapely(cell_geometry_json)
    nucleus_geom = parse_geojson_to_shapely(cell_nucleus_json)
    
    # If both are missing, allow transfer (no geometry to check)
    if cell_geom is None and nucleus_geom is None:
        return False
    
    # Check overlap with cell boundary
    if cell_geom is not None and check_overlap(cell_geom, ann_geom):
        return True
    
    # Check overlap with nucleus
    if nucleus_geom is not None and check_overlap(nucleus_geom, ann_geom):
        return True
    
    return False


def check_cell_overlaps_any_annotation(
    cell_geometry_json: Optional[str],
    cell_nucleus_json: Optional[str],
    annotation_geometries: list[str]
) -> bool:
    """Check if a cell overlaps with any annotation from a list.
    
    Parameters
    ----------
    cell_geometry_json : str | None
        Cell's outer boundary GeoJSON
    cell_nucleus_json : str | None
        Cell's nucleus GeoJSON
    annotation_geometries : list[str]
        List of annotation geometry GeoJSON strings
        
    Returns
    -------
    bool
        True if cell overlaps with at least one annotation, False otherwise
    """
    for ann_geom_json in annotation_geometries:
        if check_cell_annotation_overlap(cell_geometry_json, cell_nucleus_json, ann_geom_json):
            return True
    return False


def clear_geometry_cache():
    """Clear the LRU cache for parsed geometries.
    
    Useful for freeing memory after large transfers or when switching projects.
    """
    parse_geojson_to_shapely.cache_clear()
    log.info("Cleared geometry parsing cache")
