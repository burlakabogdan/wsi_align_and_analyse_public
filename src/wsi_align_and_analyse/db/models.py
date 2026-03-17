"""SQLAlchemy ORM models for WSI Align and Analyse."""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from sqlalchemy import (
    ForeignKey,
    String,
    Text,
    UniqueConstraint,
    text,
    Float,
    Boolean,
    DateTime,
    JSON,
    Integer,
    Index,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
import json  # Added for Feature.as_dict
import msgpack  # Added for Feature.to_msgpack


class Base(DeclarativeBase):
    """Base class for all ORM models."""


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String, nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text)
    date: Mapped[Optional[str]]
    qupath_project_link: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # Path to .qpproj
    export_template: Mapped[Optional[str]] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String, default="active", nullable=False)
    version: Mapped[int] = mapped_column(default=1, nullable=False)
    is_deleted: Mapped[bool] = mapped_column(default=False, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        server_default=text("CURRENT_TIMESTAMP"), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        server_default=text("CURRENT_TIMESTAMP"),
        onupdate=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    # Relationships
    wsi_files: Mapped[List["WsiFile"]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )
    processing_stats: Mapped[List["ProcessingStat"]] = relationship(
        back_populates="project", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<Project id={self.id} name={self.name!r}>"


class WsiFile(Base):
    __tablename__ = "wsi_files"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    path: Mapped[str] = mapped_column(Text, nullable=False)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"))
    sort_index: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    pos_x: Mapped[float] = mapped_column(default=0.0, nullable=False)
    pos_y: Mapped[float] = mapped_column(default=0.0, nullable=False)
    turn_degree: Mapped[float] = mapped_column(default=0.0, nullable=False)
    opacity: Mapped[float] = mapped_column(default=1.0, nullable=False)
    gamma: Mapped[float] = mapped_column(default=1.0, nullable=False)
    is_locked: Mapped[bool] = mapped_column(default=False, nullable=False)

    # Affine transform (first two rows of a 3×3 matrix):
    # [m00 m01 m02]
    # [m10 m11 m12]
    # [  0   0   1 ]
    # Defaults correspond to the identity transform.
    m00: Mapped[float] = mapped_column(default=1.0, nullable=False)
    m01: Mapped[float] = mapped_column(default=0.0, nullable=False)
    m02: Mapped[float] = mapped_column(default=0.0, nullable=False)
    m10: Mapped[float] = mapped_column(default=0.0, nullable=False)
    m11: Mapped[float] = mapped_column(default=1.0, nullable=False)
    m12: Mapped[float] = mapped_column(default=0.0, nullable=False)

    # Cumulative rotation angle in degrees for manual alignment (clockwise positive)
    

    project: Mapped["Project"] = relationship(back_populates="wsi_files")

    # Full GeoJSON features (annotations, cells, etc.)
    features = relationship(
        "Feature",
        back_populates="wsi_file",
        cascade="all, delete-orphan",
        foreign_keys="Feature.wsi_id",
    )
    imported_metadata: Mapped[Optional["WsiImportedMetadata"]] = relationship(
        back_populates="wsi_file",
        cascade="all, delete-orphan",
        uselist=False,
    )


    __table_args__ = (UniqueConstraint("path", "project_id", name="uq_path_project"),)


# ---------------------------------------------------------------------------
# Imported metadata cache
# ---------------------------------------------------------------------------


class WsiImportedMetadata(Base):
    """Cached metadata imported from external project manifests such as QuPath."""

    __tablename__ = "wsi_imported_metadata"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    wsi_id: Mapped[int] = mapped_column(ForeignKey("wsi_files.id"), nullable=False)
    source_type: Mapped[str] = mapped_column(String(32), nullable=False, default="qpproj")
    width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    pixel_size_x: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    pixel_size_y: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    objective_magnification: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    level_downsamples_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    preferred_tile_width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    preferred_tile_height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    raw_metadata_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        server_default=text("CURRENT_TIMESTAMP"), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        server_default=text("CURRENT_TIMESTAMP"),
        onupdate=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    wsi_file: Mapped["WsiFile"] = relationship(
        "WsiFile",
        back_populates="imported_metadata",
        foreign_keys=[wsi_id],
    )

    __table_args__ = (
        UniqueConstraint("wsi_id", name="uq_wsi_imported_metadata_wsi"),
        Index("ix_wsi_imported_metadata_wsi_source", "wsi_id", "source_type"),
    )

    def get_level_downsamples(self) -> list[float]:
        if not self.level_downsamples_json:
            return []
        try:
            values = json.loads(self.level_downsamples_json)
        except Exception:
            return []
        if not isinstance(values, list):
            return []
        result: list[float] = []
        for value in values:
            try:
                result.append(float(value))
            except (TypeError, ValueError):
                continue
        return result

    def get_raw_metadata(self) -> dict:
        if not self.raw_metadata_json:
            return {}
        try:
            data = json.loads(self.raw_metadata_json)
        except Exception:
            return {}
        return data if isinstance(data, dict) else {}


# ---------------------------------------------------------------------------
# Normalised GeoJSON storage
# ---------------------------------------------------------------------------

class Feature(Base):
    """Generic GeoJSON Feature belonging to a WSI (annotation, cell, …)."""

    __tablename__ = "features"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    wsi_id: Mapped[int] = mapped_column(ForeignKey("wsi_files.id"), nullable=False)

    object_type: Mapped[str] = mapped_column(String(32), nullable=False)

    # New export fields
    exported_class_name: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    exported_classification_color: Mapped[Optional[list[int]]] = mapped_column(JSON, nullable=True)
    # GeoJSON geometry/nucleus as exported in transfer dialog
    exported_geometry_json: Mapped[Optional[str]] = mapped_column(Text)
    exported_nucleus_json: Mapped[Optional[str]] = mapped_column(Text)
    guid_qupath: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    class_name: Mapped[Optional[str]] = mapped_column(String)
    classification_color: Mapped[Optional[dict]] = mapped_column(JSON)

    # Core geometry may be absent for placeholder records created during transfer,
    # therefore make it nullable=True.
    geometry_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    nucleus_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Transfer metadata (similar to Annotation/Detection)
    is_transferred: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, server_default=text("0"))
    is_locked: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False, server_default=text("0"))
    transferred_from_wsi_id: Mapped[Optional[int]] = mapped_column(ForeignKey("wsi_files.id"), nullable=True)
    transfer_id: Mapped[Optional[int]]
    transfer_method: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)

    # Relationships
    wsi_file = relationship(
        "WsiFile",
        back_populates="features",
        foreign_keys=[wsi_id],
    )

    transferred_from_wsi = relationship(
        "WsiFile",
        foreign_keys=[transferred_from_wsi_id],
        viewonly=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        server_default=text("CURRENT_TIMESTAMP"), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        server_default=text("CURRENT_TIMESTAMP"), onupdate=text("CURRENT_TIMESTAMP"), nullable=False
    )

    # relationships
    # Relationships to denormalized coordinate data
    # These points are used by as_dict() for efficient viewer rendering
    # without JSON parsing. See FeaturePoint docstring for details.
    points: Mapped[List["FeaturePoint"]] = relationship(
        back_populates="feature", cascade="all, delete-orphan"
    )
    measurements: Mapped[List["FeatureMeasurement"]] = relationship(
        back_populates="feature", cascade="all, delete-orphan"
    )

    # Indices for faster queries by WSI and classification
    __table_args__ = (
        Index("ix_features_wsi_id", "wsi_id"),
        Index("ix_features_wsi_id_class_name", "wsi_id", "class_name"),
        Index("ix_features_wsi_id_exported_class_name", "wsi_id", "exported_class_name"),
        Index("ix_features_wsi_id_transfer_id", "wsi_id", "transfer_id"),
        Index(
            "ix_features_transfer_lookup",
            "wsi_id",
            "is_transferred",
            "transferred_from_wsi_id",
            "transfer_method",
            "guid_qupath",
        ),
        Index(
            "ix_features_wsi_id_object_type_class",
            "wsi_id",
            "object_type",
            "class_name",
        ),
    )

    # -------------------------------------------------------------
    # Serialization helpers for UI communication
    # -------------------------------------------------------------

    def as_dict(self) -> dict:
        """Return minimal dict representation suitable for MessagePack.

        This method constructs the feature representation for the viewer by reading
        from the feature_points table rather than parsing JSON. This approach:
        - Reduces parsing overhead
        - Automatically selects aligned vs original coordinates
        - Supports nucleus display as polygon holes for cells
        - Maintains backward compatibility with existing viewer code

        Coordinate Selection Logic:
        - If ANY point has x_aligned/y_aligned set → use aligned coordinates
        - Otherwise → use x_orig/y_orig coordinates
        - This auto-detection works because aligned coords are only set during transfer

        Nucleus Handling (for cells only):
        - Nucleus points (is_nucleus=True) are returned as a second ring
        - QPainterPath with OddEvenFill treats this as a "hole" in the polygon
        - Creates visual effect: cell boundary with transparent nucleus area

        Returns
        -------
        dict
            {
                "coords": list[tuple[float, float]]  # First ring (backward compatibility)
                "rings": list[list[tuple[float, float]]]  # All rings: [0]=outer, [1+]=holes
                "class_name": str | None
                "color_rgb": list[int] | None
            }
        """

        coords: list[tuple[float, float]] = []
        rings: list[list[tuple[float, float]]] = []

        # -------------------------------------------------------------
        # Primary approach: Read from feature_points table
        # -------------------------------------------------------------
        if self.points:
            # Auto-detect coordinate mode: check if ANY point has aligned coordinates
            # This works because x_aligned/y_aligned are only populated during transfer
            has_aligned = any(p.x_aligned is not None for p in self.points)

            # Separate outer boundary and nucleus points
            outer_points = [p for p in self.points if not p.is_nucleus]
            nucleus_points = [p for p in self.points if p.is_nucleus]

            # Sort by sequence number to maintain polygon order
            outer_points.sort(key=lambda p: p.seq)
            nucleus_points.sort(key=lambda p: p.seq)

            # Build outer ring using appropriate coordinate mode
            if has_aligned:
                # Use aligned coordinates (from transfer/transformation)
                # Fallback to original if aligned is None (shouldn't happen, but defensive)
                coords = [
                    (float(p.x_aligned or p.x_orig), float(p.y_aligned or p.y_orig))
                    for p in outer_points
                ]
            else:
                # Use original coordinates (from import)
                coords = [(float(p.x_orig), float(p.y_orig)) for p in outer_points]

            # Start rings with outer boundary
            if coords:
                rings.append(coords)

            # Add nucleus as a hole ONLY for cells (not annotations/detections)
            # Nucleus becomes second ring, which QPainterPath renders as transparent area
            if nucleus_points and self.object_type == 'cell':
                if has_aligned:
                    nucleus_coords = [
                        (float(p.x_aligned or p.x_orig), float(p.y_aligned or p.y_orig))
                        for p in nucleus_points
                    ]
                else:
                    nucleus_coords = [(float(p.x_orig), float(p.y_orig)) for p in nucleus_points]

                if nucleus_coords:
                    rings.append(nucleus_coords)

        # -------------------------------------------------------------
        # Fallback: Parse from JSON if feature_points not available
        # This maintains compatibility with features imported before
        # the feature_points table was implemented
        # -------------------------------------------------------------
        else:
            geom_json: Optional[str]
            
            # Choose geometry source based on transfer status
            if self.is_transferred:
                # Transferred features: prefer exported geometry (already transformed)
                geom_json = self.exported_geometry_json or self.geometry_json
            else:
                # Regular features: use original geometry
                geom_json = self.geometry_json or self.exported_geometry_json

            if geom_json:
                try:
                    geom = json.loads(geom_json) if isinstance(geom_json, str) else geom_json
                    g_type = geom.get("type")

                    # Parse geometry based on GeoJSON type
                    if g_type == "Polygon":
                        # Extract all rings (exterior + interior holes)
                        all_rings = geom.get("coordinates", [])
                        for ring_coords in all_rings:
                            ring = [(float(x), float(y)) for x, y in ring_coords]
                            rings.append(ring)
                        # Backward compatibility: first ring as "coords"
                        if rings:
                            coords = rings[0]

                    elif g_type == "MultiPolygon":
                        # Simplified: take first ring of first polygon
                        raw = geom.get("coordinates", [[[[]]]])[0][0]
                        coords = [(float(x), float(y)) for x, y in raw]
                        rings = [coords]

                    elif g_type == "Point":
                        # Single point (rare for features, but supported)
                        x, y = geom.get("coordinates", [None, None])[:2]
                        if x is not None and y is not None:
                            coords = [(float(x), float(y))]
                            rings = [coords]

                except Exception:
                    # Parsing failed: return empty geometry
                    # Viewer will skip this feature
                    coords = []
                    rings = []

            # For JSON fallback, also try to add nucleus for cells
            # Add nucleus as second ring (hole) when we have a valid outer ring
            if self.object_type == 'cell' and rings:
                nuc_json = self.exported_nucleus_json if self.is_transferred else self.nucleus_json
                if nuc_json:
                    try:
                        nuc_geom = json.loads(nuc_json) if isinstance(nuc_json, str) else nuc_json
                        if nuc_geom.get("type") == "Polygon":
                            nuc_ring = nuc_geom.get("coordinates", [[]])[0]
                            nuc_coords = [(float(x), float(y)) for x, y in nuc_ring]
                            if nuc_coords:
                                rings.append(nuc_coords)
                    except Exception:
                        pass  # Ignore nucleus parsing errors

        # -------------------------------------------------------------
        # Select class name and color based on transfer status
        # -------------------------------------------------------------
        if self.is_transferred:
            # Transferred features use exported metadata (may differ from original)
            cls_name = self.exported_class_name or self.class_name
            clr_val = self.exported_classification_color or self.classification_color
        else:
            # Regular features use original metadata
            # Fallback to exported metadata if original is missing
            cls_name = self.class_name or self.exported_class_name
            clr_val = self.classification_color or self.exported_classification_color

        return {
            "coords": coords,      # First ring only (backward compatibility)
            "rings": rings,        # All rings including nucleus holes
            "class_name": cls_name,
            "color_rgb": clr_val,
        }

    def to_msgpack(self) -> bytes:
        """Pack `as_dict()` to MessagePack bytes for efficient transfer."""

        return msgpack.packb(self.as_dict(), use_bin_type=True)


class FeaturePoint(Base):
    """Individual coordinate point belonging to a Feature's geometry.

    This table stores the denormalized/expanded representation of GeoJSON
    polygon coordinates, enabling efficient coordinate transformations and
    viewer display without repeated JSON parsing.

    Data Population
    ---------------
    Points are created in two scenarios:

    1. **GeoJSON Import** (qupath_parser_full.py):
       - Extracted from GeoJSON 'geometry.coordinates' → is_nucleus=False
       - Extracted from GeoJSON 'nucleusGeometry.coordinates' → is_nucleus=True
       - Only x_orig/y_orig are populated
       - x_aligned/y_aligned remain NULL

    2. **Feature Transfer** (transfer_service.py):
       - Source feature points are transformed using affine matrices
       - Both x_orig/y_orig (copied from source) and x_aligned/y_aligned (transformed) are set
       - Enables viewer to display features in target WSI coordinate space

    Display Logic
    -------------
    Feature.as_dict() uses these points for viewer display:
    - If ANY point has x_aligned set → use aligned coordinates for ALL points
    - Otherwise → use original coordinates
    - This auto-detection works because aligned coords are only set during transfer

    Attributes
    ----------
    feature_id : int
        Foreign key to parent Feature
    is_nucleus : bool
        True = point belongs to nucleus geometry (inner ring/hole for cells)
        False = point belongs to outer boundary geometry
    seq : int
        Sequence number defining point order in polygon (0, 1, 2, ...)
        Critical for maintaining correct polygon shape
    x_orig, y_orig : float
        Original coordinates from GeoJSON import or transfer source
        Always populated, never NULL
    x_aligned, y_aligned : float | None
        Transformed coordinates in target WSI space (from transfer operation)
        NULL for imported features, populated for transferred features
    """
    __tablename__ = "feature_points"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    feature_id: Mapped[int] = mapped_column(ForeignKey("features.id"), nullable=False)
    
    # Flag distinguishing outer boundary from nucleus (hole)
    is_nucleus: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    
    # Sequence number for polygon point ordering (0-based)
    seq: Mapped[int] = mapped_column(Integer, nullable=False)

    # Original coordinates (from import or transfer source)
    x_orig: Mapped[float] = mapped_column(Float, nullable=False)
    y_orig: Mapped[float] = mapped_column(Float, nullable=False)
    
    # Transformed coordinates (populated during transfer, NULL otherwise)
    x_aligned: Mapped[Optional[float]]
    y_aligned: Mapped[Optional[float]]

    # Relationship back to parent feature
    feature: Mapped[Feature] = relationship(back_populates="points")

    # Indexes for efficient queries:
    # - feature_id: fast lookup of all points for a feature
    # - (feature_id, is_nucleus, seq): ordered retrieval for rendering
    __table_args__ = (
        Index("ix_feature_points_feature_id", "feature_id"),
        Index(
            "ix_feature_points_feature_id_is_nucleus_seq",
            "feature_id",
            "is_nucleus",
            "seq",
        ),
    )


class FeatureMeasurement(Base):
    __tablename__ = "feature_measurements"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    feature_id: Mapped[int] = mapped_column(ForeignKey("features.id"), nullable=False)
    name: Mapped[str] = mapped_column(String, nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False)

    feature: Mapped[Feature] = relationship(back_populates="measurements")

    # Index for quick lookup by feature_id
    __table_args__ = (Index("ix_feature_measurements_feature_id", "feature_id"),)


# ---------------------------------------------------------------------------

class ProcessingStat(Base):
    __tablename__ = "processing_stats"
    __table_args__ = (
        UniqueConstraint("project_id", name="uix_project"),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id"), nullable=False)
    tre_score: Mapped[Optional[float]]
    iou_score: Mapped[Optional[float]]
    avg_dice_coefficient: Mapped[Optional[float]]

    project: Mapped[Project] = relationship(back_populates="processing_stats")
    # One-to-many to per-WSI statistics
    wsi_stats: Mapped[list["ProcessingStatWSI"]] = relationship(
        back_populates="processing_stat", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:  # pragma: no cover
        return f"<ProcessingStat id={self.id}>"


class ProcessingStatWSI(Base):
    """Per-WSI-pair alignment statistics."""

    __tablename__ = "processing_stats_wsi"
    __table_args__ = (
        UniqueConstraint(
            "processing_stat_id",
            "ref_wsi_id",
            "aligned_wsi_id",
            "alignment_type",
            name="uix_wsi_pair_alignment",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    processing_stat_id: Mapped[int] = mapped_column(
        ForeignKey("processing_stats.id"), nullable=False
    )
    ref_wsi_id: Mapped[int] = mapped_column(ForeignKey("wsi_files.id"), nullable=False)
    aligned_wsi_id: Mapped[int] = mapped_column(ForeignKey("wsi_files.id"), nullable=False)
    alignment_type: Mapped[str] = mapped_column(String(32), nullable=False)
    tre_score: Mapped[Optional[float]]
    iou_score: Mapped[Optional[float]]
    dice_coefficient: Mapped[Optional[float]]
    processing_time: Mapped[Optional[float]]

    # Relationships
    processing_stat: Mapped[ProcessingStat] = relationship(back_populates="wsi_stats")
    ref_wsi: Mapped[WsiFile] = relationship(foreign_keys=[ref_wsi_id])
    aligned_wsi: Mapped[WsiFile] = relationship(foreign_keys=[aligned_wsi_id])

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"<ProcessingStatWSI id={self.id} ref={self.ref_wsi_id} aligned={self.aligned_wsi_id} "
            f"type={self.alignment_type}>"
        )


class WsiLandmark(Base):
    """A pair of corresponding control points for TPS (Thin Plate Spline) alignment.

    Each row stores one landmark pair for a specific reference/moving WSI pair.

    Attributes
    ----------
    id : int
        Primary key.
    moving_wsi_id : int
        FK → wsi_files.id  (the *moving* WSI that this landmark belongs to).
    ref_wsi_id : int
        FK → wsi_files.id  (the reference WSI for this landmark pair).
    ref_x, ref_y : float
        Coordinates of the landmark in the *reference* WSI coordinate space.
    mov_x, mov_y : float
        Coordinates of the landmark in the *moving* WSI coordinate space.
    order_idx : int
        Insertion order (0-based).  Preserved so TPS fitting is deterministic.
    created_at : datetime
        Timestamp for auditing.
    """

    __tablename__ = "wsi_landmarks"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    moving_wsi_id: Mapped[int] = mapped_column(ForeignKey("wsi_files.id"), nullable=False)
    ref_wsi_id: Mapped[int] = mapped_column(ForeignKey("wsi_files.id"), nullable=False)

    ref_x: Mapped[float] = mapped_column(Float, nullable=False)
    ref_y: Mapped[float] = mapped_column(Float, nullable=False)
    mov_x: Mapped[float] = mapped_column(Float, nullable=False)
    mov_y: Mapped[float] = mapped_column(Float, nullable=False)

    order_idx: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    created_at: Mapped[datetime] = mapped_column(
        server_default=text("CURRENT_TIMESTAMP"), nullable=False
    )

    moving_wsi: Mapped["WsiFile"] = relationship(
        "WsiFile",
        foreign_keys=[moving_wsi_id],
    )
    ref_wsi: Mapped["WsiFile"] = relationship("WsiFile", foreign_keys=[ref_wsi_id])

    __table_args__ = (
        Index("ix_wsi_landmarks_moving_ref", "moving_wsi_id", "ref_wsi_id"),
        Index(
            "ix_wsi_landmarks_moving_ref_order",
            "moving_wsi_id",
            "ref_wsi_id",
            "order_idx",
        ),
    )

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"<WsiLandmark id={self.id} moving_wsi_id={self.moving_wsi_id} "
            f"ref_wsi_id={self.ref_wsi_id} "
            f"ref=({self.ref_x:.1f},{self.ref_y:.1f}) "
            f"mov=({self.mov_x:.1f},{self.mov_y:.1f}) order={self.order_idx}>"
        )


class WsiTpsWarpField(Base):
    """Serialized TPS warp field for a moving WSI.

    Stores the control point pairs and parameters needed to reconstruct a
    :class:`~wsi_align_and_analyse.logic.warp_field.TPSWarpField` without
    re-running the fitting from the UI.

    One row per reference/moving WSI pair. Updated in-place on each
    "Apply & Save" press for that pair.
    """

    __tablename__ = "wsi_tps_warp_fields"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)

    moving_wsi_id: Mapped[int] = mapped_column(
        ForeignKey("wsi_files.id"), nullable=False
    )
    ref_wsi_id: Mapped[int] = mapped_column(
        ForeignKey("wsi_files.id"), nullable=False
    )

    # JSON-serialised dict produced by TPSWarpField.to_dict()
    warp_data: Mapped[str] = mapped_column(Text, nullable=False)

    n_landmarks: Mapped[int] = mapped_column(Integer, nullable=False)
    regularization: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)

    created_at: Mapped[datetime] = mapped_column(
        server_default=text("CURRENT_TIMESTAMP"), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        server_default=text("CURRENT_TIMESTAMP"),
        onupdate=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    moving_wsi: Mapped["WsiFile"] = relationship(
        "WsiFile", foreign_keys=[moving_wsi_id]
    )
    ref_wsi: Mapped["WsiFile"] = relationship(
        "WsiFile", foreign_keys=[ref_wsi_id]
    )

    __table_args__ = (
        UniqueConstraint("moving_wsi_id", "ref_wsi_id", name="uq_wsi_tps_warp_fields_pair"),
        Index("ix_wsi_tps_warp_fields_moving_ref", "moving_wsi_id", "ref_wsi_id"),
    )

    def get_warp_data(self) -> dict:
        return json.loads(self.warp_data)

    def set_warp_data(self, data: dict) -> None:
        self.warp_data = json.dumps(data, separators=(",", ":"))

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"<WsiTpsWarpField id={self.id} moving_wsi_id={self.moving_wsi_id} "
            f"n_landmarks={self.n_landmarks} reg={self.regularization}>"
        )


class WsiSelectedLandmarkSetMetric(Base):
    """Persisted metrics for the selected landmark set of a WSI pair.

    One row per (moving_wsi_id, ref_wsi_id). Updated in-place on each
    "Apply & Save" in the Smart Landmark dialog.
    """

    __tablename__ = "wsi_selected_landmark_set_metrics"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)

    moving_wsi_id: Mapped[int] = mapped_column(
        ForeignKey("wsi_files.id"), nullable=False
    )
    ref_wsi_id: Mapped[int] = mapped_column(
        ForeignKey("wsi_files.id"), nullable=False
    )

    set_name: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    points_count: Mapped[int] = mapped_column(Integer, nullable=False)
    tre_loo_mean: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    tre_loo_p90: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mean_ncc: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    inliers: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    detector_name: Mapped[str] = mapped_column(String(64), nullable=False)
    thumb_size: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    stats_source: Mapped[str] = mapped_column(String(32), nullable=False)

    created_at: Mapped[datetime] = mapped_column(
        server_default=text("CURRENT_TIMESTAMP"), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        server_default=text("CURRENT_TIMESTAMP"),
        onupdate=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    moving_wsi: Mapped["WsiFile"] = relationship(
        "WsiFile", foreign_keys=[moving_wsi_id]
    )
    ref_wsi: Mapped["WsiFile"] = relationship(
        "WsiFile", foreign_keys=[ref_wsi_id]
    )

    __table_args__ = (
        UniqueConstraint(
            "moving_wsi_id",
            "ref_wsi_id",
            name="uq_wsi_selected_landmark_set_metrics_pair",
        ),
        Index(
            "ix_wsi_selected_landmark_set_metrics_moving_ref",
            "moving_wsi_id",
            "ref_wsi_id",
        ),
    )

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"<WsiSelectedLandmarkSetMetric id={self.id} "
            f"moving_wsi_id={self.moving_wsi_id} ref_wsi_id={self.ref_wsi_id} "
            f"source={self.stats_source} points={self.points_count}>"
        )


class ClassFilter(Base):
    """Global preset of allowed QuPath classes for import/filter dialog."""

    __tablename__ = "class_filters"

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    classes_json: Mapped[str] = mapped_column(Text, nullable=False)
    last_used: Mapped[datetime] = mapped_column(
        server_default=text("CURRENT_TIMESTAMP"),
        onupdate=text("CURRENT_TIMESTAMP"),
        nullable=False,
    )

    def get_classes(self) -> list[str]:
        """Return stored class list as Python list."""
        import json as _json

        try:
            return list(_json.loads(self.classes_json))
        except Exception:
            return []

    def set_classes(self, classes: list[str]) -> None:
        import json as _json

        self.classes_json = _json.dumps(classes, separators=(",", ":"))

    def __repr__(self) -> str:  # pragma: no cover
        return f"<ClassFilter id={self.id} name={self.name!r} classes={self.get_classes()}>"
