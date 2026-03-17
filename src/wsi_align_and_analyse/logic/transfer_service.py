"""Business-logic service to transfer annotations and detections between aligned slides."""
from __future__ import annotations

import json
from typing import Sequence, Optional
from ..logic.progress import ProgressReporter
import time

import numpy as np
from sqlalchemy.orm import Session
from sqlalchemy import text, and_, or_, bindparam

from ..db import models as m
from .geojson_guard import CellAudit, LossMode, sanitize_geojson_geometry

import logging
log = logging.getLogger(__name__)


class TransferService:
    def __init__(self, session: Session):
        self.session = session

    # --------------------------------------------------
    # public API
    # --------------------------------------------------
    def transfer(
        self,
        source_wsi_ids: Sequence[int],
        target_wsi_id: int,
        *,
        annotation_ids: Optional[Sequence[int]] = None,
        detection_ids: Optional[Sequence[int]] = None,
        feature_ids: Optional[Sequence[int]] = None,
        overwrite_duplicates: bool = False,
        ann_export_class: Optional[str] = None,
        ann_export_color: Optional[list[int]] = None,
        det_export_class: Optional[str] = None,
        det_export_color: Optional[list[int]] = None,
        debug_no_transform: bool = False,
        copy_slide_transform: bool = True,
        skip_overlapping_cells: bool = True,  # NEW
        annotation_class_filter: Optional[list[str]] = None,  # NEW - None or empty = all classes
        loss_mode: LossMode = "strict",
        use_tps: bool = False,
        transfer_method: Optional[str] = None,
        progress: ProgressReporter | None = None,
        pct_base: int = 0,
        pct_span: int = 90,
    ) -> None:
        resolved_transfer_method = (transfer_method or ("tps" if use_tps else "affine")).strip().lower()
        if resolved_transfer_method not in {"affine", "tps"}:
            raise ValueError(f"transfer: unsupported method {resolved_transfer_method!r}")
        log.info(
            "[TransferService] transfer() START | src=%s tgt=%d use_tps=%s method=%s "
            "ann_ids=%s det_ids=%s",
            list(source_wsi_ids), target_wsi_id, use_tps, resolved_transfer_method,
            list(annotation_ids or [])[:5], list(detection_ids or [])[:5],
        )
        if loss_mode == "strict" and skip_overlapping_cells:
            raise ValueError("transfer: strict mode forbids skip_overlapping_cells=True")
        if loss_mode == "strict" and annotation_class_filter:
            raise ValueError("transfer: strict mode forbids annotation class filtering")

        cell_audit = CellAudit(stage="transfer", mode=loss_mode)
        _t_total = time.perf_counter()
        # ==================================================
        # PROFILING: Track time for each stage
        # ==================================================
        # import time as time_module
        # profiling = {
        #     'total_start': time_module.perf_counter(),
        #     'spatial_index_build': 0.0,
        #     'feature_query': 0.0,
        #     'geometry_transform': 0.0,
        #     'overlap_check': 0.0,
        #     'points_transform': 0.0,
        #     'measurements_copy': 0.0,
        #     'db_operations': 0.0,
        #     'features_processed': 0,
        #     'cells_skipped': 0,
        # }
        
        

        tgt = self.session.get(m.WsiFile, target_wsi_id)
        if tgt is None:
            raise ValueError("Target WSI not found")

        # --------------------------------------------------
        # SQLite specific: defer foreign‐key checks and turn off automatic index
        # updates during the large bulk-insert. This avoids per-row index
        # maintenance and speeds up inserts 20-40 %.
        # --------------------------------------------------
        _sqlite_mode = self.session.bind.dialect.name == "sqlite"
        if _sqlite_mode:
            self.session.execute(text("PRAGMA defer_foreign_keys = ON"))
            self.session.execute(text("PRAGMA automatic_index = OFF"))

        # we will compute tgt_T_inv lazily, since copy_slide_transform may
        # change the target's affine parameters inside the loop (first donor).
        tgt_T_inv = None

        # --------------------------------------------------
        # OPTIMIZATION: Build R-Tree spatial index for fast overlap queries
        # --------------------------------------------------
        target_annotation_shapes = []  # List of parsed Shapely geometries
        spatial_index = None  # R-Tree spatial index
        
        if skip_overlapping_cells:
            # _t_spatial_start = time_module.perf_counter()
            
            from shapely.strtree import STRtree
            from ..logic.geometry_utils import parse_geojson_to_shapely
            
            # Query annotations from target WSI
            ann_query = self.session.query(m.Feature).filter(
                m.Feature.wsi_id == target_wsi_id,
                m.Feature.object_type == 'annotation'
            )
            
            # Filter by annotation classes if specified
            if annotation_class_filter is not None and len(annotation_class_filter) > 0:
                # Include annotations matching any of the filter classes OR with NULL class_name
                filter_conditions = [m.Feature.class_name.in_(annotation_class_filter)]
                # If empty string is in filter, also include NULL class names
                if "" in annotation_class_filter:
                    filter_conditions.append(m.Feature.class_name.is_(None))
                ann_query = ann_query.filter(or_(*filter_conditions))
            
            # Parse geometries and collect valid shapes
            for ann in ann_query:
                if ann.geometry_json:
                    shape = parse_geojson_to_shapely(ann.geometry_json)
                    if shape and shape.is_valid:
                        target_annotation_shapes.append(shape)
            
            # Build R-Tree spatial index for O(log N) queries
            if target_annotation_shapes:
                spatial_index = STRtree(target_annotation_shapes)
                log.info(
                    f"[TransferService] Built spatial index with {len(target_annotation_shapes)} "
                    f"annotations for target WSI {target_wsi_id}"
                )
            else:
                log.info(f"[TransferService] No valid annotation geometries found for overlap filtering")
            
            # profiling['spatial_index_build'] = time_module.perf_counter() - _t_spatial_start

        def _maybe_cancel():
            if progress and not progress.active:
                raise RuntimeError("Transfer cancelled by user")

        transfer_id_value = int(
            self.session.execute(
                text("SELECT COALESCE(MAX(transfer_id), 0) + 1 FROM features")
            ).scalar()
            or 1
        )
        log.info(
            "[TransferService] transfer metadata | transfer_id=%d transfer_method=%s",
            transfer_id_value,
            resolved_transfer_method,
        )

        for sid in source_wsi_ids:
            _maybe_cancel()
            if sid == target_wsi_id:
                continue
            src = self.session.get(m.WsiFile, sid)
            if src is None:
                continue
            src_T = _slide_T(src)

            # --- Load TPS warp field if requested ---
            tps_field = None
            if use_tps:
                from .warp_field import TPSWarpField as _TPSWarpField
                tps_row = (
                    self.session.query(m.WsiTpsWarpField)
                    .filter_by(moving_wsi_id=sid, ref_wsi_id=target_wsi_id)
                    .first()
                )
                if tps_row is not None:
                    tps_field = _TPSWarpField.from_dict(tps_row.get_warp_data())
                    # Log in-sample TRE as verification
                    predicted = tps_field.apply_to_points(tps_field.src_pts)
                    tre = float(np.mean(np.linalg.norm(predicted - tps_field.dst_pts, axis=1)))
                    log.info(
                        "[TransferService] method=TPS for WSI %d | in-sample TRE: %.2f px (%d landmarks)",
                        sid, tre, len(tps_field.src_pts),
                    )
                    # --- DEBUG: coordinate space inspection ---
                    log.info(
                        "[TPS DEBUG] src slide: pos_x=%.1f pos_y=%.1f | "
                        "m00=%.4f m01=%.4f m02=%.4f m10=%.4f m11=%.4f m12=%.4f",
                        float(src.pos_x or 0), float(src.pos_y or 0),
                        float(src.m00), float(src.m01), float(src.m02),
                        float(src.m10), float(src.m11), float(src.m12),
                    )
                    log.info(
                        "[TPS DEBUG] tgt slide: pos_x=%.1f pos_y=%.1f | "
                        "m00=%.4f m01=%.4f m02=%.4f m10=%.4f m11=%.4f m12=%.4f",
                        float(tgt.pos_x or 0), float(tgt.pos_y or 0),
                        float(tgt.m00), float(tgt.m01), float(tgt.m02),
                        float(tgt.m10), float(tgt.m11), float(tgt.m12),
                    )
                    log.info(
                        "[TPS DEBUG] src_pts range: x=[%.0f..%.0f] y=[%.0f..%.0f]",
                        tps_field.src_pts[:, 0].min(), tps_field.src_pts[:, 0].max(),
                        tps_field.src_pts[:, 1].min(), tps_field.src_pts[:, 1].max(),
                    )
                    log.info(
                        "[TPS DEBUG] dst_pts range: x=[%.0f..%.0f] y=[%.0f..%.0f]",
                        tps_field.dst_pts[:, 0].min(), tps_field.dst_pts[:, 0].max(),
                        tps_field.dst_pts[:, 1].min(), tps_field.dst_pts[:, 1].max(),
                    )
                else:
                    raise ValueError(
                        f"No saved pairwise TPS warp exists for donor WSI {sid} "
                        f"and target WSI {target_wsi_id}."
                    )
            if not tps_field:
                log.info("[TransferService] method=affine for WSI %d", sid)

            if copy_slide_transform:
                # Copy donor transform but avoid double-counting translation.
                # 1) move positional offset
                # tgt.pos_x, tgt.pos_y = src.pos_x, src.pos_y  

                # 2) copy scale / rotation components
                tgt.m00, tgt.m01 = src.m00, src.m01
                tgt.m10, tgt.m11 = src.m10, src.m11

                # 3) copy translation inside affine matrix, compensated by
                #    the external slide offset just set above.
                # tgt.m02 = src.m02 - src.pos_x 
                # tgt.m12 = src.m12 - src.pos_y 
                # tgt.m02 = src.m02*(-15)
                # tgt.m02 = src.m02 + src.pos_x

                tgt.m02 = src.m02*(-1/src.m00) 
                # tgt.m12 = src.m12 + src.pos_y
                tgt.m12 = src.m12*(-src.m00)

                # Recalculate inverse with the updated transform
                tgt_T_inv = np.linalg.inv(_slide_T(tgt)) 

            # Compute inverse if not yet done (e.g., copy_slide_transform=False)
            if tgt_T_inv is None:
                tgt_T_inv = np.linalg.inv(_slide_T(tgt))

            if debug_no_transform:
                src_T = np.eye(3)
                tgt_T_inv = np.eye(3)


            # features
            log.info(f"[TransferService] Transferring features from WSI {src.id} to {tgt.id}")

            # Step 1: load Feature rows only (no relationships)
            from sqlalchemy.orm import noload
            f_q = (
                self.session.query(m.Feature)
                .filter(m.Feature.wsi_id == sid)
                .options(
                    noload(m.Feature.points),
                    noload(m.Feature.measurements),
                )
                .enable_eagerloads(False)
            )
            if feature_ids:
                f_q = f_q.filter(m.Feature.id.in_(feature_ids))
            if annotation_ids or detection_ids:
                selected_filters = []
                if annotation_ids:
                    selected_filters.append(
                        and_(
                            m.Feature.object_type == "annotation",
                            m.Feature.id.in_(annotation_ids),
                        )
                    )
                if detection_ids:
                    selected_filters.append(
                        and_(
                            m.Feature.object_type == "cell",
                            m.Feature.id.in_(detection_ids),
                        )
                    )
                if selected_filters:
                    f_q = f_q.filter(or_(*selected_filters))

            source_features_list = f_q.all()
            log.info(
                "[TransferService] Loaded %d source features from WSI %d",
                len(source_features_list), sid,
            )

            # Step 2: load points + measurements via JOIN query (no IN chunks)
            log.info("[TransferService] Loading points & measurements via sorted query ...")
            _t_pts = time.perf_counter()

            # Named tuple proxies via raw execute for speed
            from collections import defaultdict
            points_map: dict[int, list] = defaultdict(list)
            meas_map: dict[int, list] = defaultdict(list)

            conn = self.session.connection()
            pts_result = conn.execute(
                text(
                    "SELECT p.feature_id, p.seq, p.is_nucleus, p.x_orig, p.y_orig "
                    "FROM feature_points p "
                    "JOIN features f ON f.id = p.feature_id "
                    "WHERE f.wsi_id = :wsi_id"
                ),
                {"wsi_id": sid},
            )
            for row in pts_result:
                points_map[row[0]].append(row)

            meas_result = conn.execute(
                text(
                    "SELECT m.feature_id, m.name, m.value "
                    "FROM feature_measurements m "
                    "JOIN features f ON f.id = m.feature_id "
                    "WHERE f.wsi_id = :wsi_id"
                ),
                {"wsi_id": sid},
            )
            for row in meas_result:
                meas_map[row[0]].append(row)

            log.info(
                "[TransferService] Points loaded in %.2fs | %d features have points",
                time.perf_counter() - _t_pts,
                sum(1 for v in points_map.values() if v),
            )
            source_guids = [f.guid_qupath for f in source_features_list if f.guid_qupath]

            # Load existing features via raw SQL (no ORM objects in identity map)
            # Returns only id+guid — enough for update path
            existing_features_map = {}  # guid -> {"id": fid}
            if source_guids:
                log.info(
                    "[TransferService] Loading existing features for %d GUIDs (raw SQL) ...",
                    len(source_guids),
                )
                _t_dedup = time.perf_counter()
                # Method-scoped idempotency key:
                # target_wsi + donor_wsi + transfer_method + guid_qupath
                rows = conn.execute(
                    text(
                        "SELECT id, guid_qupath FROM features "
                        "WHERE wsi_id = :wsi_id "
                        "AND is_transferred = 1 "
                        "AND transferred_from_wsi_id = :src_wsi_id "
                        "AND transfer_method = :transfer_method "
                        "AND guid_qupath IS NOT NULL"
                    ),
                    {
                        "wsi_id": tgt.id,
                        "src_wsi_id": sid,
                        "transfer_method": resolved_transfer_method,
                    },
                ).fetchall()
                src_guid_set = set(source_guids)
                for fid, guid in rows:
                    if guid in src_guid_set and guid not in existing_features_map:
                        existing_features_map[guid] = fid  # store just the id
                log.info(
                    "[TransferService] Loaded %d existing features in %.2fs",
                    len(existing_features_map), time.perf_counter() - _t_dedup,
                )
            
            # Reset query iterator to process features (we consumed it above)
            # Use the list we already created
            f_q = iter(source_features_list)

            # ---------- progress setup ----------
            feat_cnt = len(source_features_list)
            # Estimate total_items without expensive COUNT queries:
            # use feat_cnt only; progress will be feature-based
            total_items = max(1, feat_cnt)
            done_units = 0
            _tstart = time.perf_counter()
            PROGRESS_UPDATE_INTERVAL = 500   # Update every N features
            PROGRESS_TIME_INTERVAL = 1.0     # Or every N seconds
            LOG_CHECKPOINT_INTERVAL = 5000   # Log every N features
            last_progress_time = _tstart
            last_progress_pct = pct_base
            log.info(
                "[TransferService] Processing %d features (use_tps=%s) ...",
                feat_cnt, use_tps,
            )
            
            # --- 3-pass bulk INSERT (bypass ORM identity map overhead) ---
            # Pass 1: transform + classify all features, build rows lists
            # Pass 2: bulk INSERT features, bulk SELECT their new IDs
            # Pass 3: bulk UPSERT points (new + updated) + INSERT measurements (new only)
            import json as _json
            from ..logic.geometry_utils import parse_geojson_to_shapely

            M = tgt_T_inv @ src_T  # combined 3×3 transform matrix

            # --- Composite TPS: refit TPS in M-transformed space ---
            # TPS was trained on src_local → dst_local (full displacement).
            # Refitting on M(src_pts) → dst_pts makes TPS act only as a
            # residual corrector after affine M, so extrapolation outside
            # landmark coverage degrades gracefully to affine behaviour.
            tps_composite = None
            if tps_field is not None:
                from .warp_field import TPSWarpField as _TPSWarpField
                _ctrl_src = tps_field.src_pts           # N×2, slide-local
                _ones_c   = np.ones((len(_ctrl_src), 1))
                _m_src    = (M @ np.hstack([_ctrl_src, _ones_c]).T)[:2].T  # M(src_pts)
                _ctrl_dst = tps_field.dst_pts
                _resid_rms = float(np.sqrt(np.mean(np.sum((_ctrl_dst - _m_src) ** 2, axis=1))))
                log.info(
                    "[TPS COMPOSITE] residual RMS at ctrl pts: %.1f px  "
                    "(M_src range x=[%.0f..%.0f] y=[%.0f..%.0f])",
                    _resid_rms,
                    _m_src[:, 0].min(), _m_src[:, 0].max(),
                    _m_src[:, 1].min(), _m_src[:, 1].max(),
                )
                try:
                    _reg = max(float(tps_field.regularization), 0.1)
                    tps_composite = _TPSWarpField(
                        src_pts=_m_src,
                        dst_pts=_ctrl_dst,
                        regularization=_reg,
                        source_resolution=tps_field.source_resolution,
                    )
                    _in_sample = tps_composite.apply_to_points(_m_src)
                    _tre_composite = float(np.mean(np.linalg.norm(_in_sample - _ctrl_dst, axis=1)))
                    log.info(
                        "[TPS COMPOSITE] in-sample TRE after M-refit: %.2f px  reg=%.2e",
                        _tre_composite, _reg,
                    )
                except Exception as _e:
                    log.warning(
                        "[TPS COMPOSITE] refit failed (%s); falling back to standalone TPS.", _e
                    )
                    tps_composite = None

            # Lists for pass-1 results
            new_feat_rows = []           # dicts for bulk INSERT into features
            new_feat_pts_data = []       # (guid_idx, raw_pts_list) for features with points
            new_feat_meas_data = []      # (guid_idx, raw_meas_list) for features with meas
            update_feat_pts_data = []    # (feature_id, raw_pts_list) for updated features
            update_existing_rows = []     # dicts for bulk UPDATE existing features

            log.info("[TransferService] Pass 1: transform geometry ...")
            _t_p1 = time.perf_counter()

            for feat in f_q:
                _maybe_cancel()
                feat_pts = points_map.get(feat.id, [])
                feat_meas = meas_map.get(feat.id, [])
                is_cell = feat.object_type == "cell"
                if is_cell:
                    cell_audit.seen += 1

                # Transform geometry
                if tps_composite is not None:
                    new_geometry = _tx_geojson_affine_then_tps(
                        feat.geometry_json, M, tps_composite
                    )
                    new_nucleus_json = (
                        _tx_geojson_affine_then_tps(feat.nucleus_json, M, tps_composite)
                        if feat.nucleus_json else None
                    )
                elif tps_field:
                    new_geometry = _tx_geojson_tps(feat.geometry_json, tps_field)
                    new_nucleus_json = (
                        _tx_geojson_tps(feat.nucleus_json, tps_field)
                        if feat.nucleus_json else None
                    )
                else:
                    new_geometry = _tx_geojson(feat.geometry_json, src_T, tgt_T_inv, M)
                    new_nucleus_json = (
                        _tx_geojson(feat.geometry_json, src_T, tgt_T_inv, M)
                        if feat.nucleus_json else None
                    )

                if is_cell and not new_geometry:
                    cell_audit.skipped_invalid_geometry += 1
                    if loss_mode == "strict":
                        raise ValueError(
                            f"transfer: strict mode found invalid transformed cell geometry id={feat.id}"
                        )
                    continue

                # Spatial overlap check
                if skip_overlapping_cells and spatial_index and feat.object_type == 'cell':
                    cell_shape = parse_geojson_to_shapely(new_geometry)
                    if cell_shape and cell_shape.is_valid:
                        if any(
                            cell_shape.intersects(s)
                            for s in spatial_index.query(cell_shape)
                            if hasattr(s, 'is_valid') and s.is_valid
                        ):
                            cell_audit.skipped_overlap += 1
                            continue
                    nuc_shape = parse_geojson_to_shapely(new_nucleus_json) if new_nucleus_json else None
                    if nuc_shape and nuc_shape.is_valid:
                        if any(
                            nuc_shape.intersects(s)
                            for s in spatial_index.query(nuc_shape)
                            if hasattr(s, 'is_valid') and s.is_valid
                        ):
                            cell_audit.skipped_overlap += 1
                            continue

                # Export meta
                if feat.object_type == "annotation":
                    exp_cls = ann_export_class if ann_export_class is not None else feat.class_name
                    exp_col = ann_export_color if ann_export_color is not None else feat.classification_color
                else:
                    exp_cls = det_export_class if det_export_class is not None else feat.class_name
                    exp_col = det_export_color if det_export_color is not None else feat.classification_color

                existing_feat = existing_features_map.get(feat.guid_qupath) if feat.guid_qupath else None

                if existing_feat is None:
                    idx = len(new_feat_rows)
                    new_feat_rows.append({
                        "wsi_id": tgt.id,
                        "object_type": feat.object_type,
                        "guid_qupath": feat.guid_qupath,
                        "exp_cls": exp_cls,
                        "exp_col": _json.dumps(exp_col) if exp_col is not None else None,
                        "exp_geom": new_geometry,
                        "exp_nuc": new_nucleus_json,
                        "src_wsi_id": sid,
                        "transfer_id": transfer_id_value,
                        "transfer_method": resolved_transfer_method,
                    })
                    if feat_pts:
                        new_feat_pts_data.append((idx, feat_pts))
                    if feat_meas:
                        new_feat_meas_data.append((idx, feat_meas))
                else:
                    update_existing_rows.append({
                        "fid": existing_feat,  # now int (raw SQL id)
                        "exp_cls": exp_cls,
                        "exp_col": _json.dumps(exp_col) if exp_col is not None else None,
                        "exp_geom": new_geometry,
                        "exp_nuc": new_nucleus_json,
                        "src_wsi_id": sid,
                        "transfer_id": transfer_id_value,
                        "transfer_method": resolved_transfer_method,
                    })
                    if feat_pts:
                        update_feat_pts_data.append((existing_feat, feat_pts))

                if is_cell:
                    cell_audit.written += 1

                done_units += 1
                now = time.perf_counter()
                if done_units % LOG_CHECKPOINT_INTERVAL == 0:
                    rate = done_units / max(now - _tstart, 0.001)
                    log.info(
                        "[TransferService] Pass1 %d/%d | %.0f feat/s",
                        done_units, total_items, rate,
                    )
                if progress:
                    if done_units % PROGRESS_UPDATE_INTERVAL == 0 or (now - last_progress_time) >= PROGRESS_TIME_INTERVAL:
                        pct = pct_base + int(done_units / total_items * (pct_span // 2))
                        if pct != last_progress_pct:
                            progress.set_progress(pct, f"Pass 1: {done_units}/{total_items}")
                            last_progress_time = now
                            last_progress_pct = pct

            log.info(
                "[TransferService] Pass 1 done in %.2fs | new=%d update=%d",
                time.perf_counter() - _t_p1, len(new_feat_rows), len(update_existing_rows),
            )

            # Pass 2a: bulk INSERT new features
            CHUNK = 2000
            new_feat_id_by_idx: dict[int, int] = {}
            max_id_before = 0
            if new_feat_rows:
                if progress:
                    progress.set_progress(pct_base + pct_span // 2, "Pass 2: inserting features ...")
                log.info("[TransferService] Pass 2: bulk INSERT %d features ...", len(new_feat_rows))
                _t_p2 = time.perf_counter()
                # Get max id before insert to use as range lower bound
                max_id_before = conn.execute(
                    text("SELECT COALESCE(MAX(id), 0) FROM features")
                ).scalar()
                for i in range(0, len(new_feat_rows), CHUNK):
                    conn.execute(
                        text(
                            "INSERT INTO features "
                            "(wsi_id, object_type, guid_qupath, "
                            " exported_class_name, exported_classification_color, "
                            " exported_geometry_json, exported_nucleus_json, "
                            " is_transferred, transferred_from_wsi_id, transfer_id, transfer_method, is_locked) "
                            "VALUES "
                            "(:wsi_id, :object_type, :guid_qupath, "
                            " :exp_cls, :exp_col, :exp_geom, :exp_nuc, "
                            " 1, :src_wsi_id, :transfer_id, :transfer_method, 0)"
                        ),
                        new_feat_rows[i:i + CHUNK],
                    )
                log.info("[TransferService] Features inserted in %.2fs", time.perf_counter() - _t_p2)

            # Pass 2b: fetch new IDs using rowid range (single query, no IN chunks)
            if new_feat_rows:
                log.info("[TransferService] Pass 2b: fetching %d new IDs via range ...", len(new_feat_rows))
                _t_p2b = time.perf_counter()
                rows = conn.execute(
                    text(
                        "SELECT id FROM features "
                        "WHERE id > :max_id AND wsi_id = :wsi_id"
                        " ORDER BY id"
                    ),
                    {"max_id": max_id_before, "wsi_id": tgt.id},
                ).fetchall()
                inserted_ids = [int(row[0]) for row in rows]
                if len(inserted_ids) < len(new_feat_rows):
                    raise RuntimeError(
                        "transfer: failed to resolve IDs for newly inserted features"
                    )
                if len(inserted_ids) > len(new_feat_rows):
                    inserted_ids = inserted_ids[-len(new_feat_rows):]
                for idx, fid in enumerate(inserted_ids):
                    new_feat_id_by_idx[idx] = fid
                log.info(
                    "[TransferService] IDs fetched in %.2fs (%d rows)",
                    time.perf_counter() - _t_p2b,
                    len(new_feat_id_by_idx),
                )

            def _build_transformed_point_rows(
                feature_point_batches: list[tuple[int, list]],
            ) -> list[dict]:
                if not feature_point_batches:
                    return []

                fid_list = []
                seq_list = []
                is_nuc_list = []
                xo_list = []
                yo_list = []

                for fid, feat_pts in feature_point_batches:
                    n = len(feat_pts)
                    if n == 0:
                        continue
                    fid_list.extend([fid] * n)
                    for p in feat_pts:
                        seq_list.append(p[1])
                        is_nuc_list.append(int(p[2]))
                        xo_list.append(p[3])
                        yo_list.append(p[4])

                if not xo_list:
                    return []

                xo_arr = np.array(xo_list, dtype=float)
                yo_arr = np.array(yo_list, dtype=float)
                ones = np.ones(len(xo_arr), dtype=float)
                pts_h = np.vstack([xo_arr, yo_arr, ones])  # 3×N
                if tps_composite is not None:
                    m_coords = (M @ pts_h)[:2].T          # affine first  N×2
                    aligned = tps_composite.apply_to_points(m_coords)  # TPS residual
                elif tps_field:
                    aligned = tps_field.apply_to_points(pts_h[:2].T)  # N×2
                else:
                    aligned = (M @ pts_h)[:2].T  # N×2

                xa_arr = aligned[:, 0]
                ya_arr = aligned[:, 1]

                return [
                    {
                        "fid": fid_list[i],
                        "seq": seq_list[i],
                        "is_nuc": is_nuc_list[i],
                        "xo": float(xo_arr[i]),
                        "yo": float(yo_arr[i]),
                        "xa": float(xa_arr[i]),
                        "ya": float(ya_arr[i]),
                    }
                    for i in range(len(fid_list))
                ]

            # Pass 3: bulk UPSERT points + INSERT measurements (new only)
            if new_feat_pts_data or new_feat_meas_data or update_existing_rows:
                if progress:
                    progress.set_progress(pct_base + pct_span * 3 // 4, "Pass 3: inserting points ...")
                log.info(
                    "[TransferService] Pass 3: inserting points for %d new + %d updated features ...",
                    len(new_feat_pts_data),
                    len(update_feat_pts_data),
                )
                _t_p3 = time.perf_counter()

                new_fid_pts_batches = []
                for idx, feat_pts in new_feat_pts_data:
                    fid = new_feat_id_by_idx.get(idx)
                    if fid is not None:
                        new_fid_pts_batches.append((fid, feat_pts))

                updated_feature_ids = sorted({int(row["fid"]) for row in update_existing_rows})
                if updated_feature_ids:
                    delete_stmt = text(
                        "DELETE FROM feature_points WHERE feature_id IN :feature_ids"
                    ).bindparams(
                        bindparam("feature_ids", expanding=True)
                    )
                    for i in range(0, len(updated_feature_ids), CHUNK):
                        conn.execute(
                            delete_stmt,
                            {"feature_ids": updated_feature_ids[i:i + CHUNK]},
                        )

                update_fid_pts_batches = [
                    (fid, feat_pts)
                    for fid, feat_pts in update_feat_pts_data
                    if feat_pts
                ]

                pt_rows = _build_transformed_point_rows(new_fid_pts_batches)
                pt_rows.extend(_build_transformed_point_rows(update_fid_pts_batches))

                if pt_rows:
                    log.info(
                        "[TransferService] Pass 3: transformed %d points, inserting ...",
                        len(pt_rows),
                    )
                    for i in range(0, len(pt_rows), CHUNK):
                        conn.execute(
                            text(
                                "INSERT INTO feature_points "
                                "(feature_id, seq, is_nucleus, x_orig, y_orig, x_aligned, y_aligned) "
                                "VALUES (:fid, :seq, :is_nuc, :xo, :yo, :xa, :ya)"
                            ),
                            pt_rows[i:i + CHUNK],
                        )

                meas_rows = []
                for idx, feat_meas in new_feat_meas_data:
                    fid = new_feat_id_by_idx.get(idx)
                    if fid is None:
                        continue
                    for src_meas in feat_meas:
                        meas_rows.append({"fid": fid, "name": src_meas[1], "val": src_meas[2]})
                if meas_rows:
                    for i in range(0, len(meas_rows), CHUNK):
                        conn.execute(
                            text("INSERT INTO feature_measurements (feature_id, name, value) VALUES (:fid, :name, :val)"),
                            meas_rows[i:i + CHUNK],
                        )
                log.info("[TransferService] Points/meas inserted in %.2fs", time.perf_counter() - _t_p3)

            # Apply updates to existing features via raw SQL bulk UPDATE
            if update_existing_rows:
                log.info(
                    "[TransferService] Pass 2 (update): bulk UPDATE %d existing features ...",
                    len(update_existing_rows),
                )
                _t_upd = time.perf_counter()
                for i in range(0, len(update_existing_rows), CHUNK):
                    conn.execute(
                        text(
                            "UPDATE features SET "
                            "exported_class_name = :exp_cls, "
                            "exported_classification_color = :exp_col, "
                            "exported_geometry_json = :exp_geom, "
                            "exported_nucleus_json = :exp_nuc, "
                            "is_transferred = 1, "
                            "transferred_from_wsi_id = :src_wsi_id, "
                            "transfer_id = :transfer_id, "
                            "transfer_method = :transfer_method "
                            "WHERE id = :fid"
                        ),
                        update_existing_rows[i:i + CHUNK],
                    )
                log.info(
                    "[TransferService] Existing features updated in %.2fs",
                    time.perf_counter() - _t_upd,
                )
                # Expunge updated ORM objects so session doesn't try to re-UPDATE them
                self.session.expire_all()

            if progress:
                progress.set_progress(pct_base + pct_span - 1, "Committing ...")

        # print(f"[DEBUG] transfer: ann_export_class={ann_export_class} "
        #       f"ann_export_color={ann_export_color} "
        #       f"det_export_class={det_export_class} det_export_color={det_export_color}")   
        import traceback, sys 
        
        try:
            cell_audit.assert_loss_policy()
            self.session.commit()
            log.info(
                "[TransferService] transfer() DONE in %.2fs (including flush+commit)",
                time.perf_counter() - _t_total,
            )
            log.info("[Transfer audit] %s", cell_audit.to_dict())
            
            # profiling['db_operations'] = time_module.perf_counter() - _t_db_start

            # Restore SQLite settings (defer_foreign_keys resets at COMMIT)
            if _sqlite_mode:
                self.session.execute(text("PRAGMA automatic_index = ON"))
            
            # ==================================================
            # PROFILING REPORT (DISABLED)
            # ==================================================
            # total_time = time_module.perf_counter() - profiling['total_start']
            # 
            # log.info("=" * 70)
            # log.info("TRANSFER PERFORMANCE PROFILING REPORT")
            # log.info("=" * 70)
            # log.info(f"Total features processed: {profiling['features_processed']}")
            # log.info(f"Cells skipped (overlap): {profiling['cells_skipped']}")
            # log.info(f"Total time: {total_time:.2f}s")
            # log.info("-" * 70)
            # log.info(f"Spatial index build:    {profiling['spatial_index_build']:8.2f}s ({profiling['spatial_index_build']/total_time*100:5.1f}%)")
            # log.info(f"Geometry transforms:    {profiling['geometry_transform']:8.2f}s ({profiling['geometry_transform']/total_time*100:5.1f}%)")
            # log.info(f"Overlap checking:       {profiling['overlap_check']:8.2f}s ({profiling['overlap_check']/total_time*100:5.1f}%)")
            # log.info(f"Points transform:       {profiling['points_transform']:8.2f}s ({profiling['points_transform']/total_time*100:5.1f}%)")
            # log.info(f"Measurements copy:      {profiling['measurements_copy']:8.2f}s ({profiling['measurements_copy']/total_time*100:5.1f}%)")
            # log.info(f"DB operations (commit): {profiling['db_operations']:8.2f}s ({profiling['db_operations']/total_time*100:5.1f}%)")
            # 
            # # Calculate "other" time
            # accounted = (profiling['spatial_index_build'] + profiling['geometry_transform'] + 
            #             profiling['overlap_check'] + profiling['points_transform'] + 
            #             profiling['measurements_copy'] + profiling['db_operations'])
            # other_time = total_time - accounted
            # log.info(f"Other (queries, etc):   {other_time:8.2f}s ({other_time/total_time*100:5.1f}%)")
            # log.info("=" * 70)
            
        except Exception:
            self.session.rollback()
            traceback.print_exc(file=sys.stdout)
            raise



# ---------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------

# -----------------------------------------------------------------------------
# Transformation helpers
# -----------------------------------------------------------------------------
def _affine(wsi):
    """Return 3×3 affine matrix built from `wsi.m00 … m12`. Does **not**
    include the slide's positional offset (`pos_x/pos_y`)."""

    return np.array(
        [
            [wsi.m00, wsi.m01, wsi.m02],
            [wsi.m10, wsi.m11, wsi.m12],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def _slide_T(wsi):
    """Full 3×3 transform for a slide = translate(pos_x, pos_y) · affine.

    Correct form: T_translate(pos_x, pos_y) @ A(m00..m12)
    which expands to [[m00, m01, m02+pos_x], [m10, m11, m12+pos_y], [0,0,1]].
    """
    # TODO: remove — wrong: T_pos already contains the full affine matrix,
    # multiplying by _affine() again squares the linear (rotation/scale) part.
    # With scale=1.5 this produced 2.25 on the diagonal instead of 1.5.
    # T_pos = np.array(
    #     [
    #         [wsi.m00, wsi.m01, wsi.m02 + wsi.pos_x],
    #         [wsi.m10, wsi.m11, wsi.m12 + wsi.pos_y],
    #         [0,        0,        1],
    #     ]
    # )
    # return T_pos @ _affine(wsi)

    T_translate = np.array(
        [
            [1.0, 0.0, float(wsi.pos_x or 0.0)],
            [0.0, 1.0, float(wsi.pos_y or 0.0)],
            [0.0, 0.0, 1.0],
        ],
        dtype=float,
    )
    return T_translate @ _affine(wsi)
 

def _tx_point(x: float, y: float, src_T: np.ndarray, tgt_T_inv: np.ndarray):
    vec = np.array([x, y, 1.0])
    gx, gy, _ = src_T @ vec
    nx, ny, _ = tgt_T_inv @ [gx, gy, 1.0]
    return float(nx), float(ny)


def _tx_geojson(
    geojson_str: str | None,
    src_T: np.ndarray,
    tgt_T_inv: np.ndarray,
    _M: np.ndarray | None = None,
) -> str | None:
    if not geojson_str:
        return None
    M = _M if _M is not None else tgt_T_inv @ src_T

    def tx_ring(ring):
        if not ring:
            return []
        arr = np.array([[p[0], p[1]] for p in ring], dtype=float)  # N×2
        # homogeneous: add ones column
        ones = np.ones((len(arr), 1), dtype=float)
        h = np.hstack([arr, ones])   # N×3
        t = (M @ h.T)[:2].T          # N×2
        return [[float(t[i, 0]), float(t[i, 1])] for i in range(len(ring))]

    def tx_coords(coords):
        return [tx_ring(r) for r in coords]

    def tx_line(line):
        return tx_ring(line)

    def tx_geom(g):
        g_type = g.get("type")
        if g_type == "Polygon" and "coordinates" in g:
            g["coordinates"] = tx_coords(g["coordinates"])
        elif g_type == "MultiPolygon" and "coordinates" in g:
            g["coordinates"] = [tx_coords(p) for p in g["coordinates"]]
        elif g_type == "Point" and "coordinates" in g:
            c = g["coordinates"]
            res = M @ [c[0], c[1], 1.0]
            g["coordinates"] = [float(res[0]), float(res[1])]
        elif g_type == "LineString" and "coordinates" in g:
            g["coordinates"] = tx_line(g["coordinates"])
        elif g_type == "MultiLineString" and "coordinates" in g:
            g["coordinates"] = [tx_line(line) for line in g["coordinates"]]

    src_res = sanitize_geojson_geometry(geojson_str)
    if src_res.geometry is None:
        return None
    data = src_res.geometry
    tx_geom(data)
    out_res = sanitize_geojson_geometry(data)
    if out_res.geometry is None:
        return None
    return json.dumps(out_res.geometry)


def _tx_geojson_affine_then_tps(
    geojson_str: str | None,
    M: np.ndarray,
    tps_in_m_space,
) -> str | None:
    """Apply affine M first, then TPS correction (composite mode).

    ``tps_in_m_space`` must be a TPSWarpField fitted on
    ``M(src_pts) → dst_pts``, i.e. it operates in M-transformed space.
    """
    if not geojson_str:
        return None

    src_res = sanitize_geojson_geometry(geojson_str)
    if src_res.geometry is None:
        return None
    data = src_res.geometry

    def tx_ring(ring):
        coords = np.array([[p[0], p[1]] for p in ring], dtype=float)
        ones = np.ones((len(coords), 1))
        m_coords = (M @ np.hstack([coords, ones]).T)[:2].T  # affine step
        transformed = tps_in_m_space.apply_to_points(m_coords)  # TPS step
        return [[float(transformed[i, 0]), float(transformed[i, 1])]
                for i in range(len(ring))]

    def tx_coords(coords):
        return [tx_ring(r) for r in coords]

    out_res = sanitize_geojson_geometry(
        {**data, "coordinates": tx_coords(data["coordinates"])}
    )
    if out_res.geometry is None:
        return None
    return json.dumps(out_res.geometry)


def _tx_geojson_tps(geojson_str: str | None, tps) -> str | None:
    """Transform GeoJSON coordinates using a TPSWarpField."""
    if not geojson_str:
        return None

    src_res = sanitize_geojson_geometry(geojson_str)
    if src_res.geometry is None:
        return None
    data = src_res.geometry

    def tx_pt(pt):
        arr = tps.apply_to_points(np.array([[pt[0], pt[1]]], dtype=float))
        return [float(arr[0, 0]), float(arr[0, 1])]

    def tx_ring(ring):
        coords = np.array([[p[0], p[1]] for p in ring], dtype=float)
        transformed = tps.apply_to_points(coords)
        return [[float(transformed[i, 0]), float(transformed[i, 1])] for i in range(len(ring))]

    def tx_coords(coords):
        return [tx_ring(r) for r in coords]

    def tx_line(line):
        return tx_ring(line)

    g_type = data.get("type")
    if g_type == "Polygon" and "coordinates" in data:
        data["coordinates"] = tx_coords(data["coordinates"])
    elif g_type == "MultiPolygon" and "coordinates" in data:
        data["coordinates"] = [tx_coords(p) for p in data["coordinates"]]
    elif g_type == "Point" and "coordinates" in data:
        data["coordinates"] = tx_pt(data["coordinates"])
    elif g_type == "LineString" and "coordinates" in data:
        data["coordinates"] = tx_line(data["coordinates"])
    elif g_type == "MultiLineString" and "coordinates" in data:
        data["coordinates"] = [tx_line(line) for line in data["coordinates"]]

    out_res = sanitize_geojson_geometry(data)
    if out_res.geometry is None:
        return None
    return json.dumps(out_res.geometry)
