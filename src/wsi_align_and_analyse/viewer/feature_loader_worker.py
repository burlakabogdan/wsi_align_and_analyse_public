"""Background worker for loading WSI features asynchronously."""
from __future__ import annotations

from typing import TYPE_CHECKING
import logging
import msgpack
import time

from PyQt6.QtCore import QObject, QRunnable, pyqtSignal

#from wsi_align_and_analyse.utils.profiler_decorator import profile_function

if TYPE_CHECKING:
    from wsi_align_and_analyse.logic.feature_cache_manager import FeatureCacheManager

from pathlib import Path
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

log = logging.getLogger(__name__)


class FeatureLoaderSignals(QObject):
    """Signals emitted by FeatureLoaderWorker."""
    
    features_ready = pyqtSignal(int, object, dict)  # wsi_id, features (list or dict), transform_params
    error = pyqtSignal(int, str)  # wsi_id, error_message
    progress = pyqtSignal(int, int, int)  # wsi_id, current, total


class FeatureLoaderWorker(QRunnable):
    """Load and pack WSI features in a background thread.
    
    This worker loads all features for a WSI from the database,
    packs them to MessagePack format, and emits a signal when ready.
    This prevents UI blocking during the expensive packing operation.
    """
    
    def __init__(
        self, 
        wsi_id: int, 
        project_manager: ProjectManager,
        cache_manager: FeatureCacheManager | None,
        transform_params: dict | None = None,
        project_db_path: Path | None = None
    ):
        super().__init__()
        self.wsi_id = wsi_id
        self.project_manager = project_manager
        self.cache_manager = cache_manager
        self.transform_params = transform_params or {}
        self.project_db_path = project_db_path
        self.signals = FeatureLoaderSignals()
        
    #@profile_function
    def run(self) -> None:
        """Load and pack features in background thread."""
        try:
            t_total_start = time.perf_counter()
            log.info(f"[PROFILE] Starting async feature loading for WSI {self.wsi_id}")
            
            # STEP 1: Check cache FIRST (before expensive DB query)
            t_cache_start = time.perf_counter()
            if self.cache_manager:
                cached_features = self.cache_manager.get_cached_features_fast(self.wsi_id)
                t_cache_end = time.perf_counter()
                log.info(f"[PROFILE] Step 1 - Cache check: {(t_cache_end - t_cache_start)*1000:.2f} ms")
                
                if cached_features is not None:
                    t_unpack_start = time.perf_counter()
                    
                    # Check format: V3 (dict grouped by class), V2 (list of dicts), V1 (list of bytes)
                    if isinstance(cached_features, dict):
                        # V3 format: already grouped by class - pass directly to viewer
                        # Format: {class_name: {color_rgb, features: [{r: rings}]}}
                        total_features = sum(len(g["features"]) for g in cached_features.values())
                        log.info(f"[PROFILE] Cache HIT for WSI {self.wsi_id}, {total_features} features (v3 grouped)")
                        
                        t_unpack_end = time.perf_counter()
                        log.info(f"[PROFILE] Cache unpack: {(t_unpack_end - t_unpack_start)*1000:.2f} ms (v3 - no unpack needed)")
                        
                        t_total_end = time.perf_counter()
                        log.info(f"[PROFILE] TOTAL (cache hit): {(t_total_end - t_total_start)*1000:.2f} ms")
                        
                        # Emit grouped data directly
                        self.signals.features_ready.emit(self.wsi_id, cached_features, self.transform_params)
                        return
                    
                    # V2/V1 format: list
                    log.info(f"[PROFILE] Cache HIT for WSI {self.wsi_id}, {len(cached_features)} items")
                    
                    # Check if already unpacked (list of dicts) or packed (list of bytes)
                    if cached_features and isinstance(cached_features[0], dict):
                        # Already unpacked (from memory cache or v2 disk cache)
                        unpacked = cached_features
                        log.info(f"[PROFILE] Cache already unpacked (memory cache)")
                    else:
                        # Need to unpack (from v1 disk cache)
                        unpacked = []
                        for item in cached_features:
                            if isinstance(item, bytes):
                                try:
                                    unpacked.append(msgpack.unpackb(item, raw=False))
                                except:
                                    pass
                            else:
                                unpacked.append(item)
                    
                    t_unpack_end = time.perf_counter()
                    log.info(f"[PROFILE] Cache unpack: {(t_unpack_end - t_unpack_start)*1000:.2f} ms for {len(unpacked)} features")
                    
                    # Note: V3 format is already stored in memory cache by save_to_cache_v2
                    # For legacy V1/V2 formats, we don't store in memory (they will be converted on next save)
                    
                    t_total_end = time.perf_counter()
                    log.info(f"[PROFILE] TOTAL (cache hit): {(t_total_end - t_total_start)*1000:.2f} ms")
                    
                    self.signals.features_ready.emit(self.wsi_id, unpacked, self.transform_params)
                    return
                
                log.info(f"[PROFILE] Cache MISS for WSI {self.wsi_id}")
            
            # STEP 2: Load features with geometry from database and convert to dicts
            # Using get_features_as_dicts() which is thread-safe - converts while session is active
            t_db_start = time.perf_counter()
            
            if self.project_db_path and self.project_db_path.exists():
                # THREAD-SAFE MODE: Create local engine/session for this thread
                engine = create_engine(f"sqlite:///{self.project_db_path}", connect_args={"check_same_thread": False})
                SessionLocal = sessionmaker(bind=engine)
                session = SessionLocal()
                try:
                    # Pass local session to project manager helper
                    features_unpacked = self.project_manager.get_features_as_dicts(self.wsi_id, session=session)
                finally:
                    session.close()
                    engine.dispose()
            else:
                # LEGACY/FALLBACK MODE: Use main thread session (RISKY)
                # Only fallback if path not provided
                features_unpacked = self.project_manager.get_features_as_dicts(self.wsi_id)
                
            t_db_end = time.perf_counter()
            log.info(f"[PROFILE] Step 2 - DB query + convert: {(t_db_end - t_db_start)*1000:.2f} ms")
            
            if not features_unpacked:
                self.signals.features_ready.emit(self.wsi_id, [], self.transform_params)
                log.info(f"[PROFILE] WSI {self.wsi_id} has no features with geometry")
                return
            
            total = len(features_unpacked)
            log.info(f"[PROFILE] Total features with geometry: {total}")
            
            # STEP 3: Save to cache (pass unpacked dicts directly)
            # save_to_cache_v2 converts to V3 format and stores in memory cache
            v3_class_groups = None
            if self.cache_manager and features_unpacked:
                t_save_start = time.perf_counter()
                # Compute simple hash based on feature count
                import hashlib
                hash_input = f"{self.wsi_id}_{len(features_unpacked)}"
                validation_hash = hashlib.sha256(hash_input.encode('utf-8')).hexdigest()[:12]
                v3_class_groups = self.cache_manager.save_to_cache_v2(self.wsi_id, features_unpacked, validation_hash)
                t_save_end = time.perf_counter()
                log.info(f"[PROFILE] Step 3 - Save to cache: {(t_save_end - t_save_start)*1000:.2f} ms")
            
            t_total_end = time.perf_counter()
            log.info(f"[PROFILE] TOTAL (cache miss): {(t_total_end - t_total_start)*1000:.2f} ms for {len(features_unpacked)} features")
            
            # Emit V3 grouped format if available, otherwise fall back to list
            emit_data = v3_class_groups if v3_class_groups is not None else features_unpacked
            self.signals.features_ready.emit(self.wsi_id, emit_data, self.transform_params)
            
        except Exception as exc:
            log.error(f"Error loading features for WSI {self.wsi_id}: {exc}", exc_info=True)
            self.signals.error.emit(self.wsi_id, str(exc))
