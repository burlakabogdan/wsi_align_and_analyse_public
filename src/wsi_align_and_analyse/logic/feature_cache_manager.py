"""Feature cache manager for WSI features.

This module provides a two-level caching system (memory + disk) for WSI features
to dramatically speed up repeated loading of the same WSI images.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

#from wsi_align_and_analyse.utils.profiler_decorator import profile_function 

if TYPE_CHECKING:
    from wsi_align_and_analyse.db.models import WsiFile

log = logging.getLogger(__name__)


@dataclass
class CacheMetadata:
    """Metadata for a cached WSI feature set."""
    
    hash: str
    feature_count: int
    created_at: str
    last_accessed: str
    file_size_mb: float


class FeatureCacheManager:
    """Manages two-level cache (memory + disk) for WSI features.
    
    Features are cached as pre-packed MessagePack bytes to avoid repeated
    serialization overhead. The cache uses:
    - Memory cache: LRU with configurable size limit
    - Disk cache: Persistent storage with automatic cleanup
    
    Cache validation is hash-based to ensure data consistency.
    """
    
    CACHE_VERSION = "1.3"
    METADATA_FILENAME = "cache_metadata.json"
    MAX_CACHE_SIZE_GB = 5
    MAX_CACHE_AGE_DAYS = 30
    
    def __init__(self, cache_dir: Path, project_id: int | None, max_memory_items: int = 5,
                 project_guid: str | None = None):
        """Initialize the cache manager.
        
        Parameters
        ----------
        cache_dir : Path
            Base directory for disk cache storage
        project_id : int | None
            Project numeric ID (legacy fallback for directory naming)
        max_memory_items : int
            Maximum number of WSI feature sets to keep in memory
        project_guid : str | None
            Project UUID string (preferred). When provided, the cache directory
            is ``project_{guid}`` which guarantees a fresh cache whenever the
            project is re-migrated (new GUID -> new folder, no stale hits).
        """
        self.base_cache_dir = Path(cache_dir)
        self.project_id = project_id
        
        # Create hierarchical structure: cache_dir/.cache/project_{key}/
        # Prefer GUID over numeric ID: re-migration creates a new GUID -> new cache dir.
        cache_root = self.base_cache_dir / ".cache"
        
        if project_guid is not None:
            self.cache_dir = cache_root / f"project_{project_guid}"
        elif project_id is not None:
            self.cache_dir = cache_root / f"project_{project_id}"
        else:
            # If neither provided, use project_0 as default
            self.cache_dir = cache_root / "project_0"
        
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
        self.max_memory_items = max_memory_items
        
        # TODO: REMOVE - Legacy V1 memory cache for packed bytes format
        # Memory cache: OrderedDict for LRU behavior
        # Key: wsi_id, Value: (validation_hash, features_packed)
        self._memory_cache: OrderedDict[int, tuple[str, list[bytes]]] = OrderedDict()
        
        # Separate memory cache for unpacked features (dicts) - much faster access
        # Key: wsi_id, Value: list[dict]
        self._memory_cache_unpacked: OrderedDict[int, list[dict]] = OrderedDict()
        
        self._lock = threading.RLock()
        
        # Load metadata
        self._metadata: dict[str, CacheMetadata] = {}
        self._load_metadata()
        
        log.info(f"FeatureCacheManager initialized: base_cache_dir={self.base_cache_dir}, guid={project_guid}, project_id={project_id}, cache_dir={self.cache_dir}, max_memory={max_memory_items}")
    
    def set_project_guid(self, project_guid: str) -> None:
        """Update the cache directory to use the given project GUID.

        Call this after ``open_project()`` so the cache is always scoped to
        the currently-open project.  Switching to a new GUID automatically
        points to a fresh cache directory (no stale hits from old migrations).

        Parameters
        ----------
        project_guid : str
            UUID string of the newly-opened project, e.g.
            ``"43251fa2-1a0b-4484-aa82-c3865fa01856"``.
        """
        new_cache_dir = self.base_cache_dir / ".cache" / f"project_{project_guid}"
        if new_cache_dir == self.cache_dir:
            return  # Nothing to do

        old_cache_dir = self.cache_dir
        log.info(
            f"FeatureCacheManager: switching cache dir from {old_cache_dir} "
            f"to {new_cache_dir} (guid={project_guid})"
        )
        with self._lock:
            self.cache_dir = new_cache_dir
            self.cache_dir.mkdir(parents=True, exist_ok=True)

            # Clear in-memory caches — they belong to the old project
            self._memory_cache.clear()
            self._memory_cache_unpacked.clear()

            # Load metadata for the new cache directory
            self._metadata = {}
            self._load_metadata()

            # Remove the old fallback directory if it has no actual cached WSI data.
            # A fallback dir (e.g. project_1) only contains cache_metadata.json with
            # zero entries — it's safe to delete it to keep .cache/ clean.
            self._cleanup_empty_fallback(old_cache_dir)

    def _cleanup_empty_fallback(self, old_dir: "Path") -> None:
        """Delete an old cache directory if it contains no real WSI cache files.

        Parameters
        ----------
        old_dir : Path
            The previous cache directory to inspect and potentially remove.
        """
        import shutil
        if not old_dir.exists():
            return
        # Count non-metadata files (real WSI cache dirs/files)
        real_files = [
            p for p in old_dir.iterdir()
            if p.name != "cache_metadata.json"
        ]
        if not real_files:
            try:
                shutil.rmtree(old_dir)
                log.info(f"FeatureCacheManager: removed empty fallback dir {old_dir}")
            except Exception as exc:
                log.warning(f"FeatureCacheManager: could not remove {old_dir}: {exc}")


    #@profile_function 
    # TODO: REMOVE - Legacy V1/V2 cache retrieval. Use get_cached_features_fast() for V3 format.
    def get_cached_features(self, wsi_id: int, validation_hash: str) -> list[bytes] | None:
        """Get cached features for a WSI if available and valid.
        
        DEPRECATED: Use get_cached_features_fast() instead for V3 format.
        
        Checks memory cache first, then disk cache. Updates LRU order on hit.
        
        Parameters
        ----------
        wsi_id : int
            WSI file ID
        validation_hash : str
            Hash to validate cache freshness
            
        Returns
        -------
        list[bytes] | None
            Cached packed features or None if not found/invalid
        """
        with self._lock:
            # Check memory cache
            if wsi_id in self._memory_cache:
                cached_hash, features = self._memory_cache[wsi_id]
                if cached_hash == validation_hash:
                    # Move to end (most recently used)
                    self._memory_cache.move_to_end(wsi_id)
                    log.info(f"Memory cache HIT for WSI {wsi_id}")
                    return features
                else:
                    # Hash mismatch - invalidate
                    log.info(f"Memory cache INVALID for WSI {wsi_id} (hash mismatch)")
                    del self._memory_cache[wsi_id]
            
            # Check disk cache
            cache_file = self._get_cache_filepath(wsi_id, validation_hash)
            if cache_file.exists():
                try:
                    features = self._load_from_disk(cache_file)
                    log.info(f"Disk cache HIT for WSI {wsi_id}, loaded {len(features)} features")
                    
                    # Update metadata last_accessed
                    self._update_last_accessed(wsi_id)
                    
                    # Store in memory cache
                    self._add_to_memory_cache(wsi_id, validation_hash, features)
                    
                    return features
                except Exception as exc:
                    log.warning(f"Failed to load from disk cache for WSI {wsi_id}: {exc}")
                    return None
            
            log.info(f"Cache MISS for WSI {wsi_id}")
            return None
    
    def get_cached_features_fast(self, wsi_id: int) -> list | None:
        """Get cached features for a WSI without validation hash check.
        
        This is a fast path that skips hash validation - useful when you want
        to check cache existence before doing expensive DB queries.
        Uses stored hash from metadata for disk cache lookup.
        
        Returns unpacked dicts from memory cache, or packed bytes from disk cache.
        
        Parameters
        ----------
        wsi_id : int
            WSI file ID
            
        Returns
        -------
        list | None
            Cached features (dicts from memory, bytes from disk) or None if not found
        """
        with self._lock:
            # Check memory cache first (fastest) - returns unpacked dicts
            if wsi_id in self._memory_cache_unpacked:
                features = self._memory_cache_unpacked[wsi_id]
                # Move to end (most recently used)
                self._memory_cache_unpacked.move_to_end(wsi_id)
                log.info(f"Memory cache HIT (fast) for WSI {wsi_id}, {len(features)} unpacked features")
                return features
            
            # Check disk cache using stored hash from metadata - returns packed bytes
            wsi_key = str(wsi_id)
            if wsi_key in self._metadata:
                stored_hash = self._metadata[wsi_key].hash
                cache_file = self._get_cache_filepath(wsi_id, stored_hash)
                
                if cache_file.exists():
                    try:
                        features = self._load_from_disk(cache_file)
                        log.info(f"Disk cache HIT (fast) for WSI {wsi_id}, loaded {len(features)} packed features")
                        
                        # Update metadata last_accessed
                        self._update_last_accessed(wsi_id)
                        
                        # Don't store packed bytes in memory - let caller unpack and store
                        return features
                    except Exception as exc:
                        log.warning(f"Failed to load from disk cache (fast) for WSI {wsi_id}: {exc}")
                        return None
            
            log.info(f"Cache MISS (fast) for WSI {wsi_id}")
            return None
    
    def _store_v3_in_memory(self, wsi_id: int, class_groups: dict) -> None:
        """Store V3 grouped features in memory cache.
        
        Parameters
        ----------
        wsi_id : int
            WSI file ID
        class_groups : dict
            V3 format: {class_name: {color_rgb, features: [{r: rings}]}}
        """
        with self._lock:
            # Remove if exists to update position
            if wsi_id in self._memory_cache_unpacked:
                del self._memory_cache_unpacked[wsi_id]
            
            # Add to end (most recently used)
            self._memory_cache_unpacked[wsi_id] = class_groups
            
            total_features = sum(len(g["features"]) for g in class_groups.values())
            log.info(f"Stored V3 grouped cache in memory for WSI {wsi_id}: {len(class_groups)} classes, {total_features} features")
            
            # Evict oldest if over limit
            while len(self._memory_cache_unpacked) > self.max_memory_items:
                evicted_id = next(iter(self._memory_cache_unpacked))
                del self._memory_cache_unpacked[evicted_id]
                log.debug(f"Evicted WSI {evicted_id} from memory cache (LRU)")

    # TODO: REMOVE - Legacy V2 memory cache for flat list format. Use _store_v3_in_memory instead.
    def store_unpacked_in_memory(self, wsi_id: int, features_unpacked: list[dict]) -> None:
        """Store unpacked features in memory cache for fast subsequent access.
        
        DEPRECATED: Use _store_v3_in_memory for V3 format.
        
        Parameters
        ----------
        wsi_id : int
            WSI file ID
        features_unpacked : list[dict]
            Already unpacked feature dictionaries
        """
        with self._lock:
            # Remove if already exists (to update position)
            if wsi_id in self._memory_cache_unpacked:
                del self._memory_cache_unpacked[wsi_id]
            
            # Add to end (most recently used)
            self._memory_cache_unpacked[wsi_id] = features_unpacked
            
            # Evict oldest if over limit
            while len(self._memory_cache_unpacked) > self.max_memory_items:
                evicted_id = next(iter(self._memory_cache_unpacked))
                del self._memory_cache_unpacked[evicted_id]
                log.debug(f"Evicted WSI {evicted_id} from unpacked memory cache (LRU)")
    
    #@profile_function 
    def save_to_cache_v2(self, wsi_id: int, features_unpacked: list[dict], validation_hash: str) -> dict:
        """Save unpacked features to both memory and disk cache (v3 format - grouped by class).
        
        V3 format stores features grouped by class with minimal fields for faster loading.
        
        Parameters
        ----------
        wsi_id : int
            WSI file ID
        features_unpacked : list[dict]
            Feature dictionaries (already unpacked)
        validation_hash : str
            Hash for cache validation
            
        Returns
        -------
        dict
            V3 grouped format: {class_name: {color_rgb, features: [{r: rings}]}}
        """
        import msgpack
        import time as _t
        
        _t0 = _t.perf_counter()
        # Group features by class for v3 format (outside lock — pure Python, no shared state)
        class_groups: dict[str, dict] = {}
        for feat in features_unpacked:
            class_name = feat.get("class_name") or "Unknown"
            if class_name not in class_groups:
                class_groups[class_name] = {
                    "color_rgb": feat.get("color_rgb"),
                    "features": []
                }
            class_groups[class_name]["features"].append(
                {
                    "id": feat.get("feature_id"),
                    "r": feat.get("rings") or [feat.get("coords", [])],
                }
            )
        log.info(
            "[Cache] Grouped %d features into %d classes in %.2fs",
            len(features_unpacked), len(class_groups), _t.perf_counter() - _t0,
        )

        # Store in memory cache under lock (fast — just dict assignment)
        self._store_v3_in_memory(wsi_id, class_groups)

        # Disk write outside lock — can be slow (I/O) and must not block readers
        try:
            _t1 = _t.perf_counter()
            cache_file = self._get_cache_filepath(wsi_id, validation_hash)
            
            with open(cache_file, 'wb') as f:
                f.write(b'V3')
                msgpack.pack(class_groups, f, use_bin_type=True)
            
            file_size_mb = cache_file.stat().st_size / (1024 * 1024)
            log.info(
                "[Cache] Disk write %.1f MB in %.2fs for WSI %d",
                file_size_mb, _t.perf_counter() - _t1, wsi_id,
            )

            now = datetime.now().isoformat()
            metadata = CacheMetadata(
                hash=validation_hash,
                feature_count=len(features_unpacked),
                created_at=now,
                last_accessed=now,
                file_size_mb=round(file_size_mb, 2)
            )
            with self._lock:
                self._metadata[str(wsi_id)] = metadata
                self._save_metadata()
            
            self._cleanup_old_cache()
            
        except Exception as exc:
            log.error(f"Failed to save to disk cache v3 for WSI {wsi_id}: {exc}", exc_info=True)
        
        return class_groups

    # TODO: REMOVE - Legacy V1 cache format, no longer used. Use save_to_cache_v2 instead.
    #@profile_function
    def save_to_cache(self, wsi_id: int, features_packed: list[bytes], validation_hash: str) -> None:
        """Save packed features to both memory and disk cache (legacy v1 format).
        
        DEPRECATED: Use save_to_cache_v2 instead.
        
        Parameters
        ----------
        wsi_id : int
            WSI file ID
        features_packed : list[bytes]
            MessagePack-packed features
        validation_hash : str
            Hash for cache validation
        """
        with self._lock:
            # Save to memory
            self._add_to_memory_cache(wsi_id, validation_hash, features_packed)
            
            # Save to disk
            try:
                cache_file = self._get_cache_filepath(wsi_id, validation_hash)
                self._save_to_disk(cache_file, features_packed)
                
                # Update metadata
                file_size_mb = cache_file.stat().st_size / (1024 * 1024)
                now = datetime.now().isoformat()
                
                metadata = CacheMetadata(
                    hash=validation_hash,
                    feature_count=len(features_packed),
                    created_at=now,
                    last_accessed=now,
                    file_size_mb=round(file_size_mb, 2)
                )
                self._metadata[str(wsi_id)] = metadata
                self._save_metadata()
                
                log.info(f"Saved {len(features_packed)} features to cache for WSI {wsi_id} ({file_size_mb:.1f} MB)")
                
                # Cleanup old cache if needed
                self._cleanup_old_cache()
                
            except Exception as exc:
                log.error(f"Failed to save to disk cache for WSI {wsi_id}: {exc}", exc_info=True)
    
    def invalidate_wsi(self, wsi_id: int) -> None:
        """Invalidate cache for a specific WSI.
        
        Removes from both memory and disk cache.
        
        Parameters
        ----------
        wsi_id : int
            WSI file ID to invalidate
        """
        with self._lock:
            # Remove from memory (legacy packed format)
            if wsi_id in self._memory_cache:
                del self._memory_cache[wsi_id]
                log.info(f"Invalidated memory cache (packed) for WSI {wsi_id}")
            
            # Remove from memory (V3 unpacked format)
            if wsi_id in self._memory_cache_unpacked:
                del self._memory_cache_unpacked[wsi_id]
                log.info(f"Invalidated memory cache (unpacked/V3) for WSI {wsi_id}")
            
            # Remove from disk
            wsi_key = str(wsi_id)
            if wsi_key in self._metadata:
                validation_hash = self._metadata[wsi_key].hash
                cache_file = self._get_cache_filepath(wsi_id, validation_hash)
                if cache_file.exists():
                    cache_file.unlink()
                    log.info(f"Deleted disk cache file for WSI {wsi_id}")
                
                del self._metadata[wsi_key]
                self._save_metadata()
    
    def clear_all_cache(self) -> None:
        """Clear all cache (memory + disk)."""
        import shutil

        with self._lock:
            # Clear memory (both formats)
            self._memory_cache.clear()
            self._memory_cache_unpacked.clear()

            # Clear disk for the current project cache dir.
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            for entry in self.cache_dir.iterdir():
                if entry.name == self.METADATA_FILENAME:
                    continue
                try:
                    if entry.is_dir():
                        shutil.rmtree(entry)
                    else:
                        entry.unlink()
                except Exception as exc:
                    log.warning(f"Failed to delete cache entry {entry}: {exc}")
            
            # Clear metadata
            self._metadata.clear()
            self._save_metadata()
            
            log.info("Cleared all feature cache (memory + disk)")
    
    def compute_validation_hash(self, wsi: WsiFile) -> str:
        """Compute validation hash for a WSI based on its features.
        
        The hash is computed from:
        - Number of features
        - Max feature ID (to detect additions/deletions)
        
        Parameters
        ----------
        wsi : WsiFile
            WSI file object with loaded features
            
        Returns
        -------
        str
            Validation hash (first 12 chars of SHA256)
        """
        # Get feature count and max ID without loading all features
        feature_count = len(wsi.features) if wsi.features else 0
        max_feature_id = max((f.id for f in wsi.features), default=0) if wsi.features else 0
        
        # Create hash from these values
        hash_input = f"{wsi.id}_{feature_count}_{max_feature_id}"
        hash_obj = hashlib.sha256(hash_input.encode('utf-8'))
        return hash_obj.hexdigest()[:12]
    
    def get_cache_stats(self) -> dict:
        """Get cache statistics.
        
        Returns
        -------
        dict
            Cache statistics including size, count, etc.
        """
        with self._lock:
            total_size_mb = sum(m.file_size_mb for m in self._metadata.values())
            
            return {
                "memory_items": len(self._memory_cache),
                "disk_items": len(self._metadata),
                "total_size_mb": round(total_size_mb, 2),
                "cache_dir": str(self.cache_dir),
                "max_memory_items": self.max_memory_items,
            }
    
    # -------------------------------------------------------------------------
    # Private methods
    # -------------------------------------------------------------------------
    
    # TODO: REMOVE - Legacy V1 memory cache, only used by deprecated save_to_cache().
    def _add_to_memory_cache(self, wsi_id: int, validation_hash: str, features: list[bytes]) -> None:
        """Add features to memory cache with LRU eviction."""
        # Remove if already exists (to update position)
        if wsi_id in self._memory_cache:
            del self._memory_cache[wsi_id]
        
        # Add to end (most recently used)
        self._memory_cache[wsi_id] = (validation_hash, features)
        
        # Evict oldest if over limit
        while len(self._memory_cache) > self.max_memory_items:
            evicted_id = next(iter(self._memory_cache))
            del self._memory_cache[evicted_id]
            log.debug(f"Evicted WSI {evicted_id} from memory cache (LRU)")
    
    def get_wsi_cache_dir(self, wsi_id: int) -> Path:
        """Get the cache directory for a WSI.
        
        Structure: cache_dir/project_{id}/wsi_{id}/
        """
        wsi_dir = self.cache_dir / f"wsi_{wsi_id}"
        wsi_dir.mkdir(parents=True, exist_ok=True)
        return wsi_dir

    def _get_cache_filepath(self, wsi_id: int, validation_hash: str) -> Path:
        """Get the cache file path for a WSI with hierarchical structure.
        
        Structure: cache_dir/project_{id}/wsi_{id}/features/cache_{hash}.msgpack
        """
        wsi_dir = self.get_wsi_cache_dir(wsi_id) / "features"
        wsi_dir.mkdir(parents=True, exist_ok=True)
        
        filename = f"cache_{validation_hash}.msgpack"
        return wsi_dir / filename
    
    # TODO: REMOVE - Legacy V1/V2 disk save, only used by deprecated save_to_cache().
    #@profile_function
    def _save_to_disk(self, cache_file: Path, features_packed: list[bytes]) -> None:
        """Save packed features to disk as single msgpack blob.
        
        New format (v2): Single msgpack blob containing list of dicts.
        This is much faster to load than the old format with individual blobs.
        """
        import msgpack
        
        # Unpack all features first (they come as individual msgpack blobs)
        features_unpacked = []
        for blob in features_packed:
            try:
                features_unpacked.append(msgpack.unpackb(blob, raw=False))
            except:
                pass
        
        # Save as single msgpack blob
        with open(cache_file, 'wb') as f:
            # Write version marker
            f.write(b'V2')
            # Write single msgpack blob with all features
            msgpack.pack(features_unpacked, f, use_bin_type=True)
    
    # NOTE: Supports V1/V2/V3 formats for backward compatibility. New code uses V3 only.
    #@profile_function
    def _load_from_disk(self, cache_file: Path) -> list | dict:
        """Load features from disk.
        
        Supports multiple formats for backward compatibility:
        - V3: grouped by class (dict) - fastest, CURRENT FORMAT
        - V2: single msgpack blob (list of dicts) - LEGACY
        - V1: individual blobs (list of bytes) - LEGACY
        
        Returns:
        - dict for V3 format (class_name -> {color_rgb, features})
        - list of dicts for V2 format
        - list of bytes for V1 format
        """
        import msgpack
        
        with open(cache_file, 'rb') as f:
            # Check version
            version_marker = f.read(2)
            
            if version_marker == b'V3':
                # V3 format: grouped by class - fastest loading
                class_groups = msgpack.unpack(f, raw=False)
                total_features = sum(len(g["features"]) for g in class_groups.values())
                log.info(f"Loaded {total_features} features from disk cache (v3 format, {len(class_groups)} classes)")
                return class_groups
            
            elif version_marker == b'V2':
                # V2 format: single msgpack blob, returns unpacked dicts
                features = msgpack.unpack(f, raw=False)
                log.info(f"Loaded {len(features)} features from disk cache (v2 format)")
                return features
            
            else:
                # V1 format: rewind and read individual blobs
                f.seek(0)
                
                features = []
                # Read number of features
                num_features_bytes = f.read(4)
                if len(num_features_bytes) < 4:
                    raise ValueError("Invalid cache file format")
                num_features = int.from_bytes(num_features_bytes, byteorder='little')
                
                # Read each feature
                for _ in range(num_features):
                    blob_len_bytes = f.read(4)
                    if len(blob_len_bytes) < 4:
                        raise ValueError("Invalid cache file format")
                    blob_len = int.from_bytes(blob_len_bytes, byteorder='little')
                    
                    blob = f.read(blob_len)
                    if len(blob) < blob_len:
                        raise ValueError("Invalid cache file format")
                    features.append(blob)
                
                log.info(f"Loaded {len(features)} features from disk cache (v1 format)")
                return features
    
    def _load_metadata(self) -> None:
        """Load cache metadata from disk."""
        metadata_file = self.cache_dir / self.METADATA_FILENAME
        if not metadata_file.exists():
            return
        
        try:
            with open(metadata_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if data.get("version") != self.CACHE_VERSION:
                log.warning(f"Cache metadata version mismatch, clearing metadata")
                return
            
            # Convert dict entries to CacheMetadata objects
            for wsi_key, entry in data.get("entries", {}).items():
                self._metadata[wsi_key] = CacheMetadata(**entry)
            
            log.info(f"Loaded cache metadata for {len(self._metadata)} WSI(s)")
            
        except Exception as exc:
            log.warning(f"Failed to load cache metadata: {exc}")
    
    def _save_metadata(self) -> None:
        """Save cache metadata to disk."""
        metadata_file = self.cache_dir / self.METADATA_FILENAME
        
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            data = {
                "version": self.CACHE_VERSION,
                "entries": {k: asdict(v) for k, v in self._metadata.items()}
            }
            
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2)
                
        except Exception as exc:
            log.error(f"Failed to save cache metadata: {exc}", exc_info=True)
    
    def _update_last_accessed(self, wsi_id: int) -> None:
        """Update last accessed timestamp for a WSI in metadata."""
        wsi_key = str(wsi_id)
        if wsi_key in self._metadata:
            self._metadata[wsi_key].last_accessed = datetime.now().isoformat()
            self._save_metadata()
    
    def _cleanup_old_cache(self) -> None:
        """Clean up old cache files based on age and size limits."""
        try:
            # Calculate total cache size
            total_size_gb = sum(m.file_size_mb for m in self._metadata.values()) / 1024
            
            # Check size limit
            if total_size_gb > self.MAX_CACHE_SIZE_GB:
                log.info(f"Cache size {total_size_gb:.2f} GB exceeds limit {self.MAX_CACHE_SIZE_GB} GB, cleaning up")
                self._cleanup_by_lru()
            
            # Check age limit
            cutoff_date = datetime.now() - timedelta(days=self.MAX_CACHE_AGE_DAYS)
            old_entries = []
            
            for wsi_key, metadata in self._metadata.items():
                last_accessed = datetime.fromisoformat(metadata.last_accessed)
                if last_accessed < cutoff_date:
                    old_entries.append(int(wsi_key))
            
            if old_entries:
                log.info(f"Removing {len(old_entries)} cache entries older than {self.MAX_CACHE_AGE_DAYS} days")
                for wsi_id in old_entries:
                    self.invalidate_wsi(wsi_id)
                    
        except Exception as exc:
            log.warning(f"Error during cache cleanup: {exc}")
    
    def _cleanup_by_lru(self) -> None:
        """Remove least recently used cache entries until size is under limit."""
        # Sort by last_accessed (oldest first)
        sorted_entries = sorted(
            self._metadata.items(),
            key=lambda x: datetime.fromisoformat(x[1].last_accessed)
        )
        
        total_size_gb = sum(m.file_size_mb for _, m in sorted_entries) / 1024
        target_size_gb = self.MAX_CACHE_SIZE_GB * 0.8  # Clean to 80% of limit
        
        for wsi_key, metadata in sorted_entries:
            if total_size_gb <= target_size_gb:
                break
            
            wsi_id = int(wsi_key)
            self.invalidate_wsi(wsi_id)
            total_size_gb -= metadata.file_size_mb / 1024
            log.info(f"Removed WSI {wsi_id} from cache (LRU cleanup)")
