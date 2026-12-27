"""Transactional, lossless storage of original-generation activations (M5, D-220..D-233).

Layers (one concern each): ``encoding`` (native bits, lossless codecs), ``transfer`` (bounded buffers, ownership
lifecycle, transfer engines), ``backend`` (local reference store: staging, exclusive publication, journal),
``writer`` (bounded block writer), ``artifact`` (index and trace-level storage record), ``sink`` (storage-backed
capture sink, M4 integration), ``reader`` (verified partial reads), ``recovery`` (crash recovery), ``copying``
(verified copy, repack, backup evidence) and ``benchmark`` (bounded measurements). The physical format is a provisional
reference implementation; the final production format stays open (M5-D1).
"""

from .backend import (ActivationStoreError, CorruptActivationData, FaultPoints, LocalActivationStore,
                      PublicationConflict)
from .encoding import UnsupportedEncoding, native_encoding
from .sink import CaptureStorage, CaptureStorageConfig, StorageBackedCaptureSink

__all__ = ["ActivationStoreError", "CaptureStorage", "CaptureStorageConfig", "CorruptActivationData", "FaultPoints",
           "LocalActivationStore", "PublicationConflict", "StorageBackedCaptureSink", "UnsupportedEncoding",
           "native_encoding"]
