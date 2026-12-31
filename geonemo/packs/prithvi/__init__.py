# SPDX-License-Identifier: Apache-2.0

"""GeoNeMo model pack for NASA/IBM Prithvi-EO-2.0 via ClarkCGA/GELOS.

Provides:
- ``register(registry)`` in ``part.py`` for drop-in registration with NVIDIA GeoNeMo.
- Frozen ``PrithviEncoder`` with active Date + Lat/Lon conditioning via GELOS.
- Zero-auth NASA HLS v2.0 Planetary Computer streaming and local GeoTIFF loaders.
- Typed Triton v2 and in-process local embedding adapters plus shared retrieval hooks.
"""

from __future__ import annotations

__version__ = "0.1.1"

from .profile import (
    BACKBONE_NAME,
    BANDS,
    DEFAULT_LAYER_AGGREGATION,
    DEFAULT_LAYERS,
    DEFAULT_NUM_FRAMES,
    DEFAULT_POOLING,
    DIMENSION,
    GSD_METERS,
    MODEL_NAME,
    NUM_LAYERS,
    PRITHVI_V2_MEAN,
    PRITHVI_V2_STD,
    SIZE,
    SPACE_ID,
    embedding_dimension,
    space_id_for,
)

__all__ = [
    "BACKBONE_NAME",
    "BANDS",
    "DEFAULT_LAYERS",
    "DEFAULT_LAYER_AGGREGATION",
    "DEFAULT_NUM_FRAMES",
    "DEFAULT_POOLING",
    "DIMENSION",
    "GSD_METERS",
    "MODEL_NAME",
    "NUM_LAYERS",
    "PRITHVI_V2_MEAN",
    "PRITHVI_V2_STD",
    "SIZE",
    "SPACE_ID",
    "__version__",
    "embedding_dimension",
    "space_id_for",
]
