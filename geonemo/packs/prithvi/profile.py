# SPDX-License-Identifier: Apache-2.0

"""Scientific profile and input validation contract for Prithvi-EO-2.0 (300M-TL via GELOS).

Pretraining normalization constants match NASA/IBM Prithvi-EO-2.0 and ClarkCGA/GELOS
(``gelos.normalization.PRITHVI_V2_MEAN`` and ``PRITHVI_V2_STD``).
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

MODEL_NAME = "prithvi-eo-v2-300-tl"
BACKBONE_NAME = "prithvi_eo_v2_300_tl_coords"
MODEL_REVISION = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL@gelos-coords-v1"

# Six NASA HLS v2.0 optical bands (30 m GSD), exact Prithvi-EO-2.0 pretraining order.
BANDS: tuple[str, ...] = ("B02", "B03", "B04", "B8A", "B11", "B12")
BAND_LABELS: tuple[str, ...] = ("BLUE", "GREEN", "RED", "NIR_NARROW", "SWIR_1", "SWIR_2")

# Exact pretraining surface reflectance statistics (10,000x reflectance DN scale).
PRITHVI_V2_MEAN: tuple[float, ...] = (1087.0, 1342.0, 1433.0, 2734.0, 1958.0, 1363.0)
PRITHVI_V2_STD: tuple[float, ...] = (2248.0, 2179.0, 2178.0, 1850.0, 1242.0, 1049.0)

SIZE = 224  # 224 x 224 pixels at 30 m = 6.72 km chip (14 x 14 patch tokens)
PATCH_SIZE = 16
GRID_TOKENS = SIZE // PATCH_SIZE  # 14
GSD_METERS = 30.0
DIMENSION = 1024  # Matches GeoNeMo Milvus/AiSAQ qualified dimension (32, 1024, 2048)

NUM_LAYERS = 24  # Prithvi-EO-2.0 300M-TL has 24 ViT blocks (0..23)
DEFAULT_NUM_FRAMES = 4
SUPPORTED_NUM_FRAMES: frozenset[int] = frozenset({1, 4})
DEFAULT_LAYERS: tuple[int, ...] = (23,)
DEFAULT_LAYER_AGGREGATION = "mean"
SUPPORTED_LAYER_AGGREGATIONS: frozenset[str] = frozenset({"mean", "concat"})
DEFAULT_POOLING = "chip_mean"
SUPPORTED_POOLINGS: frozenset[str] = frozenset({"chip_mean", "center_2x2", "cls"})
MAX_BATCH = 8


def normalize_layers(layers: int | tuple[int, ...] | list[int]) -> tuple[int, ...]:
    """Normalize and validate user-selected ViT block indices (any subset of 0..23)."""
    if isinstance(layers, int):
        seq = (layers,)
    else:
        seq = tuple(int(x) for x in layers)
    if not seq:
        raise ValueError("layers must contain at least one ViT block index in 0..23")
    if len(set(seq)) != len(seq):
        raise ValueError(f"layers must not contain duplicates, got {seq}")
    for idx in seq:
        if not 0 <= idx < NUM_LAYERS:
            raise ValueError(f"layer index must be in 0..{NUM_LAYERS - 1}, got {idx}")
    return tuple(sorted(seq))


def embedding_dimension(
    layers: int | tuple[int, ...] | list[int] = DEFAULT_LAYERS,
    *,
    layer_aggregation: str = DEFAULT_LAYER_AGGREGATION,
) -> int:
    """Return output embedding dimension for the chosen layers and aggregation."""
    norm_layers = normalize_layers(layers)
    if layer_aggregation not in SUPPORTED_LAYER_AGGREGATIONS:
        raise ValueError(
            f"layer_aggregation must be one of {sorted(SUPPORTED_LAYER_AGGREGATIONS)}, "
            f"got {layer_aggregation!r}"
        )
    if layer_aggregation == "concat":
        return DIMENSION * len(norm_layers)
    return DIMENSION


def build_profile(
    *,
    num_frames: int = DEFAULT_NUM_FRAMES,
    layers: int | tuple[int, ...] | list[int] = DEFAULT_LAYERS,
    layer_aggregation: str = DEFAULT_LAYER_AGGREGATION,
    pooling: str = DEFAULT_POOLING,
    l2_normalize: bool = False,
) -> dict[str, object]:
    """Return the canonical scientific contract dict for a Prithvi configuration."""
    if num_frames not in SUPPORTED_NUM_FRAMES:
        raise ValueError(f"num_frames must be one of {sorted(SUPPORTED_NUM_FRAMES)}, got {num_frames}")
    norm_layers = normalize_layers(layers)
    dim = embedding_dimension(norm_layers, layer_aggregation=layer_aggregation)
    if pooling not in SUPPORTED_POOLINGS:
        raise ValueError(f"pooling must be one of {sorted(SUPPORTED_POOLINGS)}, got {pooling!r}")
    return {
        "model_name": MODEL_NAME,
        "backbone": BACKBONE_NAME,
        "model_revision": MODEL_REVISION,
        "sensor": "hls2-s30-l30",
        "bands": list(BANDS),
        "band_labels": list(BAND_LABELS),
        "size": SIZE,
        "gsd_meters": GSD_METERS,
        "num_frames": num_frames,
        "layers": list(norm_layers),
        "layer_aggregation": layer_aggregation,
        "pooling": pooling,
        "l2_normalize": bool(l2_normalize),
        "mean": list(PRITHVI_V2_MEAN),
        "std": list(PRITHVI_V2_STD),
        "dimension": dim,
        "tl_conditioning": "gelos-ymd-latlon",
    }


def space_id_for(
    *,
    num_frames: int = DEFAULT_NUM_FRAMES,
    layers: int | tuple[int, ...] | list[int] = DEFAULT_LAYERS,
    layer_aggregation: str = DEFAULT_LAYER_AGGREGATION,
    pooling: str = DEFAULT_POOLING,
    l2_normalize: bool = False,
) -> str:
    """Compute the deterministic GeoNeMo embedding space identifier for this config."""
    profile = build_profile(
        num_frames=num_frames,
        layers=layers,
        layer_aggregation=layer_aggregation,
        pooling=pooling,
        l2_normalize=l2_normalize,
    )
    digest = hashlib.sha256(
        json.dumps(profile, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return f"prithvi:{digest}"


PROFILE = build_profile()
SPACE_ID = space_id_for()


def validate_batch(
    pixels: np.ndarray,
    timestamps: np.ndarray,
    latlon: np.ndarray,
    *,
    num_frames: int = DEFAULT_NUM_FRAMES,
    max_batch: int = MAX_BATCH,
) -> None:
    """Validate batch tensors before Prithvi-EO-2.0 inference or Triton transport.

    Expected shapes:
    - ``pixels``:     ``[B, 6, T, 224, 224]`` finite float32 reflectance DN (0..10000 scale)
    - ``timestamps``: ``[B, T, 3]`` int32/int64 canonical ``[year, month, day]``
    - ``latlon``:     ``[B, 2]`` finite float32 WGS84 ``[latitude, longitude]``
    """
    if pixels.ndim != 5 or pixels.shape[1:] != (len(BANDS), num_frames, SIZE, SIZE):
        raise ValueError(
            f"PIXELS must have shape [B,{len(BANDS)},{num_frames},{SIZE},{SIZE}], "
            f"got {tuple(pixels.shape)}"
        )
    count = pixels.shape[0]
    if not 1 <= count <= max_batch:
        raise ValueError(f"Prithvi batch must contain 1..{max_batch} chips, got {count}")
    if pixels.dtype != np.float32 or not np.isfinite(pixels).all():
        raise ValueError("PIXELS must be a finite float32 tensor")

    if timestamps.shape != (count, num_frames, 3):
        raise ValueError(
            f"TIMESTAMPS must have shape [{count},{num_frames},3], got {tuple(timestamps.shape)}"
        )
    if not np.issubdtype(timestamps.dtype, np.integer):
        raise ValueError(f"TIMESTAMPS must be integer [year,month,day], got {timestamps.dtype}")
    years = timestamps[..., 0]
    months = timestamps[..., 1]
    days = timestamps[..., 2]
    if np.any((years < 1970) | (years > 2100)):
        raise ValueError("TIMESTAMPS year must be in [1970, 2100]")
    if np.any((months < 1) | (months > 12)):
        raise ValueError("TIMESTAMPS month must be in [1, 12]")
    if np.any((days < 1) | (days > 31)):
        raise ValueError("TIMESTAMPS day must be in [1, 31]")

    if latlon.shape != (count, 2):
        raise ValueError(f"LATLON must have shape [{count},2], got {tuple(latlon.shape)}")
    if latlon.dtype != np.float32 or not np.isfinite(latlon).all():
        raise ValueError("LATLON must be a finite float32 tensor")
    if np.any((latlon[:, 0] < -90.0) | (latlon[:, 0] > 90.0)):
        raise ValueError("LATLON latitude must be in [-90, 90]")
    if np.any((latlon[:, 1] < -180.0) | (latlon[:, 1] > 180.0)):
        raise ValueError("LATLON longitude must be in [-180, 180]")
