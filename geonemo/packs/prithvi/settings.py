# SPDX-License-Identifier: Apache-2.0

"""Settings for the Prithvi-EO-2.0 GeoNeMo model pack."""

from __future__ import annotations

from typing import ClassVar, Literal

from pydantic import BaseModel, Field, field_validator

from .profile import (
    DEFAULT_LAYER_AGGREGATION,
    DEFAULT_LAYERS,
    DEFAULT_NUM_FRAMES,
    DEFAULT_POOLING,
    normalize_layers,
)


class PrithviSettings(BaseModel):
    """Locally hosted or Triton-served Prithvi-EO-2.0 (300M-TL via GELOS).

    Composed into GeoNeMo Core's ``Settings`` via ``PartRegistry.add_settings``, so
    fields read standard ``GEONEMO_`` environment variables and YAML keys.
    """

    YAML_KEYS: ClassVar[dict[tuple[str, str], str]] = {}

    prithvi_enabled: bool = Field(
        default=False,
        description="Whether the Prithvi-EO-2.0 embedding model is enabled.",
    )
    prithvi_gpu_uuid: str = Field(
        default="",
        description="UUID of the physical GPU (GPU-...) serving Prithvi-EO-2.0.",
    )
    prithvi_device: str = Field(
        default="cuda:0",
        description="PyTorch device used by the resident in-process Prithvi encoder.",
    )
    prithvi_num_frames: Literal[1, 4] = Field(
        default=DEFAULT_NUM_FRAMES,
        description="Number of seasonal HLS frames per chip (1 or 4).",
    )
    prithvi_layers: tuple[int, ...] = Field(
        default=DEFAULT_LAYERS,
        description="Any ViT block index or subset of blocks from 0..23 to extract.",
    )
    prithvi_layer_aggregation: Literal["mean", "concat"] = Field(
        default=DEFAULT_LAYER_AGGREGATION,
        description="How multiple selected layers are combined: 'mean' (1024-d) or 'concat' (1024*k-d).",
    )
    prithvi_pooling: Literal["chip_mean", "center_2x2", "cls"] = Field(
        default=DEFAULT_POOLING,
        description="Spatial token pooling strategy: chip_mean (6.72 km), center_2x2 (~960 m), or cls.",
    )
    prithvi_l2_normalize: bool = Field(
        default=False,
        description="If true, L2-normalize output vectors before storage/search.",
    )

    @field_validator("prithvi_layers", mode="before")
    @classmethod
    def _check_layers(cls, value):
        return normalize_layers(value)
