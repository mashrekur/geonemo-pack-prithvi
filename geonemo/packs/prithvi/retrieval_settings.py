# SPDX-License-Identifier: Apache-2.0

"""Shared-retrieval configuration keys for the Prithvi-EO-2.0 pack."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, field_validator

from .profile import (
    DEFAULT_LAYER_AGGREGATION,
    DEFAULT_LAYERS,
    DEFAULT_NUM_FRAMES,
    DEFAULT_POOLING,
    normalize_layers,
)


class PrithviRetrievalSettings(BaseModel):
    """Fields composed into GeoNeMo retrieval's ``DeploymentConfig``."""

    prithvi_profile_id: str | None = None
    prithvi_num_frames: Literal[1, 4] = DEFAULT_NUM_FRAMES
    prithvi_layers: tuple[int, ...] = DEFAULT_LAYERS
    prithvi_layer_aggregation: Literal["mean", "concat"] = DEFAULT_LAYER_AGGREGATION
    prithvi_pooling: Literal["chip_mean", "center_2x2", "cls"] = DEFAULT_POOLING
    prithvi_l2_normalize: bool = False

    @field_validator("prithvi_layers", mode="before")
    @classmethod
    def _check_layers(cls, value):
        return normalize_layers(value)

    def retrieval_arguments(self) -> dict[str, Any]:
        return {
            "prithvi_profile_id": self.prithvi_profile_id,
            "prithvi_num_frames": self.prithvi_num_frames,
            "prithvi_layers": self.prithvi_layers,
            "prithvi_layer_aggregation": self.prithvi_layer_aggregation,
            "prithvi_pooling": self.prithvi_pooling,
            "prithvi_l2_normalize": self.prithvi_l2_normalize,
        }
