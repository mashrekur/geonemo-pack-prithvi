# SPDX-License-Identifier: Apache-2.0

"""Typed embedding adapters for Prithvi-EO-2.0 (Triton v2 HTTP and local in-process runtime)."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import httpx
import numpy as np

from .preparation import PreparedPrithviChip
from .profile import (
    DEFAULT_LAYER_AGGREGATION,
    DEFAULT_LAYERS,
    DEFAULT_NUM_FRAMES,
    DEFAULT_POOLING,
    DIMENSION,
    MAX_BATCH,
    MODEL_NAME,
    MODEL_REVISION,
    embedding_dimension,
    normalize_layers,
    space_id_for,
    validate_batch,
)


class PrithviTritonAdapter:
    """Typed Triton v2 HTTP client for self-hosted Triton serving Prithvi-EO-2.0."""

    name = MODEL_NAME

    def __init__(
        self,
        *,
        client: httpx.Client | None = None,
        request: Callable[[dict], httpx.Response] | None = None,
        num_frames: int = DEFAULT_NUM_FRAMES,
        layers: int | tuple[int, ...] | list[int] = DEFAULT_LAYERS,
        layer_aggregation: str = DEFAULT_LAYER_AGGREGATION,
        pooling: str = DEFAULT_POOLING,
        l2_normalize: bool = False,
        max_batch_size: int = MAX_BATCH,
    ) -> None:
        if (client is None) == (request is None):
            raise ValueError("provide exactly one Prithvi transport (client or request)")
        if not 1 <= max_batch_size <= MAX_BATCH:
            raise ValueError(f"invalid Prithvi batch limit: {max_batch_size}")
        self.client = client
        self.request = request
        self.num_frames = num_frames
        self.layers = normalize_layers(layers)
        self.layer_aggregation = layer_aggregation
        self.dim = embedding_dimension(self.layers, layer_aggregation=layer_aggregation)
        self.pooling = pooling
        self.l2_normalize = l2_normalize
        self.max_batch_size = max_batch_size
        self.space_id = space_id_for(
            num_frames=num_frames,
            layers=self.layers,
            layer_aggregation=layer_aggregation,
            pooling=pooling,
            l2_normalize=l2_normalize,
        )

    def embed_chips(self, chips: Sequence[PreparedPrithviChip]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for offset in range(0, len(chips), self.max_batch_size):
            batch = chips[offset : offset + self.max_batch_size]
            pixels = np.stack([chip.pixels for chip in batch])
            timestamps = np.stack([chip.timestamps for chip in batch]).astype(np.int64)
            latlon = np.stack([chip.latlon for chip in batch]).astype(np.float32)
            validate_batch(pixels, timestamps, latlon, num_frames=self.num_frames)

            inputs = [
                {
                    "name": "PIXELS",
                    "shape": list(pixels.shape),
                    "datatype": "FP32",
                    "data": pixels.ravel().tolist(),
                },
                {
                    "name": "TIMESTAMPS",
                    "shape": list(timestamps.shape),
                    "datatype": "INT64",
                    "data": timestamps.ravel().tolist(),
                },
                {
                    "name": "LATLON",
                    "shape": list(latlon.shape),
                    "datatype": "FP32",
                    "data": latlon.ravel().tolist(),
                },
            ]
            payload = {"inputs": inputs, "outputs": [{"name": "EMBEDDINGS"}]}
            if self.request is not None:
                response = self.request(payload)
            else:
                assert self.client is not None
                response = self.client.post(f"/v2/models/{MODEL_NAME}/infer", json=payload)
            response.raise_for_status()

            body = response.json()
            outputs = body.get("outputs", []) if isinstance(body, dict) else []
            if body.get("model_name") != MODEL_NAME or len(outputs) != 1:
                raise RuntimeError("unexpected Prithvi Triton response contract")
            output = outputs[0]
            if (
                output.get("name") != "EMBEDDINGS"
                or output.get("datatype") != "FP32"
                or output.get("shape") != [len(batch), self.dim]
            ):
                raise RuntimeError("unexpected Prithvi output tensor contract")
            values = np.asarray(output.get("data", []), dtype=np.float32)
            if values.size != len(batch) * self.dim or not np.isfinite(values).all():
                raise RuntimeError("invalid Prithvi embedding values")
            vectors.extend(values.reshape(len(batch), self.dim).tolist())
        return vectors


class PrithviLocalAdapter:
    """In-process GPU/CPU adapter wrapping ``PrithviEncoder`` (no Docker or Triton needed).

    Ideal for HPC clusters (e.g., Slurm GPU nodes) and local workstations.
    """

    name = MODEL_NAME

    def __init__(
        self,
        *,
        encoder=None,
        num_frames: int = DEFAULT_NUM_FRAMES,
        layers: int | tuple[int, ...] | list[int] = DEFAULT_LAYERS,
        layer_aggregation: str = DEFAULT_LAYER_AGGREGATION,
        pooling: str = DEFAULT_POOLING,
        l2_normalize: bool = False,
        device: str = "cuda:0",
        max_batch_size: int = MAX_BATCH,
    ) -> None:
        self.num_frames = num_frames
        self.layers = normalize_layers(layers)
        self.layer_aggregation = layer_aggregation
        self.dim = embedding_dimension(self.layers, layer_aggregation=layer_aggregation)
        self.pooling = pooling
        self.l2_normalize = l2_normalize
        self.device = device
        self.max_batch_size = max_batch_size
        self.space_id = space_id_for(
            num_frames=num_frames,
            layers=self.layers,
            layer_aggregation=layer_aggregation,
            pooling=pooling,
            l2_normalize=l2_normalize,
        )
        self._encoder = encoder

    @property
    def encoder(self):
        if self._encoder is None:
            from .encoder import PrithviEncoder

            self._encoder = PrithviEncoder(
                num_frames=self.num_frames,
                layers=self.layers,
                layer_aggregation=self.layer_aggregation,
                pooling=self.pooling,
                l2_normalize=self.l2_normalize,
                device=self.device,
            )
        return self._encoder

    def embed_chips(self, chips: Sequence[PreparedPrithviChip]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for offset in range(0, len(chips), self.max_batch_size):
            batch = chips[offset : offset + self.max_batch_size]
            pixels = np.stack([chip.pixels for chip in batch])
            timestamps = np.stack([chip.timestamps for chip in batch]).astype(np.int64)
            latlon = np.stack([chip.latlon for chip in batch]).astype(np.float32)
            out = self.encoder.encode(pixels, timestamps, latlon)
            vectors.extend(out.tolist())
        return vectors


class PrithviEmbeddingAdapter:
    """GeoNeMo ``EmbeddingService`` codec registered via ``PartRegistry.add_embedding_adapter``."""

    protocol = "triton-v2"
    path = f"/v2/models/{MODEL_NAME}/infer"
    timeout = 300.0
    gpu_model = MODEL_NAME
    gpu_label = "Prithvi-EO-2.0 (GELOS)"
    chip_input_type = "hls2"
    chip_label = "NASA HLS v2.0"

    @staticmethod
    def unavailable_reason(settings) -> str | None:
        if getattr(settings, "prithvi_enabled", False):
            return None
        return "Prithvi-EO-2.0 embedding model is not enabled by the service operator"

    @staticmethod
    def validate_profile(profile) -> None:
        if (
            profile.model_identity != MODEL_NAME
            or profile.model_revision != MODEL_REVISION
            or profile.dimension < DIMENSION
            or profile.dimension % DIMENSION != 0
        ):
            raise ValueError(
                f"Prithvi profile must match model_identity={MODEL_NAME!r}, "
                f"model_revision={MODEL_REVISION!r}, and dimension a positive multiple of {DIMENSION}"
            )
