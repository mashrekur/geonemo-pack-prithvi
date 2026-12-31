# SPDX-License-Identifier: Apache-2.0

"""Prithvi-EO-2.0 in GeoNeMo shared embedding retrieval: binary codec, preparer, encoder, and contribute()."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

from .preparation import (
    PreparedPrithviChip,
    fetch_hls_chip_pc,
    load_local_hls_chip,
    make_synthetic_chip,
)
from .profile import (
    BANDS,
    DEFAULT_LAYER_AGGREGATION,
    DEFAULT_LAYERS,
    DEFAULT_NUM_FRAMES,
    DEFAULT_POOLING,
    MODEL_NAME,
    MODEL_REVISION,
    SIZE,
    embedding_dimension,
    normalize_layers,
    space_id_for,
    validate_batch,
)

# Use GeoNeMo's native retrieval contracts when geonemo-server is installed;
# otherwise expose structurally identical lightweight fallbacks for standalone usage.
try:  # pragma: no cover - exercised when geonemo-server is installed
    from geonemo.knowledge.embedding_retrieval.contracts import (
        PreparedInput,
        Recipe,
        Representation,
        RetrievalError,
        canonical,
    )
except ImportError:

    def canonical(value: Any) -> str:
        return json.dumps(value, sort_keys=True, separators=(",", ":"))

    class RetrievalError(RuntimeError):
        def __init__(self, code: str, message: str) -> None:
            self.code = code
            super().__init__(f"{code}: {message}")

    @dataclass(frozen=True)
    class Recipe:
        id: str
        package_digest: str
        media_type: str
        output_schema: str
        parameters_json: str = "{}"

    @dataclass(frozen=True)
    class Representation:
        source: Any
        recipe_id: str
        locator_json: str
        content_digest: str
        schema: str

    @dataclass(frozen=True)
    class PreparedInput:
        representation: Representation
        value: bytes
        provenance_json: str = "{}"


HLS_REQUEST_MEDIA_TYPE = "application/vnd.geonemo.hls-request+json"
PRITHVI_SCHEMA = "prithvi-hls-tensor-v1"
CONTENT_QUERY_SCHEMAS = frozenset({PRITHVI_SCHEMA})


def _payload_byte_size(num_frames: int) -> int:
    pixels_bytes = len(BANDS) * num_frames * SIZE * SIZE * 4
    timestamps_bytes = num_frames * 3 * 8
    latlon_bytes = 2 * 4
    return pixels_bytes + timestamps_bytes + latlon_bytes


def pack_prithvi(chip: PreparedPrithviChip) -> bytes:
    """Serialize a chip into fixed-size little-endian binary bytes (zero pickle, zero JSON tensors)."""
    num_frames = int(chip.pixels.shape[1])
    validate_batch(chip.pixels[None], chip.timestamps[None], chip.latlon[None], num_frames=num_frames)
    return b"".join(
        (
            np.asarray(chip.pixels, dtype="<f4").tobytes(),
            np.asarray(chip.timestamps, dtype="<i8").tobytes(),
            np.asarray(chip.latlon, dtype="<f4").tobytes(),
        )
    )


def unpack_prithvi(
    item: PreparedInput,
    *,
    num_frames: int = DEFAULT_NUM_FRAMES,
    space_id: str | None = None,
) -> PreparedPrithviChip:
    """Deserialize a ``PreparedInput`` back into a validated ``PreparedPrithviChip``."""
    expected_bytes = _payload_byte_size(num_frames)
    if item.representation.schema != PRITHVI_SCHEMA or len(item.value) != expected_bytes:
        raise RetrievalError(
            "INCOMPATIBLE_RECIPE",
            f"Prithvi tensor payload differs (expected {expected_bytes} bytes, got {len(item.value)})",
        )
    p_bytes = len(BANDS) * num_frames * SIZE * SIZE * 4
    t_bytes = num_frames * 3 * 8
    pixels = np.frombuffer(item.value[:p_bytes], dtype="<f4").reshape(
        len(BANDS), num_frames, SIZE, SIZE
    ).copy()
    timestamps = np.frombuffer(item.value[p_bytes : p_bytes + t_bytes], dtype="<i8").reshape(
        num_frames, 3
    ).copy()
    latlon = np.frombuffer(item.value[p_bytes + t_bytes :], dtype="<f4").reshape(2).copy()
    locator = json.loads(item.representation.locator_json)
    if space_id is not None:
        locator = locator | {"space_id": space_id}
    return PreparedPrithviChip(pixels=pixels, timestamps=timestamps, latlon=latlon, provenance=locator)


class PrithviHlsInputs:
    """GeoNeMo ``Preparer`` turning HLS JSON requests into ``PreparedInput`` tensors.

    Supported JSON source payloads:
    - ``{"mode": "planetary_computer", "latitude": ..., "longitude": ..., "year": 2022, "label": "..."}``
    - ``{"mode": "local", "path": "/path/to/chip.tif", "timestamps": [[...]], "latitude": ..., "longitude": ...}``
    - ``{"mode": "synthetic", "latitude": ..., "longitude": ..., "year": 2022, "seed": 42}``
    """

    def __init__(
        self,
        *,
        num_frames: int = DEFAULT_NUM_FRAMES,
        space_id: str | None = None,
    ) -> None:
        self.num_frames = num_frames
        self.space_id = space_id or space_id_for(num_frames=num_frames)

    def prepare(self, source: Any, content: bytes, recipe: Recipe):
        if recipe.output_schema != PRITHVI_SCHEMA or recipe.package_digest != self.space_id:
            raise RetrievalError("INCOMPATIBLE_RECIPE", "Prithvi scientific preparation differs")
        try:
            spec = json.loads(content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RetrievalError("INVALID_SOURCE", f"invalid HLS JSON request: {exc}") from None

        mode = spec.get("mode", "planetary_computer")
        label = str(spec.get("label", ""))
        if mode == "planetary_computer":
            chip = fetch_hls_chip_pc(
                float(spec["latitude"]),
                float(spec["longitude"]),
                int(spec["year"]),
                num_frames=self.num_frames,
                label=label,
            )
        elif mode == "local":
            chip = load_local_hls_chip(
                spec["path"],
                timestamps=spec["timestamps"],
                latitude=spec.get("latitude"),
                longitude=spec.get("longitude"),
                num_frames=self.num_frames,
                label=label,
            )
        elif mode == "synthetic":
            chip = make_synthetic_chip(
                float(spec["latitude"]),
                float(spec["longitude"]),
                int(spec.get("year", 2022)),
                num_frames=self.num_frames,
                seed=int(spec.get("seed", 42)),
                label=label or "synthetic",
            )
        else:
            raise RetrievalError("INVALID_SOURCE", f"unsupported Prithvi input mode: {mode!r}")

        payload = pack_prithvi(chip)
        yield PreparedInput(
            Representation(
                source,
                recipe.id,
                canonical(chip.provenance),
                hashlib.sha256(payload).hexdigest(),
                PRITHVI_SCHEMA,
            ),
            payload,
            canonical({"preparation": self.space_id, "implementation": "prithvi-gelos-hls-v1"}),
        )


class PrithviRetrievalEncoder:
    """GeoNeMo ``Encoder`` batching ``PreparedInput`` items through a bound Prithvi adapter."""

    def __init__(self, bindings, *, num_frames: int = DEFAULT_NUM_FRAMES) -> None:
        self.bindings = bindings
        self.num_frames = num_frames

    def execution_descriptor(self) -> dict[str, str]:
        return {"adapter": "prithvi-triton", "protocol": "triton-v2"}

    def encode(self, inputs, space, *, role: str):
        if role not in space.roles or not inputs:
            raise RetrievalError("INCOMPATIBLE_SPACE", "encoder role or batch differs")
        bound = self.bindings.bound(space)
        if bound.profile.adapter not in {"prithvi-triton", "prithvi-local"}:
            raise RetrievalError("INCOMPATIBLE_SPACE", "execution binding is not Prithvi")
        vectors = []
        batch_limit = getattr(bound.profile, "max_batch_size", 4)
        for start in range(0, len(inputs), batch_limit):
            batch = inputs[start : start + batch_limit]
            chips = [
                unpack_prithvi(item, num_frames=self.num_frames, space_id=space.id)
                for item in batch
            ]
            vectors.extend(space.vector(v) for v in bound.embed_chips(chips))
        return vectors


def contribute(
    runtime,
    products,
    *,
    profile_id: str,
    num_frames: int = DEFAULT_NUM_FRAMES,
    layers: int | tuple[int, ...] | list[int] = DEFAULT_LAYERS,
    layer_aggregation: str = DEFAULT_LAYER_AGGREGATION,
    pooling: str = DEFAULT_POOLING,
    l2_normalize: bool = False,
    budget,
):
    """Register Prithvi-EO-2.0 recipes, preparer, and encoder with GeoNeMo shared retrieval."""
    norm_layers = normalize_layers(layers)
    dim = embedding_dimension(norm_layers, layer_aggregation=layer_aggregation)
    space_id = space_id_for(
        num_frames=num_frames,
        layers=norm_layers,
        layer_aggregation=layer_aggregation,
        pooling=pooling,
        l2_normalize=l2_normalize,
    )
    profile = runtime.embedding_service.profile(profile_id)
    if (
        profile.adapter not in {"prithvi-triton", "prithvi-local"}
        or profile.model_identity != MODEL_NAME
        or profile.model_revision != MODEL_REVISION
        or profile.preprocessing_revision != space_id
        or profile.dimension != dim
    ):
        raise ValueError("Prithvi profile differs from the supported scientific contract")

    if budget.representations < 1 or _payload_byte_size(num_frames) > budget.prepared_bytes:
        raise ValueError("Prithvi chip exceeds the configured retrieval preparation budget")

    recipe = Recipe(
        "prithvi-hls",
        space_id,
        HLS_REQUEST_MEDIA_TYPE,
        PRITHVI_SCHEMA,
        parameters_json=canonical(
            {
                "num_frames": num_frames,
                "layers": list(norm_layers),
                "layer_aggregation": layer_aggregation,
                "pooling": pooling,
                "l2_normalize": l2_normalize,
            }
        ),
    )

    def _encoder_factory(bindings):
        return PrithviRetrievalEncoder(bindings, num_frames=num_frames)

    layer_tag = "-".join(f"l{i:02d}" for i in norm_layers)
    return [
        (
            profile,
            recipe,
            PrithviHlsInputs(num_frames=num_frames, space_id=space_id),
            _encoder_factory,
            f"gelos-{pooling}-{layer_tag}-{layer_aggregation}",
        )
    ]
