# SPDX-License-Identifier: Apache-2.0

"""Offline tests for GeoNeMo retrieval composition, Triton HTTP adapter, and local adapter."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import numpy as np

from geonemo.packs.prithvi.adapter import PrithviLocalAdapter, PrithviTritonAdapter
from geonemo.packs.prithvi.preparation import make_synthetic_chip
from geonemo.packs.prithvi.profile import (
    DIMENSION,
    MODEL_NAME,
    MODEL_REVISION,
    space_id_for,
)
from geonemo.packs.prithvi.retrieval import contribute


class _FakeEncoder:
    """Deterministic lightweight encoder that depends on pixels, timestamps, and latlon."""

    def encode(self, pixels: np.ndarray, timestamps: np.ndarray, latlon: np.ndarray) -> np.ndarray:
        out = np.zeros((len(pixels), DIMENSION), dtype=np.float32)
        for i in range(len(pixels)):
            out[i, 0] = float(pixels[i].mean()) / 1000.0
            out[i, 1] = float(latlon[i, 0]) / 90.0
            out[i, 2] = float(latlon[i, 1]) / 180.0
            out[i, 3] = float(timestamps[i, 0, 0]) / 2025.0
        return out


def test_triton_adapter_roundtrip() -> None:
    chip = make_synthetic_chip(39.74, -104.99, year=2022, num_frames=4, seed=11)

    def _fake_request(body: dict) -> httpx.Response:
        names = [inp["name"] for inp in body["inputs"]]
        assert names == ["PIXELS", "TIMESTAMPS", "LATLON"]
        vec = np.linspace(0.0, 1.0, DIMENSION, dtype=np.float32).tolist()
        return httpx.Response(
            200,
            request=httpx.Request("POST", "http://triton.local/v2/models/prithvi/infer"),
            json={
                "model_name": MODEL_NAME,
                "outputs": [
                    {
                        "name": "EMBEDDINGS",
                        "datatype": "FP32",
                        "shape": [1, DIMENSION],
                        "data": vec,
                    }
                ],
            },
        )

    adapter = PrithviTritonAdapter(request=_fake_request)
    vectors = adapter.embed_chips([chip])
    assert len(vectors) == 1
    assert len(vectors[0]) == DIMENSION


def test_retrieval_contribute_and_end_to_end_encode() -> None:
    space_id = space_id_for(num_frames=4, layers=(5, 17, 23), layer_aggregation="mean", pooling="chip_mean")
    profile = SimpleNamespace(
        id="prithvi-local-default",
        adapter="prithvi-local",
        model_identity=MODEL_NAME,
        model_revision=MODEL_REVISION,
        preprocessing_revision=space_id,
        dimension=DIMENSION,
        max_batch_size=4,
    )
    runtime = SimpleNamespace(
        embedding_service=SimpleNamespace(profile=lambda pid: profile if pid == profile.id else None)
    )
    budget = SimpleNamespace(representations=4, prepared_bytes=32 * 1024 * 1024)

    contribs = contribute(
        runtime,
        products=None,
        profile_id=profile.id,
        num_frames=4,
        layers=(5, 17, 23),
        layer_aggregation="mean",
        pooling="chip_mean",
        budget=budget,
    )
    assert len(contribs) == 1
    got_profile, recipe, preparer, encoder_factory, output_tag = contribs[0]
    assert got_profile is profile
    assert output_tag == "gelos-chip_mean-l05-l17-l23-mean"

    req_bytes = json.dumps(
        {"mode": "synthetic", "latitude": 42.03, "longitude": -93.62, "year": 2022, "seed": 5}
    ).encode("utf-8")
    prepared = list(preparer.prepare("site-1", req_bytes, recipe))
    assert len(prepared) == 1

    local_adapter = PrithviLocalAdapter(encoder=_FakeEncoder(), num_frames=4)
    bound = SimpleNamespace(profile=profile, embed_chips=local_adapter.embed_chips)
    bindings = SimpleNamespace(bound=lambda _space: bound)
    space = SimpleNamespace(id=space_id, roles={"document", "query"}, vector=lambda v: tuple(v))

    encoder = encoder_factory(bindings)
    vectors = encoder.encode(prepared, space, role="document")
    assert len(vectors) == 1
    assert len(vectors[0]) == DIMENSION
    assert np.isclose(vectors[0][1], 42.03 / 90.0, atol=1e-4)
