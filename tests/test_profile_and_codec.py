# SPDX-License-Identifier: Apache-2.0

"""Tests for scientific profile contracts, batch validation, and binary tensor codec."""

from __future__ import annotations

import numpy as np
import pytest

from geonemo.packs.prithvi.preparation import make_synthetic_chip
from geonemo.packs.prithvi.profile import (
    BANDS,
    DIMENSION,
    NUM_LAYERS,
    SIZE,
    SPACE_ID,
    embedding_dimension,
    normalize_layers,
    space_id_for,
    validate_batch,
)
from geonemo.packs.prithvi.retrieval import (
    PRITHVI_SCHEMA,
    PreparedInput,
    Representation,
    RetrievalError,
    canonical,
    pack_prithvi,
    unpack_prithvi,
)


def test_space_id_supports_any_layers_0_to_23_and_aggregation() -> None:
    s_l23_mean = space_id_for(layers=(23,), pooling="chip_mean")
    s_l00_mean = space_id_for(layers=(0,), pooling="chip_mean")
    s_multi_mean = space_id_for(layers=(3, 14, 23), layer_aggregation="mean")
    s_multi_concat = space_id_for(layers=(3, 14), layer_aggregation="concat")
    s_l23_center = space_id_for(layers=(23,), pooling="center_2x2")

    assert s_l23_mean == SPACE_ID
    assert len({s_l23_mean, s_l00_mean, s_multi_mean, s_multi_concat, s_l23_center}) == 5
    assert NUM_LAYERS == 24
    assert normalize_layers([14, 3]) == (3, 14)
    assert embedding_dimension((3, 14, 23), layer_aggregation="mean") == 1024
    assert embedding_dimension((3, 14), layer_aggregation="concat") == 2048
    assert DIMENSION == 1024
    assert len(BANDS) == 6
    assert SIZE == 224

    with pytest.raises(ValueError, match="0..23"):
        normalize_layers([24])
    with pytest.raises(ValueError, match="duplicates"):
        normalize_layers([5, 5])


def test_pack_unpack_roundtrip_is_exact() -> None:
    chip = make_synthetic_chip(42.03, -93.62, year=2022, num_frames=4, seed=7, label="ames")
    payload = pack_prithvi(chip)
    item = PreparedInput(
        Representation("src-1", "prithvi-hls", canonical(chip.provenance), "deadbeef", PRITHVI_SCHEMA),
        payload,
    )
    restored = unpack_prithvi(item, num_frames=4, space_id=SPACE_ID)

    np.testing.assert_array_equal(restored.pixels, chip.pixels)
    np.testing.assert_array_equal(restored.timestamps, chip.timestamps)
    np.testing.assert_array_equal(restored.latlon, chip.latlon)
    assert restored.provenance["space_id"] == SPACE_ID
    assert restored.provenance["label"] == "ames"


def test_unpack_rejects_corrupted_payload() -> None:
    item = PreparedInput(
        Representation("src-1", "prithvi-hls", "{}", "deadbeef", PRITHVI_SCHEMA),
        b"too-short",
    )
    with pytest.raises(RetrievalError):
        unpack_prithvi(item, num_frames=4)


def test_validate_batch_rejects_invalid_latlon_and_dates() -> None:
    chip = make_synthetic_chip(40.0, -105.0, year=2022, num_frames=4, seed=1)
    validate_batch(chip.pixels[None], chip.timestamps[None], chip.latlon[None], num_frames=4)

    bad_latlon = np.asarray([[95.0, -105.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="latitude"):
        validate_batch(chip.pixels[None], chip.timestamps[None], bad_latlon, num_frames=4)

    bad_ts = chip.timestamps[None].copy()
    bad_ts[0, 0, 1] = 13
    with pytest.raises(ValueError, match="month"):
        validate_batch(chip.pixels[None], bad_ts, chip.latlon[None], num_frames=4)
