# SPDX-License-Identifier: Apache-2.0

"""Integration test verifying real GELOS + Prithvi-EO-2.0 Date & Location conditioning."""

from __future__ import annotations

import numpy as np
import pytest

from geonemo.packs.prithvi.preparation import make_synthetic_chip
from geonemo.packs.prithvi.profile import DIMENSION


@pytest.mark.gelos
def test_gelos_prithvi_date_and_location_sensitivity() -> None:
    """Confirm that changing Lat/Lon or Dates genuinely changes Prithvi-EO-2.0 outputs."""
    from geonemo.packs.prithvi.encoder import PrithviEncoder

    encoder = PrithviEncoder(
        num_frames=4,
        layers=(5, 23),
        layer_aggregation="mean",
        pooling="chip_mean",
        device="cuda:0",
    )
    chip_a = make_synthetic_chip(39.74, -104.99, year=2022, num_frames=4, seed=42)

    emb_a = encoder.encode(chip_a.pixels[None], chip_a.timestamps[None], chip_a.latlon[None])
    assert emb_a.shape == (1, DIMENSION)
    assert np.isfinite(emb_a).all()

    # Identical pixels + timestamps, different location (Miami, FL)
    loc_b = np.asarray([[25.76, -80.19]], dtype=np.float32)
    emb_loc_b = encoder.encode(chip_a.pixels[None], chip_a.timestamps[None], loc_b)
    loc_diff = float(np.abs(emb_a - emb_loc_b).mean())
    assert loc_diff > 1e-5, f"TL location embeddings appear inactive (diff={loc_diff})"

    # Identical pixels + location, shifted timestamps (summer vs winter)
    ts_b = np.asarray([[[2022, 7, 15], [2022, 8, 15], [2022, 9, 15], [2022, 10, 15]]], dtype=np.int64)
    emb_ts_b = encoder.encode(chip_a.pixels[None], ts_b, chip_a.latlon[None])
    ts_diff = float(np.abs(emb_a - emb_ts_b).mean())
    assert ts_diff > 1e-5, f"TL temporal embeddings appear inactive (diff={ts_diff})"
