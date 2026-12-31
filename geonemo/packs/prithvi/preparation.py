# SPDX-License-Identifier: Apache-2.0

"""Chip preparation for Prithvi-EO-2.0: live Planetary Computer HLS streaming, local GeoTIFFs, and synthetic fixtures."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .profile import BANDS, DEFAULT_NUM_FRAMES, GSD_METERS, SIZE, validate_batch

# Four quarterly seasonal windows for annual multi-temporal Prithvi chips.
SEASON_WINDOWS: tuple[tuple[str, str, int, int], ...] = (
    ("01-15", "03-31", 2, 15),   # Winter
    ("04-15", "06-30", 5, 15),   # Spring
    ("07-01", "09-15", 8, 15),   # Summer
    ("10-01", "12-15", 11, 15),  # Autumn
)

_PC_SAS_LOCK = threading.Lock()
_PC_SAS_TOKEN: tuple[str, float] = ("", 0.0)
_PC_STAC_LOCK = threading.Lock()
_PC_STAC_CACHE: dict[tuple[int, int, float, float], list[tuple[Any, dict[str, Any]]]] = {}


@dataclass(frozen=True)
class PreparedPrithviChip:
    """Validated Prithvi-EO-2.0 input chip ready for encoding or binary packing.

    Attributes:
        pixels: ``[6, T, 224, 224]`` float32 surface reflectance DN (0..10000 scale).
        timestamps: ``[T, 3]`` int64 canonical ``[year, month, day]`` per frame.
        latlon: ``[2]`` float32 WGS84 ``[latitude, longitude]`` of chip center.
        provenance: JSON-serializable metadata describing source, region, and dates.
    """

    pixels: np.ndarray
    timestamps: np.ndarray
    latlon: np.ndarray
    provenance: dict[str, Any]

    def __post_init__(self) -> None:
        num_frames = int(self.pixels.shape[1]) if self.pixels.ndim == 4 else DEFAULT_NUM_FRAMES
        validate_batch(
            self.pixels[None],
            self.timestamps[None],
            self.latlon[None],
            num_frames=num_frames,
        )


def chip_bbox_wgs84(
    latitude: float,
    longitude: float,
    *,
    chip_px: int = SIZE,
    res_m: float = GSD_METERS,
) -> tuple[float, float, float, float]:
    """Return WGS84 ``(min_lon, min_lat, max_lon, max_lat)`` for a centered square chip."""
    half_m = (chip_px * res_m) / 2.0
    dlat = half_m / 111320.0
    dlon = half_m / (111320.0 * max(0.2, float(np.cos(np.deg2rad(latitude)))))
    return (longitude - dlon, latitude - dlat, longitude + dlon, latitude + dlat)


def _get_pc_sas_token(collection: str = "hls2-s30") -> str:
    """Fetch and cache an anonymous Microsoft Planetary Computer SAS token (~35 min cache)."""
    global _PC_SAS_TOKEN
    with _PC_SAS_LOCK:
        tok, ts = _PC_SAS_TOKEN
        if tok and (time.time() - ts) < 2100.0:
            return tok
        for attempt in range(4):
            try:
                url = f"https://planetarycomputer.microsoft.com/api/sas/v1/token/{collection}"
                with urllib.request.urlopen(url, timeout=15) as resp:
                    tok = json.loads(resp.read())["token"]
                _PC_SAS_TOKEN = (tok, time.time())
                return tok
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
    return ""


def _query_pc_hls_cell(
    year: int,
    t_idx: int,
    cell_lat: float,
    cell_lon: float,
) -> list[tuple[Any, dict[str, Any]]]:
    """Query Planetary Computer ``hls2-s30`` STAC once per 0.5-deg cell x season."""
    from shapely.geometry import shape

    key = (year, t_idx, cell_lat, cell_lon)
    with _PC_STAC_LOCK:
        cached = _PC_STAC_CACHE.get(key)
    if cached is not None:
        return cached

    start_md, end_md, _, _ = SEASON_WINDOWS[t_idx % len(SEASON_WINDOWS)]
    bbox = [cell_lon - 0.30, cell_lat - 0.30, cell_lon + 0.30, cell_lat + 0.30]

    def _search(max_cloud: int | None) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "collections": ["hls2-s30"],
            "bbox": bbox,
            "datetime": f"{year}-{start_md}T00:00:00Z/{year}-{end_md}T23:59:59Z",
            "limit": 40,
        }
        if max_cloud is not None:
            payload["query"] = {"eo:cloud_cover": {"lt": max_cloud}}
        body = json.dumps(payload).encode("utf-8")
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    "https://planetarycomputer.microsoft.com/api/stac/v1/search",
                    data=body,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=20) as resp:
                    return json.loads(resp.read()).get("features", [])
            except Exception:
                if attempt == 3:
                    return []
                time.sleep(1.5 * (attempt + 1))
        return []

    feats = _search(45) or _search(None)
    parsed: list[tuple[Any, dict[str, Any]]] = []
    for feat in feats:
        try:
            parsed.append((shape(feat["geometry"]), feat))
        except Exception:
            continue

    with _PC_STAC_LOCK:
        if len(_PC_STAC_CACHE) > 2000:
            _PC_STAC_CACHE.clear()
        _PC_STAC_CACHE[key] = parsed
    return parsed


def fetch_hls_chip_pc(
    latitude: float,
    longitude: float,
    year: int,
    *,
    num_frames: int = DEFAULT_NUM_FRAMES,
    label: str = "",
) -> PreparedPrithviChip:
    """Stream a 6-band seasonal NASA HLS v2.0 (``hls2-s30``) chip directly into RAM.

    Uses anonymous Microsoft Planetary Computer SAS signing, Fmask cloud/shadow masking,
    and 2-scene clear-pixel compositing without saving raw satellite scenes to disk.
    """
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds
    from shapely.geometry import box

    chip_bbox = chip_bbox_wgs84(latitude, longitude, chip_px=SIZE, res_m=GSD_METERS)
    chip_poly = box(*chip_bbox)
    cell_lat = round(latitude * 2.0) / 2.0
    cell_lon = round(longitude * 2.0) / 2.0
    tok = _get_pc_sas_token("hls2-s30")

    pixels = np.zeros((len(BANDS), num_frames, SIZE, SIZE), dtype=np.float32)
    timestamps = np.zeros((num_frames, 3), dtype=np.int64)
    scene_ids: list[str] = []
    clear_fractions: list[float] = []

    gdal_opts = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.TIF",
        "GDAL_HTTP_MULTIPLEX": "YES",
        "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        "VSI_CACHE": "TRUE",
    }

    with rasterio.Env(**gdal_opts):
        for t_idx in range(num_frames):
            _, _, fallback_m, fallback_d = SEASON_WINDOWS[t_idx % len(SEASON_WINDOWS)]
            timestamps[t_idx] = [year, fallback_m, fallback_d]
            candidates = _query_pc_hls_cell(year, t_idx, cell_lat, cell_lon)
            scored = []
            for geom, feat in candidates:
                if not geom.intersects(chip_poly):
                    continue
                cov = geom.intersection(chip_poly).area / max(chip_poly.area, 1e-12)
                if cov < 0.20:
                    continue
                cc = float(feat.get("properties", {}).get("eo:cloud_cover", 100.0))
                scored.append((-round(cov, 2), cc, feat))
            scored.sort(key=lambda row: (row[0], row[1]))

            season_cube = np.zeros((len(BANDS), SIZE, SIZE), dtype=np.float32)
            filled_mask = np.zeros((SIZE, SIZE), dtype=bool)
            date_set = False
            used_id = ""

            for _, _, feat in scored[:2]:
                assets = feat.get("assets", {})
                if not all(b in assets for b in BANDS):
                    continue
                if not date_set:
                    dt_str = str(feat.get("properties", {}).get("datetime", ""))[:10]
                    if len(dt_str) == 10 and dt_str[4] == "-":
                        try:
                            y_s, m_s, d_s = dt_str.split("-")
                            timestamps[t_idx] = [int(y_s), int(m_s), int(d_s)]
                            date_set = True
                            used_id = str(feat.get("id", ""))
                        except ValueError:
                            pass

                clear_mask = np.ones((SIZE, SIZE), dtype=bool)
                if "Fmask" in assets:
                    try:
                        fm_href = assets["Fmask"]["href"]
                        fm_url = fm_href + ("&" if "?" in fm_href else "?") + tok
                        with rasterio.open(fm_url) as src:
                            b = transform_bounds("EPSG:4326", src.crs, *chip_bbox)
                            win = from_bounds(*b, src.transform)
                            fm = src.read(
                                1, window=win, out_shape=(SIZE, SIZE), boundless=True, fill_value=255
                            )
                            clear_mask = (fm != 255) & ((fm & 0b00001010) == 0)
                    except Exception:
                        pass

                scene_vals = np.zeros((len(BANDS), SIZE, SIZE), dtype=np.float32)
                ok_read = True
                for b_idx, bname in enumerate(BANDS):
                    try:
                        href = assets[bname]["href"]
                        url = href + ("&" if "?" in href else "?") + tok
                        with rasterio.open(url) as src:
                            b = transform_bounds("EPSG:4326", src.crs, *chip_bbox)
                            win = from_bounds(*b, src.transform)
                            arr = src.read(
                                1,
                                window=win,
                                out_shape=(SIZE, SIZE),
                                boundless=True,
                                fill_value=-9999,
                            ).astype(np.float32)
                            scene_vals[b_idx] = np.clip(np.where(arr > 0, arr, 0.0), 0.0, 10000.0)
                    except Exception:
                        ok_read = False
                        break
                if not ok_read:
                    continue

                valid_here = clear_mask & (scene_vals[0] > 0) & (scene_vals[3] > 0)
                fill_here = valid_here & (~filled_mask)
                if fill_here.any():
                    for b_idx in range(len(BANDS)):
                        season_cube[b_idx][fill_here] = scene_vals[b_idx][fill_here]
                    filled_mask |= fill_here
                if float(filled_mask.mean()) >= 0.85:
                    break

            pixels[:, t_idx] = season_cube
            scene_ids.append(used_id)
            clear_fractions.append(round(float(filled_mask.mean()), 4))

    latlon = np.asarray([latitude, longitude], dtype=np.float32)
    provenance = {
        "source": "planetary-computer-hls2-s30",
        "label": label,
        "latitude": round(float(latitude), 6),
        "longitude": round(float(longitude), 6),
        "year": int(year),
        "bbox_wgs84": [round(v, 6) for v in chip_bbox],
        "timestamps": timestamps.tolist(),
        "scene_ids": scene_ids,
        "clear_fractions": clear_fractions,
    }
    return PreparedPrithviChip(pixels=pixels, timestamps=timestamps, latlon=latlon, provenance=provenance)


def load_local_hls_chip(
    path: str | Path,
    *,
    timestamps: np.ndarray | list[list[int]],
    latitude: float | None = None,
    longitude: float | None = None,
    num_frames: int = DEFAULT_NUM_FRAMES,
    label: str = "",
) -> PreparedPrithviChip:
    """Load a local multi-band GeoTIFF (``6*T`` bands) or ``.npz`` chip into a PreparedPrithviChip."""
    file_path = Path(path)
    ts_arr = np.asarray(timestamps, dtype=np.int64)
    if ts_arr.shape != (num_frames, 3):
        raise ValueError(f"timestamps must have shape ({num_frames}, 3), got {ts_arr.shape}")

    if file_path.suffix.lower() == ".npz":
        data = np.load(file_path)
        pixels = np.asarray(data["pixels"], dtype=np.float32)
        if latitude is None or longitude is None:
            ll = np.asarray(data["latlon"], dtype=np.float32).reshape(2)
            latitude, longitude = float(ll[0]), float(ll[1])
    else:
        import rasterio
        from rasterio.warp import transform_bounds

        with rasterio.open(file_path) as src:
            expected_bands = len(BANDS) * num_frames
            if src.count != expected_bands:
                raise ValueError(
                    f"Expected {expected_bands} bands (6 bands x {num_frames} frames), "
                    f"found {src.count} in {file_path}"
                )
            arr = src.read(out_shape=(expected_bands, SIZE, SIZE)).astype(np.float32)
            arr = np.clip(np.where(np.isfinite(arr) & (arr > 0), arr, 0.0), 0.0, 10000.0)
            # Stored as [T, 6, H, W] -> transpose to [6, T, H, W]
            pixels = arr.reshape(num_frames, len(BANDS), SIZE, SIZE).transpose(1, 0, 2, 3)
            if latitude is None or longitude is None:
                w, s, e, n = transform_bounds(src.crs, "EPSG:4326", *src.bounds)
                longitude = (w + e) / 2.0
                latitude = (s + n) / 2.0

    latlon = np.asarray([float(latitude), float(longitude)], dtype=np.float32)
    provenance = {
        "source": "local-file",
        "path": str(file_path),
        "label": label or file_path.stem,
        "latitude": round(float(latitude), 6),
        "longitude": round(float(longitude), 6),
        "timestamps": ts_arr.tolist(),
    }
    return PreparedPrithviChip(pixels=pixels, timestamps=ts_arr, latlon=latlon, provenance=provenance)


def make_synthetic_chip(
    latitude: float,
    longitude: float,
    year: int = 2022,
    *,
    num_frames: int = DEFAULT_NUM_FRAMES,
    seed: int = 42,
    label: str = "synthetic",
) -> PreparedPrithviChip:
    """Create a deterministic finite synthetic HLS chip for offline testing and CI."""
    rng = np.random.default_rng(seed)
    pixels = rng.uniform(400.0, 3800.0, size=(len(BANDS), num_frames, SIZE, SIZE)).astype(np.float32)
    timestamps = np.asarray(
        [[year, m, d] for _, _, m, d in SEASON_WINDOWS[:num_frames]], dtype=np.int64
    )
    latlon = np.asarray([latitude, longitude], dtype=np.float32)
    provenance = {
        "source": "synthetic",
        "label": label,
        "latitude": round(float(latitude), 6),
        "longitude": round(float(longitude), 6),
        "year": int(year),
        "seed": int(seed),
        "timestamps": timestamps.tolist(),
    }
    return PreparedPrithviChip(pixels=pixels, timestamps=timestamps, latlon=latlon, provenance=provenance)
