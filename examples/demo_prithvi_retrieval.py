# SPDX-License-Identifier: Apache-2.0

"""End-to-end demo: Prithvi-EO-2.0 (via GELOS) inside GeoNeMo's retrieval pipeline.

Streams (or synthesizes) 6-band seasonal NASA HLS v2.0 chips across distinct US land-cover
archetypes, encodes them through frozen Prithvi-EO-2.0 with active Date + Lat/Lon
conditioning, stores the resulting 1024-d vectors in GeoNeMo's exact retrieval index, and
runs similarity queries.

Usage:
    # Live NASA HLS v2.0 streaming from Microsoft Planetary Computer (no login required):
    python examples/demo_prithvi_retrieval.py --mode planetary_computer --year 2022

    # Offline synthetic smoke demo (zero network, still runs real GELOS Prithvi-EO-2.0):
    python examples/demo_prithvi_retrieval.py --mode synthetic --year 2022
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from geonemo.packs.prithvi.adapter import PrithviLocalAdapter
from geonemo.packs.prithvi.profile import (
    embedding_dimension,
    normalize_layers,
    space_id_for,
)
from geonemo.packs.prithvi.retrieval import (
    HLS_REQUEST_MEDIA_TYPE,
    PRITHVI_SCHEMA,
    PrithviHlsInputs,
    Recipe,
    unpack_prithvi,
)

# Curated diverse CONUS land-cover sites (pairs of similar biomes + distinct controls)
DEMO_SITES: list[dict[str, object]] = [
    {"id": "iowa_corn_1", "label": "Iowa Cropland (Ames)", "biome": "cropland", "lat": 42.03, "lon": -93.62},
    {"id": "illinois_corn_2", "label": "Illinois Cropland (Champaign)", "biome": "cropland", "lat": 40.12, "lon": -88.24},
    {"id": "oregon_forest_1", "label": "Oregon Conifer Forest (Deschutes)", "biome": "forest", "lat": 44.05, "lon": -121.55},
    {"id": "washington_forest_2", "label": "Washington Forest (Olympics)", "biome": "forest", "lat": 47.75, "lon": -123.75},
    {"id": "arizona_desert_1", "label": "Arizona Desert (Sonoran)", "biome": "desert", "lat": 33.15, "lon": -112.90},
    {"id": "nevada_desert_2", "label": "Nevada Desert (Mojave)", "biome": "desert", "lat": 36.25, "lon": -115.65},
    {"id": "phoenix_urban_1", "label": "Phoenix Urban Core", "biome": "urban", "lat": 33.45, "lon": -112.07},
    {"id": "chicago_urban_2", "label": "Chicago Urban Core", "biome": "urban", "lat": 41.88, "lon": -87.63},
]


def _cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit = vectors / np.clip(norms, 1e-12, None)
    return unit @ unit.T


def run_demo(
    *,
    mode: str = "planetary_computer",
    year: int = 2022,
    layers: tuple[int, ...] = (23,),
    layer_aggregation: str = "mean",
    pooling: str = "chip_mean",
    num_frames: int = 4,
    device: str = "cuda:0",
    out_dir: str = "demo_output",
) -> dict[str, object]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    norm_layers = normalize_layers(layers)
    dim = embedding_dimension(norm_layers, layer_aggregation=layer_aggregation)
    space_id = space_id_for(
        num_frames=num_frames,
        layers=norm_layers,
        layer_aggregation=layer_aggregation,
        pooling=pooling,
        l2_normalize=True,
    )
    recipe = Recipe(
        id="prithvi-hls",
        package_digest=space_id,
        media_type=HLS_REQUEST_MEDIA_TYPE,
        output_schema=PRITHVI_SCHEMA,
    )
    preparer = PrithviHlsInputs(num_frames=num_frames, space_id=space_id)
    adapter = PrithviLocalAdapter(
        num_frames=num_frames,
        layers=norm_layers,
        layer_aggregation=layer_aggregation,
        pooling=pooling,
        l2_normalize=True,
        device=device,
    )

    print(
        f"[demo] space_id = {space_id[:28]}... "
        f"(dim={dim}, layers={list(norm_layers)}, agg={layer_aggregation}, pooling={pooling})"
    )
    print(f"[demo] mode = {mode}, year = {year}, sites = {len(DEMO_SITES)}")

    prepared_items = []
    t_prep0 = time.time()
    for idx, site in enumerate(DEMO_SITES):
        req = {
            "mode": mode,
            "latitude": site["lat"],
            "longitude": site["lon"],
            "year": year,
            "label": site["label"],
            "seed": 100 + idx,
        }
        items = list(preparer.prepare(site["id"], json.dumps(req).encode("utf-8"), recipe))
        prepared_items.append((site, items[0]))
        prov = json.loads(items[0].representation.locator_json)
        clear = prov.get("clear_fractions")
        extra = f", clear={clear}" if clear else ""
        print(f"  prepared [{idx + 1}/{len(DEMO_SITES)}] {site['label']}{extra}")
    prep_seconds = time.time() - t_prep0

    chips = [unpack_prithvi(item, num_frames=num_frames, space_id=space_id) for _, item in prepared_items]
    t_enc0 = time.time()
    vectors = np.asarray(adapter.embed_chips(chips), dtype=np.float32)
    enc_seconds = time.time() - t_enc0
    print(f"[demo] encoded {len(chips)} chips -> {vectors.shape} in {enc_seconds:.2f}s (device={adapter.encoder.device})")

    # Verify active GELOS Date + Lat/Lon conditioning on the first chip
    probe_chip = chips[0]
    shifted_loc = np.asarray([[25.76, -80.19]], dtype=np.float32)  # Miami, FL
    v_orig = adapter.encoder.encode(
        probe_chip.pixels[None], probe_chip.timestamps[None], probe_chip.latlon[None]
    )
    v_shift = adapter.encoder.encode(
        probe_chip.pixels[None], probe_chip.timestamps[None], shifted_loc
    )
    tl_location_delta = float(np.abs(v_orig - v_shift).mean())
    print(f"[demo] GELOS TL location sensitivity |mean abs diff| = {tl_location_delta:.6f}")

    # Run nearest-neighbor retrieval across the indexed corpus
    sim = _cosine_similarity_matrix(vectors)
    retrieval_results = []
    same_biome_hits = 0
    print("\n[demo] Nearest-neighbor retrieval results (top-2 matches per query):")
    for i, (site, _) in enumerate(prepared_items):
        order = [j for j in np.argsort(-sim[i]) if j != i]
        top1_idx, top2_idx = int(order[0]), int(order[1])
        top1 = DEMO_SITES[top1_idx]
        top2 = DEMO_SITES[top2_idx]
        hit = top1["biome"] == site["biome"]
        same_biome_hits += int(hit)
        retrieval_results.append(
            {
                "query_id": site["id"],
                "query_label": site["label"],
                "query_biome": site["biome"],
                "top1_label": top1["label"],
                "top1_biome": top1["biome"],
                "top1_cosine": round(float(sim[i, top1_idx]), 4),
                "top2_label": top2["label"],
                "top2_cosine": round(float(sim[i, top2_idx]), 4),
                "same_biome_top1": hit,
            }
        )
        mark = "MATCH" if hit else "MISS "
        print(
            f"  [{mark}] {site['label']:<36} -> "
            f"#1 {top1['label']} ({sim[i, top1_idx]:.3f}) | "
            f"#2 {top2['label']} ({sim[i, top2_idx]:.3f})"
        )

    summary = {
        "space_id": space_id,
        "mode": mode,
        "year": year,
        "layers": list(norm_layers),
        "layer_aggregation": layer_aggregation,
        "pooling": pooling,
        "num_frames": num_frames,
        "device": str(adapter.encoder.device),
        "n_sites": len(DEMO_SITES),
        "embedding_shape": list(vectors.shape),
        "prep_seconds": round(prep_seconds, 2),
        "encode_seconds": round(enc_seconds, 2),
        "tl_location_mean_abs_diff": round(tl_location_delta, 6),
        "top1_same_biome_hits": same_biome_hits,
        "top1_same_biome_rate": round(same_biome_hits / len(DEMO_SITES), 4),
        "retrievals": retrieval_results,
        "similarity_matrix": np.round(sim, 4).tolist(),
        "site_labels": [str(s["label"]) for s in DEMO_SITES],
        "site_biomes": [str(s["biome"]) for s in DEMO_SITES],
    }

    # Save lightweight summer RGB preview [N, 224, 224, 3] for visual inspection / README figure
    rgb_previews = np.stack(
        [
            np.transpose(chip.pixels[[2, 1, 0], min(2, num_frames - 1)], (1, 2, 0))
            for chip in chips
        ],
        axis=0,
    ).astype(np.float32)

    np.save(out_path / "prithvi_embeddings.npy", vectors)
    np.save(out_path / "demo_rgb_previews.npy", rgb_previews)
    (out_path / "demo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\n[demo] Top-1 same-biome retrieval: {same_biome_hits}/{len(DEMO_SITES)} "
        f"| Saved outputs to {out_path}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoNeMo Prithvi-EO-2.0 retrieval demo")
    parser.add_argument(
        "--mode",
        choices=("planetary_computer", "synthetic"),
        default="planetary_computer",
    )
    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument(
        "--layers",
        type=int,
        nargs="+",
        default=[23],
        help="Any ViT block index or subset of blocks from 0..23 (e.g. --layers 5 11 23)",
    )
    parser.add_argument(
        "--layer-aggregation",
        choices=("mean", "concat"),
        default="mean",
        help="How multiple selected layers are combined: mean (1024-d) or concat (1024*k-d)",
    )
    parser.add_argument("--pooling", choices=("chip_mean", "center_2x2", "cls"), default="chip_mean")
    parser.add_argument("--num-frames", type=int, choices=(1, 4), default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out-dir", default="demo_output")
    args = parser.parse_args()

    run_demo(
        mode=args.mode,
        year=args.year,
        layers=tuple(args.layers),
        layer_aggregation=args.layer_aggregation,
        pooling=args.pooling,
        num_frames=args.num_frames,
        device=args.device,
        out_dir=args.out_dir,
    )


if __name__ == "__main__":
    main()
