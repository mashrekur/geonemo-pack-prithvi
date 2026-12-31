# geonemo-pack-prithvi

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25827187.svg)](https://doi.org/10.5281/zenodo.25827187)
[![CI](https://github.com/mashrekur/geonemo-pack-prithvi/actions/workflows/ci.yml/badge.svg)](https://github.com/mashrekur/geonemo-pack-prithvi/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)

An open-source, standalone **NVIDIA GeoNeMo** model pack wrapping **Prithvi-EO-2.0 (300M-TL)** with active **Date + Lat/Lon** conditioning powered by **[ClarkCGA/GELOS](https://github.com/ClarkCGA/gelos)**.

Instead of maintaining a heavy fork of `NVIDIA/GeoNeMo`, this repository provides a clean, drop-in `geonemo.packs.prithvi` package that installs alongside any GeoNeMo deployment — or runs standalone on a local GPU, cloud VM, or HPC cluster with zero Docker required.

![geonemo-pack-prithvi Architecture](docs/architecture.png)

---

## Why This Pack Exists

1. **First Prithvi-EO-2.0 pack for NVIDIA GeoNeMo:** GeoNeMo ships with Clay and Nemotron embedding packs out of the box. This pack adds NASA/IBM **Prithvi-EO-2.0 (300M-TL)** as a native `1024`-d embedding space (matching GeoNeMo's Milvus/AiSAQ vector store).
2. **Active Date & Location conditioning via GELOS:** Stock TerraTorch inference pipelines can silently skip Prithvi-EO-2.0's learned temporal (`[year, day_of_year]`) and spatial (`[lat, lon]`) embeddings. By building on **ClarkCGA/GELOS** (`prithvi_eo_v2_300_tl_coords`), this wrapper guarantees date and location inputs stay active.
3. **Configurable ViT layers (`0..23`) and pooling:** Extract embeddings from **any single ViT block or subset of blocks** (`0..23`), combined by `mean` (`1024`-d) or `concat` (`1024 × k`-d), with selectable spatial pooling (`chip_mean` 6.72 km, `center_2x2` ~960 m, or `cls`).
4. **Zero-auth NASA HLS streaming + local file support:** Stream 6-band seasonal NASA HLS v2.0 cutouts directly into RAM from Microsoft Planetary Computer (no login, Fmask cloud masking, zero raw scenes saved), or load your own pre-downloaded HLS GeoTIFF / `.npz` chips.
5. **Two self-hosted runtimes:** Use **`PrithviLocalAdapter`** directly on your own GPU/CPU (great for Slurm HPC nodes and laptops without Docker) or **`PrithviTritonAdapter`** against a self-hosted NVIDIA Triton server inside a full GeoNeMo deployment.

---

## Installation

> **Note on compute:** Like NVIDIA GeoNeMo itself, this pack is self-hosted software — you run inference on your own GPU (or CPU for small tests). Pretrained Prithvi-EO-2.0 weights download automatically from HuggingFace on first run.

### 1. Core pack (lightweight control-plane / offline tests)
```bash
pip install "git+https://github.com/mashrekur/geonemo-pack-prithvi.git"
```

### 2. Full GPU encoder + live NASA HLS streaming
```bash
# Install PyTorch matching your CUDA version (example: CUDA 12.4)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install pack + streaming + TerraTorch
pip install "geonemo-pack-prithvi[stream] @ git+https://github.com/mashrekur/geonemo-pack-prithvi.git"
pip install terratorch==1.1.1 timm einops loguru safetensors
```

**Installing ClarkCGA/GELOS:**
- On **Python 3.11**:
  ```bash
  pip install "gelos @ git+https://github.com/ClarkCGA/gelos.git@main"
  ```
- On **Python 3.12** (required by `geonemo-server`): `gelos==0.7.0` currently declares `requires-python = "~=3.11.0"`, though `gelos.backbones.prithvi_tl_backbone` runs cleanly on Python 3.12 once TerraTorch is installed:
  ```bash
  pip install --no-deps --ignore-requires-python "git+https://github.com/ClarkCGA/gelos.git@main"
  ```

---

## Quickstart

### Run the live NASA HLS retrieval demo
Streams 8 real 4-season NASA HLS v2.0 chips across the U.S. from Planetary Computer, encodes them with frozen Prithvi-EO-2.0, checks Date + Lat/Lon sensitivity, and runs nearest-neighbor retrieval:

```bash
python examples/demo_prithvi_retrieval.py \
  --mode planetary_computer \
  --year 2022 \
  --layers 23 \
  --pooling chip_mean \
  --out-dir demo_output

# Optional: render the visual summary figure
python examples/plot_demo_results.py --demo-dir demo_output --out demo_output/results.png
```

Use `--layers` to pick **any layer or combination from `0..23`** (for example `--layers 5 11 23 --layer-aggregation mean`, or `--layers 11 23 --layer-aggregation concat`). For an offline run without network access, pass `--mode synthetic`.

### Plug into an NVIDIA GeoNeMo deployment
1. Add the part entry from [`configs/parts.prithvi.yaml`](geonemo/packs/prithvi/configs/parts.prithvi.yaml) to your GeoNeMo `deploy/*/parts.yaml`:
   ```yaml
   parts:
     - name: prithvi
       module: geonemo.packs.prithvi.part
   ```
2. Print the exact deterministic `space_id` for your chosen layer/pooling configuration:
   ```bash
   python -c "from geonemo.packs.prithvi import space_id_for; print(space_id_for(layers=(23,), pooling='chip_mean'))"
   ```
3. Paste that `space_id` as `preprocessing_revision` in [`configs/embedding-models.prithvi.yaml`](geonemo/packs/prithvi/configs/embedding-models.prithvi.yaml) and add the profile to your GeoNeMo `embedding-models.yaml`.

### Use directly in Python
```python
from geonemo.packs.prithvi.adapter import PrithviLocalAdapter
from geonemo.packs.prithvi.preparation import fetch_hls_chip_pc

chip = fetch_hls_chip_pc(latitude=42.03, longitude=-93.62, year=2022, label="Ames, IA")
adapter = PrithviLocalAdapter(layers=(5, 11, 23), layer_aggregation="mean", pooling="chip_mean")
embedding = adapter.embed_chips([chip])[0]  # 1024-dim float32 list
```

---

## Live GPU Demo Results

Verified on a single NVIDIA A16 (15 GB) GPU streaming 8 real 4-season 2022 NASA HLS v2.0 chips (6.72 km each) with frozen Prithvi-EO-2.0 (Layer 23, `chip_mean`, 1024-d):

![Live GPU Demo Results](docs/demo_retrieval_results.png)

- **Encoding time:** 11.3 s for all 8 multi-temporal chips (including model load).
- **Active coordinate check:** Shifting Lat/Lon on identical pixels produced a non-zero embedding change (`|mean abs diff| = 0.000288` on unit-norm vectors), confirming GELOS TL conditioning is active.
- **Retrieval:** 5/8 queries matched their exact biome pair at Layer 23 (100% on cropland and forest), motivating the wrapper's configurable layer selector (`0..23`) for experimenting with earlier/intermediate ViT representations.

---

## Running Tests

```bash
# Fast offline contract, codec, and GeoNeMo registration tests (CPU, no weights required)
pytest -v -m "not gelos"

# Full suite including live GELOS Prithvi-EO-2.0 Date + Lat/Lon sensitivity check
pytest -v
```

---

## Credits & Upstream Projects

This package stands directly on top of three open-source projects — please credit and cite them alongside this wrapper:

- **[ClarkCGA/GELOS](https://github.com/ClarkCGA/gelos)** (MIT License, Copyright 2025 Denys Godwin) — provides the `prithvi_eo_v2_300_tl_coords` TerraTorch wrapper and pretraining normalization that enable active temporal and spatial coordinate conditioning in Prithvi-EO-2.0.
- **[NASA/IBM Prithvi-EO-2.0](https://huggingface.co/ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL)** (Apache-2.0 License) — open-weight geospatial foundation model trained on NASA HLS v2.0 imagery (Szwarcman et al., 2024).
- **[NVIDIA GeoNeMo](https://github.com/NVIDIA/GeoNeMo)** (Apache-2.0 License) — open-source geospatial AI agent toolkit defining the pack registration, embedding adapter, and retrieval contracts.

---

## Citation

If you use `geonemo-pack-prithvi` in research or software, please cite this repository via Zenodo (see [`CITATION.cff`](CITATION.cff)) as well as **ClarkCGA/GELOS**, **Prithvi-EO-2.0**, and **NVIDIA GeoNeMo**:

- **Zenodo Concept DOI (all versions):** [10.5281/zenodo.25827187](https://doi.org/10.5281/zenodo.25827187)
- **Zenodo `v0.1.0` DOI:** [10.5281/zenodo.25827188](https://doi.org/10.5281/zenodo.25827188)

```bibtex
@software{rahman2026geonemo_pack_prithvi,
  author  = {Rahman, Mashrekur},
  title   = {geonemo-pack-prithvi: NVIDIA GeoNeMo Model Pack for Prithvi-EO-2.0 via GELOS},
  year    = {2026},
  version = {0.1.0},
  doi     = {10.5281/zenodo.25827187},
  url     = {https://doi.org/10.5281/zenodo.25827187}
}
```

## License

Released under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for upstream attributions.
