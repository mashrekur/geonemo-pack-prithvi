# SPDX-License-Identifier: Apache-2.0

"""Resident frozen Prithvi-EO-2.0 encoder powered by ClarkCGA/GELOS.

Imported lazily inside the GPU/CPU serving runtime so CPU-only GeoNeMo control-plane
processes never import PyTorch or TerraTorch at startup.
"""

from __future__ import annotations

import numpy as np

from .profile import (
    BACKBONE_NAME,
    DEFAULT_LAYER_AGGREGATION,
    DEFAULT_LAYERS,
    DEFAULT_NUM_FRAMES,
    DEFAULT_POOLING,
    GRID_TOKENS,
    PRITHVI_V2_MEAN,
    PRITHVI_V2_STD,
    SIZE,
    embedding_dimension,
    normalize_layers,
    validate_batch,
)


class PrithviEncoder:
    """Frozen NASA/IBM Prithvi-EO-2.0 (300M-TL) encoder with active Date + Lat/Lon inputs.

    Uses ClarkCGA/GELOS (``prithvi_eo_v2_300_tl_coords``) so temporal and spatial
    coordinates are explicitly injected into Prithvi-EO-2.0's learned TL embeddings
    instead of being silently skipped.

    Supports extracting any single ViT block (``0..23``) or any combination of blocks,
    aggregated via ``layer_aggregation="mean"`` (1024-d) or ``"concat"`` (1024*k-d).
    """

    def __init__(
        self,
        *,
        backbone_name: str = BACKBONE_NAME,
        num_frames: int = DEFAULT_NUM_FRAMES,
        layers: int | tuple[int, ...] | list[int] = DEFAULT_LAYERS,
        layer_aggregation: str = DEFAULT_LAYER_AGGREGATION,
        pooling: str = DEFAULT_POOLING,
        l2_normalize: bool = False,
        device: str = "cuda:0",
    ) -> None:
        import gelos.backbones.prithvi_tl_backbone  # noqa: F401  (registers *_tl_coords)
        import torch
        from terratorch.registry import TERRATORCH_BACKBONE_REGISTRY

        self.torch = torch
        self.backbone_name = backbone_name
        self.num_frames = int(num_frames)
        self.layers = normalize_layers(layers)
        self.layer_aggregation = str(layer_aggregation)
        self.output_dim = embedding_dimension(
            self.layers, layer_aggregation=self.layer_aggregation
        )
        self.pooling = str(pooling)
        self.l2_normalize = bool(l2_normalize)

        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)

        self.model = TERRATORCH_BACKBONE_REGISTRY.build(
            backbone_name,
            pretrained=True,
            num_frames=self.num_frames,
            img_size=SIZE,
            out_indices=list(self.layers),
        )
        # Strictly frozen inference mode — weights are never updated.
        self.model.requires_grad_(False).eval().to(self.device)

        self.mean = torch.tensor(PRITHVI_V2_MEAN, device=self.device, dtype=torch.float32).view(
            1, 6, 1, 1, 1
        )
        self.std = torch.tensor(PRITHVI_V2_STD, device=self.device, dtype=torch.float32).view(
            1, 6, 1, 1, 1
        )

    def _pool_single_layer(self, feat) -> object:
        """Pool ViT tokens ``(B, 1 + T*14*14, 1024)`` into ``(B, 1024)``."""
        batch_size, n_tokens, dim = feat.shape
        has_cls = n_tokens == 1 + self.num_frames * GRID_TOKENS * GRID_TOKENS
        if self.pooling == "cls":
            if not has_cls:
                raise RuntimeError("Prithvi backbone output did not contain a CLS token")
            return feat[:, 0, :]
        patch_tokens = feat[:, 1:, :] if has_cls else feat
        grid = patch_tokens.reshape(batch_size, self.num_frames, GRID_TOKENS, GRID_TOKENS, dim)
        spatial_grid = grid.mean(dim=1)  # (B, 14, 14, D)
        if self.pooling == "center_2x2":
            return spatial_grid[:, 6:8, 6:8, :].mean(dim=(1, 2))
        if self.pooling == "chip_mean":
            return spatial_grid.mean(dim=(1, 2))
        raise ValueError(f"Unsupported pooling mode: {self.pooling!r}")

    def _aggregate_layers(self, feats: list) -> object:
        """Pool each selected ViT layer and combine via mean (1024-d) or concat (1024*k-d)."""
        pooled_layers = [self._pool_single_layer(f) for f in feats]
        if len(pooled_layers) == 1:
            combined = pooled_layers[0]
        elif self.layer_aggregation == "mean":
            combined = self.torch.stack(pooled_layers, dim=0).mean(dim=0)
        elif self.layer_aggregation == "concat":
            combined = self.torch.cat(pooled_layers, dim=-1)
        else:
            raise ValueError(f"Unsupported layer_aggregation: {self.layer_aggregation!r}")

        if self.l2_normalize:
            combined = self.torch.nn.functional.normalize(combined, p=2, dim=-1)
        return combined

    def encode(
        self,
        pixels: np.ndarray,
        timestamps: np.ndarray,
        latlon: np.ndarray,
    ) -> np.ndarray:
        """Encode a batch of HLS chips into ``[B, output_dim]`` float32 embeddings."""
        validate_batch(pixels, timestamps, latlon, num_frames=self.num_frames)
        torch = self.torch

        x = (torch.from_numpy(pixels).to(self.device) - self.mean) / self.std
        ts = torch.from_numpy(np.asarray(timestamps, dtype=np.int64))
        loc = torch.from_numpy(np.asarray(latlon, dtype=np.float32))

        with torch.inference_mode():
            self.model.set_batch_timestamps(ts)
            self.model.set_batch_location(loc)
            try:
                feats = self.model(x)
            finally:
                self.model.clear_batch_timestamps()
                self.model.clear_batch_location()
            combined = self._aggregate_layers(feats)
            output = combined.float().cpu().numpy()

        if output.shape != (len(pixels), self.output_dim) or not np.isfinite(output).all():
            raise RuntimeError(
                f"Prithvi returned invalid embeddings with shape {output.shape} "
                f"(expected {(len(pixels), self.output_dim)})"
            )
        return output
