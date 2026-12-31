# SPDX-License-Identifier: Apache-2.0

"""GeoNeMo part registration entry point for the Prithvi-EO-2.0 pack.

GeoNeMo Core loads this module when ``geonemo.packs.prithvi.part`` is listed in
``parts.yaml``. Heavy ML imports stay deferred inside factory functions.
"""

from __future__ import annotations


def _embedding_adapter():
    from .adapter import PrithviEmbeddingAdapter

    return PrithviEmbeddingAdapter()


def attach_gpu_identity(runtime) -> None:
    """Attach the configured GPU UUID for locally hosted Prithvi-EO-2.0 embeddings."""
    service = getattr(runtime, "embedding_service", None)
    if service is not None and getattr(runtime, "gpu_control", None) is not None:
        service.gpu_uuids = getattr(service, "gpu_uuids", {}) | {
            "prithvi-triton": runtime.settings.prithvi_gpu_uuid,
            "prithvi-local": runtime.settings.prithvi_gpu_uuid,
        }


def _settings():
    from .settings import PrithviSettings

    return PrithviSettings


def _retrieval_settings():
    from .retrieval_settings import PrithviRetrievalSettings

    return PrithviRetrievalSettings


def register(registry) -> None:
    """Register Prithvi-EO-2.0 settings, GPU hook, embedding adapter, and retrieval model."""
    registry.add_settings(_settings)
    registry.on_runtime("tools", attach_gpu_identity)
    registry.add_embedding_adapter("prithvi-triton", _embedding_adapter)
    registry.add_embedding_adapter("prithvi-local", _embedding_adapter)
    registry.add_retrieval_model(
        "prithvi",
        "geonemo.packs.prithvi.retrieval",
        settings=_retrieval_settings,
    )
