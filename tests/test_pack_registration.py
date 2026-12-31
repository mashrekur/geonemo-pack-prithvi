# SPDX-License-Identifier: Apache-2.0

"""Unit tests verifying GeoNeMo PartRegistry registration for geonemo.packs.prithvi."""

from __future__ import annotations

from types import SimpleNamespace

from geonemo.packs.prithvi.part import attach_gpu_identity, register
from geonemo.packs.prithvi.profile import DIMENSION, MODEL_NAME, MODEL_REVISION
from geonemo.packs.prithvi.retrieval_settings import PrithviRetrievalSettings
from geonemo.packs.prithvi.settings import PrithviSettings


class _FakeRegistry:
    def __init__(self) -> None:
        self.settings = []
        self.runtime_hooks = []
        self.embedding_adapters = {}
        self.retrieval_models = {}

    def add_settings(self, factory) -> None:
        self.settings.append(factory)

    def on_runtime(self, stage: str, hook) -> None:
        self.runtime_hooks.append((stage, hook))

    def add_embedding_adapter(self, name: str, factory) -> None:
        self.embedding_adapters[name] = factory

    def add_retrieval_model(self, name: str, module: str, *, settings) -> None:
        self.retrieval_models[name] = (module, settings)


def test_part_registers_all_geonemo_hooks() -> None:
    registry = _FakeRegistry()
    register(registry)

    assert len(registry.settings) == 1
    assert registry.settings[0]() is PrithviSettings
    assert registry.runtime_hooks == [("tools", attach_gpu_identity)]
    assert set(registry.embedding_adapters) == {"prithvi-triton", "prithvi-local"}

    adapter = registry.embedding_adapters["prithvi-triton"]()
    assert adapter.protocol == "triton-v2"
    assert adapter.chip_input_type == "hls2"
    assert adapter.unavailable_reason(PrithviSettings(prithvi_enabled=False)) is not None
    assert adapter.unavailable_reason(PrithviSettings(prithvi_enabled=True)) is None

    profile = SimpleNamespace(
        model_identity=MODEL_NAME,
        model_revision=MODEL_REVISION,
        dimension=DIMENSION,
    )
    adapter.validate_profile(profile)

    module_path, settings_factory = registry.retrieval_models["prithvi"]
    assert module_path == "geonemo.packs.prithvi.retrieval"
    assert settings_factory() is PrithviRetrievalSettings


def test_attach_gpu_identity_sets_uuid() -> None:
    runtime = SimpleNamespace(
        embedding_service=SimpleNamespace(gpu_uuids={}),
        gpu_control=object(),
        settings=PrithviSettings(prithvi_enabled=True, prithvi_gpu_uuid="GPU-1234"),
    )
    attach_gpu_identity(runtime)
    assert runtime.embedding_service.gpu_uuids["prithvi-triton"] == "GPU-1234"
    assert runtime.embedding_service.gpu_uuids["prithvi-local"] == "GPU-1234"
