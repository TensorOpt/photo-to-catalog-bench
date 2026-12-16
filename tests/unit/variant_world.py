"""Stub open-weight variants for the index, runner and replay tests: no GPU, no weights, no ``torch`` (DESIGN.md §9.4).

The stub embedder sits where :class:`~benchmark.providers.local_image.LocalImageEmbedder` does: behind the caching
decorators, reporting ``gpu_seconds`` usage under a ``local_embed`` scope. It accepts any bytes, so the tests keep their
stand-in images.
"""

from __future__ import annotations

import hashlib
import io
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from PIL import Image

from benchmark.common.cache import CacheScope, CallMeta
from benchmark.common.models import CallRecord
from benchmark.common.protocols import ImageEmbedder
from benchmark.config import OpenWeightVariant
from benchmark.providers.local_image import (
    PROCESSOR_CLASS,
    LoadedVariant,
    LocalImageEmbedder,
    ResolvedVariant,
    VariantLoader,
)
from tests.unit.index_world import DIM, PRICES_YAML

_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")
SHA = "0123456789abcdef0123456789abcdef01234567"
GPU_SECONDS_PER_IMAGE = 0.01
EMBED_MS = 12.5
PREPROCESS_MS = 4.0
GPU_PRICE_PER_HOUR = 3.6  # one cent per GPU second... of 3,600 s: $0.001 per second
GPU_PRICES_YAML = PRICES_YAML.replace(
    "gpu: {type: null, price_per_hour: null, source: null, looked_up: null}",
    f"gpu: {{type: nvidia-l4, price_per_hour: {GPU_PRICE_PER_HOUR}, source: x, looked_up: 2026-12-14}}",
)
GPU_DESCRIPTION = {"device": "cuda", "type": "NVIDIA L4", "driver": "550.1", "cuda": "12.4", "torch": "2.9", "transformers": "5.27.1", "dtype": "fp16"}


def resolved_for(
    variant: str, config: OpenWeightVariant, *, revision: str = SHA, dimension: int = DIM, device: str = "cuda"
) -> ResolvedVariant:
    return ResolvedVariant(
        variant=variant,
        hf_model=config.hf_model,
        revision=revision,
        processor_class=PROCESSOR_CLASS[variant],
        resample=3 if variant == "b-dinov2" else 2,
        dimension=dimension,
        image_size=config.image_size,
        device=device,
    )


class GpuStubEmbedder(ImageEmbedder):
    """Deterministic vectors from the image bytes, ``gpu_seconds`` usage, the ``local_embed`` scope of the real connector."""

    def __init__(self, resolved: ResolvedVariant, batch_size: int, events: list[str] | None = None) -> None:
        self.id = resolved.hf_model
        self.resolved, self._batch_size = resolved, batch_size
        self.events = events if events is not None else []
        self.sent: list[list[bytes]] = []
        self._meta: CallMeta | None = None
        self.fail_on_call: int | None = None
        self.failure: Exception = RuntimeError("the GPU gave up")

    @property
    def dim(self) -> int:
        return self.resolved.dimension

    @property
    def image_batch_limit(self) -> int:
        return self._batch_size

    def cache_scope(self) -> CacheScope:
        return LocalImageEmbedder(self.resolved, _NoBackend(), batch_size=self._batch_size).cache_scope()

    def read_call(self) -> CallMeta | None:
        return self._meta

    def embed_image_documents(self, images: Sequence[bytes]) -> list[list[float]]:
        return self._embed(images)

    def embed_image_queries(self, images: Sequence[bytes]) -> list[list[float]]:
        return self._embed(images)

    def _embed(self, images: Sequence[bytes]) -> list[list[float]]:
        self.events.append(self.resolved.variant)
        self.sent.append(list(images))
        if self.fail_on_call == len(self.sent):
            self._fail()
        gpu_seconds = GPU_SECONDS_PER_IMAGE * len(images)
        record = CallRecord(
            attempts=1, failed_attempts=(), ms=EMBED_MS, ms_incl_retries=EMBED_MS, usage={"gpu_seconds": gpu_seconds},
            connection_reused=None, stale_reconnects=None, error_code=None, cache_status=None, ms_preprocess=PREPROCESS_MS,
        )  # fmt: skip
        self._meta = CallMeta(record, None)
        return [
            [b / 255.0 / 3.0 + 0.1 for b in hashlib.sha256(self.resolved.variant.encode() + b"|" + image).digest()[: self.dim]]
            for image in images
        ]


    def _fail(self) -> None:
        """Run the failure through the real connector, so the tests see what it makes of a model exception."""
        real = LocalImageEmbedder(self.resolved, _RaisingBackend(self.failure), batch_size=self._batch_size)
        real.embed_image_documents([_TINY_PNG])
        raise AssertionError("the raising backend did not raise")


def _tiny_png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), (9, 9, 9)).save(buffer, format="PNG")
    return buffer.getvalue()


_TINY_PNG = _tiny_png()


class _RaisingBackend:
    """A model whose forward pass raises ``error`` (a ``RuntimeError`` for CUDA out-of-memory)."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    def preprocess(self, images: Sequence[Any]) -> Any:
        return images

    def synchronize(self) -> None:
        return None

    def forward(self, pixel_values: Any) -> Any:
        raise self._error


class _NoBackend:
    def preprocess(self, images: Sequence[Any]) -> Any:
        raise AssertionError("the stub embedder never runs a model")

    def synchronize(self) -> None:
        raise AssertionError("the stub embedder never runs a model")

    def forward(self, pixel_values: Any) -> Any:
        raise AssertionError("the stub embedder never runs a model")


@dataclass(frozen=True)
class StubLoadedVariant(LoadedVariant):
    """A loaded variant whose connector is the stub; ``embedders`` collects every stub it hands out."""

    embedders: list[GpuStubEmbedder] | None = None
    fail_on_call: int | None = None
    failure: Exception = field(default_factory=lambda: RuntimeError("the GPU gave up"))

    def embedder(self, *, batch_size: int, clock: Callable[[], int] = lambda: 0) -> Any:
        stub = GpuStubEmbedder(self.resolved, batch_size)
        stub.fail_on_call, stub.failure = self.fail_on_call, self.failure
        if self.embedders is not None:
            self.embedders.append(stub)
        return stub


@dataclass
class Loader:
    """A :data:`VariantLoader` that records its calls; ``revision`` and ``dimension`` set what it resolves."""

    revision: str = SHA
    dimension: int = DIM
    #: The device every model this loader resolves runs on (``cuda`` or ``mps``).
    device: str = "cuda"
    calls: list[str] | None = None
    #: The ``variants.<id>`` config of every call: a SHA in ``revision`` is loaded as it is, like the real loader.
    configs: list[OpenWeightVariant] = field(default_factory=list)
    embedders: list[GpuStubEmbedder] | None = None
    #: The thread count of every call (``search.faiss_threads``, DESIGN.md §5.3).
    threads: list[int] = field(default_factory=list)
    #: Makes the n-th call of every embedder this loader's models hand out raise ``failure``.
    fail_on_call: int | None = None
    failure: Exception = field(default_factory=lambda: RuntimeError("the GPU gave up"))

    def __post_init__(self) -> None:
        self.calls = [] if self.calls is None else self.calls
        self.embedders = [] if self.embedders is None else self.embedders

    def __call__(self, variant: str, config: OpenWeightVariant, faiss_threads: int) -> LoadedVariant:
        assert self.calls is not None
        self.calls.append(variant)
        self.threads.append(faiss_threads)
        self.configs.append(config)
        revision = config.revision if config.revision is not None and _COMMIT_SHA.fullmatch(config.revision) else self.revision
        return StubLoadedVariant(
            resolved_for(variant, config, revision=revision, dimension=self.dimension, device=self.device),
            config,
            _NoBackend(),
            {**GPU_DESCRIPTION, "device": self.device},
            self.embedders,
            self.fail_on_call,
            self.failure,
        )


def as_loader(loader: Loader) -> VariantLoader:
    return loader
