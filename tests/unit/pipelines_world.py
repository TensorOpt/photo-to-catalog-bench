"""Stubs and a small world (indexes, products, decorated clients) for the pipeline tests (DESIGN.md §9.4)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import faiss
import numpy as np

from benchmark.common.cache import (
    CacheMode,
    CacheScope,
    CachingCaptioner,
    CachingEmbedder,
    CachingImageEmbedder,
    CachingRerankClient,
    CallMeta,
    DiskCache,
)
from benchmark.common.models import CallRecord, Caption, FailedAttempt, ImageQuery
from benchmark.common.protocols import Captioner, Embedder, ImageEmbedder, RerankClient
from benchmark.config import OpenWeightVariant
from benchmark.pipelines import (
    CaptionPipeline,
    ImagePipeline,
    RerankStage,
    fast_stage,
    pro_stage,
)
from benchmark.providers.inference import ProviderError
from benchmark.search import ExactSearcher, ImageProductSearcher
from tests.unit.test_cache import embed_scope, image_scope, rerank_scope

SEED = 20261212
DIM = 4
N_PRODUCTS = 120
TOP_K = 100
IMAGE_BYTES = b"\xff\xd8 query photo"
CAPTION_TEXT = "a red wooden chair"
VLM_MS, VLM_INCL = 900.0, 900.0
EMBED_MS, EMBED_INCL = 40.0, 40.0
RERANK_MS, RERANK_INCL = 300.0, 300.0
SEARCH_TICK_MS = 2.0  # one timed search spans two clock readings, this far apart


def product_id(index: int) -> str:
    return f"P{index:03d}"


def failed_record(code: str, attempts: int = 4) -> CallRecord:
    return CallRecord(
        attempts=attempts,
        failed_attempts=tuple(FailedAttempt(i + 1, code, 503, 5.0) for i in range(attempts)),
        ms=None,
        ms_incl_retries=7000.0,
        usage=None,
        connection_reused=None,
        stale_reconnects=0,
        error_code=code,
        cache_status=None,
    )


def provider_error(code: str, attempts: int = 4) -> ProviderError:
    return ProviderError("stub", 503, "https://stub", "boom", error_code=code, record=failed_record(code, attempts))


def meta(usage: Mapping[str, Any] | None, *, ms: float, incl: float | None = None, attempts: int = 1) -> CallMeta:
    record = CallRecord(
        attempts=attempts,
        failed_attempts=tuple(FailedAttempt(i + 1, "http_503", 503, 5.0) for i in range(attempts - 1)),
        ms=ms,
        ms_incl_retries=ms if incl is None else incl,
        usage=usage,
        connection_reused=True,
        stale_reconnects=0,
        error_code=None,
        cache_status=None,
    )
    return CallMeta(record, "returned")


class TickClock:
    """A fake ``perf_counter_ns``: every reading is ``SEARCH_TICK_MS`` after the last, so a timed region is one tick."""

    def __init__(self) -> None:
        self._now = 0

    def __call__(self) -> int:
        self._now += int(SEARCH_TICK_MS * 1_000_000)
        return self._now


@dataclass
class Script:
    """What a stub does on its next calls: an exception to raise, or ``None`` for the normal answer."""

    failures: list[Exception | None] = field(default_factory=list)

    def next(self) -> Exception | None:
        return self.failures.pop(0) if self.failures else None


class StubCaptioner(Captioner):
    def __init__(self, events: list[str], *, caption: Caption | None = None) -> None:
        self.id = "vlm-stub"
        self.events = events
        self.script = Script()
        self.sent: list[bytes] = []
        self.caption_to_return = caption or Caption(
            CAPTION_TEXT, False, False, "stop", input_tokens=1200, output_tokens=40, image_tokens=1100
        )
        self.attempts = 1
        self._meta: CallMeta | None = None

    def caption(self, image_bytes: bytes) -> Caption:
        self.events.append("vlm")
        self.sent.append(image_bytes)
        failure = self.script.next()
        if failure is not None:
            raise failure
        self._meta = meta(None, ms=VLM_MS, incl=VLM_INCL, attempts=self.attempts)
        return self.caption_to_return

    def read_call(self) -> CallMeta | None:
        return self._meta


class StubEmbedder(Embedder):
    """Text embedder: every text maps to ``vector`` (default: along the first axis, norm ``scale``)."""

    def __init__(self, events: list[str], *, scale: float = 1.0) -> None:
        self.id = "embed-stub"
        self.events = events
        self.script = Script()
        self.sent: list[list[str]] = []
        self.scale = scale
        self.tokens = 11
        self.attempts = 1
        self._meta: CallMeta | None = None

    @property
    def dim(self) -> int:
        return DIM

    @property
    def text_batch_limit(self) -> int:
        return 96

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise AssertionError("a query pipeline never embeds documents")

    def embed_queries(self, texts: Sequence[str]) -> list[list[float]]:
        self.events.append("embed_text")
        self.sent.append(list(texts))
        failure = self.script.next()
        if failure is not None:
            raise failure
        self._meta = meta({"input_tokens": self.tokens * len(texts)}, ms=EMBED_MS, incl=EMBED_INCL, attempts=self.attempts)
        return [[self.scale, 0.0, 0.0, 0.0] for _ in texts]

    def read_call(self) -> CallMeta | None:
        return self._meta


class StubImageEmbedder(ImageEmbedder):
    def __init__(self, events: list[str], *, scale: float = 1.0, model_id: str = "image-embed-stub") -> None:
        self.id = model_id
        self.events = events
        self.script = Script()
        self.sent: list[list[bytes]] = []
        self.scale = scale
        self.tokens = 1030
        self.attempts = 1
        self._meta: CallMeta | None = None

    @property
    def dim(self) -> int:
        return DIM

    @property
    def image_batch_limit(self) -> int:
        return 1

    def embed_image_documents(self, images: Sequence[bytes]) -> list[list[float]]:
        raise AssertionError("a query pipeline never embeds catalog images")

    def embed_image_queries(self, images: Sequence[bytes]) -> list[list[float]]:
        self.events.append("embed_image")
        self.sent.append(list(images))
        failure = self.script.next()
        if failure is not None:
            raise failure
        self._meta = meta({"image_tokens": self.tokens * len(images)}, ms=EMBED_MS, incl=EMBED_INCL, attempts=self.attempts)
        return [[self.scale, 0.0, 0.0, 0.0] for _ in images]

    def read_call(self) -> CallMeta | None:
        return self._meta


class StubRerankClient(RerankClient):
    """Pointwise scorer: a later product (larger index in its document) scores higher, so the order reverses."""

    def __init__(self, events: list[str], name: str, *, unit: str = "tokens") -> None:
        self.events = events
        self.name = name
        self.unit = unit
        self.script = Script()
        self.sent: list[tuple[str, list[str]]] = []
        self.attempts = 1
        self.short = False
        self._meta: CallMeta | None = None

    def rerank_scores(self, query: str, documents: Sequence[str]) -> list[float]:
        self.events.append(f"rerank_{self.name}")
        self.sent.append((query, list(documents)))
        failure = self.script.next()
        if failure is not None:
            raise failure
        usage = {"input_tokens": 10 * len(documents)} if self.unit == "tokens" else {"search_units": 1}
        self._meta = meta(usage, ms=RERANK_MS, incl=RERANK_INCL, attempts=self.attempts)
        scores = [int(document.split()[-1][1:]) / 1000.0 + (0.0 if self.name == "pro" else 0.0005) for document in documents]
        return scores[:-1] if self.short else scores

    def read_call(self) -> CallMeta | None:
        return self._meta


def unit_vector(angle: float) -> list[float]:
    return [math.cos(angle), math.sin(angle), 0.0, 0.0]


def text_searcher(n_products: int = N_PRODUCTS) -> ExactSearcher:
    """Product ``i`` sits at angle ``0.01 * i``; the query points along the first axis, so ``P000`` ranks first."""
    matrix = np.array([unit_vector(0.01 * i) for i in range(n_products)], dtype=np.float32)
    index = faiss.IndexFlatIP(DIM)
    index.add(matrix)
    return ExactSearcher(index, [product_id(i) for i in range(n_products)], overfetch=8)


def image_searcher(n_products: int = N_PRODUCTS, *, initial_k: int = 150) -> ImageProductSearcher:
    """Two images per product at angles ``0.01 * i`` and ``0.01 * i + 0.001``."""
    rows = [(f"I{i:03d}-{j}", product_id(i), 0.01 * i + 0.001 * j) for i in range(n_products) for j in range(2)]
    index = faiss.IndexFlatIP(DIM)
    index.add(np.array([unit_vector(angle) for _, _, angle in rows], dtype=np.float32))
    return ImageProductSearcher(
        index, [image for image, _, _ in rows], [product for _, product, _ in rows], initial_k=initial_k, overfetch=8
    )


def doc_texts(n_products: int = N_PRODUCTS, *, shared: tuple[int, int] | None = None) -> dict[str, str]:
    """``doc P007``-style texts, unique unless ``shared`` names two products that get the same text."""
    texts = {product_id(i): f"doc {product_id(i)}" for i in range(n_products)}
    if shared is not None:
        texts[product_id(shared[1])] = texts[product_id(shared[0])]
    return texts


class SpySearcher(ExactSearcher):
    """An :class:`ExactSearcher` that logs each call and the identity of the vector it got."""

    def __init__(self, inner: ExactSearcher, events: list[str], name: str) -> None:
        self._inner = inner
        self.events = events
        self.name = name
        self.vectors: list[np.ndarray] = []

    def search(self, query_vector: np.ndarray, *, top_k: int) -> list[Any]:
        self.events.append(f"search_{self.name}")
        self.vectors.append(query_vector)
        return self._inner.search(query_vector, top_k=top_k)


class SpyImageSearcher(ImageProductSearcher):
    def __init__(self, inner: ImageProductSearcher, events: list[str]) -> None:
        self._inner = inner
        self.events = events
        self.vectors: list[np.ndarray] = []

    def search_with_stats(self, query_vector: np.ndarray, *, top_k: int) -> Any:
        self.events.append("search_B")
        self.vectors.append(query_vector)
        return self._inner.search_with_stats(query_vector, top_k=top_k)


@dataclass
class CaptionWorld:
    pipeline: CaptionPipeline
    events: list[str]
    cache: DiskCache
    captioner: StubCaptioner
    embedder: StubEmbedder
    pro: StubRerankClient
    fast: StubRerankClient | None
    search: SpySearcher
    caching_pro: CachingRerankClient
    query: ImageQuery


def make_caption_world(
    cache: DiskCache,
    *,
    mode: CacheMode = CacheMode.WRITE_ONLY,
    with_fast: bool = False,
    unit: str = "tokens",
    shared: tuple[int, int] | None = None,
    scale: float = 1.0,
    pipeline: str = "main",
    caption: Caption | None = None,
    query_id: str = "mvr-0001",
    seed: int = SEED,
    caption_client: Any = None,
) -> CaptionWorld:
    events: list[str] = []
    captioner = StubCaptioner(events, caption=caption)
    embedder = StubEmbedder(events, scale=scale)
    pro = StubRerankClient(events, "pro", unit=unit)
    fast = StubRerankClient(events, "fast", unit=unit) if with_fast else None
    vlm_scope = CacheScope(
        "vlm", "stub", "/chat", "https://stub", "vlm-stub", {"prompt": "describe", "temperature": 0, "max_tokens": 150}
    )
    caching_captioner = caption_client or CachingCaptioner(
        captioner, cache, mode=mode, scope=vlm_scope, read_call=captioner.read_call
    )
    caching_embedder = CachingEmbedder(embedder, cache, mode=mode, scope=embed_scope(), read_call=embedder.read_call)
    caching_pro = CachingRerankClient(
        pro, cache, mode=mode, scope=rerank_scope(), pointwise=True, read_call=pro.read_call
    )
    stages: list[RerankStage] = [pro_stage(caching_pro)]
    if fast is not None:
        caching_fast = CachingRerankClient(
            fast, cache, mode=mode, scope=rerank_scope(model_id="rerank-v5.0-fast"), pointwise=True, read_call=fast.read_call
        )
        stages.append(fast_stage(caching_fast))
    search = SpySearcher(text_searcher(), events, "A")
    common: dict[str, Any] = {
        "captioner": caching_captioner,
        "embedder": caching_embedder,
        "searcher": search,
        "seed": seed,
        "top_k": TOP_K,
        "clock": TickClock(),
    }
    if pipeline == "main":
        built = CaptionPipeline.main(
            **common, rerank_stages=stages, doc_texts=doc_texts(shared=shared), billing_unit=unit
        )
    elif pipeline == "repeat":
        built = CaptionPipeline.repeat(2, **common)
    else:
        built = CaptionPipeline.a_large(**common)
    return CaptionWorld(
        built, events, cache, captioner, embedder, pro, fast, search, caching_pro,
        ImageQuery.from_bytes(query_id, IMAGE_BYTES),
    )


@dataclass
class ImageWorld:
    pipeline: ImagePipeline
    events: list[str]
    embedder: StubImageEmbedder
    b: SpyImageSearcher
    c: SpySearcher | None
    query: ImageQuery


def make_image_world(
    cache: DiskCache,
    *,
    mode: CacheMode = CacheMode.WRITE_ONLY,
    with_c: bool = True,
    scale: float = 1.0,
    query_id: str = "mvr-0001",
    seed: int = SEED,
    initial_k: int = 150,
    pipeline_id: str = "image",
    gpu: bool = False,
) -> ImageWorld:
    events: list[str] = []
    embedder: Any
    if gpu:  # an open-weight variant's connector: GPU seconds, a preprocessing time, the local_embed namespace
        from tests.unit.variant_world import GpuStubEmbedder, resolved_for

        embedder = GpuStubEmbedder(resolved_for(pipeline_id, OpenWeightVariant("m/x", None, "fp16", "pad", 224, 1), dimension=DIM), 1, events)
        scope = embedder.cache_scope()
    else:
        embedder = StubImageEmbedder(events, scale=scale)
        scope = image_scope()
    caching = CachingImageEmbedder(embedder, cache, mode=mode, scope=scope, read_call=embedder.read_call)
    b = SpyImageSearcher(image_searcher(initial_k=initial_k), events)
    c = SpySearcher(text_searcher(), events, "C") if with_c else None
    built = ImagePipeline(
        pipeline_id=pipeline_id,
        embedder=caching,
        image_searcher=b,
        text_searcher=c,
        seed=seed,
        top_k=TOP_K,
        clock=TickClock(),
    )
    return ImageWorld(built, events, embedder, b, c, ImageQuery.from_bytes(query_id, IMAGE_BYTES))


def ids(ranking: Sequence[Any]) -> list[str]:
    return [doc.doc_id for doc in ranking]


def stored_namespaces(cache: DiskCache) -> list[str]:
    return sorted({namespace for namespace, _ in cache.all_keys()})
