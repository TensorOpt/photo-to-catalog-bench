"""A small world for the runner tests: prepared data with queries, built indexes, a pinned config and stub clients.

No network and no paid call (DESIGN.md §9.4): every model is a stub behind the real caching decorators, so the runner
is tested through the same wiring as a real run.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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
from benchmark.common.determinism import derive_rng
from benchmark.common.models import Caption, sha512_hex
from benchmark.config import Config, load_config, load_prices
from benchmark.index import build_index, make_local_embedder, plan_build
from benchmark.io_csv import PREPARE_META_NAME, write_prepare_meta, write_queries_csv
from benchmark.runner import (
    ClientFactory,
    ModelClients,
    RunResult,
    execute,
    plan_resume,
    plan_run,
)
from tests.unit.index_world import (
    ROOT,
    FakeClock,
    build_prepared,
    image_embedder,
    product_id,
    text_embedder,
    write_index_config,
    write_prices,
)
from tests.unit.pipelines_world import (
    StubCaptioner,
    StubEmbedder,
    StubImageEmbedder,
    StubRerankClient,
    provider_error,
)
from tests.unit.test_cache import embed_scope, image_scope, rerank_scope
from tests.unit.variant_world import GPU_PRICES_YAML, Loader

DIM = 4
N_PRODUCTS = 8
LARGE_MODEL = "vlm-large-stub"
FAST_MODEL = "rerank-v5.0-fast"
ENVIRONMENT: dict[str, Any] = {
    "git_commit": "0123abcd",
    "host": {"platform": "test-os", "machine": "x86_64"},
    "gpu": None,
    "library_versions": {"python": "3.11", "numpy": "1"},
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run_config_of(run_dir: Path) -> dict[str, Any]:
    (path,) = run_dir.glob("run_config_*.json")
    return json.loads(path.read_text(encoding="utf-8"))


def artifact_names(run_dir: Path) -> set[str]:
    return {path.name.rsplit("_", 1)[0] if path.name != "progress.jsonl" else path.name for path in run_dir.iterdir()}


RUN_PRICES = """\
currency: USD
models:
  embed-v5.0-pro: {unit: per_1m_tokens, input: 2.0, image_input: 4.0, source: x, looked_up: 2026-12-14}
  vlm-stub: {unit: per_1m_tokens, input: 3.0, output: 15.0, source: x, looked_up: 2026-12-14}
  vlm-large-stub: {unit: per_1m_tokens, input: 10.0, output: 50.0, source: x, looked_up: 2026-12-14}
  rerank-v5.0-pro: {unit: per_1m_tokens, input: 1.0, source: x, looked_up: 2026-12-14}
  rerank-v5.0-fast: {unit: per_1m_tokens, input: 0.5, source: x, looked_up: 2026-12-14}
gpu: {type: null, price_per_hour: null, source: null, looked_up: null}
traffic_scenarios: {queries_per_day: [1000]}
"""


GPU_RUN_PRICES = RUN_PRICES.replace(
    "gpu: {type: null, price_per_hour: null, source: null, looked_up: null}",
    "gpu: {type: nvidia-l4, price_per_hour: 3.6, source: x, looked_up: 2026-12-14}",
)


def write_run_prices(root: Path, text: str = RUN_PRICES) -> Path:
    """``prices.yaml`` pricing every model of the stub run (the usage of one stub query costs 0.008422 per query)."""
    return write_prices(root, text)


class Killed(BaseException):
    """A process kill in the middle of a query: not an ``Exception``, so no handler of the run swallows it."""


def environment() -> dict[str, Any]:
    return dict(ENVIRONMENT)


def query_image(query_id: str) -> bytes:
    return b"QUERY:" + query_id.encode()


def query_ids(prefix: str, n: int) -> list[str]:
    return [f"{prefix}-{i:016x}" for i in range(n)]


def doc_text(index: int) -> str:
    """``doc P003``: the stub rerank scorer reads the number at the end, so a later product scores higher."""
    return f"doc P{index:03d}"


def write_queries(
    prepared: Path,
    query_set: str,
    *,
    measured: Sequence[str],
    warmup: Sequence[str] = (),
    smoke: Sequence[str] = (),
) -> None:
    """``queries_<set>.csv`` and the query JPEGs (stand-ins) of the given IDs; spin rows carry a frame, MVR a view."""
    rows = []
    for role, ids in (("measured", measured), ("warmup", warmup), ("smoke", smoke)):
        for index, query_id in enumerate(ids):
            data = query_image(query_id)
            relative = f"queries/{query_set}/{query_id}.jpg"
            (prepared / relative).parent.mkdir(parents=True, exist_ok=True)
            (prepared / relative).write_bytes(data)
            rows.append(
                {
                    "query_id": query_id, "group_id": f"G-{query_id}", "product_id": product_id(index % N_PRODUCTS),
                    "role": role, "source_path": "x", "view_id": "v1" if query_set == "mvr" else None, "env_map": None,
                    "frame_index": 6 if query_set == "spin" else None, "yaw_deg": None, "query_path": relative,
                    "width": 640 + index, "height": 480, "bytes": len(data), "sha512": sha512_hex(data),
                }
            )  # fmt: skip
    write_queries_csv(rows, query_set, prepared)


def pinned_config(
    root: Path, *, large: bool = True, billing_unit: str = "tokens", pin_vlm: bool = True, warmup: int = 20, smoke: int = 20
) -> Config:
    """The repository config on ``root``, with a pinned VLM, a billing unit, a dimension and (optionally) ``a-large``."""
    path = write_index_config(root)
    text = path.read_text()
    if pin_vlm:
        for key, value in (("provider", "openai"), ("model_id", "vlm-stub"), ("base_url", "https://vlm.example.test")):
            text, count = re.subn(rf"^(    {key}: )PIN_BEFORE_RUN", rf"\g<1>{value}", text, count=1, flags=re.MULTILINE)
            assert count == 1, key
    text = text.replace("prompt_file: prompts/caption_v1.txt", f"prompt_file: {ROOT / 'prompts' / 'caption_v1.txt'}")
    text = text.replace("reserved_groups: {warmup: 20, smoke: 20}", f"reserved_groups: {{warmup: {warmup}, smoke: {smoke}}}")
    text = text.replace("billing_unit: null", f"billing_unit: {billing_unit}")
    if large:
        text = text.replace("a-large:   {model_id: null}", f"a-large:   {{model_id: {LARGE_MODEL}}}")
    path.write_text(text)
    return load_config(path)


class ActionCaptioner(StubCaptioner):
    """A VLM stub whose behaviour depends on the query image: ``plan[image bytes]`` is a set of action names.

    ``fail`` and ``fail500`` (HTTP 503 or 500 after all retries), ``empty_output`` (a stop at ``max_tokens`` without text), ``refuse``
    (a refusal result), ``empty`` (an empty caption with a normal stop, flagged refused), ``kill`` (a process kill),
    ``hit`` and ``miss`` (the proxy's ``X-Cache``), ``fresh`` (a new connection), ``retry`` (success on attempt 2).
    The image-embedding stub reads the same plan for ``fail_image``, ``kill``, ``hit``, ``miss`` and ``fresh``.
    """

    def __init__(self, events: list[str], plan: Mapping[bytes, set[str]]) -> None:
        super().__init__(events)
        self.plan = plan
        self.calls = 0

    def caption(self, image_bytes: bytes) -> Caption:
        self.calls += 1
        actions = self.plan.get(image_bytes, set())
        if "kill" in actions:
            raise Killed()
        if "fail" in actions or "fail500" in actions:
            self.events.append("vlm")
            raise provider_error("http_500" if "fail500" in actions else "http_503")
        if "empty_output" in actions:
            self.events.append("vlm")
            raise provider_error("empty_output", attempts=1)
        if "refuse" in actions:
            self.caption_to_return = Caption("", False, True, "content_filter", input_tokens=1200, output_tokens=0, image_tokens=1100)
        elif "empty" in actions:
            self.caption_to_return = Caption("", False, True, "stop", input_tokens=1200, output_tokens=0, image_tokens=1100)
        else:
            self.caption_to_return = Caption("a red wooden chair", False, False, "stop", input_tokens=1200, output_tokens=40, image_tokens=1100)
        self.attempts = 2 if "retry" in actions else 1
        result = super().caption(image_bytes)
        _decorate(self, actions)
        return result


class ActionImageEmbedder(StubImageEmbedder):
    """An image-embedding stub with the same plan: ``fail_image``, ``kill``, ``hit``, ``miss``, ``fresh``."""

    def __init__(self, events: list[str], plan: Mapping[bytes, set[str]]) -> None:
        super().__init__(events)
        self.plan = plan

    def embed_image_queries(self, images: Any) -> list[list[float]]:
        actions = self.plan.get(images[0], set())
        if "kill" in actions:
            raise Killed()
        if "fail_image" in actions:
            self.events.append("embed_image")
            raise provider_error("http_503")
        vectors = super().embed_image_queries(images)
        _decorate(self, actions)
        return vectors


def _decorate(stub: Any, actions: set[str]) -> None:
    """Replace the record of the stub's last call with the proxy status and connection of ``actions``."""
    record = stub._meta.record
    if "hit" in actions:
        record = dataclasses.replace(record, cache_status="HIT")
    if "miss" in actions:
        record = dataclasses.replace(record, cache_status="MISS")
    if "fresh" in actions:
        record = dataclasses.replace(record, connection_reused=False)
    stub._meta = CallMeta(record, stub._meta.model_id_returned)


@dataclass
class Stubs:
    """Every stub model of a run and the factory that decorates them; ``modes`` records the cache mode asked for."""

    events: list[str] = field(default_factory=list)
    plan: dict[bytes, set[str]] = field(default_factory=dict)
    modes: list[CacheMode] = field(default_factory=list)
    with_fast: bool = True
    unit: str = "tokens"

    def __post_init__(self) -> None:
        self.captioner = ActionCaptioner(self.events, self.plan)
        self.large = ActionCaptioner(self.events, {})
        self.embedder = StubEmbedder(self.events)
        self.image_embedder = ActionImageEmbedder(self.events, self.plan)
        self.pro = StubRerankClient(self.events, "pro", unit=self.unit)
        self.fast = StubRerankClient(self.events, "fast", unit=self.unit)

    def act_on(self, query_id: str, *actions: str) -> None:
        self.plan[query_image(query_id)] = set(actions)

    def factory(self, cache: DiskCache, mode: CacheMode) -> ModelClients:
        self.modes.append(mode)

        def vlm_scope(model_id: str) -> CacheScope:
            return CacheScope(
                "vlm", "stub", "/chat", "https://stub", model_id, {"prompt": "describe", "temperature": 0, "max_tokens": 150}
            )

        return ModelClients(
            captioner=CachingCaptioner(self.captioner, cache, mode=mode, scope=vlm_scope("vlm-stub"), read_call=self.captioner.read_call),
            text_embedder=CachingEmbedder(self.embedder, cache, mode=mode, scope=embed_scope(), read_call=self.embedder.read_call),
            image_embedder=CachingImageEmbedder(
                self.image_embedder, cache, mode=mode, scope=image_scope(), read_call=self.image_embedder.read_call
            ),
            rerank_pro=CachingRerankClient(self.pro, cache, mode=mode, scope=rerank_scope(), pointwise=True, read_call=self.pro.read_call),
            rerank_fast=CachingRerankClient(
                self.fast, cache, mode=mode, scope=rerank_scope(model_id=FAST_MODEL), pointwise=True, read_call=self.fast.read_call
            )
            if self.with_fast
            else None,
            captioner_large=CachingCaptioner(
                self.large, cache, mode=mode, scope=vlm_scope(LARGE_MODEL), read_call=self.large.read_call
            ),
            repeat_captioner=lambda repeat: CachingCaptioner(
                self.captioner, cache, mode=mode, scope=vlm_scope("vlm-stub"), repeat_index=repeat, read_call=self.captioner.read_call
            ),
        )


@dataclass
class RunWorld:
    root: Path
    config: Config
    prepared: Path
    stubs: Stubs
    clock: FakeClock
    measured: list[str]
    warmup: list[str]
    smoke: list[str]
    loader: Loader = field(default_factory=Loader)

    @property
    def run_order(self) -> list[str]:
        """The measured queries in the order a run executes them: the seeded permutation of the sorted IDs (DESIGN.md §5.3)."""
        ids = sorted(self.measured)
        return [ids[int(i)] for i in derive_rng(self.config.seed, "query_order", "mvr").permutation(len(ids))]

    @property
    def make_clients(self) -> ClientFactory:
        return self.stubs.factory

    @property
    def runs(self) -> list[Path]:
        runs_dir = self.config.paths.runs_dir
        return sorted(runs_dir.iterdir()) if runs_dir.exists() else []

    def run(
        self,
        *,
        variants: tuple[str, ...] = (),
        query_set: str = "mvr",
        gallery: str = "full",
        smoke: bool = False,
        config: Config | None = None,
        make_clients: ClientFactory | None = None,
    ) -> RunResult:
        plan = plan_run(
            config or self.config, smoke=smoke, query_set=query_set, gallery=gallery, variants=variants, load=self.loader
        )
        return execute(plan, make_clients=make_clients or self.make_clients, now=self.clock, environment=environment)

    def resume(
        self, run_id: str, *, config: Config | None = None, make_clients: ClientFactory | None = None
    ) -> RunResult:
        plan = plan_resume(config or self.config, run_id, load=self.loader)
        return execute(plan, make_clients=make_clients or self.make_clients, now=self.clock, environment=environment)

    def only_run(self) -> Path:
        (run_dir,) = self.runs
        return run_dir


def build_run_world(
    root: Path,
    *,
    n_measured: int = 6,
    n_warmup: int = 3,
    n_smoke: int = 2,
    large: bool = True,
    with_spin: bool = False,
    pin_vlm: bool = True,
    billing_unit: str = "tokens",
    stubs: Stubs | None = None,
    n_products: int = N_PRODUCTS,
    texts: Mapping[str, str] | None = None,
    variant_indexes: Sequence[str] = (),
    variant_dimension: int = DIM,
) -> RunWorld:
    """Prepared data with queries and doc texts the stub reranker reads, full-gallery text and image indexes, config."""
    texts = {product_id(i): doc_text(i) for i in range(n_products)} | dict(texts or {})
    prepared = build_prepared(root, n_products=n_products, texts=texts)
    meta = json.loads((prepared / PREPARE_META_NAME).read_text())
    write_prepare_meta({**meta, "source_checksums": {"abo-listings.tar": "f" * 64}}, prepared)
    measured, warmup, smoke = query_ids("mvr", n_measured), query_ids("mvw", n_warmup), query_ids("mvs", n_smoke)
    write_queries(prepared, "mvr", measured=measured, warmup=warmup, smoke=smoke)
    if with_spin:
        write_queries(prepared, "spin", measured=query_ids("spin", n_measured))
    config = pinned_config(root, large=large, billing_unit=billing_unit, pin_vlm=pin_vlm, warmup=n_warmup, smoke=n_smoke)
    write_prices(root)
    prices = load_prices(root / "prices.yaml")
    index_cache = DiskCache(root / "index_cache.sqlite")
    try:
        for index, make in (("text", text_embedder), ("image", image_embedder)):
            plan = plan_build(config, prices, index=index, gallery="full")
            build_index(plan, make(index_cache)[0], confirm_cost=True, clock=FakeClock())
        build_loader = Loader(dimension=variant_dimension)
        gpu_prices = load_prices(write_prices(root, GPU_PRICES_YAML))
        for variant in variant_indexes:  # the variants' image indexes, built through the stub GPU embedder
            plan = plan_build(config, gpu_prices, index="image", gallery="full", variant=variant, load=build_loader)
            assert plan.variant is not None
            build_index(plan, make_local_embedder(config, index_cache, plan.variant), confirm_cost=True, clock=FakeClock())
    finally:
        index_cache.close()
    write_prices(root)
    return RunWorld(root, config, prepared, stubs or Stubs(), FakeClock(), measured, warmup, smoke, Loader(dimension=variant_dimension))
