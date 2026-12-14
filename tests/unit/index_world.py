"""A tiny prepared tree, config, prices and stub embedders for the index tests (no network, DESIGN.md §9.4)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from benchmark.common.cache import (
    CacheMode,
    CachingEmbedder,
    CachingImageEmbedder,
    CallMeta,
    DiskCache,
)
from benchmark.common.models import CallRecord, FailedAttempt, Product, sha512_hex
from benchmark.config import Config, Prices, load_config, load_prices
from benchmark.index import BoundEmbedder, bind_embedder
from benchmark.io_csv import (
    write_catalog_images_csv,
    write_prepare_meta,
    write_products_jsonl,
)
from benchmark.providers.inference import ProviderError
from tests.fixture_files import dump_yaml, fixture_config_raw, set_path
from tests.unit.test_cache import (
    StubEmbedder,
    StubImageEmbedder,
    call_meta,
    embed_scope,
    image_scope,
)

ROOT = Path(__file__).resolve().parents[2]
DIM = 4
BATCH = 3
SEED = 20261212

PRICES_YAML = """\
currency: USD
models:
  embed-v5.0-pro: {unit: per_1m_tokens, input: 2.0, image_input: 4.0, source: x, looked_up: 2026-12-14}
gpu: {type: null, price_per_hour: null, source: null, looked_up: null}
traffic_scenarios: {queries_per_day: [1000]}
"""


def product_id(index: int) -> str:
    return f"P{index:03d}@amazon.com"


def image_bytes(image_id: str) -> bytes:
    return b"IMG:" + image_id.encode()


def build_prepared(
    root: Path,
    *,
    n_products: int = 8,
    texts: Mapping[str, str] | None = None,
    shared_image: bool = False,
    original: bool = False,
    n_small_mvr: int = 4,
    doc_char_cap: int = 2000,
    doc_byte_cap: int = 4096,
    salt: str = "",
) -> Path:
    """``root/prepared`` with ``n_products`` products, two images each, and the finished-prepare record.

    The first ``n_small_mvr`` products are in ``small-mvr``. ``texts`` overrides the ``doc_text`` of products;
    ``shared_image`` makes product 1 list the first image of product 0 as well (one image, two products);
    ``salt`` changes every ``doc_text`` and image, as a prepare with another seed would; ``original`` adds
    ``original`` rows.
    """
    prepared = root / "prepared"
    prepared.mkdir(parents=True, exist_ok=True)
    products: list[Product] = []
    rows: list[dict[str, Any]] = []
    for i in range(n_products):
        pid = product_id(i)
        ids = [f"img{i}a{salt}", f"img{i}b{salt}"]
        if shared_image and i == 1:
            ids = [f"img0a{salt}", *ids]
        products.append(
            Product(
                product_id=pid,
                group_id=f"G{i // 2:03d}",
                small_galleries=("small-mvr",) if i < n_small_mvr else (),
                item_name=f"item {i}",
                product_type=None,
                doc_text=(texts or {}).get(pid, f"document {i}{salt}"),
                doc_capped=False,
                lang_tags={},
                image_ids=tuple(ids),
            )
        )
        for image_id in ids:
            for resolution, directory in (("small", "catalog_small"), ("original", "catalog_512")):
                if resolution == "original" and not original:
                    continue
                data = image_bytes(image_id) + (b"/512" if resolution == "original" else b"")
                relative = f"{directory}/{image_id}.jpg"
                (prepared / directory).mkdir(exist_ok=True)
                (prepared / relative).write_bytes(data)
                rows.append(
                    {
                        "image_id": image_id, "product_id": pid, "resolution": resolution, "path": relative,
                        "width": 8, "height": 8, "bytes": len(data), "sha512": sha512_hex(data),
                    }
                )  # fmt: skip
    write_products_jsonl(products, prepared)
    write_catalog_images_csv(rows, prepared)
    write_prepare_meta(
        {"seed": 1, "settings": {"doc_char_cap": doc_char_cap, "doc_byte_cap": doc_byte_cap}, "max_doc_text_bytes": 40},
        prepared,
    )
    return prepared


def write_index_config(
    root: Path,
    *,
    dimension: int | None = DIM,
    batch_image: int | None = BATCH,
    rate_limit_per_min: tuple[float | None, float | None] = (None, None),
) -> Path:
    """The test config (``tests/fixture_files.py``) with every directory below ``root`` and the settings an index
    build needs."""
    raw = fixture_config_raw()
    values: dict[str, Any] = {
        "paths.data_dir": str(root),
        "paths.index_dir": str(root / "indexes"),
        "paths.runs_dir": str(root / "runs"),
        "paths.cache_file": str(root / "cache" / "cache.sqlite"),
        "paths.logs_dir": str(root / "logs"),
        "paths.verify_dir": str(root / "verify"),
        "dataset.doc_template": str(ROOT / "config" / "doc_template.txt"),
        "models.embed.output_dimension": dimension,
        "models.embed.batch_size_text": BATCH,
        "models.embed.batch_size_image": batch_image,
        "http.index_rate_limit_per_min": {"text": rate_limit_per_min[0], "image": rate_limit_per_min[1]},
    }
    for dotted, value in values.items():
        set_path(raw, dotted, value)
    path = root / "config.yaml"
    path.write_text(dump_yaml(raw))
    return path


def write_prices(root: Path, text: str = PRICES_YAML) -> Path:
    path = root / "prices.yaml"
    path.write_text(text)
    return path


def load_world_config(root: Path, **kwargs: Any) -> Config:
    return load_config(write_index_config(root, **kwargs))


def load_world_prices(root: Path, text: str = PRICES_YAML) -> Prices:
    return load_prices(write_prices(root, text))


class FakeClock:
    """A UTC clock that only moves when a stub call advances it."""

    def __init__(self) -> None:
        self.now = datetime(2026, 12, 14, 10, 22, 29, 112000, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


def bad_request() -> ProviderError:
    """A non-retryable provider failure (HTTP 400) with its call record."""
    record = CallRecord(
        attempts=1,
        failed_attempts=(FailedAttempt(1, "http_400", 400, 3.0),),
        ms=None,
        ms_incl_retries=3.0,
        usage=None,
        connection_reused=None,
        stale_reconnects=0,
        error_code="http_400",
        cache_status=None,
    )
    return ProviderError("cohere", 400, "https://api.cohere.com/v2/embed", "bad request", error_code="http_400", record=record)


class _Behaviour:
    """What a stub does on its n-th call: take ``seconds`` on the clock and optionally fail."""

    clock: FakeClock | None
    seconds: float
    fail_on_call: int | None
    n_calls_made: int

    def _before_call(self) -> bool:
        """Advance the clock; return whether this call must fail."""
        self.n_calls_made += 1
        if self.clock is not None:
            self.clock.advance(self.seconds)
        return self.fail_on_call == self.n_calls_made


class TextStub(_Behaviour, StubEmbedder):
    def __init__(
        self, *, batch_limit: int = BATCH, clock: FakeClock | None = None, seconds: float = 0.0, fail_on_call: int | None = None
    ) -> None:
        StubEmbedder.__init__(self, dim=DIM, batch_limit=batch_limit)
        self.clock, self.seconds, self.fail_on_call, self.n_calls_made = clock, seconds, fail_on_call, 0

    def _embed(self, texts: Sequence[str], kind: str) -> list[list[float]]:
        if self._before_call():
            self.sent.append(list(texts))
            raise bad_request()
        return super()._embed(texts, kind)


class ImageStub(_Behaviour, StubImageEmbedder):
    def __init__(
        self, *, batch_limit: int = BATCH, clock: FakeClock | None = None, seconds: float = 0.0, fail_on_call: int | None = None
    ) -> None:
        StubImageEmbedder.__init__(self, dim=DIM, batch_limit=batch_limit)
        self.clock, self.seconds, self.fail_on_call, self.n_calls_made = clock, seconds, fail_on_call, 0

    def _embed(self, images: Sequence[bytes], kind: str) -> list[list[float]]:
        if self._before_call():
            self.sent.append((kind, list(images)))
            raise bad_request()
        return super()._embed(images, kind)


def with_failed_attempt(inner: TextStub | ImageStub) -> Callable[[], CallMeta]:
    """A ``read_call`` whose record says the request succeeded on its second attempt, after one HTTP 503."""

    def read() -> CallMeta:
        meta = call_meta(inner.last_usage)
        record = CallRecord(
            attempts=2,
            failed_attempts=(FailedAttempt(1, "http_503", 503, 5.0),),
            ms=meta.record.ms,
            ms_incl_retries=meta.record.ms_incl_retries + 5.0,
            usage=meta.record.usage,
            connection_reused=True,
            stale_reconnects=0,
            error_code=None,
            cache_status=None,
        )
        return CallMeta(record, meta.model_id_returned)

    return read


def text_embedder(
    cache: DiskCache,
    *,
    mode: CacheMode = CacheMode.READ_WRITE,
    retried: bool = False,
    **stub_options: Any,
) -> tuple[BoundEmbedder, TextStub]:
    inner = TextStub(**stub_options)
    read = with_failed_attempt(inner) if retried else (lambda: call_meta(inner.last_usage))
    caching = CachingEmbedder(inner, cache, mode=mode, scope=embed_scope(), read_call=read)
    return bind_embedder("text", caching), inner


def image_embedder(
    cache: DiskCache,
    *,
    mode: CacheMode = CacheMode.READ_WRITE,
    **stub_options: Any,
) -> tuple[BoundEmbedder, ImageStub]:
    inner = ImageStub(**stub_options)
    caching = CachingImageEmbedder(inner, cache, mode=mode, scope=image_scope(), read_call=lambda: call_meta(inner.last_usage))
    return bind_embedder("image", caching), inner
