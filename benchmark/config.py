"""Typed, frozen config and prices loaders (DESIGN.md §9.1, §9.7, §9.6).

``load_config`` reads ``config.yaml`` and ``load_prices`` reads ``prices.yaml``. Every key of
DESIGN.md §9.7 is a typed field; an unknown or missing key, a wrong type, an out-of-range number
or an invalid enumerated value is a :class:`ConfigError` naming the dotted path of the key.

Secrets (DESIGN.md §9.1): a key whose name matches ``_SECRET_KEY_RE`` must hold a whole-value
``${VAR}`` placeholder, never a literal. The loader does not read the environment: a secret becomes a
:class:`Secret` that reads ``os.environ`` when ``value()`` is called. No other config value may use
``${VAR}``.

Imports only the standard library, yaml and ``benchmark.common``.
"""

from __future__ import annotations

import dataclasses
import datetime
import math
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeVar

import yaml

from benchmark.common.determinism import canonical_json, freeze
from benchmark.common.usage import VLM_PROVIDERS

T = TypeVar("T")

PIN_BEFORE_RUN = "PIN_BEFORE_RUN"

#: Depth of a ranked list and the k of Hit@100 and MRR@100 (DESIGN.md §6.1). ``search.top_k`` must
#: equal it; the metrics import it from here.
RANKING_DEPTH = 100

#: Whole-value ``${VAR}`` placeholder (DESIGN.md §9.1). Secrets are always their own scalar.
_ENV_PLACEHOLDER = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")

#: Keys whose values are secrets (house ``_SECRET_KEY_RE``). Inside the free-form ``extra_params``
#: a string under such a key is rejected, so no secret hides in a config value.
_SECRET_KEY_RE = re.compile(r"(api_key|token|secret|password|credential)", re.IGNORECASE)

#: The four main systems in the order of DESIGN.md §5.2; the one home of the list.
SYSTEM_IDS = ("A", "A+R", "B", "C")
#: The systems the side-by-side examples and the per-product-type breakdown show (DESIGN.md §7.1, §7.2, §10.4).
EXAMPLE_SYSTEMS = ("A", "B", "C")
#: ``system`` of the one shared image-embedding call of B and C in ``calls_{ts}.jsonl`` (DESIGN.md §10.4).
SHARED_IMAGE_CALL_SYSTEM = "B+C"
#: The stages of a system's latency breakdown in the order of DESIGN.md §5.2.
STAGE_ORDER = ("preprocess", "caption", "embed", "search", "rerank")
#: The side-by-side example buckets as (bucket ID, right system, wrong system), in processing order (DESIGN.md §7.1).
EXAMPLE_BUCKETS = (
    ("b_over_a", "B", "A"),
    ("a_over_b", "A", "B"),
    ("c_over_a", "C", "A"),
    ("a_over_c", "A", "C"),
)
A_LARGE = "a-large"
A_R_FAST = "a+r-fast"
VARIANT_IDS = (A_LARGE, A_R_FAST, "b-dinov2", "b-siglip2")
#: The variants that run a local open-weight model (DESIGN.md §4.6); the one home.
OPEN_WEIGHT_VARIANTS = ("b-dinov2", "b-siglip2")
#: The metric names of the comparison files (DESIGN.md §6.1, §6.3); the one home, shared by analyze and report.
#: The 0/1 metrics: one hit-or-miss value per query (DESIGN.md §6.1); the others are ranks or times.
HIT_METRICS = ("hit@1", "hit@5", "hit@10", "hit@100")
#: Added after the confirmatory run, so exploratory everywhere and in no family (DESIGN.md §6.5).
EXPLORATORY_ACCURACY_METRIC = "hit@10"
ACCURACY_METRICS = ("hit@1", "hit@5", EXPLORATORY_ACCURACY_METRIC, "mrr@100")
METRIC_TOTAL, METRIC_TOTAL_RETRIES, METRIC_SEARCH = "total_ms", "total_ms_incl_retries", "search_ms"
LATENCY_METRICS = (METRIC_TOTAL, METRIC_TOTAL_RETRIES, METRIC_SEARCH)
#: The metrics a pre-registered family may test (DESIGN.md §6.5), in report order.
FAMILY_METRICS = (*(m for m in ACCURACY_METRICS if m != EXPLORATORY_ACCURACY_METRIC), METRIC_TOTAL)
#: The discordance rate the MDE warning of DESIGN.md §6.7 reads; ``stats.power.discordance_rates`` must contain it.
WARN_DISCORDANCE = 0.20
DISCORDANCE_MATCH_TOL = 1e-9


class ConfigError(ValueError):
    """A malformed or incomplete config or prices file, or a missing precondition of a command."""


@dataclass(frozen=True)
class Secret:
    """A reference to a secret held in the environment: only the variable name is stored."""

    env_var: str

    def value(self) -> str:
        """Read the secret from ``os.environ`` now; ``ConfigError`` naming the variable if unset."""
        value = os.environ.get(self.env_var)
        if not value:
            raise ConfigError(f"environment variable {self.env_var!r} (${{{self.env_var}}}) is not set")
        return value

    def __repr__(self) -> str:
        return "${" + self.env_var + "}"

    __str__ = __repr__


# --- config blocks ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PathsConfig:
    data_dir: Path
    index_dir: Path
    runs_dir: Path
    cache_file: Path
    logs_dir: Path
    verify_dir: Path


@dataclass(frozen=True)
class ReservedGroups:
    warmup: int
    smoke: int


@dataclass(frozen=True)
class SpinConfig:
    yaw_min_deg: float
    yaw_max_deg: float
    phash_max_distance: int
    max_queries: int
    fetch_oversample: float


@dataclass(frozen=True)
class DatasetConfig:
    s3_base_url: str
    english_tag_preference: tuple[str, ...]
    doc_template: Path
    doc_char_cap: int
    doc_byte_cap: int
    min_image_side: int
    query_long_side: int
    original_long_side: int
    jpeg_quality: int
    reserved_groups: ReservedGroups
    min_usable_groups: int
    spin: SpinConfig


@dataclass(frozen=True)
class CatalogImages:
    full: str
    small: str


@dataclass(frozen=True)
class DefaultsConfig:
    query_set: str
    gallery: str
    catalog_images: CatalogImages


@dataclass(frozen=True)
class EmbedConfig:
    provider: str
    model_id: str
    base_url: str
    api_key: Secret
    output_dimension: int | None
    embedding_type: str
    truncate: str
    batch_size_text: int
    batch_size_image: int | None


@dataclass(frozen=True)
class RerankConfig:
    provider: str
    model_id: str
    base_url: str
    api_key: Secret
    max_tokens_per_doc: int
    query_budget_tokens: int
    billing_unit: str | None
    pointwise_tolerance: float
    pointwise_cache: bool


@dataclass(frozen=True)
class VlmConfig:
    provider: str
    model_id: str
    base_url: str
    api_key: Secret
    temperature: float | None
    max_tokens: int
    max_tokens_field: str
    extra_params: Mapping[str, Any]
    prompt_file: Path


@dataclass(frozen=True)
class ModelsConfig:
    embed: EmbedConfig
    rerank: RerankConfig
    vlm: VlmConfig


@dataclass(frozen=True)
class ALargeVariant:
    """``a-large``: ``vlm`` is the full VLM config (``models.vlm`` with the fields set on the
    variant replacing the inherited ones whole), or ``None`` while ``model_id`` is null."""

    model_id: str | None
    vlm: VlmConfig | None

    @property
    def configured(self) -> bool:
        return self.vlm is not None


@dataclass(frozen=True)
class APlusRFastVariant:
    rerank_model_id: str


@dataclass(frozen=True)
class OpenWeightVariant:
    hf_model: str
    revision: str | None
    dtype: str
    preprocess: str
    image_size: int
    batch_size: int


@dataclass(frozen=True)
class VariantsConfig:
    a_large: ALargeVariant = field(metadata={"yaml": "a-large"})
    a_r_fast: APlusRFastVariant = field(metadata={"yaml": "a+r-fast"})
    b_dinov2: OpenWeightVariant = field(metadata={"yaml": "b-dinov2"})
    b_siglip2: OpenWeightVariant = field(metadata={"yaml": "b-siglip2"})


@dataclass(frozen=True)
class HttpTimeouts:
    vlm: float
    embed: float
    rerank: float


@dataclass(frozen=True)
class IndexRateLimits:
    """Inputs per minute of one index build per index kind; ``None`` = not limited (DESIGN.md §5.5)."""

    text: float | None
    image: float | None


@dataclass(frozen=True)
class HttpConfig:
    timeout_s: HttpTimeouts
    fetch_workers: int
    max_retries: int
    backoff_base_s: float
    backoff_cap_s: float
    index_rate_limit_per_min: IndexRateLimits


@dataclass(frozen=True)
class ProxyConfig:
    layer: str | int | None
    epoch: str | int | None


@dataclass(frozen=True)
class SearchConfig:
    top_k: int
    b_initial_k: int
    overfetch: int
    faiss_threads: int


@dataclass(frozen=True)
class Variability:
    n_queries: int
    repeats: int


@dataclass(frozen=True)
class RunConfig:
    max_failure_rate: float
    variability: Variability


@dataclass(frozen=True)
class Family:
    correction: str
    metrics: tuple[str, ...]
    contrasts: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class Families:
    primary: Family
    secondary: Family


@dataclass(frozen=True)
class PowerConfig:
    alpha: float
    power: float
    discordance_rates: tuple[float, ...]
    grid_step_pp: float
    mde_warn_pp: float


@dataclass(frozen=True)
class StatsConfig:
    bootstrap_B: int
    ci_level: float
    alpha: float
    wilcoxon_zero_method: str
    wilcoxon_correction: bool
    wilcoxon_method: str
    families: Families
    confirmatory_run: str | None
    exploratory_contrasts: tuple[tuple[str, str], ...]
    power: PowerConfig


@dataclass(frozen=True)
class ReportExamples:
    """The example quotas; one field per bucket ID of ``EXAMPLE_BUCKETS`` (a test checks they agree)."""

    b_over_a: int
    a_over_b: int
    c_over_a: int
    a_over_c: int

    def quota(self, bucket: str) -> int:
        """The quota of bucket ID ``bucket``; ``ValueError`` for an unknown bucket."""
        if bucket not in {b for b, _, _ in EXAMPLE_BUCKETS}:
            raise ValueError(f"unknown example bucket {bucket!r}; expected one of {[b for b, _, _ in EXAMPLE_BUCKETS]}")
        return int(getattr(self, bucket))


@dataclass(frozen=True)
class ReportConfig:
    examples: ReportExamples
    top_product_types: int


@dataclass(frozen=True)
class Config:
    seed: int
    paths: PathsConfig
    dataset: DatasetConfig
    defaults: DefaultsConfig
    models: ModelsConfig
    variants: VariantsConfig
    http: HttpConfig
    proxy: ProxyConfig
    search: SearchConfig
    run: RunConfig
    stats: StatsConfig
    report: ReportConfig

    def snapshot(self) -> dict[str, Any]:
        """The validated config as plain JSON-ready data; secrets appear as ``${VAR}``."""
        plain = _to_plain(self)
        assert isinstance(plain, dict)
        return plain


# --- prices ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelPrice:
    unit: str | None
    input: float | None
    output: float | None
    image_input: float | None
    source: str | None
    looked_up: str | None


@dataclass(frozen=True)
class GpuPrice:
    type: str | None
    price_per_hour: float | None
    source: str | None
    looked_up: str | None


@dataclass(frozen=True)
class TrafficScenarios:
    queries_per_day: tuple[int, ...]


@dataclass(frozen=True)
class Prices:
    currency: str
    models: Mapping[str, ModelPrice]
    gpu: GpuPrice
    traffic_scenarios: TrafficScenarios


# --- parsing machinery -----------------------------------------------------------------------

_REQUIRED: Any = object()

Parser = Callable[[Any, str], T]


def _fail(path: str, message: str) -> ConfigError:
    return ConfigError(f"{path}: {message}")


class _Block:
    """A mapping being read: every key must be taken, none may be left over."""

    def __init__(self, raw: Any, path: str) -> None:
        if not isinstance(raw, Mapping):
            raise _fail(path or "config", f"expected a mapping, got {type(raw).__name__}")
        for key in raw:
            if not isinstance(key, str):
                raise _fail(path or "config", f"key {key!r} is not a string")
        self._raw: Mapping[str, Any] = raw
        self.path = path
        self._taken: set[str] = set()

    def child_path(self, key: str) -> str:
        return f"{self.path}.{key}" if self.path else key

    def has(self, key: str) -> bool:
        return key in self._raw

    def names(self) -> list[str]:
        return sorted(self._raw)

    def take(self, key: str, parse: Parser[T], default: Any = _REQUIRED) -> T:
        path = self.child_path(key)
        self._taken.add(key)
        if key not in self._raw:
            if default is _REQUIRED:
                raise ConfigError(f"missing required key {path!r}")
            return default  # type: ignore[no-any-return]
        return parse(self._raw[key], path)

    def block(self, key: str) -> _Block:
        path = self.child_path(key)
        self._taken.add(key)
        if key not in self._raw:
            raise ConfigError(f"missing required key {path!r}")
        return _Block(self._raw[key], path)

    def done(self) -> None:
        extra = sorted(set(self._raw) - self._taken)
        if extra:
            raise ConfigError(f"unknown key {self.child_path(extra[0])!r}")


def _str(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise _fail(path, f"expected a non-empty string, got {value!r}")
    if "${" in value:
        raise _fail(path, "${VAR} placeholders are allowed only for secrets (api_key)")
    return value


def _path(value: Any, path: str) -> Path:
    return Path(_str(value, path))


def _bool(value: Any, path: str) -> bool:
    if not isinstance(value, bool):
        raise _fail(path, f"expected true or false, got {value!r}")
    return value


def _int(*, ge: int | None = None, le: int | None = None) -> Parser[int]:
    def parse(value: Any, path: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise _fail(path, f"expected an integer, got {value!r}")
        if ge is not None and value < ge:
            raise _fail(path, f"must be at least {ge}, got {value}")
        if le is not None and value > le:
            raise _fail(path, f"must be at most {le}, got {value}")
        return value

    return parse


def _float(
    *,
    gt: float | None = None,
    ge: float | None = None,
    lt: float | None = None,
    le: float | None = None,
) -> Parser[float]:
    def parse(value: Any, path: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _fail(path, f"expected a number, got {value!r}")
        number = float(value)
        if (
            (gt is not None and not number > gt)
            or (ge is not None and not number >= ge)
            or (lt is not None and not number < lt)
            or (le is not None and not number <= le)
        ):
            bounds = ", ".join(
                f"{name} {bound}"
                for name, bound in (("> ", gt), (">= ", ge), ("< ", lt), ("<= ", le))
                if bound is not None
            )
            raise _fail(path, f"must be {bounds}, got {value}")
        return number

    return parse


_RUN_ID_PATTERN = re.compile(r"^\d{8}T\d{6}Z$")


def _run_id(value: Any, path: str) -> str:
    """A run ID in the format of ``benchmark.common.timestamps.TIMESTAMP_FORMAT``."""
    if not isinstance(value, str) or not _RUN_ID_PATTERN.match(value):
        raise _fail(path, f"expected a run ID such as '20261215T150512Z' or null, got {value!r}")
    return value


def _nullable(parse: Parser[T]) -> Parser[T | None]:
    def parse_nullable(value: Any, path: str) -> T | None:
        return None if value is None else parse(value, path)

    return parse_nullable


def _enum(allowed: tuple[str, ...]) -> Parser[str]:
    def parse(value: Any, path: str) -> str:
        if not isinstance(value, str) or value not in allowed:
            raise _fail(path, f"must be one of {', '.join(allowed)}; got {value!r}")
        return value

    return parse


def _str_list(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise _fail(path, "expected a non-empty list of strings")
    return tuple(_str(item, f"{path}[{idx}]") for idx, item in enumerate(value))


def _secret(value: Any, path: str) -> Secret:
    match = _ENV_PLACEHOLDER.match(value) if isinstance(value, str) else None
    if match is None:
        raise _fail(path, f"a secret must be a whole-value ${{VAR}} placeholder, not {value!r}")
    return Secret(match.group(1))


def _extra_params(value: Any, path: str) -> Mapping[str, Any]:
    """Free-form request fields (DESIGN.md §10.3): JSON-like data, with no ``${VAR}`` and no
    string under a secret-named key."""
    if not isinstance(value, Mapping):
        raise _fail(path, f"expected a mapping, got {type(value).__name__}")

    def check(node: Any, node_path: str, key: str | None) -> Any:
        if isinstance(node, Mapping):
            out = {}
            for sub_key, sub_value in node.items():
                if not isinstance(sub_key, str):
                    raise _fail(node_path, f"key {sub_key!r} is not a string")
                out[sub_key] = check(sub_value, f"{node_path}.{sub_key}", sub_key)
            return out
        if isinstance(node, list):
            return [check(item, f"{node_path}[{idx}]", key) for idx, item in enumerate(node)]
        if isinstance(node, str):
            if "${" in node:
                raise _fail(node_path, "${VAR} placeholders are allowed only for secrets (api_key)")
            if key is not None and _SECRET_KEY_RE.search(key):
                raise _fail(node_path, "secrets are not allowed inside extra_params")
            return node
        if node is None or isinstance(node, (bool, int, float)):
            return node
        raise _fail(node_path, f"unsupported value {node!r}")

    checked = check(value, path, None)
    assert isinstance(checked, dict)
    return freeze(checked)


def _proxy_id(value: Any, path: str) -> str | int:
    if isinstance(value, bool) or not isinstance(value, (str, int)) or value == "":
        raise _fail(path, f"expected a non-empty string or an integer, got {value!r}")
    if isinstance(value, str) and "${" in value:
        raise _fail(path, "${VAR} placeholders are allowed only for secrets (api_key)")
    return value


def _contrasts(value: Any, path: str) -> tuple[tuple[str, str], ...]:
    known = SYSTEM_IDS + VARIANT_IDS
    if not isinstance(value, list):
        raise _fail(path, "expected a list of [system, system] pairs")
    pairs = []
    for idx, pair in enumerate(value):
        where = f"{path}[{idx}]"
        if not isinstance(pair, list) or len(pair) != 2:
            raise _fail(where, f"expected a [system, system] pair, got {pair!r}")
        first, second = pair
        for system in pair:
            if not isinstance(system, str) or system not in known:
                raise _fail(where, f"unknown system ID {system!r}; known: {', '.join(known)}")
        if first == second:
            raise _fail(where, f"a contrast needs two different systems, got {first!r} twice")
        pairs.append((first, second))
    return tuple(pairs)


def _metrics(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not value:
        raise _fail(path, "expected a non-empty list of metrics")
    enum = _enum(FAMILY_METRICS)
    return tuple(enum(item, f"{path}[{idx}]") for idx, item in enumerate(value))


_BASIS_POINTS_PER_PP = 100
_WHOLE_BP_ABS_TOL = 1e-9  # tolerance for a step in percentage points being whole basis points


def grid_step_basis_points(grid_step_pp: float) -> int:
    """Return ``grid_step_pp`` as whole basis points (DESIGN.md §6.7, §9.7).

    The one home of the rule that ``grid_step_pp * 100`` is a whole number of at least 1; the
    config loader and the power grid both call it. Raises ``ValueError`` otherwise.
    """
    step_exact = grid_step_pp * _BASIS_POINTS_PER_PP
    step_bp = round(step_exact)
    if step_bp < 1 or not math.isclose(step_exact, step_bp, abs_tol=_WHOLE_BP_ABS_TOL):
        raise ValueError(
            f"grid_step_pp * 100 must be a whole number of basis points, got {step_exact}"
        )
    return step_bp


def _grid_step_pp(value: Any, path: str) -> float:
    step = _float(gt=0)(value, path)
    try:
        grid_step_basis_points(step)
    except ValueError as exc:
        raise _fail(path, str(exc)) from exc
    return step


def _float_list(*, gt: float, lt: float) -> Parser[tuple[float, ...]]:
    item = _float(gt=gt, lt=lt)

    def parse(value: Any, path: str) -> tuple[float, ...]:
        if not isinstance(value, list) or not value:
            raise _fail(path, "expected a non-empty list of numbers")
        return tuple(item(entry, f"{path}[{idx}]") for idx, entry in enumerate(value))

    return parse


def _discordance_rates(value: Any, path: str) -> tuple[float, ...]:
    """Rates in (0, 1) that include ``WARN_DISCORDANCE``: the 6.7 warning reads that row (DESIGN.md §6.7)."""
    rates = _float_list(gt=0, lt=1)(value, path)
    if not any(math.isclose(rate, WARN_DISCORDANCE, abs_tol=DISCORDANCE_MATCH_TOL) for rate in rates):
        raise _fail(path, f"must contain {WARN_DISCORDANCE} (the discordance rate of the minimum-detectable-difference warning)")
    return rates


def _date_or_str(value: Any, path: str) -> str:
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()
    return _str(value, path)


def _to_plain(node: Any) -> Any:
    """Dataclasses, tuples, paths and secrets as fresh plain data; secrets become ``${VAR}``."""
    if isinstance(node, Secret):
        return str(node)
    if dataclasses.is_dataclass(node) and not isinstance(node, type):
        return {
            f.metadata.get("yaml", f.name): _to_plain(getattr(node, f.name))
            for f in dataclasses.fields(node)
        }
    if isinstance(node, Path):
        return str(node)
    if isinstance(node, (list, tuple)):
        return [_to_plain(item) for item in node]
    if isinstance(node, Mapping):
        return {key: _to_plain(value) for key, value in node.items()}
    return node


def _read_yaml(path: str | Path) -> Mapping[str, Any]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        raw = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{path}: root must be a mapping, got {type(raw).__name__}")
    return raw


# --- config sections -------------------------------------------------------------------------

_VLM_PROVIDERS = (*VLM_PROVIDERS, PIN_BEFORE_RUN)
_MAX_TOKENS_FIELDS = ("max_tokens", "max_completion_tokens")
#: The ``meta.billed_units`` field of each rerank billing unit, the one home of the unit names
#: (``models.rerank.billing_unit``). ``tokens`` is confirmed (docs/data-notes.md, item 8); ``search_units`` was never billed here.
RERANK_BILLED_FIELD: Mapping[str, str] = MappingProxyType({"tokens": "input_tokens", "search_units": "search_units"})
_BILLING_UNITS = tuple(RERANK_BILLED_FIELD)
_IMAGE_RESOLUTIONS = ("small", "original")
#: The query sets (DESIGN.md §3.3, §3.4, §3.8); ``queries_<set>.csv`` and ``defaults.query_set`` use these names.
CUSTOMER_QUERY_SET = "customer"
QUERY_SETS = ("mvr", "spin", CUSTOMER_QUERY_SET)

#: VLM fields shared by ``models.vlm`` and the overridable part of ``variants.a-large``.
_VLM_OVERRIDABLE: dict[str, Parser[Any]] = {
    "provider": _enum(_VLM_PROVIDERS),
    "base_url": _str,
    "api_key": _secret,
    "temperature": _nullable(_float(ge=0)),
    "max_tokens": _int(ge=1),
    "max_tokens_field": _enum(_MAX_TOKENS_FIELDS),
    "extra_params": _extra_params,
}


def _parse_paths(b: _Block) -> PathsConfig:
    cfg = PathsConfig(
        data_dir=b.take("data_dir", _path),
        index_dir=b.take("index_dir", _path),
        runs_dir=b.take("runs_dir", _path),
        cache_file=b.take("cache_file", _path),
        logs_dir=b.take("logs_dir", _path),
        verify_dir=b.take("verify_dir", _path),
    )
    b.done()
    return cfg


def _parse_dataset(b: _Block) -> DatasetConfig:
    groups = b.block("reserved_groups")
    reserved = ReservedGroups(
        warmup=groups.take("warmup", _int(ge=1)), smoke=groups.take("smoke", _int(ge=1))
    )
    groups.done()
    spin_block = b.block("spin")
    spin = SpinConfig(
        yaw_min_deg=spin_block.take("yaw_min_deg", _float(ge=0, le=180)),
        yaw_max_deg=spin_block.take("yaw_max_deg", _float(ge=0, le=180)),
        phash_max_distance=spin_block.take("phash_max_distance", _int(ge=0)),
        max_queries=spin_block.take("max_queries", _int(ge=0)),  # 0 turns the spin set off (DESIGN.md §3.4)
        fetch_oversample=spin_block.take("fetch_oversample", _float(ge=1)),
    )
    spin_block.done()
    if spin.yaw_min_deg >= spin.yaw_max_deg:
        raise _fail(spin_block.path, "yaw_min_deg must be below yaw_max_deg")
    cfg = DatasetConfig(
        s3_base_url=b.take("s3_base_url", _str),
        english_tag_preference=b.take("english_tag_preference", _str_list),
        doc_template=b.take("doc_template", _path),
        doc_char_cap=b.take("doc_char_cap", _int(ge=1)),
        doc_byte_cap=b.take("doc_byte_cap", _int(ge=4)),
        min_image_side=b.take("min_image_side", _int(ge=1)),
        query_long_side=b.take("query_long_side", _int(ge=1)),
        original_long_side=b.take("original_long_side", _int(ge=1)),
        jpeg_quality=b.take("jpeg_quality", _int(ge=1, le=100)),
        reserved_groups=reserved,
        min_usable_groups=b.take("min_usable_groups", _int(ge=1)),
        spin=spin,
    )
    b.done()
    return cfg


def _parse_defaults(b: _Block) -> DefaultsConfig:
    images = b.block("catalog_images")
    catalog = CatalogImages(
        full=images.take("full", _enum(_IMAGE_RESOLUTIONS)),
        small=images.take("small", _enum(_IMAGE_RESOLUTIONS)),
    )
    images.done()
    cfg = DefaultsConfig(
        query_set=b.take("query_set", _enum(QUERY_SETS)),
        gallery=b.take("gallery", _enum(("full", "small"))),
        catalog_images=catalog,
    )
    b.done()
    return cfg


def _parse_embed(b: _Block) -> EmbedConfig:
    cfg = EmbedConfig(
        provider=b.take("provider", _str),
        model_id=b.take("model_id", _str),
        base_url=b.take("base_url", _str),
        api_key=b.take("api_key", _secret),
        output_dimension=b.take("output_dimension", _nullable(_int(ge=1))),
        embedding_type=b.take("embedding_type", _str),
        truncate=b.take("truncate", _enum(("NONE",))),
        batch_size_text=b.take("batch_size_text", _int(ge=1)),
        batch_size_image=b.take("batch_size_image", _nullable(_int(ge=1))),
    )
    b.done()
    return cfg


def _parse_rerank(b: _Block) -> RerankConfig:
    cfg = RerankConfig(
        provider=b.take("provider", _str),
        model_id=b.take("model_id", _str),
        base_url=b.take("base_url", _str),
        api_key=b.take("api_key", _secret),
        max_tokens_per_doc=b.take("max_tokens_per_doc", _int(ge=1)),
        query_budget_tokens=b.take("query_budget_tokens", _int(ge=0)),
        billing_unit=b.take("billing_unit", _nullable(_enum(_BILLING_UNITS))),
        pointwise_tolerance=b.take("pointwise_tolerance", _float(gt=0)),
        pointwise_cache=b.take("pointwise_cache", _bool),
    )
    b.done()
    return cfg


def _parse_vlm(b: _Block) -> VlmConfig:
    values = {name: b.take(name, parse) for name, parse in _VLM_OVERRIDABLE.items()}
    cfg = VlmConfig(
        model_id=b.take("model_id", _str),
        prompt_file=b.take("prompt_file", _path),
        **values,
    )
    b.done()
    return cfg


def _parse_a_large(b: _Block, base: VlmConfig) -> ALargeVariant:
    """Fields set here replace the inherited ``models.vlm`` field whole (DESIGN.md §10.3)."""
    model_id = b.take("model_id", _nullable(_str))
    overrides = {
        name: b.take(name, parse) for name, parse in _VLM_OVERRIDABLE.items() if b.has(name)
    }
    b.done()
    if model_id is None:
        return ALargeVariant(model_id=None, vlm=None)
    fields = {"extra_params": base.extra_params, **overrides}
    return ALargeVariant(model_id=model_id, vlm=dataclasses.replace(base, model_id=model_id, **fields))


def _parse_a_r_fast(b: _Block) -> APlusRFastVariant:
    cfg = APlusRFastVariant(rerank_model_id=b.take("rerank_model_id", _str))
    b.done()
    return cfg


def _parse_open_weight(b: _Block) -> OpenWeightVariant:
    cfg = OpenWeightVariant(
        hf_model=b.take("hf_model", _str),
        revision=b.take("revision", _nullable(_str)),
        dtype=b.take("dtype", _enum(("fp16",))),
        preprocess=b.take("preprocess", _enum(("pad",))),
        image_size=b.take("image_size", _int(ge=1)),
        batch_size=b.take("batch_size", _int(ge=1)),
    )
    b.done()
    return cfg


def _parse_http(b: _Block) -> HttpConfig:
    timeouts = b.block("timeout_s")
    timeout = HttpTimeouts(
        vlm=timeouts.take("vlm", _float(gt=0)),
        embed=timeouts.take("embed", _float(gt=0)),
        rerank=timeouts.take("rerank", _float(gt=0)),
    )
    timeouts.done()
    limits = b.block("index_rate_limit_per_min")
    index_limits = IndexRateLimits(
        text=limits.take("text", _nullable(_float(gt=0))),
        image=limits.take("image", _nullable(_float(gt=0))),
    )
    limits.done()
    cfg = HttpConfig(
        timeout_s=timeout,
        fetch_workers=b.take("fetch_workers", _int(ge=1)),
        max_retries=b.take("max_retries", _int(ge=0)),
        backoff_base_s=b.take("backoff_base_s", _float(gt=0)),
        backoff_cap_s=b.take("backoff_cap_s", _float(gt=0)),
        index_rate_limit_per_min=index_limits,
    )
    if cfg.backoff_cap_s < cfg.backoff_base_s:
        raise _fail(
            b.child_path("backoff_cap_s"),
            f"must be at least backoff_base_s ({cfg.backoff_base_s}), got {cfg.backoff_cap_s}",
        )
    b.done()
    return cfg


def _parse_proxy(b: _Block) -> ProxyConfig:
    cfg = ProxyConfig(
        layer=b.take("layer", _nullable(_proxy_id)), epoch=b.take("epoch", _nullable(_proxy_id))
    )
    b.done()
    if (cfg.layer is None) != (cfg.epoch is None):
        raise ConfigError(f"{b.child_path('layer')} and {b.child_path('epoch')} must be set together")
    return cfg


def _parse_search(b: _Block) -> SearchConfig:
    cfg = SearchConfig(
        top_k=b.take("top_k", _int(ge=RANKING_DEPTH, le=RANKING_DEPTH)),
        b_initial_k=b.take("b_initial_k", _int(ge=1)),
        overfetch=b.take("overfetch", _int(ge=1)),
        faiss_threads=b.take("faiss_threads", _int(ge=1)),
    )
    b.done()
    return cfg


def _parse_run(b: _Block) -> RunConfig:
    var = b.block("variability")
    variability = Variability(
        n_queries=var.take("n_queries", _int(ge=1)), repeats=var.take("repeats", _int(ge=1))
    )
    var.done()
    cfg = RunConfig(
        max_failure_rate=b.take("max_failure_rate", _float(ge=0, le=1)), variability=variability
    )
    b.done()
    return cfg


def _parse_family(b: _Block) -> Family:
    cfg = Family(
        correction=b.take("correction", _enum(("holm",))),
        metrics=b.take("metrics", _metrics),
        contrasts=b.take("contrasts", _contrasts),
    )
    # A duplicate or empty entry silently changes the Holm family size (DESIGN.md §6.5).
    if not cfg.contrasts:
        raise _fail(b.child_path("contrasts"), "expected a non-empty list of contrasts")
    # [B, A] and [A, B] are the same test.
    if len({frozenset(pair) for pair in cfg.contrasts}) != len(cfg.contrasts):
        raise _fail(b.child_path("contrasts"), "duplicate contrast pair")
    if len(set(cfg.metrics)) != len(cfg.metrics):
        raise _fail(b.child_path("metrics"), "duplicate metric")
    b.done()
    return cfg


def _parse_stats(b: _Block) -> StatsConfig:
    fam = b.block("families")
    families = Families(
        primary=_parse_family(fam.block("primary")),
        secondary=_parse_family(fam.block("secondary")),
    )
    fam.done()
    # A (contrast, metric) test in both families would be counted twice (DESIGN.md §6.5).
    shared = {
        (frozenset(contrast), metric)
        for contrast in families.primary.contrasts
        for metric in families.primary.metrics
    } & {
        (frozenset(contrast), metric)
        for contrast in families.secondary.contrasts
        for metric in families.secondary.metrics
    }
    if shared:
        contrast_set, metric = min(shared, key=lambda item: (sorted(item[0]), item[1]))
        first, second = sorted(contrast_set)
        raise _fail(
            fam.child_path("secondary"),
            f"overlaps stats.families.primary at ({first} vs {second}, {metric})",
        )
    pw = b.block("power")
    power = PowerConfig(
        alpha=pw.take("alpha", _float(gt=0, lt=1)),
        power=pw.take("power", _float(gt=0, lt=1)),
        discordance_rates=pw.take("discordance_rates", _discordance_rates),
        grid_step_pp=pw.take("grid_step_pp", _grid_step_pp),
        mde_warn_pp=pw.take("mde_warn_pp", _float(gt=0)),
    )
    pw.done()
    cfg = StatsConfig(
        bootstrap_B=b.take("bootstrap_B", _int(ge=1)),
        ci_level=b.take("ci_level", _float(gt=0, lt=1)),
        alpha=b.take("alpha", _float(gt=0, lt=1)),
        wilcoxon_zero_method=b.take("wilcoxon_zero_method", _enum(("wilcox", "pratt", "zsplit"))),
        wilcoxon_correction=b.take("wilcoxon_correction", _bool),
        wilcoxon_method=b.take("wilcoxon_method", _enum(("asymptotic",))),
        families=families,
        confirmatory_run=b.take("confirmatory_run", _nullable(_run_id)),
        exploratory_contrasts=b.take("exploratory_contrasts", _contrasts),
        power=power,
    )
    b.done()
    return cfg


def _parse_report(b: _Block) -> ReportConfig:
    ex = b.block("examples")
    examples = ReportExamples(**{bucket: ex.take(bucket, _int(ge=0)) for bucket, _, _ in EXAMPLE_BUCKETS})
    ex.done()
    cfg = ReportConfig(examples=examples, top_product_types=b.take("top_product_types", _int(ge=1)))
    b.done()
    return cfg


# --- prices sections -------------------------------------------------------------------------

#: The ``unit`` values of ``prices.yaml`` and the rerank ``billing_unit`` each corresponds to (DESIGN.md §9.7).
PRICE_UNIT_BILLING: Mapping[str, str] = MappingProxyType({"per_1m_tokens": "tokens", "per_1k_search_units": "search_units"})
_PRICE_UNITS = tuple(PRICE_UNIT_BILLING)
_price = _nullable(_float(ge=0))


def _parse_model_price(b: _Block) -> ModelPrice:
    cfg = ModelPrice(
        unit=b.take("unit", _nullable(_enum(_PRICE_UNITS))),
        input=b.take("input", _price),
        output=b.take("output", _price, default=None),
        image_input=b.take("image_input", _price, default=None),
        source=b.take("source", _nullable(_str)),
        looked_up=b.take("looked_up", _nullable(_date_or_str)),
    )
    b.done()
    return cfg


def _parse_gpu_price(b: _Block) -> GpuPrice:
    cfg = GpuPrice(
        type=b.take("type", _nullable(_str)),
        price_per_hour=b.take("price_per_hour", _price),
        source=b.take("source", _nullable(_str)),
        looked_up=b.take("looked_up", _nullable(_date_or_str)),
    )
    b.done()
    return cfg


# --- loaders and command helpers -------------------------------------------------------------


def load_config(path: str | Path) -> Config:
    """Load and validate ``config.yaml`` (DESIGN.md §9.7). Reads no environment variable."""
    root = _Block(_read_yaml(path), "")
    models_block = root.block("models")
    models = ModelsConfig(
        embed=_parse_embed(models_block.block("embed")),
        rerank=_parse_rerank(models_block.block("rerank")),
        vlm=_parse_vlm(models_block.block("vlm")),
    )
    models_block.done()
    variants_block = root.block("variants")
    variants = VariantsConfig(
        a_large=_parse_a_large(variants_block.block("a-large"), models.vlm),
        a_r_fast=_parse_a_r_fast(variants_block.block("a+r-fast")),
        b_dinov2=_parse_open_weight(variants_block.block("b-dinov2")),
        b_siglip2=_parse_open_weight(variants_block.block("b-siglip2")),
    )
    variants_block.done()
    config = Config(
        seed=root.take("seed", _int(ge=0)),
        paths=_parse_paths(root.block("paths")),
        dataset=_parse_dataset(root.block("dataset")),
        defaults=_parse_defaults(root.block("defaults")),
        models=models,
        variants=variants,
        http=_parse_http(root.block("http")),
        proxy=_parse_proxy(root.block("proxy")),
        search=_parse_search(root.block("search")),
        run=_parse_run(root.block("run")),
        stats=_parse_stats(root.block("stats")),
        report=_parse_report(root.block("report")),
    )
    root.done()
    return config


def load_prices(path: str | Path) -> Prices:
    """Load and validate ``prices.yaml`` (DESIGN.md §9.7); ``null`` is accepted anywhere."""
    root = _Block(_read_yaml(path), "")
    currency = root.take("currency", _enum(("USD",)))
    models_block = root.block("models")
    models = {
        model_id: _parse_model_price(models_block.block(model_id)) for model_id in models_block.names()
    }
    models_block.done()
    gpu = _parse_gpu_price(root.block("gpu"))
    traffic_block = root.block("traffic_scenarios")
    traffic = TrafficScenarios(
        queries_per_day=traffic_block.take("queries_per_day", _int_list(ge=1))
    )
    traffic_block.done()
    root.done()
    return Prices(currency=currency, models=MappingProxyType(models), gpu=gpu, traffic_scenarios=traffic)


def _int_list(*, ge: int) -> Parser[tuple[int, ...]]:
    item = _int(ge=ge)

    def parse(value: Any, path: str) -> tuple[int, ...]:
        if not isinstance(value, list) or not value:
            raise _fail(path, "expected a non-empty list of integers")
        return tuple(item(entry, f"{path}[{idx}]") for idx, entry in enumerate(value))

    return parse


def require_vlm_pinned(config: Config) -> None:
    """``ConfigError`` listing every VLM field of ``models.vlm`` still ``PIN_BEFORE_RUN``."""
    vlm = config.models.vlm
    unpinned = [
        f"models.vlm.{name}"
        for name in ("provider", "model_id", "base_url")
        if getattr(vlm, name) == PIN_BEFORE_RUN
    ]
    if unpinned:
        raise ConfigError(
            f"the VLM is not pinned: {', '.join(unpinned)} still {PIN_BEFORE_RUN} in config.yaml"
        )


def output_dimension_of(embed: EmbedConfig) -> int:
    """``models.embed.output_dimension``; ``ConfigError`` if it is null (DESIGN.md §9.6)."""
    if embed.output_dimension is None:
        raise ConfigError("models.embed.output_dimension is null; set it in config.yaml")
    return embed.output_dimension


def differing_variant_blocks(config: Config, saved_config: Mapping[str, Any], active: Sequence[str]) -> list[str]:
    """``variants.<id>`` for each active variant whose block differs from ``saved_config`` (a run config's ``config``).

    The one rule of smoke-run matching and of replay: a variant that is not active decided nothing of what ran, so its
    block may change freely (DESIGN.md §5.9, §9.6).
    """
    current = config.snapshot()["variants"]
    saved = saved_config["variants"]
    return [f"variants.{v}" for v in active if canonical_json(current[v]) != canonical_json(saved[v])]


def owning_variants(variants_snapshot: Mapping[str, Any], active: Sequence[str], hf_model: str) -> list[str]:
    """The active open-weight variants whose ``hf_model`` is ``hf_model``, in ``active`` order.

    ``variants_snapshot`` is the ``variants`` block of a config snapshot or of a run config. The one place that maps a
    recorded variant index (by its model ID) to its variant, for ``analyze`` and ``replay``.
    """
    return [v for v in active if v in OPEN_WEIGHT_VARIANTS and variants_snapshot[v]["hf_model"] == hf_model]


def open_weight_config(config: Config, variant: str) -> OpenWeightVariant:
    """The ``variants.<id>`` block of an open-weight variant; ``ValueError`` for any other ID."""
    match variant:
        case "b-dinov2":
            return config.variants.b_dinov2
        case "b-siglip2":
            return config.variants.b_siglip2
        case _:
            raise ValueError(f"{variant!r} is not an open-weight variant; expected one of {OPEN_WEIGHT_VARIANTS}")


def require_output_dimension(config: Config) -> None:
    """``ConfigError`` if ``models.embed.output_dimension`` is null (DESIGN.md §9.6)."""
    output_dimension_of(config.models.embed)


def require_prices(
    prices: Prices,
    *,
    model_ids: Iterable[str],
    generative_model_ids: Iterable[str],
    image_input_for: Iterable[str] = (),
    gpu: bool = False,
) -> None:
    """``ConfigError`` listing every missing or null price entry the caller needs (DESIGN.md §9.6).

    Each model ID in ``model_ids`` or ``generative_model_ids`` needs ``unit`` and ``input``. A
    generative model also needs ``output`` when its unit is ``per_1m_tokens`` or null (null
    could still turn out to be ``per_1m_tokens``); ``per_1k_search_units`` needs ``input``
    only. Each ID in ``image_input_for`` needs ``image_input``; ``gpu`` asks for ``gpu.type``
    and ``gpu.price_per_hour``. Pass ``generative_model_ids=()`` when no model generates text.
    """
    generative = set(generative_model_ids)
    ids = list(dict.fromkeys([*model_ids, *sorted(generative)]))
    image_ids = list(dict.fromkeys(image_input_for))
    missing: list[str] = []
    for model_id in dict.fromkeys([*ids, *image_ids]):
        entry = prices.models.get(model_id)
        if entry is None:
            missing.append(f"models.{model_id} (no entry)")
            continue
        if model_id in ids:
            if entry.unit is None:
                missing.append(f"models.{model_id}.unit")
            if entry.input is None:
                missing.append(f"models.{model_id}.input")
            if model_id in generative:
                if entry.unit in ("per_1m_tokens", None):
                    if entry.output is None:
                        missing.append(f"models.{model_id}.output")
                elif entry.unit != "per_1k_search_units":
                    raise ValueError(f"impossible price unit {entry.unit!r} for {model_id}")
        if model_id in image_ids and entry.image_input is None:
            missing.append(f"models.{model_id}.image_input")
    if gpu:
        if prices.gpu.type is None:
            missing.append("gpu.type")
        if prices.gpu.price_per_hour is None:
            missing.append("gpu.price_per_hour")
    if missing:
        raise ConfigError(f"prices.yaml is missing or null for: {', '.join(missing)}")


#: Tokens per price unit of a ``per_1m_tokens`` model and units per price unit of ``per_1k_search_units``.
_UNIT_SIZE = {"per_1m_tokens": 1_000_000.0, "per_1k_search_units": 1_000.0}


def token_price(prices: Prices, model_id: str, field: str) -> float:
    """The price of one token of ``model_id``'s ``field`` (``input``, ``output`` or ``image_input``).

    ``ConfigError`` for a model priced in another unit or a null price. Used by the budget guard and by ``analyze``.
    """
    entry = prices.models[model_id]  # require_prices has checked that the entry exists
    if entry.unit != "per_1m_tokens":
        raise ConfigError(f"prices.yaml: models.{model_id}.unit is {entry.unit!r}, expected per_1m_tokens")
    price: float | None = getattr(entry, field)
    if price is None:
        raise ConfigError(f"prices.yaml has no models.{model_id}.{field}")
    return price / _UNIT_SIZE[entry.unit]


def rerank_unit_price(billing_unit: str | None, prices: Prices, model_id: str) -> float:
    """The price of one billed unit of a reranker, which must be priced in the unit the run's ``billing_unit`` reports.

    A mismatch (tokens against search units) would misprice by a factor of 1,000 (DESIGN.md §5.4): ``ConfigError``.
    """
    entry = prices.models[model_id]
    if entry.unit is None or PRICE_UNIT_BILLING[entry.unit] != billing_unit:
        raise ConfigError(
            f"prices.yaml: models.{model_id}.unit is {entry.unit!r} but the rerank billing unit is {billing_unit!r}; "
            "the run's usage would be priced by a factor of 1,000 wrong"
        )
    if entry.input is None:
        raise ConfigError(f"prices.yaml has no models.{model_id}.input")
    return entry.input / _UNIT_SIZE[entry.unit]
