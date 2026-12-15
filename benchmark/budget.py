"""The budget guard of ``bench run`` (DESIGN.md §9.6): prices first, then an estimate from a smoke run.

Nothing here calls a model. :func:`require_run_prices` stops a run whose models have no price. :func:`find_smoke_run`
picks the smoke run an estimate is read from (the one named with ``--estimate-from``, or the most recent materialised
one with ``estimate_eligible: true`` that matches the current config) and :func:`estimate_cost` prices the average
usage per query of that smoke run over the queries the run is about to make, warm-up included.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from benchmark.chains import chain_of
from benchmark.common.logging_setup import get_logger
from benchmark.common.usage import SECONDS_PER_HOUR
from benchmark.config import (
    A_LARGE,
    A_R_FAST,
    OPEN_WEIGHT_VARIANTS,
    Config,
    ConfigError,
    Prices,
    require_prices,
    rerank_unit_price,
)
from benchmark.io_csv import RUN_MODE_SMOKE, find_artifact, find_run_config
from benchmark.pipelines import SEARCH_UNIT_BLOCK_DOCUMENTS
from benchmark.pricing import (
    EMBED,
    RERANK,
    VLM_INPUT,
    VLM_OUTPUT,
    PricedModels,
    components,
    distinct_components,
    gpu_seconds_column,
)

logger = get_logger(__name__)

#: ``dataset`` settings that shape the query images and the documents, hence the usage per query (DESIGN.md §9.6).
_USAGE_DATASET_KEYS = ("query_long_side", "jpeg_quality", "doc_char_cap", "doc_byte_cap")


def priced_models(config: Config, variants: Sequence[str]) -> PricedModels:
    """The models a run of ``variants`` bills, from the current config."""
    large_vlm_id = None
    if A_LARGE in variants:
        large = config.variants.a_large.vlm
        assert large is not None, "check_variants refuses a-large without a model before any run"
        large_vlm_id = large.model_id
    return PricedModels(
        embed_id=config.models.embed.model_id,
        rerank_id=config.models.rerank.model_id,
        vlm_id=config.models.vlm.model_id,
        large_vlm_id=large_vlm_id,
        fast_rerank_id=config.variants.a_r_fast.rerank_model_id if A_R_FAST in variants else None,
        billing_unit=config.models.rerank.billing_unit,
    )


#: What a budget line is called in the log, by (system, component); the column and price come from :mod:`benchmark.pricing`.
_LABEL_WORDS = {VLM_INPUT: "vlm input", VLM_OUTPUT: "vlm output", EMBED: "caption embedding", RERANK: "rerank"}


def _label(system: str, component: str) -> str:
    if system == "B":
        return "query image embedding"  # B's only component; C shares its call
    words = _LABEL_WORDS[component]
    return words if system in ("A", "A+R") else f"{system} {words}"


def require_run_prices(config: Config, prices: Prices, variants: Sequence[str]) -> None:
    """``ConfigError`` listing every price a run of ``variants`` needs and ``prices.yaml`` lacks (DESIGN.md §9.6).

    The embedding model (text price, and ``image_input``: B and C embed the query image), the pinned VLM, the
    reranker, and the API-based variant models: ``a-large``'s VLM and the Fast reranker. The open-weight variants are
    priced from ``prices.yaml -> gpu`` (``type`` and ``price_per_hour``), not under ``models``.
    """
    models = priced_models(config, variants)
    require_prices(
        prices,
        model_ids=[models.embed_id, *models.rerank_ids],
        generative_model_ids=models.vlm_ids,
        image_input_for=[models.embed_id],
        gpu=any(variant in OPEN_WEIGHT_VARIANTS for variant in variants),
    )


# --- the smoke run to estimate from --------------------------------------------------------------


def _differences(
    config: Config, variants: Sequence[str], stored: Mapping[str, Any], prompt_sha256: str, devices: Mapping[str, str]
) -> list[str]:
    """What differs between the current config and a smoke run's ``run_config_{ts}.json``, for the usage per query.

    The whole ``models`` block and the blocks of the active variants (an inactive variant may change freely), the
    active variants themselves, the device each open-weight variant ran on (``resolved_models.<id>.device``: GPU seconds
    differ between devices), the prompt hash, the query-image preprocessing and the document caps. Query set and
    gallery are not compared: neither changes the cost of a query (DESIGN.md §9.6).
    """
    current = json.loads(json.dumps(config.snapshot()))
    saved = stored["config"]
    found = []
    if current["models"] != saved["models"]:
        found.append("models")
    found.extend(f"variants.{v}" for v in variants if current["variants"][v] != saved["variants"][v])
    if list(stored["variants"]) != list(variants):
        found.append("active variants")
    for variant in (v for v in variants if v in OPEN_WEIGHT_VARIANTS):
        if variant not in devices:
            raise ValueError(f"the device of {variant} is needed to match a smoke run (DESIGN.md §9.6)")
        if stored.get("resolved_models", {}).get(variant, {}).get("device") != devices[variant]:
            found.append(f"resolved_models.{variant}.device")
    if stored["prompt"]["sha256"] != prompt_sha256:
        found.append("prompt")
    found.extend(f"dataset.{k}" for k in _USAGE_DATASET_KEYS if current["dataset"][k] != saved["dataset"][k])
    return found


def _read_run_config(run_dir: Path) -> dict[str, Any] | None:
    """The ``run_config_{ts}.json`` of ``run_dir``, or ``None`` for a directory that is not a readable run."""
    try:
        path, _ = find_run_config(run_dir)
    except FileNotFoundError as exc:
        logger.debug("%s: not a run", exc)
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.warning("%s is not valid JSON (%s): skipped when looking for a smoke run", path, exc)
        return None
    return loaded if isinstance(loaded, dict) else None


def _not_usable(stored: Mapping[str, Any]) -> str | None:
    """Why a run cannot feed an estimate, or ``None`` when it can (a materialised, eligible smoke run)."""
    if stored.get("run_mode") != RUN_MODE_SMOKE or stored.get("is_smoke") is not True:
        return "it is not a smoke run"
    if stored.get("materialized") is not True:
        return "it is not materialised"
    if stored.get("estimate_eligible") is not True:
        return "it is not estimate-eligible (a call failed, or every query was refused)"
    return None


def find_smoke_run(
    config: Config,
    variants: Sequence[str],
    prompt_sha256: str,
    *,
    devices: Mapping[str, str] = MappingProxyType({}),
    estimate_from: str | None = None,
) -> Path:
    """The run directory of the smoke run the estimate is read from (DESIGN.md §9.6).

    ``estimate_from`` names it; it must still be materialised, estimate-eligible and match the current config (a
    smoke run of other models or prompts would misprice the run). ``devices`` maps each active open-weight variant to
    the device its model was loaded on; a smoke run matches only if its variants ran on the same ones. Without it, the most recent smoke run that is
    materialised, ``estimate_eligible: true`` and matching. ``ConfigError`` when none is usable, asking for
    ``bench run --smoke`` first.
    """
    runs_dir = config.paths.runs_dir
    if estimate_from is not None:
        run_dir = runs_dir / estimate_from
        stored = _read_run_config(run_dir) if run_dir.is_dir() else None
        if stored is None:
            raise ConfigError(f"--estimate-from {estimate_from}: there is no run with that ID in {runs_dir}")
        if (reason := _not_usable(stored)) is not None:
            raise ConfigError(f"--estimate-from {estimate_from} cannot feed an estimate: {reason}")
        if differing := _differences(config, variants, stored, prompt_sha256, devices):
            raise ConfigError(
                f"--estimate-from {estimate_from} does not match the current config in: {', '.join(differing)}; "
                "run `bench run --smoke` again"
            )
        return run_dir
    for run_dir in sorted((p for p in runs_dir.iterdir() if p.is_dir()), reverse=True) if runs_dir.is_dir() else []:
        stored = _read_run_config(run_dir)
        if stored is None or _not_usable(stored) is not None:
            continue
        if not _differences(config, variants, stored, prompt_sha256, devices):
            return run_dir
    raise ConfigError(
        f"no materialised smoke run in {runs_dir} matches the current config and the active variants "
        f"{list(variants)} and is estimate-eligible: run `bench run --smoke` first"
    )


# --- the estimate --------------------------------------------------------------------------------


@dataclass(frozen=True)
class CostEstimate:
    """The estimated cost of a run: ``per_query`` prices each component's average usage, ``total`` covers
    ``n_queries`` queries to run plus ``n_warmup`` warm-up queries, each through every active pipeline."""

    source_run_id: str
    currency: str
    n_queries: int
    n_warmup: int
    per_query: Mapping[str, float]
    per_query_total: float
    total: float
    source_kind: str = "smoke run"
    unit: str = "queries"

    def describe(self) -> str:
        """A multi-line text for the log: the components, the sum per query and the total."""
        lines = [f"estimated cost, from {self.source_kind} {self.source_run_id}:"]
        lines += [f"  {name}: {value:.6f} {self.currency} per query" for name, value in self.per_query.items()]
        lines.append(
            f"  all calls: {self.per_query_total:.6f} {self.currency} per query x ({self.n_queries} {self.unit} + "
            f"{self.n_warmup} warm-up) = {self.total:.4f} {self.currency}"
        )
        return "\n".join(lines)


def _averages(run_dir: Path, columns: Sequence[str], refused_column: Mapping[str, str | None]) -> dict[str, float]:
    """The mean of each of ``columns`` over the rows of the source run's ``per_query_{ts}.csv`` (a smoke run, or the measured run a variability run repeats) with the cell filled.
    ``refused_column`` names the ``*_refused`` column that leaves a refused query out of a caption-pipeline column;
    ``None`` (the image pipeline) uses every query (DESIGN.md §9.6)."""
    try:
        path, _ = find_artifact(run_dir, "per_query")
    except FileNotFoundError as exc:
        raise ConfigError(f"{exc}: the run is not materialised") from exc
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ConfigError(f"{path} holds no queries, so the usage per query is unknown")
    averages: dict[str, float] = {}
    for column in columns:
        if column not in rows[0]:
            raise ConfigError(f"{path} has no column {column!r}")
        values = [float(row[column]) for row in rows if row[column] != "" and (refused_column[column] is None or row[refused_column[column]] != "true")]
        if not values:
            raise ConfigError(f"{path}: no query has a value for {column}, so the usage per query is unknown")
        averages[column] = sum(values) / len(values)
    return averages


def estimate_cost(
    config: Config,
    prices: Prices,
    variants: Sequence[str],
    smoke_run: Path,
    *,
    n_queries: int,
    n_warmup: int,
) -> CostEstimate:
    """The cost of ``n_queries`` queries plus ``n_warmup`` warm-up queries at the usage of ``smoke_run`` (DESIGN.md §9.6).

    Per query: the VLM (input and output tokens), the caption embedding (text price), the rerank (``r_billed``) and the
    query-image embedding (``image_input``), plus the same for ``a-large`` and the Fast reranker when active, and the GPU
    seconds of each open-weight variant at the hourly GPU price (the lower bound at full utilisation, DESIGN.md §5.4). A refused
    caption leaves its query out of the caption-pipeline averages only; the query-image embedding uses every query. ``ConfigError`` for a price in a unit that does not match the run's rerank
    billing unit.
    """
    models = priced_models(config, variants)
    systems = ["A", "A+R", "B", *(v for v in (A_LARGE, A_R_FAST) if v in variants)]
    components: dict[str, tuple[str, float]] = {}  # name -> (per_query_{ts}.csv column, price of one unit)
    refused: dict[str, str | None] = {}
    for system, component, column, unit_price in distinct_components(systems, models, prices):
        components[_label(system, component)] = (column, unit_price)
        refused[column] = chain_of(system).refused  # the image pipeline does not depend on the caption
    gpu_price = prices.gpu.price_per_hour
    for variant in (v for v in variants if v in OPEN_WEIGHT_VARIANTS):
        if gpu_price is None:
            raise ConfigError("prices.yaml: gpu.price_per_hour is null, but an open-weight variant runs on the GPU")
        column = gpu_seconds_column(variant)
        components[f"{variant} gpu (lower bound)"] = (column, gpu_price / SECONDS_PER_HOUR)  # lower bound: full utilisation (DESIGN.md §5.4)
        refused[column] = None  # the image pipeline does not depend on the caption
    averages = _averages(smoke_run, [column for column, _ in components.values()], refused)
    per_query = {name: averages[column] * unit_price for name, (column, unit_price) in components.items()}
    per_query_total = sum(per_query.values())
    return CostEstimate(
        source_run_id=smoke_run.name,
        currency=prices.currency,
        n_queries=n_queries,
        n_warmup=n_warmup,
        per_query=per_query,
        per_query_total=per_query_total,
        total=per_query_total * (n_queries + n_warmup),
    )


# --- the fill-in of a replay (DESIGN.md §5.9, §9.6) ----------------------------------------------


def require_replay_prices(config: Config, prices: Prices, variants: Sequence[str]) -> None:
    """``ConfigError`` listing every rerank price a replay's live fill-in needs and ``prices.yaml`` lacks (DESIGN.md §9.6).

    The fill-in only reranks: the Pro model, and the Fast model when the source run had ``a+r-fast`` (it covers both).
    """
    rerank_ids = [config.models.rerank.model_id]
    if A_R_FAST in variants:
        rerank_ids.append(config.variants.a_r_fast.rerank_model_id)
    require_prices(prices, model_ids=rerank_ids, generative_model_ids=())


@dataclass(frozen=True)
class FillDemand:
    """What the fill-in of one rerank model has to score live.

    ``request_sizes`` are the documents of each live request, one per query that has any missing pair (the missing
    pairs only, or all documents under ``pointwise_cache: false``). ``usage_per_document`` is the source run's mean
    billed usage per document slot, used under token billing (``None`` when the source run has none).
    """

    system: str
    model_id: str
    request_sizes: tuple[int, ...]
    usage_per_document: float | None


@dataclass(frozen=True)
class ReplayEstimate:
    """The estimated cost of a replay's live fill-in, per rerank model."""

    currency: str
    n_requests: int
    n_documents: int
    per_system: Mapping[str, float]
    total: float

    def describe(self) -> str:
        """A multi-line text for the log: the work, the cost per model and the total."""
        lines = [f"estimated fill-in cost: {self.n_documents} document(s) in {self.n_requests} rerank request(s)"]
        lines += [f"  {system}: {cost:.6f} {self.currency}" for system, cost in self.per_system.items()]
        lines.append(f"  total: {self.total:.6f} {self.currency}")
        return "\n".join(lines)


def estimate_replay_fill(config: Config, prices: Prices, demands: Sequence[FillDemand]) -> ReplayEstimate:
    """The cost of scoring ``demands`` live (DESIGN.md §9.6).

    Token billing prices the documents at the source run's usage per document slot; search-unit billing prices one
    unit per started block of 100 documents of each request. ``ConfigError`` for a price in another unit than the
    run's rerank billing unit, or when token billing has no usage per document to go by.
    """
    unit = config.models.rerank.billing_unit
    per_system: dict[str, float] = {}
    for demand in demands:
        unit_price = rerank_unit_price(unit, prices, demand.model_id)
        match unit:
            case "search_units":
                billed = float(sum(math.ceil(size / SEARCH_UNIT_BLOCK_DOCUMENTS) for size in demand.request_sizes))
            case "tokens":
                if demand.usage_per_document is None:
                    raise ConfigError(
                        f"the source run has no rerank usage per document for {demand.system}, so the fill-in cannot be priced"
                    )
                billed = sum(demand.request_sizes) * demand.usage_per_document
            case _:  # rerank_unit_price has refused a null unit
                raise ValueError(f"unknown rerank billing unit {unit!r}")
        per_system[demand.system] = billed * unit_price
    return ReplayEstimate(
        currency=prices.currency,
        n_requests=sum(len(demand.request_sizes) for demand in demands),
        n_documents=sum(sum(demand.request_sizes) for demand in demands),
        per_system=per_system,
        total=sum(per_system.values()),
    )


# --- the caption variability run (DESIGN.md §5.8, §9.6) -------------------------------------------


def require_variability_prices(config: Config, prices: Prices) -> None:
    """``ConfigError`` listing every price a caption variability run needs and ``prices.yaml`` lacks (DESIGN.md §9.6).

    Only the pinned VLM and the text price of the embedding model: the run has no image pipeline and no rerank.
    """
    require_prices(prices, model_ids=[config.models.embed.model_id], generative_model_ids=[config.models.vlm.model_id])


def estimate_variability_cost(config: Config, prices: Prices, source_run: Path, *, n_calls: int) -> CostEstimate:
    """The cost of ``n_calls`` (query, repeat) pairs at the average usage per query of ``source_run`` (DESIGN.md §9.6).

    Per pair: the VLM (input and output tokens) and the caption embedding, as measured in the source run's
    ``per_query_{ts}.csv`` (a refused caption leaves its query out of the averages). No warm-up.
    """
    spec = components("A", priced_models(config, ()), prices)  # the caption call and the caption embedding
    columns = {_label("A", component): (column, unit_price) for component, column, unit_price in spec}
    averages = _averages(source_run, [column for column, _ in columns.values()], {column: chain_of("A").refused for column, _ in columns.values()})
    per_query = {name: averages[column] * unit_price for name, (column, unit_price) in columns.items()}
    per_query_total = sum(per_query.values())
    return CostEstimate(
        source_run_id=source_run.name,
        currency=prices.currency,
        n_queries=n_calls,
        n_warmup=0,
        per_query=per_query,
        per_query_total=per_query_total,
        total=per_query_total * n_calls,
        source_kind="run",
        unit="caption calls",
    )
