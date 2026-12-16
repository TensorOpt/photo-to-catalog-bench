"""Config and prices loaders (DESIGN.md §9.1, §9.6, §9.7)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import pytest
import yaml

from benchmark.common.determinism import canonical_json, thaw
from benchmark.config import (
    PIN_BEFORE_RUN,
    RANKING_DEPTH,
    Config,
    ConfigError,
    Prices,
    Secret,
    load_config,
    load_prices,
    require_output_dimension,
    require_prices,
    require_vlm_pinned,
    rerank_unit_price,
)
from tests.fixture_files import FIXTURE_CONFIG, FIXTURE_PRICES

REPO_ROOT = Path(__file__).resolve().parents[2]
SHIPPED_CONFIG = REPO_ROOT / "config.yaml"
SHIPPED_PRICES = REPO_ROOT / "prices.yaml"
ABS_TOL = 1e-6
SECRET_ENV_VARS = ("COHERE_API_KEY", "VLM_API_KEY")


@pytest.fixture(autouse=True)
def _no_api_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Config loads with no API keys set (DESIGN.md §9.1)."""
    for var in SECRET_ENV_VARS:
        monkeypatch.delenv(var, raising=False)


def _raw_config() -> dict[str, Any]:
    loaded = yaml.safe_load(FIXTURE_CONFIG.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return copy.deepcopy(loaded)


def _raw_prices() -> dict[str, Any]:
    loaded = yaml.safe_load(FIXTURE_PRICES.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return copy.deepcopy(loaded)


def _set(raw: dict[str, Any], dotted: str, value: Any) -> dict[str, Any]:
    node = raw
    *parents, last = dotted.split(".")
    for part in parents:
        node = node[part]
    node[last] = value
    return raw


def _set_price(raw: dict[str, Any], model_id: str, key: str, value: Any) -> dict[str, Any]:
    raw["models"][model_id][key] = value
    return raw


def _write(tmp_path: Path, raw: dict[str, Any], name: str = "file.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def _load(tmp_path: Path, raw: dict[str, Any]) -> Config:
    return load_config(_write(tmp_path, raw))


def _load_prices(tmp_path: Path, raw: dict[str, Any]) -> Prices:
    return load_prices(_write(tmp_path, raw, "prices.yaml"))


def test_top_k_is_exactly_the_ranking_depth(tmp_path: Path) -> None:
    config = _load(tmp_path, _set(_raw_config(), "search.top_k", RANKING_DEPTH))
    assert config.search.top_k == RANKING_DEPTH == 100


def test_negative_seed_rejected(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="seed"):
        _load(tmp_path, _set(_raw_config(), "seed", -1))
    assert _load(tmp_path, _set(_raw_config(), "seed", 0)).seed == 0


@pytest.mark.parametrize("key", ["metrics", "contrasts"])
def test_family_entries_must_be_non_empty(tmp_path: Path, key: str) -> None:
    raw = _set(_raw_config(), f"stats.families.secondary.{key}", [])
    with pytest.raises(ConfigError, match=rf"stats\.families\.secondary\.{key}"):
        _load(tmp_path, raw)


def test_family_duplicates_rejected(tmp_path: Path) -> None:
    raw = _set(_raw_config(), "stats.families.primary.contrasts", [["B", "A"], ["B", "A"]])
    with pytest.raises(ConfigError, match=r"stats\.families\.primary\.contrasts.*duplicate"):
        _load(tmp_path, raw)
    raw = _set(_raw_config(), "stats.families.primary.metrics", ["hit@5", "hit@5"])
    with pytest.raises(ConfigError, match=r"stats\.families\.primary\.metrics.*duplicate"):
        _load(tmp_path, raw)


@pytest.mark.parametrize("family", ["primary", "secondary"])
def test_hit_at_10_is_refused_in_a_family(tmp_path: Path, family: str) -> None:
    """DESIGN.md §6.5: Hit@10 was added after the confirmatory run and is never in a family."""
    raw = _set(_raw_config(), f"stats.families.{family}.metrics", ["hit@1", "hit@10"])
    with pytest.raises(ConfigError, match=rf"stats\.families\.{family}\.metrics\[1\].*hit@10"):
        _load(tmp_path, raw)


def test_backoff_cap_below_base_rejected(tmp_path: Path) -> None:
    raw = _set(_raw_config(), "http.backoff_cap_s", 0.5)
    with pytest.raises(ConfigError, match=r"http\.backoff_cap_s"):
        _load(tmp_path, raw)
    _load(tmp_path, _set(_raw_config(), "http.backoff_cap_s", 1))  # equal to base is fine


# --- shipped files ---------------------------------------------------------------------------


def _frozen_config_asserts(config: Config) -> None:
    """What both the shipped file and the frozen fixture say, whatever the owner has filled in."""
    assert config.seed == 20261212
    assert config.paths.cache_file == Path("cache/cache.sqlite")
    assert config.defaults.query_set == "mvr"
    assert config.defaults.catalog_images.full == "small"
    assert config.models.embed.api_key == Secret("COHERE_API_KEY")
    assert config.dataset.spin.max_queries == 1000
    assert config.stats.families.primary.contrasts == (("B", "A"), ("C", "A"))
    assert config.stats.families.secondary.metrics == ("hit@5", "mrr@100", "total_ms")
    assert config.stats.exploratory_contrasts[0] == ("C", "B")
    assert config.variants.b_siglip2.image_size == 384


def test_shipped_config_loads_without_env() -> None:
    """The shipped file: what holds whatever the owner has filled in. The VLM is not asserted here."""
    config = load_config(SHIPPED_CONFIG)
    _frozen_config_asserts(config)
    require_output_dimension(config)  # index build and run need it
    assert config.models.embed.batch_size_image is not None
    assert config.models.rerank.billing_unit is not None


def test_fixture_config_keeps_the_open_placeholders() -> None:
    """The test config (``tests/fixture_files.py``): every owner decision still open."""
    config = load_config(FIXTURE_CONFIG)
    _frozen_config_asserts(config)
    assert config.models.embed.output_dimension is None
    assert config.models.embed.batch_size_image is None
    assert config.models.rerank.billing_unit is None
    assert config.models.vlm.provider == PIN_BEFORE_RUN
    assert config.models.vlm.model_id == PIN_BEFORE_RUN
    assert config.models.vlm.base_url == PIN_BEFORE_RUN
    assert math.isclose(config.models.vlm.temperature, 0.0, abs_tol=ABS_TOL)
    assert config.models.vlm.max_tokens == 150
    assert config.models.vlm.max_tokens_field == "max_tokens"
    assert config.models.vlm.extra_params == {}
    assert config.variants.b_dinov2.revision is None
    assert config.variants.b_siglip2.revision is None
    assert config.variants.a_large.vlm is None
    assert config.proxy.layer is None
    assert config.proxy.epoch is None
    assert math.isclose(config.http.timeout_s.vlm, 60.0, abs_tol=ABS_TOL)
    assert config.http.fetch_workers == 512
    assert config.models.rerank.max_tokens_per_doc == 4096
    assert config.models.rerank.query_budget_tokens == 0
    assert config.models.rerank.pointwise_cache is True
    assert config.variants.b_dinov2.batch_size == 64


def test_shipped_prices_load() -> None:
    """The prices the paid commands of the cached models need are present, whatever their values."""
    config = load_config(SHIPPED_CONFIG)
    prices = load_prices(SHIPPED_PRICES)
    assert prices.currency == "USD"
    embed_id = config.models.embed.model_id
    rerank_ids = [config.models.rerank.model_id, config.variants.a_r_fast.rerank_model_id]
    require_prices(
        prices,
        model_ids=[embed_id, *rerank_ids],
        generative_model_ids=(),
        image_input_for=[embed_id],
    )
    for model_id in rerank_ids:
        assert rerank_unit_price(config.models.rerank.billing_unit, prices, model_id) > 0.0
    assert prices.traffic_scenarios.queries_per_day == (1000, 10000)  # design: DESIGN.md §5.4


def test_fixture_prices_keep_the_open_placeholders() -> None:
    config = load_config(SHIPPED_CONFIG)
    prices = load_prices(FIXTURE_PRICES)
    assert prices.currency == "USD"
    embed_id = config.models.embed.model_id
    rerank_ids = [config.models.rerank.model_id, config.variants.a_r_fast.rerank_model_id]
    assert set(prices.models) == {embed_id, *rerank_ids, PIN_BEFORE_RUN}
    embed = prices.models[embed_id]
    assert embed.unit == "per_1m_tokens"
    assert math.isclose(embed.input or 0.0, 0.12, abs_tol=ABS_TOL)
    assert embed.image_input is None
    assert embed.looked_up is not None
    for model_id in rerank_ids:
        entry = prices.models[model_id]
        assert (entry.unit, entry.input, entry.source, entry.looked_up) == (None, None, None, None)
    vlm = prices.models[PIN_BEFORE_RUN]
    assert (vlm.input, vlm.output, vlm.source, vlm.looked_up) == (None, None, None, None)
    gpu = prices.gpu
    assert (gpu.type, gpu.price_per_hour, gpu.source, gpu.looked_up) == (None, None, None, None)


def test_config_dataclasses_are_frozen() -> None:
    config = load_config(FIXTURE_CONFIG)
    with pytest.raises(AttributeError):
        config.seed = 1  # type: ignore[misc]


def test_missing_file_and_bad_yaml(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="YAML"):
        load_config(bad)
    notmap = tmp_path / "list.yaml"
    notmap.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(notmap)


# --- secrets ---------------------------------------------------------------------------------


def test_literal_secret_rejected(tmp_path: Path) -> None:
    raw = _set(_raw_config(), "models.embed.api_key", "co-literal-key")
    with pytest.raises(ConfigError, match=r"models\.embed\.api_key.*\$\{VAR\}"):
        _load(tmp_path, raw)


@pytest.mark.parametrize(
    "bad", ["prefix-${COHERE_API_KEY}", "${COHERE_API_KEY}-suffix", "${1BAD}", ""]
)
def test_secret_must_be_whole_value_placeholder(tmp_path: Path, bad: str) -> None:
    raw = _set(_raw_config(), "models.rerank.api_key", bad)
    with pytest.raises(ConfigError, match=r"models\.rerank\.api_key"):
        _load(tmp_path, raw)


def test_non_secret_key_may_not_use_placeholder(tmp_path: Path) -> None:
    raw = _set(_raw_config(), "dataset.s3_base_url", "${S3_URL}")
    with pytest.raises(ConfigError, match=r"dataset\.s3_base_url.*\$\{"):
        _load(tmp_path, raw)
    raw = _set(_raw_config(), "models.vlm.base_url", "${VLM_URL}")
    with pytest.raises(ConfigError, match=r"models\.vlm\.base_url"):
        _load(tmp_path, raw)


def test_extra_params_reject_placeholders_and_secret_named_strings(tmp_path: Path) -> None:
    raw = _set(_raw_config(), "models.vlm.extra_params", {"a": {"b": "${X}"}})
    with pytest.raises(ConfigError, match=r"extra_params\.a\.b"):
        _load(tmp_path, raw)
    raw = _set(_raw_config(), "models.vlm.extra_params", {"auth_token": "abc"})
    with pytest.raises(ConfigError, match=r"extra_params\.auth_token"):
        _load(tmp_path, raw)
    raw = _set(_raw_config(), "models.vlm.extra_params", {"thinking": {"budget_tokens": 0}})
    assert _load(tmp_path, raw).models.vlm.extra_params == {"thinking": {"budget_tokens": 0}}


def test_secret_value_reads_environment_at_call_time(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = load_config(FIXTURE_CONFIG).models.embed.api_key
    with pytest.raises(ConfigError, match="COHERE_API_KEY"):
        secret.value()
    monkeypatch.setenv("COHERE_API_KEY", "co-secret-123")
    assert secret.value() == "co-secret-123"
    monkeypatch.setenv("COHERE_API_KEY", "")
    with pytest.raises(ConfigError, match="COHERE_API_KEY"):
        secret.value()


def test_secret_repr_never_shows_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COHERE_API_KEY", "co-secret-123")
    config = load_config(FIXTURE_CONFIG)
    secret = config.models.embed.api_key
    assert repr(secret) == "${COHERE_API_KEY}"
    assert str(secret) == "${COHERE_API_KEY}"
    assert "co-secret-123" not in repr(config)
    assert "${COHERE_API_KEY}" in repr(config)


# --- unknown, missing, types -----------------------------------------------------------------


@pytest.mark.parametrize(
    "dotted",
    [
        "surprise",
        "paths.surprise",
        "dataset.spin.surprise",
        "models.embed.surprise",
        "models.vlm.surprise",
        "variants.surprise",
        "variants.a-large.surprise",
        "variants.a-large.prompt_file",
        "variants.b-dinov2.surprise",
        "http.timeout_s.surprise",
        "stats.families.surprise",
        "stats.families.primary.surprise",
        "stats.power.surprise",
        "report.examples.surprise",
    ],
)
def test_unknown_key_names_its_path(tmp_path: Path, dotted: str) -> None:
    raw = _raw_config()
    _set(raw, dotted, 1)
    with pytest.raises(ConfigError, match="unknown key") as exc:
        _load(tmp_path, raw)
    assert dotted in str(exc.value)


@pytest.mark.parametrize(
    "dotted",
    [
        "seed",
        "paths.runs_dir",
        "dataset.spin.yaw_min_deg",
        "models.embed.api_key",
        "models.vlm.prompt_file",
        "variants.a-large.model_id",
        "variants.b-siglip2.dtype",
        "http.timeout_s.embed",
        "stats.families.secondary",
        "stats.confirmatory_run",
        "stats.power.grid_step_pp",
        "report.top_product_types",
    ],
)
def test_missing_key_names_its_path(tmp_path: Path, dotted: str) -> None:
    raw = _raw_config()
    node = raw
    *parents, last = dotted.split(".")
    for part in parents:
        node = node[part]
    del node[last]
    with pytest.raises(ConfigError, match="missing required key") as exc:
        _load(tmp_path, raw)
    assert dotted in str(exc.value)


@pytest.mark.parametrize(
    ("dotted", "value"),
    [
        ("seed", "20261212"),
        ("seed", True),
        ("search.top_k", 1.5),
        ("search.top_k", True),
        ("dataset.doc_char_cap", "2000"),
        ("models.vlm.max_tokens", None),
        ("models.rerank.pointwise_cache", "yes"),
        ("paths.data_dir", 5),
        ("dataset.english_tag_preference", "en_US"),
        ("dataset.english_tag_preference", []),
        ("stats.alpha", "0.05"),
        ("models.vlm.extra_params", [1]),
        ("proxy.layer", 1.5),
    ],
)
def test_wrong_type_rejected(tmp_path: Path, dotted: str, value: Any) -> None:
    raw = _set(_raw_config(), dotted, value)
    with pytest.raises(ConfigError, match=dotted.replace(".", r"\.")):
        _load(tmp_path, raw)


# --- ranges ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dotted", "value"),
    [
        ("search.overfetch", 0),
        ("search.top_k", 0),
        ("search.top_k", 99),
        ("search.top_k", 101),
        ("search.b_initial_k", 0),
        ("search.faiss_threads", 0),
        ("stats.alpha", 0.0),
        ("stats.alpha", 1.0),
        ("stats.power.alpha", 1.0),
        ("stats.power.alpha", 0),
        ("stats.power.power", 1.0),
        ("stats.ci_level", 1.0),
        ("stats.bootstrap_B", 0),
        ("stats.power.discordance_rates", [0.1, 1.0]),
        ("stats.power.discordance_rates", [0.1, 0.3]),  # no 0.20: the §6.7 warning has no row to read
        ("stats.power.grid_step_pp", 0),
        ("stats.power.grid_step_pp", 0.5001),
        ("stats.power.grid_step_pp", 0.005),
        ("dataset.doc_byte_cap", 3),
        ("dataset.doc_char_cap", 0),
        ("dataset.min_image_side", 0),
        ("dataset.jpeg_quality", 101),
        ("dataset.reserved_groups.smoke", 0),
        ("dataset.spin.max_queries", -1),
        ("run.max_failure_rate", -0.01),
        ("run.max_failure_rate", 1.01),
        ("run.variability.repeats", 0),
        ("models.embed.batch_size_text", 0),
        ("models.embed.output_dimension", 0),
        ("models.embed.batch_size_image", 0),
        ("models.rerank.query_budget_tokens", -1),
        ("models.vlm.max_tokens", 0),
        ("http.timeout_s.vlm", 0),
        ("http.fetch_workers", 0),
        ("http.max_retries", -1),
        ("variants.b-dinov2.batch_size", 0),
        ("variants.b-dinov2.image_size", 0),
        ("report.top_product_types", 0),
    ],
)
def test_out_of_range_rejected(tmp_path: Path, dotted: str, value: Any) -> None:
    raw = _set(_raw_config(), dotted, value)
    with pytest.raises(ConfigError, match=dotted.replace(".", r"\.")):
        _load(tmp_path, raw)


@pytest.mark.parametrize(
    ("dotted", "value"),
    [
        ("dataset.doc_byte_cap", 4),
        ("dataset.spin.max_queries", 0),  # turns the spin set off (DESIGN.md §3.4)
        ("run.max_failure_rate", 0),
        ("run.max_failure_rate", 1),
        ("stats.alpha", 0.5),
        ("search.overfetch", 1),
        ("models.embed.output_dimension", 1024),
        ("http.index_rate_limit_per_min.text", 5),
        ("http.index_rate_limit_per_min.image", None),
    ],
)
def test_boundary_values_accepted(tmp_path: Path, dotted: str, value: Any) -> None:
    config = _load(tmp_path, _set(_raw_config(), dotted, value))
    assert isinstance(config, Config)


def test_the_shipped_index_rate_limits_are_plausible_inputs_per_minute() -> None:
    """The owner may raise them (DESIGN.md section 5.5); a value below 60 would be a per-second figure."""
    limits = load_config(SHIPPED_CONFIG).http.index_rate_limit_per_min
    for limit in (limits.text, limits.image):
        assert limit is None or limit >= 60.0


def test_index_rate_limits_are_read_in_inputs_per_minute(tmp_path: Path) -> None:
    raw = _set(_raw_config(), "http.index_rate_limit_per_min", {"text": 1800, "image": 360})
    limits = _load(tmp_path, raw).http.index_rate_limit_per_min
    assert limits.text is not None and math.isclose(limits.text, 1800.0, abs_tol=ABS_TOL)
    assert limits.image is not None and math.isclose(limits.image, 360.0, abs_tol=ABS_TOL)


def test_the_shipped_config_names_the_one_confirmatory_run() -> None:
    assert load_config(SHIPPED_CONFIG).stats.confirmatory_run == "20261215T150512Z"
    assert load_config(FIXTURE_CONFIG).stats.confirmatory_run is None


@pytest.mark.parametrize("bad", ["", "latest", "20261215T150512", "20261215T150512Zx", 20261215, True, ["20261215T150512Z"]])
def test_confirmatory_run_is_a_run_id_or_null(tmp_path: Path, bad: Any) -> None:
    raw = _set(_raw_config(), "stats.confirmatory_run", bad)
    with pytest.raises(ConfigError, match=r"stats\.confirmatory_run"):
        _load(tmp_path, raw)
    assert _load(tmp_path, _set(_raw_config(), "stats.confirmatory_run", "20261215T150512Z")).stats.confirmatory_run


def test_the_index_rate_limits_are_off_in_the_test_config() -> None:
    limits = load_config(FIXTURE_CONFIG).http.index_rate_limit_per_min
    assert (limits.text, limits.image) == (None, None)


@pytest.mark.parametrize("missing", ["text", "image"])
def test_both_index_rate_limit_kinds_are_required(tmp_path: Path, missing: str) -> None:
    raw = _raw_config()
    del raw["http"]["index_rate_limit_per_min"][missing]
    with pytest.raises(ConfigError, match=rf"index_rate_limit_per_min\.{missing}"):
        _load(tmp_path, raw)


@pytest.mark.parametrize("bad", [0, -1, "fast", True, [360]])
def test_an_index_rate_limit_is_positive_or_null(tmp_path: Path, bad: Any) -> None:
    raw = _set(_raw_config(), "http.index_rate_limit_per_min.image", bad)
    with pytest.raises(ConfigError, match=r"index_rate_limit_per_min\.image"):
        _load(tmp_path, raw)


def test_unknown_index_rate_limit_kinds_and_the_old_key_are_rejected(tmp_path: Path) -> None:
    raw = _raw_config()
    raw["http"]["index_rate_limit_per_min"]["rerank"] = 10
    with pytest.raises(ConfigError, match=r"index_rate_limit_per_min\.rerank"):
        _load(tmp_path, raw)
    raw = _raw_config()
    raw["http"]["index_rate_limit_rps"] = None
    with pytest.raises(ConfigError, match=r"unknown key 'http\.index_rate_limit_rps'"):
        _load(tmp_path, raw)


def test_proxy_layer_and_epoch_set_together(tmp_path: Path) -> None:
    raw = _set(_raw_config(), "proxy.layer", "L1")
    with pytest.raises(ConfigError, match=r"proxy\.layer.*proxy\.epoch"):
        _load(tmp_path, raw)
    raw = _set(_raw_config(), "proxy.epoch", 3)
    with pytest.raises(ConfigError, match=r"proxy\.layer.*proxy\.epoch"):
        _load(tmp_path, raw)
    raw = _set(_set(_raw_config(), "proxy.layer", "L1"), "proxy.epoch", 3)
    config = _load(tmp_path, raw)
    assert (config.proxy.layer, config.proxy.epoch) == ("L1", 3)


# --- enumerated values -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dotted", "bad", "good"),
    [
        ("defaults.query_set", "turntable", "spin"),
        ("defaults.gallery", "medium", "small"),
        ("defaults.catalog_images.full", "large", "original"),
        ("defaults.catalog_images.small", "large", "original"),
        ("models.vlm.provider", "mistral", "anthropic"),
        ("models.vlm.max_tokens_field", "max_new_tokens", "max_completion_tokens"),
        ("models.rerank.billing_unit", "pages", "search_units"),
        ("models.embed.truncate", "END", "NONE"),
        ("variants.b-dinov2.dtype", "bf16", "fp16"),
        ("variants.b-siglip2.preprocess", "crop", "pad"),
        ("stats.families.primary.correction", "bonferroni", "holm"),
        ("stats.families.secondary.correction", "fdr", "holm"),
        ("stats.wilcoxon_method", "auto", "asymptotic"),
        ("stats.wilcoxon_zero_method", "ignore", "pratt"),
    ],
)
def test_enumerated_field_rejects_invalid_value(
    tmp_path: Path, dotted: str, bad: str, good: str
) -> None:
    with pytest.raises(ConfigError, match=dotted.replace(".", r"\.")):
        _load(tmp_path, _set(_raw_config(), dotted, bad))
    _load(tmp_path, _set(_raw_config(), dotted, good))


def test_vlm_provider_accepts_each_value_and_billing_unit_null(tmp_path: Path) -> None:
    for provider in ("openai", "anthropic", "gemini", PIN_BEFORE_RUN):
        config = _load(tmp_path, _set(_raw_config(), "models.vlm.provider", provider))
        assert config.models.vlm.provider == provider
    for unit in ("tokens", "search_units", None):
        config = _load(tmp_path, _set(_raw_config(), "models.rerank.billing_unit", unit))
        assert config.models.rerank.billing_unit == unit


@pytest.mark.parametrize("dotted", ["models.embed.truncate", "defaults.query_set"])
def test_null_not_allowed_for_required_enum(tmp_path: Path, dotted: str) -> None:
    with pytest.raises(ConfigError, match=dotted.replace(".", r"\.")):
        _load(tmp_path, _set(_raw_config(), dotted, None))


def test_family_metrics_and_contrasts_validated(tmp_path: Path) -> None:
    raw = _set(_raw_config(), "stats.families.primary.metrics", ["hit@3"])
    with pytest.raises(ConfigError, match=r"stats\.families\.primary\.metrics"):
        _load(tmp_path, raw)
    raw = _set(_raw_config(), "stats.families.primary.metrics", [])
    with pytest.raises(ConfigError, match=r"stats\.families\.primary\.metrics"):
        _load(tmp_path, raw)
    raw = _set(_raw_config(), "stats.families.primary.contrasts", [["B", "Z"]])
    with pytest.raises(ConfigError, match=r"stats\.families\.primary\.contrasts"):
        _load(tmp_path, raw)
    raw = _set(_raw_config(), "stats.families.primary.contrasts", [["B", "B"]])
    with pytest.raises(ConfigError, match=r"stats\.families\.primary\.contrasts"):
        _load(tmp_path, raw)
    raw = _set(_raw_config(), "stats.exploratory_contrasts", [["B", "A", "C"]])
    with pytest.raises(ConfigError, match=r"stats\.exploratory_contrasts"):
        _load(tmp_path, raw)
    raw = _set(_raw_config(), "stats.exploratory_contrasts", [["Q", "A"]])
    with pytest.raises(ConfigError, match=r"stats\.exploratory_contrasts"):
        _load(tmp_path, raw)
    raw = _set(
        _raw_config(), "stats.exploratory_contrasts", [["b-dinov2", "B"], ["A+R", "a-large"]]
    )
    config = _load(tmp_path, raw)
    assert config.stats.exploratory_contrasts == (("b-dinov2", "B"), ("A+R", "a-large"))


# --- a-large inheritance ---------------------------------------------------------------------


def test_a_large_null_model_id_is_unconfigured(tmp_path: Path) -> None:
    config = load_config(FIXTURE_CONFIG)
    assert config.variants.a_large.model_id is None
    assert config.variants.a_large.vlm is None
    assert not config.variants.a_large.configured
    # overrides are still validated while unconfigured
    raw = _set(_raw_config(), "variants.a-large", {"model_id": None, "max_tokens": 0})
    with pytest.raises(ConfigError, match=r"variants\.a-large\.max_tokens"):
        _load(tmp_path, raw)


def test_a_large_inherits_unset_fields(tmp_path: Path) -> None:
    raw = _raw_config()
    _set(raw, "models.vlm.extra_params", {"seed": 7})
    _set(raw, "models.vlm.temperature", 0.2)
    raw["variants"]["a-large"] = {"model_id": "big-vlm", "max_tokens": 300}
    config = _load(tmp_path, raw)
    vlm = config.models.vlm
    large = config.variants.a_large.vlm
    assert large is not None
    assert config.variants.a_large.configured
    assert large.model_id == "big-vlm"
    assert large.max_tokens == 300
    assert vlm.max_tokens == 150  # the main VLM is untouched
    assert large.provider == vlm.provider
    assert large.base_url == vlm.base_url
    assert large.api_key == vlm.api_key
    assert large.temperature is not None
    assert math.isclose(large.temperature, 0.2, abs_tol=ABS_TOL)
    assert large.max_tokens_field == vlm.max_tokens_field
    assert large.extra_params == {"seed": 7}
    assert large.prompt_file == vlm.prompt_file


def test_a_large_extra_params_replaces_whole_not_merged(tmp_path: Path) -> None:
    raw = _raw_config()
    _set(raw, "models.vlm.extra_params", {"reasoning": {"effort": "low"}, "seed": 7})
    raw["variants"]["a-large"] = {"model_id": "big-vlm", "extra_params": {"reasoning": {"x": 1}}}
    config = _load(tmp_path, raw)
    large = config.variants.a_large.vlm
    assert large is not None
    assert large.extra_params == {"reasoning": {"x": 1}}
    assert "seed" not in large.extra_params
    assert config.models.vlm.extra_params == {"reasoning": {"effort": "low"}, "seed": 7}


def test_a_large_empty_extra_params_and_null_temperature_replace(tmp_path: Path) -> None:
    raw = _raw_config()
    _set(raw, "models.vlm.extra_params", {"seed": 7})
    raw["variants"]["a-large"] = {"model_id": "big-vlm", "extra_params": {}, "temperature": None}
    large = _load(tmp_path, raw).variants.a_large.vlm
    assert large is not None
    assert large.extra_params == {}
    assert large.temperature is None


def test_a_large_overrides_secret_and_provider(tmp_path: Path) -> None:
    raw = _raw_config()
    raw["variants"]["a-large"] = {
        "model_id": "big-vlm",
        "provider": "anthropic",
        "base_url": "https://example.test",
        "api_key": "${OTHER_KEY}",
    }
    large = _load(tmp_path, raw).variants.a_large.vlm
    assert large is not None
    assert large.api_key == Secret("OTHER_KEY")
    assert large.provider == "anthropic"
    raw["variants"]["a-large"]["api_key"] = "literal"
    with pytest.raises(ConfigError, match=r"variants\.a-large\.api_key"):
        _load(tmp_path, raw)
    raw["variants"]["a-large"].update(api_key="${OTHER_KEY}", provider="mistral")
    with pytest.raises(ConfigError, match=r"variants\.a-large\.provider"):
        _load(tmp_path, raw)


# --- snapshot --------------------------------------------------------------------------------


def test_snapshot_redacts_secrets_and_is_json(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COHERE_API_KEY", "co-secret-123")
    monkeypatch.setenv("VLM_API_KEY", "vlm-secret-456")
    snap = load_config(FIXTURE_CONFIG).snapshot()
    text = json.dumps(snap, sort_keys=True)
    assert snap["models"]["embed"]["api_key"] == "${COHERE_API_KEY}"
    assert snap["models"]["rerank"]["api_key"] == "${COHERE_API_KEY}"
    assert snap["models"]["vlm"]["api_key"] == "${VLM_API_KEY}"
    assert "co-secret-123" not in text
    assert "vlm-secret-456" not in text


def test_snapshot_shape(tmp_path: Path) -> None:
    raw = _raw_config()
    raw["variants"]["a-large"] = {"model_id": "big-vlm"}
    snap = _load(tmp_path, raw).snapshot()
    assert set(snap) == set(_raw_config())
    assert set(snap["variants"]) == {"a-large", "a+r-fast", "b-dinov2", "b-siglip2"}
    assert snap["variants"]["b-dinov2"]["revision"] is None
    assert snap["variants"]["a-large"]["vlm"]["model_id"] == "big-vlm"
    assert snap["paths"]["cache_file"] == "cache/cache.sqlite"
    assert snap["stats"]["families"]["primary"]["contrasts"] == [["B", "A"], ["C", "A"]]
    assert snap["models"]["embed"]["output_dimension"] is None
    snap["models"]["vlm"]["extra_params"]["x"] = 1  # a copy: the config is unaffected
    assert load_config(FIXTURE_CONFIG).models.vlm.extra_params == {}


# --- prices ----------------------------------------------------------------------------------


def test_prices_accept_nulls_everywhere(tmp_path: Path) -> None:
    raw = _raw_prices()
    for entry in raw["models"].values():
        for key in entry:
            entry[key] = None
    for key in raw["gpu"]:
        raw["gpu"][key] = None
    prices = _load_prices(tmp_path, raw)
    assert prices.models["embed-v5.0-pro"].input is None


def test_prices_valid_units_and_currency(tmp_path: Path) -> None:
    for unit in ("per_1m_tokens", "per_1k_search_units", None):
        raw = _set_price(_raw_prices(), "rerank-v5.0-pro", "unit", unit)
        assert _load_prices(tmp_path, raw).models["rerank-v5.0-pro"].unit == unit
    raw = _set_price(_raw_prices(), "rerank-v5.0-pro", "unit", "per_token")
    with pytest.raises(ConfigError, match=r"models\.rerank-v5\.0-pro\.unit"):
        _load_prices(tmp_path, raw)
    with pytest.raises(ConfigError, match="currency"):
        _load_prices(tmp_path, _set(_raw_prices(), "currency", "EUR"))


def test_prices_unknown_missing_and_range(tmp_path: Path) -> None:
    raw = _raw_prices()
    raw["models"]["embed-v5.0-pro"]["surprise"] = 1
    with pytest.raises(ConfigError, match=r"unknown key.*models\.embed-v5\.0-pro\.surprise"):
        _load_prices(tmp_path, raw)
    raw = _raw_prices()
    del raw["gpu"]
    with pytest.raises(ConfigError, match=r"missing required key.*gpu"):
        _load_prices(tmp_path, raw)
    raw = _raw_prices()
    raw["surprise"] = 1
    with pytest.raises(ConfigError, match="surprise"):
        _load_prices(tmp_path, raw)
    with pytest.raises(ConfigError, match=r"models\.embed-v5\.0-pro\.input"):
        _load_prices(tmp_path, _set_price(_raw_prices(), "embed-v5.0-pro", "input", -1))
    with pytest.raises(ConfigError, match=r"models\.embed-v5\.0-pro\.input"):
        _load_prices(tmp_path, _set_price(_raw_prices(), "embed-v5.0-pro", "input", "0.12"))
    with pytest.raises(ConfigError, match=r"traffic_scenarios\.queries_per_day"):
        _load_prices(tmp_path, _set(_raw_prices(), "traffic_scenarios.queries_per_day", [0]))


def test_prices_looked_up_date_becomes_iso_string(tmp_path: Path) -> None:
    raw = _raw_prices()  # yaml parses the shipped date into datetime.date
    looked_up = raw["models"]["embed-v5.0-pro"]["looked_up"]
    assert not isinstance(looked_up, str)
    assert _load_prices(tmp_path, raw).models["embed-v5.0-pro"].looked_up == looked_up.isoformat()


def _filled_prices(tmp_path: Path) -> Prices:
    raw = _raw_prices()
    for model_id, entry in raw["models"].items():
        entry["unit"] = "per_1m_tokens"
        entry["input"] = 1.0
        entry["source"] = "s"
        entry["looked_up"] = "2026-12-12"
        if model_id == "embed-v5.0-pro":
            entry["image_input"] = 2.0
        if model_id == PIN_BEFORE_RUN:
            entry["output"] = 3.0
    raw["gpu"].update(type="nvidia-l4", price_per_hour=0.8)
    return _load_prices(tmp_path, raw)


def test_require_prices_passes_when_everything_is_set(tmp_path: Path) -> None:
    prices = _filled_prices(tmp_path)
    require_prices(
        prices,
        model_ids=["embed-v5.0-pro", "rerank-v5.0-pro", PIN_BEFORE_RUN],
        generative_model_ids=[PIN_BEFORE_RUN],
        image_input_for=["embed-v5.0-pro"],
        gpu=True,
    )


def test_require_prices_lists_every_missing_key_in_one_message() -> None:
    prices = load_prices(FIXTURE_PRICES)
    with pytest.raises(ConfigError) as exc:
        require_prices(
            prices,
            model_ids=["embed-v5.0-pro", "rerank-v5.0-pro", PIN_BEFORE_RUN, "unlisted-model"],
            generative_model_ids=[PIN_BEFORE_RUN],
            image_input_for=["embed-v5.0-pro"],
            gpu=True,
        )
    message = str(exc.value)
    for expected in (
        "models.embed-v5.0-pro.image_input",
        "models.rerank-v5.0-pro.unit",
        "models.rerank-v5.0-pro.input",
        f"models.{PIN_BEFORE_RUN}.input",
        f"models.{PIN_BEFORE_RUN}.output",
        "models.unlisted-model",
        "gpu.type",
        "gpu.price_per_hour",
    ):
        assert expected in message
    assert "models.embed-v5.0-pro.input" not in message.replace("image_input", "")
    assert f"models.{PIN_BEFORE_RUN}.unit" not in message


def test_require_prices_only_checks_what_is_asked() -> None:
    prices = load_prices(FIXTURE_PRICES)
    # no image_input, no gpu needed
    require_prices(prices, model_ids=["embed-v5.0-pro"], generative_model_ids=[])
    with pytest.raises(ConfigError, match="image_input"):
        require_prices(
            prices,
            model_ids=["embed-v5.0-pro"],
            generative_model_ids=[],
            image_input_for=["embed-v5.0-pro"],
        )
    with pytest.raises(ConfigError, match=r"gpu\.type"):
        require_prices(prices, model_ids=[], generative_model_ids=[], gpu=True)
    # generative output is required only for the listed generative models
    with pytest.raises(ConfigError, match="output"):
        require_prices(prices, model_ids=[PIN_BEFORE_RUN], generative_model_ids=[PIN_BEFORE_RUN])


def test_require_prices_output_needed_only_for_per_1m_tokens_generative(tmp_path: Path) -> None:
    raw = _raw_prices()
    raw["models"]["rerank-v5.0-pro"].update(unit="per_1k_search_units", input=2.0)
    raw["models"]["gen"] = {
        "unit": "per_1m_tokens",
        "input": 1.0,
        "source": None,
        "looked_up": None,
    }
    prices = _load_prices(tmp_path, raw)
    require_prices(prices, model_ids=["rerank-v5.0-pro"], generative_model_ids=["rerank-v5.0-pro"])
    with pytest.raises(ConfigError, match=r"models\.gen\.output"):
        require_prices(prices, model_ids=["gen"], generative_model_ids=["gen"])
    require_prices(prices, model_ids=["gen"], generative_model_ids=[])


def test_require_prices_null_unit_generative_lists_unit_input_and_output(tmp_path: Path) -> None:
    raw = _raw_prices()
    raw["models"]["gen"] = {
        "unit": None,
        "input": None,
        "output": None,
        "source": None,
        "looked_up": None,
    }
    prices = _load_prices(tmp_path, raw)
    with pytest.raises(ConfigError) as exc:
        require_prices(prices, model_ids=["gen"], generative_model_ids=["gen"])
    for key in ("unit", "input", "output"):
        assert f"models.gen.{key}" in str(exc.value)


def test_require_prices_is_keyword_only_and_requires_generative_ids() -> None:
    prices = load_prices(FIXTURE_PRICES)
    with pytest.raises(TypeError):
        require_prices(prices, model_ids=["embed-v5.0-pro"])  # type: ignore[call-arg]


def test_require_prices_checks_generative_ids_missing_from_model_ids() -> None:
    prices = load_prices(FIXTURE_PRICES)
    with pytest.raises(ConfigError) as exc:
        require_prices(prices, model_ids=[], generative_model_ids=[PIN_BEFORE_RUN, "ghost"])
    message = str(exc.value)
    assert f"models.{PIN_BEFORE_RUN}.input" in message
    assert f"models.{PIN_BEFORE_RUN}.output" in message
    assert "models.ghost (no entry)" in message
    assert message.count(f"models.{PIN_BEFORE_RUN}.input") == 1  # each ID once


# --- command helpers on the shipped config ---------------------------------------------------


def test_require_vlm_pinned_lists_every_unpinned_field(tmp_path: Path) -> None:
    config = load_config(FIXTURE_CONFIG)
    with pytest.raises(ConfigError) as exc:
        require_vlm_pinned(config)
    for field_name in ("provider", "model_id", "base_url"):
        assert f"models.vlm.{field_name}" in str(exc.value)
    raw = _raw_config()
    _set(raw, "models.vlm.provider", "openai")
    with pytest.raises(ConfigError) as exc2:
        require_vlm_pinned(_load(tmp_path, raw))
    assert "models.vlm.provider" not in str(exc2.value)
    assert "models.vlm.model_id" in str(exc2.value)
    _set(raw, "models.vlm.model_id", "some-vlm")
    _set(raw, "models.vlm.base_url", "https://api.example.test")
    require_vlm_pinned(_load(tmp_path, raw))


def test_require_output_dimension(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=r"models\.embed\.output_dimension"):
        require_output_dimension(load_config(FIXTURE_CONFIG))
    raw = _set(_raw_config(), "models.embed.output_dimension", 1024)
    require_output_dimension(_load(tmp_path, raw))


# --- frozen data, rerank top_n, disjoint families (DESIGN.md §9.7, §10.1) ---------------------

NESTED_EXTRA = {"reasoning": {"effort": "low", "stops": ["a", "b"]}, "seed": 7}


def test_extra_params_are_read_only_all_the_way_down(tmp_path: Path) -> None:
    raw = _set(_raw_config(), "models.vlm.extra_params", copy.deepcopy(NESTED_EXTRA))
    extra = _load(tmp_path, raw).models.vlm.extra_params
    with pytest.raises(TypeError):
        extra["seed"] = 8  # type: ignore[index]
    with pytest.raises(TypeError):
        extra["reasoning"]["effort"] = "high"  # type: ignore[index]
    with pytest.raises(AttributeError):
        extra["reasoning"]["stops"].append("c")  # a tuple, not a list
    assert thaw(extra) == NESTED_EXTRA


def test_a_large_extra_params_are_read_only_and_inherited(tmp_path: Path) -> None:
    raw = _set(_raw_config(), "models.vlm.extra_params", copy.deepcopy(NESTED_EXTRA))
    raw["variants"]["a-large"] = {"model_id": "big-vlm"}
    config = _load(tmp_path, raw)
    large = config.variants.a_large.vlm
    assert large is not None
    assert thaw(large.extra_params) == NESTED_EXTRA
    with pytest.raises(TypeError):
        large.extra_params["reasoning"]["effort"] = "high"  # type: ignore[index]


def test_prices_models_are_read_only(tmp_path: Path) -> None:
    prices = load_prices(FIXTURE_PRICES)
    with pytest.raises(TypeError):
        prices.models["x"] = prices.models["embed-v5.0-pro"]  # type: ignore[index]


def test_snapshot_of_frozen_extra_params_is_plain_and_unchanged(tmp_path: Path) -> None:
    raw = _set(_raw_config(), "models.vlm.extra_params", copy.deepcopy(NESTED_EXTRA))
    snap = _load(tmp_path, raw).snapshot()
    assert snap["models"]["vlm"]["extra_params"] == NESTED_EXTRA
    assert type(snap["models"]["vlm"]["extra_params"]) is dict
    assert type(snap["models"]["vlm"]["extra_params"]["reasoning"]["stops"]) is list
    assert (
        canonical_json(snap["models"]["vlm"]["extra_params"])
        == '{"reasoning":{"effort":"low","stops":["a","b"]},"seed":7}'
    )


def test_rerank_top_n_is_an_unknown_key(tmp_path: Path) -> None:
    raw = _set(_raw_config(), "models.rerank.top_n", 100)
    with pytest.raises(ConfigError, match=r"models\.rerank\.top_n"):
        _load(tmp_path, raw)
    assert "top_n" not in SHIPPED_CONFIG.read_text(encoding="utf-8")


def test_families_must_be_disjoint(tmp_path: Path) -> None:
    raw = _raw_config()
    pair = raw["stats"]["families"]["primary"]["contrasts"][0]
    metric = raw["stats"]["families"]["primary"]["metrics"][0]
    assert list(pair) in raw["stats"]["families"]["secondary"]["contrasts"]
    raw["stats"]["families"]["secondary"]["metrics"].append(metric)
    with pytest.raises(ConfigError, match=r"stats\.families\.secondary.*primary"):
        _load(tmp_path, raw)


def test_families_treat_a_reversed_pair_as_the_same_test(tmp_path: Path) -> None:
    raw = _set(_raw_config(), "stats.families.primary.contrasts", [["B", "A"], ["A", "B"]])
    with pytest.raises(ConfigError, match=r"stats\.families\.primary\.contrasts.*duplicate"):
        _load(tmp_path, raw)
    raw = _raw_config()
    _set(raw, "stats.families.secondary.contrasts", [["A", "B"]])
    _set(raw, "stats.families.secondary.metrics", ["hit@1"])
    with pytest.raises(ConfigError, match=r"stats\.families\.secondary.*primary"):
        _load(tmp_path, raw)


def test_discordance_rates_with_0_20_among_others_are_accepted(tmp_path: Path) -> None:
    raw = _set(_raw_config(), "stats.power.discordance_rates", [0.3, 0.2, 0.05])
    assert _load(tmp_path, raw).stats.power.discordance_rates == (0.3, 0.2, 0.05)
