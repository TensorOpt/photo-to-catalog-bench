"""The ``config.yaml`` and ``prices.yaml`` the tests build on.

The tests read the **shipped** files and reset the values the owner fills in to their open placeholders
(``DESIGN.md`` section 2 items 7 to 10, the VLM pin, the prices). ``CONFIG_PLACEHOLDERS`` and the functions
below are the one home of "what the owner fills in": a value the owner sets later changes no test, a new
key of the shipped files needs no second copy, and a key listed here that the shipped file lost fails
loudly. Only the tests whose subject is the shipped files themselves read them directly
(``tests/unit/test_config.py`` and ``tests/unit/test_schema_lint.py``).

``FIXTURE_CONFIG`` and ``FIXTURE_PRICES`` are the two results written once per process to a temporary
directory, for the tests that need a path (``load_config(path)``, ``--config``).
"""

from __future__ import annotations

import atexit
import copy
import shutil
import tempfile
from pathlib import Path
from typing import Any

import yaml

PIN_BEFORE_RUN = "PIN_BEFORE_RUN"
REPO_ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIG = REPO_ROOT / "config.yaml"
SHIPPED_PRICES = REPO_ROOT / "prices.yaml"

# Dotted path -> placeholder (or, for the rate limit, the value the tests need). Each path must exist in the shipped file.
CONFIG_PLACEHOLDERS: dict[str, Any] = {
    "stats.confirmatory_run": None,  # the owner names the one confirmatory run; tests set it where they need it
    "models.embed.output_dimension": None,
    "models.embed.batch_size_image": None,
    "models.rerank.billing_unit": None,
    "models.vlm.provider": PIN_BEFORE_RUN,
    "models.vlm.model_id": PIN_BEFORE_RUN,
    "models.vlm.base_url": PIN_BEFORE_RUN,
    "models.vlm.temperature": 0,
    "models.vlm.max_tokens": 150,
    "models.vlm.max_tokens_field": "max_tokens",
    "models.vlm.extra_params": {},
    "models.rerank.max_tokens_per_doc": 4096,
    "models.rerank.query_budget_tokens": 0,
    "models.rerank.pointwise_cache": True,
    "variants.a-large": {"model_id": None},
    "variants.b-dinov2.revision": None,
    "variants.b-siglip2.revision": None,
    "variants.b-dinov2.batch_size": 64,
    "variants.b-siglip2.batch_size": 64,
    # Owner decisions about the proxy (DESIGN.md section 2 item 10): null = no proxy.
    "proxy.layer": None,
    "proxy.epoch": None,
    # Operational settings the owner or operator tunes without a design change (timeouts; the fetch worker count
    # is tuned with `fetch-probe`, DESIGN.md section 3.1).
    "http.timeout_s": {"vlm": 60, "embed": 30, "rerank": 30},
    "http.fetch_workers": 512,
    # Operational, not an owner decision: no test may wait on the index build's rate limit (DESIGN.md section 5.5).
    "http.index_rate_limit_per_min": {"text": None, "image": None},
}

_PRICE_PLACEHOLDER_ENTRY: dict[str, Any] = {
    "unit": "per_1m_tokens",
    "input": None,
    "output": None,
    "source": None,
    "looked_up": None,
}
_EMBED_TEXT_PRICE = 0.12  # a test input: the owner may confirm another price in the shipped file
_RERANK_PRICE_PLACEHOLDER: dict[str, Any] = {"unit": None, "input": None, "source": None, "looked_up": None}
_GPU_PLACEHOLDER: dict[str, Any] = {"type": None, "price_per_hour": None, "source": None, "looked_up": None}


def _load(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict), path
    return loaded


def set_path(raw: dict[str, Any], dotted: str, value: Any) -> None:
    """Set ``dotted`` in ``raw``; the key must already exist."""
    node = raw
    *parents, last = dotted.split(".")
    for part in parents:
        node = node[part]
    assert last in node, f"{dotted} is not in the shipped file"
    node[last] = copy.deepcopy(value)


def fixture_config_raw() -> dict[str, Any]:
    """The shipped ``config.yaml`` as a dict, every owner decision reset to its open placeholder."""
    raw = _load(SHIPPED_CONFIG)
    for dotted, value in CONFIG_PLACEHOLDERS.items():
        set_path(raw, dotted, value)
    return raw


def fixture_prices_raw() -> dict[str, Any]:
    """The shipped ``prices.yaml`` as a dict with the owner's prices reset.

    The embed model gets a fixed text price (an input of the tests) and loses its image price. The two rerank entries are emptied. The VLM entry is keyed by the pinned model ID, which is the
    owner's choice, so every ``models`` key that is neither the embed nor a rerank model ID of the shipped config
    (the pinned VLM, an ``a-large`` model) collapses to the single ``PIN_BEFORE_RUN`` entry.
    """
    config = _load(SHIPPED_CONFIG)
    embed_id = config["models"]["embed"]["model_id"]
    rerank_ids = [config["models"]["rerank"]["model_id"], config["variants"]["a+r-fast"]["rerank_model_id"]]
    raw = _load(SHIPPED_PRICES)
    models: dict[str, Any] = {embed_id: raw["models"][embed_id]}
    models[embed_id]["input"] = _EMBED_TEXT_PRICE
    models[embed_id]["image_input"] = None
    for model_id in rerank_ids:
        assert model_id in raw["models"], model_id
        models[model_id] = dict(_RERANK_PRICE_PLACEHOLDER)
    models[PIN_BEFORE_RUN] = dict(_PRICE_PLACEHOLDER_ENTRY)
    raw["models"] = models
    raw["gpu"] = dict(_GPU_PLACEHOLDER)
    return raw


def dump_yaml(raw: dict[str, Any]) -> str:
    return yaml.safe_dump(raw, sort_keys=False, width=1_000_000)


def fixture_config_text() -> str:
    return dump_yaml(fixture_config_raw())


def fixture_prices_text() -> str:
    return dump_yaml(fixture_prices_raw())


_TMP_DIR = Path(tempfile.mkdtemp(prefix="ptcb-fixtures-"))
atexit.register(shutil.rmtree, _TMP_DIR, ignore_errors=True)
FIXTURE_CONFIG = _TMP_DIR / "config.yaml"
FIXTURE_PRICES = _TMP_DIR / "prices.yaml"
FIXTURE_CONFIG.write_text(fixture_config_text(), encoding="utf-8")
FIXTURE_PRICES.write_text(fixture_prices_text(), encoding="utf-8")
