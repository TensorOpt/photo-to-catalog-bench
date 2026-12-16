"""CSV and JSON artifact writers with fixed schemas (DESIGN.md §5.2, §10.1, §10.4).

One writer per artifact of a run directory, each naming its file with the run's UTC timestamp
``YYYYMMDDTHHMMSSZ`` (DESIGN.md §5.7):

- :func:`write_results_csv`           -> ``result_{ts}.csv``
- :func:`write_per_query_csv`         -> ``per_query_{ts}.csv``
- :func:`write_calls_jsonl`           -> ``calls_{ts}.jsonl``
- :func:`write_variability_csv`       -> ``variability_{ts}.csv``
- :func:`write_metrics_csv`           -> ``metrics_{ts}.csv``
- :func:`write_comparison_csv`        -> ``comparison_{ts}.csv``
- :func:`write_latency_comparison_csv` -> ``latency_comparison_{ts}.csv``
- :func:`write_run_config`            -> ``run_config_{ts}.json`` (and :func:`update_run_config`, which adds the diagnostics)
- :func:`write_query_vectors_npz`     -> ``query_vectors_{ts}.npz``
- :func:`write_analysis_json`, :func:`write_summary_json` -> ``analysis_{ts}.json``, ``summary.json`` (strict JSON)

and the readers ``analyze`` uses on a materialised run: :func:`read_per_query_csv`, :func:`read_results_csv`,
:func:`read_calls_jsonl`, :func:`read_variability_csv`.

and the prepared-data files of ``bench data prepare`` (DESIGN.md §3.7), which have no timestamp and are
sorted as the contract says:

- :func:`write_products_jsonl`        -> ``products.jsonl``
- :func:`write_catalog_images_csv`    -> ``catalog_images.csv``
- :func:`write_exclusions_csv`        -> ``exclusions.csv``
- :func:`write_prepare_meta`          -> ``prepare_meta.json``

and the id map and metadata of an index directory (DESIGN.md §4.8, §10.4), written by ``bench index build``:

- :func:`write_index_map_csv`         -> ``index_map.csv``
- :func:`write_index_meta`            -> ``index_meta.json``

Serialisation rules (byte-stable files, DESIGN.md §10.1):

- CSVs are UTF-8, comma-separated, ``\\n`` line ends, header present, written with :mod:`csv`.
- A float cell is ``repr`` of the float; ``None`` and NaN are empty cells. Booleans are lowercase
  ``true`` and ``false``. No cell holds a list or JSON.
- Table rows are mappings keyed by column name and must hold exactly the columns of the schema:
  a missing or unknown column is an error, never a silent default.
- JSON has sorted keys and no NaN: calls lines use :func:`benchmark.common.determinism.canonical_json`;
  the run config is the same data, indented for reading.
- Every file is written to a temporary name in its own directory and then renamed with
  :func:`os.replace`, so a reader never sees a half-written artifact.

Imports ``benchmark.common`` and ``benchmark.config`` and the standard library only. ``config``
does not import this module.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import fields
from pathlib import Path
from typing import Any

import numpy as np

from benchmark.common.determinism import canonical_json, thaw
from benchmark.common.logging_setup import get_logger
from benchmark.common.models import CALL_TYPES, Product, RankedResult
from benchmark.config import (
    _ENV_PLACEHOLDER,
    _SECRET_KEY_RE,
    A_LARGE,
    A_R_FAST,
    OPEN_WEIGHT_VARIANTS,
    QUERY_SETS,
    VARIANT_IDS,
    Config,
)

logger = get_logger(__name__)


def _read_umask() -> int:
    """Return the process umask. The stdlib only reads it by setting it, so this is done once at
    import, before any thread writes files, and restored at once."""
    current = os.umask(0)
    os.umask(current)
    return current


#: ``mkstemp`` creates files with mode 0600; artifacts get what a plain ``open()`` would give.
_ARTIFACT_MODE = 0o666 & ~_read_umask()

REDACTED = "${REDACTED}"

RESULT_HEADER: tuple[str, ...] = ("variant", "query_id", "product_id", "score", "position")

METRICS_HEADER: tuple[str, ...] = (
    "variant",
    "query_id",
    "hit@1",
    "hit@5",
    "hit@10",
    "hit@100",
    "mrr@100",
    "first_relevant_rank",
    "n_results",
)

CATALOG_IMAGES_HEADER: tuple[str, ...] = (
    "image_id", "product_id", "resolution", "path", "width", "height", "bytes", "sha512",
)  # fmt: skip

EXCLUSIONS_HEADER: tuple[str, ...] = ("entity", "id", "reason")

GROUPS_HEADER: tuple[str, ...] = ("group_id", "product_id")

#: ``bench data customer`` (DESIGN.md §3.8): the candidates it fetches below ``data/raw/customer_photos/`` and the record it
#: writes below ``data/prepared/``.
CUSTOMER_CANDIDATES_NAME = "candidates.csv"
CUSTOMER_META_NAME = "customer_meta.json"
CUSTOMER_CANDIDATES_HEADER: tuple[str, ...] = ("position", "group_id", "product_id", "asin", "url", "file", "status")

QUERIES_HEADER: tuple[str, ...] = (
    "query_id", "group_id", "product_id", "role", "source_path", "view_id", "env_map", "frame_index", "yaw_deg",
    "query_path", "width", "height", "bytes", "sha512",
)  # fmt: skip

_COMPARISON_STATS: tuple[str, ...] = (
    "delta",
    "delta_ci_lo",
    "delta_ci_high",
)
_FAMILY_FLAGS: tuple[str, ...] = (
    "significant_raw",
    "in_family",
    "p_value_adjusted",
    "significant",
    "n_common",
)

COMPARISON_HEADER: tuple[str, ...] = (
    "system_a",
    "system_b",
    "metric",
    "value_a",
    "value_b",
    *_COMPARISON_STATS,
    "p_value",
    *_FAMILY_FLAGS,
)

LATENCY_COMPARISON_HEADER: tuple[str, ...] = (
    "system_a",
    "system_b",
    "metric",
    "median_a",
    "median_b",
    *_COMPARISON_STATS,
    "share_first_faster",
    "p_value",
    *_FAMILY_FLAGS,
)

#: The run-directory artifacts that carry the run's timestamp: stem -> extension (DESIGN.md §10.4). The one home of
#: their file names: ``{stem}_{ts}.{extension}``.
RUN_ARTIFACT_EXTENSIONS: Mapping[str, str] = {
    "run_config": "json",
    "per_query": "csv",
    "result": "csv",
    "calls": "jsonl",
    "variability": "csv",
    "query_vectors": "npz",
    "metrics": "csv",
    "comparison": "csv",
    "latency_comparison": "csv",
    "analysis": "json",
}


def artifact_name(stem: str, timestamp: str) -> str:
    """The file name ``{stem}_{timestamp}.{extension}`` of a run artifact; ``ValueError`` for a stem that is not one."""
    if stem not in RUN_ARTIFACT_EXTENSIONS:
        raise ValueError(f"unknown run artifact {stem!r}; expected one of {sorted(RUN_ARTIFACT_EXTENSIONS)}")
    return f"{stem}_{timestamp}.{RUN_ARTIFACT_EXTENSIONS[stem]}"


def find_artifact(run_dir: Path, stem: str) -> tuple[Path, str]:
    """``(path, timestamp)`` of the one ``{stem}_{ts}`` file of ``run_dir``; ``FileNotFoundError`` unless there is exactly one."""
    pattern = artifact_name(stem, "*")
    paths = sorted(run_dir.glob(pattern))
    if len(paths) != 1:
        raise FileNotFoundError(f"{run_dir} must hold exactly one {pattern}, found {len(paths)}")
    return paths[0], paths[0].name.removeprefix(f"{stem}_").removesuffix(f".{RUN_ARTIFACT_EXTENSIONS[stem]}")


def find_run_config(run_dir: Path) -> tuple[Path, str]:
    """``(path, timestamp)`` of the one ``run_config_{ts}.json`` of ``run_dir``; ``FileNotFoundError`` unless there is exactly one."""
    return find_artifact(run_dir, "run_config")


# --- per_query_{ts}.csv (DESIGN.md §5.2) ------------------------------------------------------

_PER_QUERY_SHARED: tuple[str, ...] = (
    "query_id",
    "group_id",
    "product_id",
    "view_id",
    "frame_index",
    "query_bytes",
    "query_width",
    "query_height",
    "pipeline_order",
    "search_order",
    "rerank_order",
    "session",
)
#: Caption pipeline (A and A+R), in the row order of the DESIGN.md §5.2 table. The ``a_`` columns, with the
#: ``a_`` prefix replaced, are also the columns of variant ``a-large`` ("the same order as A's").
PER_QUERY_CAPTION: tuple[str, ...] = (
    "a_caption",
    "a_caption_truncated",
    "a_ms_caption",
    "a_ms_embed",
    "a_ms_search",
    "a_ms_total",
    "a_vlm_input_tokens",
    "a_vlm_output_tokens",
    "a_vlm_image_tokens",
    "a_embed_tokens",
    "r_ms_rerank",
    "r_ms_total",
    "r_billed",
    "r_billed_live",
    "a_vlm_attempts",
    "a_embed_attempts",
    "r_attempts",
    "a_error",
    "r_error",
    "a_ms_total_incl_retries",
    "r_ms_total_incl_retries",
    "a_refused",
)
PER_QUERY_IMAGE: tuple[str, ...] = (
    "q_ms_embed",
    "q_embed_tokens",
    "q_attempts",
    "q_error",
    "q_ms_embed_incl_retries",
    "b_ms_search",
    "b_ms_total",
    "b_ms_total_incl_retries",
    "b_k_final",
    "b_n_images_kept",
    "c_ms_search",
    "c_ms_total",
    "c_ms_total_incl_retries",
)
A_RERANK_FAST_SUFFIXES: tuple[str, ...] = (
    "ms_rerank",
    "ms_total",
    "billed",
    "billed_live",
    "attempts",
    "error",
    "ms_total_incl_retries",
)
OPEN_WEIGHT_SUFFIXES: tuple[str, ...] = (
    "ms_preprocess",
    "ms_embed",
    "ms_search",
    "ms_total",
    "gpu_seconds",
    "k_final",
    "n_images_kept",
    "error",
)


def variant_prefix(variant_id: str) -> str:
    """Column prefix of a variant (DESIGN.md §5.2): ``a-large`` gives ``v_a_large_``, ``a+r-fast`` ``v_a_r_fast_``."""
    return "v_" + variant_id.replace("-", "_").replace("+", "_") + "_"


def _variant_columns(variant_id: str) -> tuple[str, ...]:
    """Columns of one variant (DESIGN.md §5.2), in the order of the section."""
    prefix = variant_prefix(variant_id)
    if variant_id == A_LARGE:
        return tuple(prefix + c[len("a_") :] for c in PER_QUERY_CAPTION if c.startswith("a_"))
    if variant_id == A_R_FAST:
        return tuple(prefix + s for s in A_RERANK_FAST_SUFFIXES)
    if variant_id in OPEN_WEIGHT_VARIANTS:
        return tuple(prefix + s for s in OPEN_WEIGHT_SUFFIXES)
    raise ValueError(f"unknown variant {variant_id!r}; expected one of {VARIANT_IDS}")


def per_query_header(variants: Sequence[str]) -> tuple[str, ...]:
    """Header of ``per_query_{ts}.csv`` for the active ``variants``.

    Shared fields, caption pipeline, image pipeline, then the variants in the fixed order of
    ``VARIANT_IDS`` whatever the order of ``variants`` (DESIGN.md §5.2, never the flag order).
    """
    if len(set(variants)) != len(variants):
        raise ValueError(f"duplicate variant in {list(variants)}")
    unknown = [v for v in variants if v not in VARIANT_IDS]
    if unknown:
        raise ValueError(f"unknown variant {unknown[0]!r}; expected one of {VARIANT_IDS}")
    header = [*_PER_QUERY_SHARED, *PER_QUERY_CAPTION, *PER_QUERY_IMAGE]
    for variant_id in VARIANT_IDS:
        if variant_id in variants:
            header.extend(_variant_columns(variant_id))
    return tuple(header)


# --- calls_{ts}.jsonl (DESIGN.md §10.4) -------------------------------------------------------

CALL_KEYS: frozenset[str] = frozenset(
    {
        "query_id",
        "session",
        "phase",
        "pipeline",
        "system",
        "call",
        "model_id",
        "model_id_returned",
        "attempts",
        "connection_reused",
        "stale_reconnects",
        "n_items_total",
        "n_items_cached",
        "n_items_sent",
        "failed_attempts",
        "error_code",
        "refused",
        "refusal_reason",
        "caption_truncated",
        "ms",
        "ms_incl_retries",
        "usage",
        "cache_keys",
        "cache_namespace",
        "cache_status",
        "local_cache_hit",
    }
)
PHASE_WARMUP, PHASE_MEASURED, PHASE_SMOKE, PHASE_VARIABILITY, PHASE_REPLAY_FILL = (
    "warmup", "measured", "smoke", "variability", "replay_fill"
)  # fmt: skip
#: The ``run_mode`` of ``run_config_{ts}.json`` (DESIGN.md §5.7); the one home.
RUN_MODE_MEASURED, RUN_MODE_SMOKE, RUN_MODE_VARIABILITY, RUN_MODE_REPLAY = "measured", "smoke", "variability", "replay"
#: The modes ``bench analyze --run`` takes; a variability run goes to ``--variability-run``.
ANALYZED_RUN_MODES: tuple[str, ...] = (RUN_MODE_MEASURED, RUN_MODE_SMOKE, RUN_MODE_REPLAY)
REPEAT_SYSTEM_PREFIX = "A-rep"


def repeat_system_id(repeat: int) -> str:
    """The ID of caption repeat ``repeat`` in ``result_{ts}.csv`` and ``progress.jsonl``: ``A-rep0``, ``A-rep1`` ... (DESIGN.md §5.8)."""
    if repeat < 0:
        raise ValueError(f"repeat must be >= 0, got {repeat}")
    return f"{REPEAT_SYSTEM_PREFIX}{repeat}"


CALL_PHASES: tuple[str, ...] = (PHASE_WARMUP, PHASE_MEASURED, PHASE_SMOKE, PHASE_VARIABILITY, PHASE_REPLAY_FILL)


# --- cells ------------------------------------------------------------------------------------


def _float_cell(value: float | None) -> str:
    """Float cell: empty for ``None`` or NaN, else the shortest round-trip ``repr``.

    ``float()`` first, so a numpy float prints as ``0.5`` and not ``np.float64(0.5)``.
    """
    if value is None or math.isnan(value):
        return ""
    return repr(float(value))


def _bool_cell(value: bool | None) -> str:
    """Boolean cell: lowercase ``true`` or ``false``; ``None`` is empty."""
    if value is None:
        return ""
    return "true" if value else "false"


def _cell(value: Any) -> str:
    """One CSV cell: exhaustive over the scalar types a row may hold."""
    if value is None:
        return ""
    if isinstance(value, bool):  # before int: bool is an int
        return _bool_cell(value)
    if isinstance(value, float):
        return _float_cell(value)
    if isinstance(value, (int, str)):
        return str(value)
    raise TypeError(f"a CSV cell must be None, bool, int, float or str, not {type(value).__name__}")


# --- atomic writing ---------------------------------------------------------------------------


def write_bytes_atomic(output_dir: str | Path, filename: str, data: bytes) -> Path:
    """Write ``data`` to ``output_dir/filename`` via a temporary name, fsync and ``os.replace``.

    The one atomic writer of the repository; prepared images use it too (DESIGN.md §3.7).
    """
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    handle, temp_name = tempfile.mkstemp(dir=directory, prefix=f".{filename}.", suffix=".tmp")
    replaced = False
    try:
        with os.fdopen(handle, "wb") as temp_file:
            os.fchmod(temp_file.fileno(), _ARTIFACT_MODE)
            temp_file.write(data)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_name, path)
        replaced = True
    finally:
        if not replaced:
            Path(temp_name).unlink(missing_ok=True)
    return path


def _write_atomic(output_dir: str | Path, filename: str, text: str) -> Path:
    """Write ``text`` (UTF-8) to ``output_dir/filename`` via :func:`write_bytes_atomic`."""
    path = write_bytes_atomic(output_dir, filename, text.encode("utf-8"))
    logger.info("wrote %s", path)
    return path


def _write_json_document(document: Mapping[str, Any], filename: str, output_dir: str | Path) -> Path:
    """Write a JSON artifact: sorted keys, indented, no NaN (``ValueError``), ending with a newline."""
    text = json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return _write_atomic(output_dir, filename, text + "\n")


def _table_text(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def _check_columns(row: Mapping[str, Any], header: Sequence[str]) -> None:
    missing = [c for c in header if c not in row]
    unknown = [c for c in row if c not in header]
    if missing or unknown:
        raise ValueError(f"row columns differ from the schema: missing {missing}, unknown {unknown}")


def _write_table(
    header: Sequence[str],
    rows: Iterable[Mapping[str, Any]],
    filename: str,
    output_dir: str | Path,
) -> Path:
    cells: list[list[str]] = []
    for row in rows:
        _check_columns(row, header)
        cells.append([_cell(row[column]) for column in header])
    return _write_atomic(output_dir, filename, _table_text(header, cells))


# --- writers ----------------------------------------------------------------------------------


def write_results_csv(
    results_by_variant: Mapping[str, Sequence[RankedResult]],
    timestamp: str,
    output_dir: str | Path,
) -> Path:
    """Write ``result_{ts}.csv``: one row per ranked doc, ``variant`` = system or variant ID.

    ``position`` is the 1-based index into ``RankedResult.docs``, derived here and never stored
    (DESIGN.md §10.1). Variants and queries are written in the order given.
    """
    rows = [
        [variant_id, result.query_id, doc.doc_id, _float_cell(doc.score), str(position)]
        for variant_id, results in results_by_variant.items()
        for result in results
        for position, doc in enumerate(result.docs, start=1)
    ]
    return _write_atomic(output_dir, artifact_name("result", timestamp), _table_text(RESULT_HEADER, rows))


def write_per_query_csv(
    rows: Iterable[Mapping[str, Any]],
    timestamp: str,
    output_dir: str | Path,
    *,
    variants: Sequence[str],
) -> Path:
    """Write ``per_query_{ts}.csv``: the scalar fields of DESIGN.md §5.2, one row per query.

    ``variants`` are the active variant IDs; their columns follow the fixed variant order.
    Every row must hold exactly the columns of :func:`per_query_header`, ``None`` for an empty cell.
    """
    return _write_table(per_query_header(variants), rows, artifact_name("per_query", timestamp), output_dir)


def write_calls_jsonl(
    calls: Iterable[Mapping[str, Any]], timestamp: str, output_dir: str | Path, *, copied: bytes = b""
) -> Path:
    """Write ``calls_{ts}.jsonl``: one canonical JSON object per API call (DESIGN.md §10.4).

    ``copied`` is a prefix written first, byte for byte: the source run's calls file in a replay (DESIGN.md §5.9).
    """
    lines: list[str] = []
    for call in calls:
        keys = set(call)
        if keys != CALL_KEYS:
            raise ValueError(
                f"call keys differ from the schema: missing {sorted(CALL_KEYS - keys)}, "
                f"unknown {sorted(keys - CALL_KEYS)}"
            )
        if call["phase"] not in CALL_PHASES:
            raise ValueError(f"unknown call phase {call['phase']!r}; expected one of {CALL_PHASES}")
        if call["call"] not in CALL_TYPES:
            raise ValueError(f"unknown call type {call['call']!r}; expected one of {CALL_TYPES}")
        lines.append(canonical_json(call) + "\n")
    path = write_bytes_atomic(output_dir, artifact_name("calls", timestamp), copied + "".join(lines).encode("utf-8"))
    logger.info("wrote %s", path)
    return path


def write_variability_csv(rows: Iterable[Mapping[str, Any]], timestamp: str, output_dir: str | Path) -> Path:
    """Write ``variability_{ts}.csv``: ``query_id, repeat, caption, caption_truncated, refused, error`` (DESIGN.md §5.8).

    Rows are written in the order given; each must hold exactly these columns.
    """
    return _write_table(VARIABILITY_HEADER, rows, artifact_name("variability", timestamp), output_dir)


def write_metrics_csv(
    rows: Iterable[Mapping[str, Any]], timestamp: str, output_dir: str | Path
) -> Path:
    """Write ``metrics_{ts}.csv``: one row per (system, measured query), columns of DESIGN.md §10.4."""
    return _write_table(METRICS_HEADER, rows, artifact_name("metrics", timestamp), output_dir)


def write_comparison_csv(
    rows: Iterable[Mapping[str, Any]], timestamp: str, output_dir: str | Path
) -> Path:
    """Write ``comparison_{ts}.csv``: the 14-column house schema, one row per (contrast, metric).

    Cells are empty for ``None`` or NaN; flags are lowercase ``true`` and ``false``;
    ``p_value_adjusted`` and ``significant`` are ``None`` on rows outside a family.
    """
    return _write_table(COMPARISON_HEADER, rows, artifact_name("comparison", timestamp), output_dir)


def write_latency_comparison_csv(
    rows: Iterable[Mapping[str, Any]], timestamp: str, output_dir: str | Path
) -> Path:
    """Write ``latency_comparison_{ts}.csv``: one row per (contrast, latency metric), DESIGN.md §10.4."""
    return _write_table(
        LATENCY_COMPARISON_HEADER, rows, artifact_name("latency_comparison", timestamp), output_dir
    )


def write_run_config(
    config: Config,
    timestamp: str,
    output_dir: str | Path,
    *,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write ``run_config_{ts}.json`` in the shape of DESIGN.md §10.4.

    The resolved snapshot (``Config.snapshot()``, where a secret is already its ``${VAR}`` name: the
    environment is never read, so a secret value cannot reach the file, DESIGN.md §9.1) sits under ``config``,
    and ``seed`` is a top-level key. ``extra`` holds the other top-level items of the run (``variants``, the
    active list, resolved models, hashes, mode, diagnostics); it may not reuse ``config`` or ``seed``, and
    secret-named keys in it go through :func:`_redact_secrets`. Keys are sorted and the file ends with a newline.
    """
    payload: dict[str, Any] = {RUN_CONFIG_SNAPSHOT_KEY: config.snapshot(), "seed": config.seed}
    if extra is not None:
        clash = sorted(set(extra) & set(payload))
        if clash:
            raise ValueError(f"extra items may not overwrite {clash}")
        payload.update(_redact_secrets(dict(extra)))
    return _write_run_config_payload(payload, timestamp, output_dir)


def _write_run_config_payload(payload: Mapping[str, Any], timestamp: str, output_dir: str | Path) -> Path:
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return _write_atomic(output_dir, artifact_name("run_config", timestamp), text + "\n")


#: The top-level key holding the resolved config in ``run_config_{ts}.json`` (DESIGN.md §10.4).
RUN_CONFIG_SNAPSHOT_KEY = "config"
#: Top-level keys of ``run_config_{ts}.json`` that are fixed when the run starts; an update never sets them.
RUN_CONFIG_FIXED_KEYS = frozenset({RUN_CONFIG_SNAPSHOT_KEY, "seed", "variants", "run_id"})

#: Name of the ID array of ``query_vectors_{ts}.npz`` (DESIGN.md §10.4).
QUERY_IDS_ARRAY = "query_ids"


def update_run_config(output_dir: str | Path, timestamp: str, updates: Mapping[str, Any]) -> Path:
    """Set top-level run items of an existing ``run_config_{ts}.json`` (materialisation, DESIGN.md §5.7).

    Reads the file back, sets each key of ``updates`` and writes it again atomically in the same format as
    :func:`write_run_config`. The config and the items fixed at the start (:data:`RUN_CONFIG_FIXED_KEYS`) are never
    touched: such a key in ``updates`` is a ``ValueError``, and secret-named keys go through :func:`_redact_secrets`.
    """
    path = Path(output_dir) / artifact_name("run_config", timestamp)
    payload = json.loads(path.read_text(encoding="utf-8"))
    clash = sorted(set(updates) & RUN_CONFIG_FIXED_KEYS)
    if clash:
        raise ValueError(f"updates may not overwrite {clash}")
    payload.update(_redact_secrets(dict(updates)))
    return _write_run_config_payload(payload, timestamp, output_dir)


def write_query_vectors_npz(
    query_ids: Sequence[str],
    arrays: Mapping[str, np.ndarray],
    timestamp: str,
    output_dir: str | Path,
) -> Path:
    """Write ``query_vectors_{ts}.npz``: ``query_ids`` (fixed-width Unicode) and the named 2D float32 arrays.

    Loads with ``allow_pickle=False`` (DESIGN.md §10.4). Every array has one row per query ID.
    """
    if QUERY_IDS_ARRAY in arrays:
        raise ValueError(f"{QUERY_IDS_ARRAY} is the name of the ID array, not of a vector array")
    for name, array in arrays.items():
        if array.ndim != 2 or array.dtype != np.float32 or array.shape[0] != len(query_ids):
            raise ValueError(
                f"{name} must be a 2D float32 array with {len(query_ids)} rows, got {array.ndim}-D "
                f"{array.dtype} with shape {array.shape}"
            )
    buffer = io.BytesIO()
    np.savez(buffer, **{QUERY_IDS_ARRAY: np.array(list(query_ids), dtype=str)}, **arrays)
    path = write_bytes_atomic(output_dir, artifact_name("query_vectors", timestamp), buffer.getvalue())
    logger.info("wrote %s", path)
    return path


def _redact_secrets(node: Any, *, secret: bool = False) -> Any:
    """Return a copy of ``node`` where every string under a secret-named key is redacted.

    A key matching ``_SECRET_KEY_RE`` (api_key, token, secret, password, credential) marks its
    whole subtree as secret. A string there is kept only when it is a whole-value ``${VAR}``
    placeholder (a name, DESIGN.md §9.1) and becomes ``${REDACTED}`` otherwise. Numbers, booleans
    and ``None`` are never secret values (``max_tokens: 150``) and stay.
    """
    if isinstance(node, Mapping):
        return {
            key: _redact_secrets(
                value, secret=secret or (isinstance(key, str) and _SECRET_KEY_RE.search(key) is not None)
            )
            for key, value in node.items()
        }
    if isinstance(node, (list, tuple)):
        return [_redact_secrets(item, secret=secret) for item in node]
    if secret and isinstance(node, str) and _ENV_PLACEHOLDER.match(node) is None:
        return REDACTED
    return node


# --- prepared data (DESIGN.md §3.7) ------------------------------------------------------------


#: File names of prepared files that later commands read (DESIGN.md §3.7); the one home of writers and readers.
PRODUCTS_NAME = "products.jsonl"
CATALOG_IMAGES_NAME = "catalog_images.csv"
GROUPS_NAME = "groups.csv"
#: Directory of the small catalog images below ``data/prepared/`` (DESIGN.md §3.6, §3.7).
CATALOG_SMALL_DIR = "catalog_small"

#: Roles of a query (DESIGN.md §3.3, §3.7).
ROLE_MEASURED, ROLE_WARMUP, ROLE_SMOKE = "measured", "warmup", "smoke"
QUERY_ROLES = (ROLE_MEASURED, ROLE_WARMUP, ROLE_SMOKE)


def queries_name(query_set: str) -> str:
    """File name of the query CSV of ``query_set`` (DESIGN.md §3.7)."""
    return f"queries_{query_set}.csv"


def write_products_jsonl(products: Iterable[Product], output_dir: str | Path) -> Path:
    """Write ``products.jsonl``: one canonical JSON line per gallery product, sorted by ``product_id``.

    A line has the fields of :class:`~benchmark.common.models.Product` (the one home of the schema),
    containers as JSON arrays and objects.
    """
    lines = sorted(
        (product.product_id, canonical_json({f.name: thaw(getattr(product, f.name)) for f in fields(Product)}) + "\n")
        for product in products
    )
    return _write_atomic(output_dir, PRODUCTS_NAME, "".join(text for _, text in lines))


def write_catalog_images_csv(rows: Iterable[Mapping[str, Any]], output_dir: str | Path) -> Path:
    """Write ``catalog_images.csv`` sorted by ``product_id, image_id, resolution``."""
    ordered = sorted(rows, key=lambda row: (row["product_id"], row["image_id"], row["resolution"]))
    return _write_table(CATALOG_IMAGES_HEADER, ordered, CATALOG_IMAGES_NAME, output_dir)


def write_exclusions_csv(rows: Iterable[Mapping[str, Any]], output_dir: str | Path) -> Path:
    """Write ``exclusions.csv`` sorted by ``entity, id, reason``."""
    ordered = sorted(rows, key=lambda row: (row["entity"], row["id"], row["reason"]))
    return _write_table(EXCLUSIONS_HEADER, ordered, "exclusions.csv", output_dir)


def write_groups_csv(rows: Iterable[Mapping[str, Any]], output_dir: str | Path) -> Path:
    """Write ``groups.csv`` sorted by ``group_id, product_id``."""
    ordered = sorted(rows, key=lambda row: (row["group_id"], row["product_id"]))
    return _write_table(GROUPS_HEADER, ordered, GROUPS_NAME, output_dir)


def write_queries_csv(rows: Iterable[Mapping[str, Any]], query_set: str, output_dir: str | Path) -> Path:
    """Write ``queries_<query_set>.csv`` sorted by ``query_id``; a column that does not apply is ``None`` (empty)."""
    if query_set not in QUERY_SETS:
        raise ValueError(f"unknown query set {query_set!r}, expected one of {list(QUERY_SETS)}")
    ordered = sorted(rows, key=lambda row: row["query_id"])
    return _write_table(QUERIES_HEADER, ordered, queries_name(query_set), output_dir)


def write_customer_candidates_csv(rows: Iterable[Mapping[str, Any]], output_dir: str | Path) -> Path:
    """Write ``candidates.csv`` of ``bench data customer`` (DESIGN.md §3.8) in the order given (the order of the walk)."""
    return _write_table(CUSTOMER_CANDIDATES_HEADER, rows, CUSTOMER_CANDIDATES_NAME, output_dir)


def write_customer_meta(meta: Mapping[str, Any], output_dir: str | Path) -> Path:
    """Write ``customer_meta.json``: sorted keys, indented, no NaN, ending with a newline."""
    return _write_json_document(meta, CUSTOMER_META_NAME, output_dir)


#: File name of the record that marks a finished prepare (DESIGN.md §3.7).
PREPARE_META_NAME = "prepare_meta.json"


def write_prepare_meta(meta: Mapping[str, Any], output_dir: str | Path) -> Path:
    """Write ``prepare_meta.json``: sorted keys, indented, no NaN, ending with a newline."""
    return _write_json_document(meta, PREPARE_META_NAME, output_dir)


# --- index directories (DESIGN.md §4.8, §10.4) --------------------------------------------------


#: File names of an index directory (DESIGN.md §9.3); the one home of the build and of the loader. ``index.faiss`` is
#: written by the index module itself (FAISS writes it), the logs are appended there.
INDEX_FILE_NAME = "index.faiss"
INDEX_MAP_NAME = "index_map.csv"
INDEX_META_NAME = "index_meta.json"
BUILD_LOG_NAME = "build_log.jsonl"
PROBE_LOG_NAME = "probe_log.jsonl"

INDEX_MAP_HEADER: tuple[str, ...] = ("row_idx", "entry_id", "product_id")


def write_index_map_csv(rows: Iterable[Mapping[str, Any]], output_dir: str | Path) -> Path:
    """Write ``index_map.csv`` in the order given (the row order of the FAISS index, DESIGN.md §4.8)."""
    return _write_table(INDEX_MAP_HEADER, rows, INDEX_MAP_NAME, output_dir)


def write_index_meta(meta: Mapping[str, Any], output_dir: str | Path) -> Path:
    """Write ``index_meta.json``: sorted keys, indented, no NaN, ending with a newline."""
    return _write_json_document(meta, INDEX_META_NAME, output_dir)


# --- readers of run files (DESIGN.md §5.2, §10.4) ----------------------------------------------

_PER_QUERY_STR_COLUMNS = frozenset(
    {"query_id", "group_id", "product_id", "view_id", "pipeline_order", "search_order", "rerank_order", "a_caption", "v_a_large_caption"}
)
_PER_QUERY_INT_COLUMNS = frozenset(
    {"frame_index", "query_bytes", "query_width", "query_height", "session"}
)


def _per_query_kind(column: str) -> str:
    """``str``, ``bool``, ``int`` or ``float``: the type of a ``per_query_{ts}.csv`` column (DESIGN.md §5.2)."""
    if column in _PER_QUERY_STR_COLUMNS or column.endswith("_error"):
        return "str"
    if column.endswith(("_refused", "_truncated")):
        return "bool"
    if column in _PER_QUERY_INT_COLUMNS or column.endswith(("_attempts", "k_final", "n_images_kept")):
        return "int"
    return "float"


def _read_cell(kind: str, cell: str, where: str) -> str | bool | int | float | None:
    """One typed cell; the empty cell is ``None`` (the writers' encoding of a missing value)."""
    if cell == "":
        return None
    try:
        match kind:
            case "str":
                return cell
            case "bool":
                if cell not in ("true", "false"):
                    raise ValueError(f"expected true or false, got {cell!r}")
                return cell == "true"
            case "int":
                return int(cell)
            case "float":
                return float(cell)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from exc
    raise ValueError(f"unknown cell kind {kind!r}")


def read_per_query_csv(path: str | Path, variants: Sequence[str]) -> list[dict[str, Any]]:
    """The rows of ``per_query_{ts}.csv`` with typed cells and ``None`` for an empty cell, in file order.

    The header must equal :func:`per_query_header` of ``variants`` exactly; otherwise ``ValueError``.
    """
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        expected = list(per_query_header(variants))
        if header != expected:
            raise ValueError(f"{path}: the header differs from the per-query schema for variants {list(variants)}")
        kinds = [_per_query_kind(column) for column in expected]
        rows: list[dict[str, Any]] = []
        for number, cells in enumerate(reader, start=2):
            if len(cells) != len(expected):
                raise ValueError(f"{path} line {number}: {len(cells)} cells, expected {len(expected)}")
            rows.append(
                {
                    column: _read_cell(kind, cell, f"{path} line {number}, column {column}")
                    for column, kind, cell in zip(expected, kinds, cells, strict=True)
                }
            )
    return rows


def read_results_csv(path: str | Path) -> dict[str, dict[str, list[tuple[str, float]]]]:
    """``result_{ts}.csv`` as ``variant -> query_id -> [(product_id, score), ...]`` in rank order.

    ``ValueError`` for another header, or positions that are not 1, 2, 3 ... per (variant, query).
    A (variant, query) with no row (a failed or refused stage) is simply absent.
    """
    path = Path(path)
    results: dict[str, dict[str, list[tuple[str, float]]]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if header != list(RESULT_HEADER):
            raise ValueError(f"{path}: the header differs from {list(RESULT_HEADER)}")
        for number, cells in enumerate(reader, start=2):
            if len(cells) != len(RESULT_HEADER):
                raise ValueError(f"{path} line {number}: {len(cells)} cells, expected {len(RESULT_HEADER)}")
            variant, query_id, product_id, score, position = cells
            ranking = results.setdefault(variant, {}).setdefault(query_id, [])
            try:
                parsed = (int(position), float(score))
            except ValueError as exc:
                raise ValueError(f"{path} line {number}: {exc}") from exc
            if parsed[0] != len(ranking) + 1:
                raise ValueError(f"{path} line {number}: position {parsed[0]} follows {len(ranking)} rows of {variant} {query_id}")
            ranking.append((product_id, parsed[1]))
    return results


def read_calls_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """The objects of ``calls_{ts}.jsonl`` in file order; ``ValueError`` for a line that is not an object with the call keys."""
    path = Path(path)
    calls: list[dict[str, Any]] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            call = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path} line {number}: not JSON ({exc})") from exc
        if not isinstance(call, dict) or set(call) != CALL_KEYS:
            raise ValueError(f"{path} line {number}: not a call object with the keys of DESIGN.md §10.4")
        calls.append(call)
    return calls


VARIABILITY_HEADER: tuple[str, ...] = ("query_id", "repeat", "caption", "caption_truncated", "refused", "error")


def read_variability_csv(path: str | Path) -> list[dict[str, Any]]:
    """The rows of ``variability_{ts}.csv`` (DESIGN.md §5.8) with typed cells, ``None`` for an empty one."""
    path = Path(path)
    kinds = {"query_id": "str", "repeat": "int", "caption": "str", "caption_truncated": "bool", "refused": "bool", "error": "str"}
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        if next(reader, None) != list(VARIABILITY_HEADER):
            raise ValueError(f"{path}: the header differs from {list(VARIABILITY_HEADER)}")
        rows: list[dict[str, Any]] = []
        for number, cells in enumerate(reader, start=2):
            if len(cells) != len(VARIABILITY_HEADER):
                raise ValueError(f"{path} line {number}: {len(cells)} cells, expected {len(VARIABILITY_HEADER)}")
            rows.append(
                {c: _read_cell(kinds[c], cell, f"{path} line {number}, column {c}") for c, cell in zip(VARIABILITY_HEADER, cells, strict=True)}
            )
    return rows


def write_analysis_json(analysis: Mapping[str, Any], timestamp: str, output_dir: str | Path) -> Path:
    """Write ``analysis_{ts}.json``: strict JSON (no NaN), sorted keys, indented, ending with a newline."""
    return _write_json_document(analysis, artifact_name("analysis", timestamp), output_dir)


SUMMARY_NAME = "summary.json"


#: The top-level keys of ``summary.json`` (DESIGN.md §10.4): what ``analyze`` writes and ``report`` requires.
SUMMARY_KEYS = frozenset(
    {
        "run_id", "replay_of", "query_set", "gallery", "n_queries", "systems", "actual_spend_usd", "manifest",
        "contrasts", "cost_contrasts", "indexing_cost", "example_bucket_sizes", "examples", "power",
        "by_product_type", "sensitivity", "variability", "settings", "flags",
    }
)


def write_summary_json(summary: Mapping[str, Any], output_dir: str | Path) -> Path:
    """Write ``summary.json``: strict JSON (``allow_nan=False``, a missing value is ``null``), sorted keys, indented.

    ``ValueError`` unless the top-level keys are exactly :data:`SUMMARY_KEYS`.
    """
    if set(summary) != SUMMARY_KEYS:
        raise ValueError(f"summary.json must hold exactly the keys {sorted(SUMMARY_KEYS)}, got {sorted(summary)}")
    return _write_json_document(summary, SUMMARY_NAME, output_dir)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not valid JSON")


def read_summary_json(path: str | Path) -> dict[str, Any]:
    """Read ``summary.json`` as strict JSON (``NaN`` and ``Infinity`` are errors); ``ValueError`` for anything else.

    ``FileNotFoundError`` when the file does not exist: ``report`` needs ``bench analyze`` first (DESIGN.md §9.3).
    """
    text = Path(path).read_text(encoding="utf-8")
    try:
        loaded = json.loads(text, parse_constant=_reject_constant)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"{path}: the top level must be an object")  # noqa: TRY004 (every parse failure is a ValueError)
    return loaded
