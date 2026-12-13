"""Fetch selections and prepare outputs of the synthetic world, as digests (DESIGN.md §3.1, §3.7).

``scenario_digests`` runs :func:`select_candidates_for_fetch`, writes the objects it selected the way fetch
leaves them (a manifest with every ninth original absent and every render the archive lacks absent) and runs
``run_prepare``. The digests pin both so that a refactor of the shared rules cannot change a result; the
tests compare them with the values recorded from the code before the refactor.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import io
import json
from pathlib import Path
from typing import Any

from benchmark.common.determinism import canonical_json
from benchmark.datasets.abo import select_candidates_for_fetch
from benchmark.datasets.fetch import _manifest_row, write_manifest
from benchmark.datasets.layout import (
    MANIFEST_NAME,
    METADATA_ARCHIVES,
    prepared_path,
    raw_path,
)
from benchmark.datasets.prepare import run_prepare
from tests.unit.datasets.prepare_raw import make_config
from tests.unit.datasets.world import World, render_members

#: Columns that depend on the JPEG encoder of the Pillow build (sizes of re-encoded files); the encoder-free digests leave them out.
ENCODER_COLUMNS = ("bytes", "sha512")
#: name -> keyword arguments of ``make_config``
SCENARIOS: dict[str, dict[str, Any]] = {
    "small_spin3": {"spin": {"max_queries": 3, "fetch_oversample": 1.5}},
    "small_spin_no_leak_check": {"spin": {"max_queries": 4, "fetch_oversample": 2.0, "phash_max_distance": -1}},
    "small_original_spin2": {"small": "original", "spin": {"max_queries": 2, "fetch_oversample": 1.5, "phash_max_distance": -1}},
    "full_original_spin_off": {"full": "original"},
    "spin_off": {},
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _selection_json(config: Any, raw: Path) -> str:
    selection = select_candidates_for_fetch(raw, config)
    return canonical_json(
        {
            "objects": [dataclasses.asdict(obj) for obj in selection.objects],
            "spin_groups": list(selection.spin_groups),
        }
    )


def _write_fetched(world: World, raw: Path, config: Any) -> str:
    """Write what fetch would leave for the selection and return the selection as canonical JSON."""
    selection = select_candidates_for_fetch(raw, config)
    members = dict(render_members())
    rows: dict[str, dict[str, str]] = {}
    originals = 0
    for obj in selection.objects:
        data = members.get(obj.key) if obj.kind == "render" else world.files.get(obj.key)
        if obj.kind == "original":
            originals += 1
            if originals % 9 == 0:
                data = None
        if data is not None:
            (raw / obj.dest).parent.mkdir(parents=True, exist_ok=True)
            (raw / obj.dest).write_bytes(data)
        rows[obj.key] = _manifest_row(obj, None if data is None else len(data))
    write_manifest(raw / MANIFEST_NAME, rows)
    return _selection_json(config, raw)


def _csv_without(text: str, columns: tuple[str, ...]) -> str:
    rows = list(csv.reader(io.StringIO(text)))
    keep = [i for i, name in enumerate(rows[0]) if name not in columns]
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerows([row[i] for i in keep] for row in rows)
    return out.getvalue()


def scenario_digests(world: World, tmp_path: Path, name: str, *, encoder_free: bool) -> dict[str, str]:
    config = make_config(tmp_path, **SCENARIOS[name])
    raw = raw_path(config.paths.data_dir)
    world.write_raw(raw)
    for archive in METADATA_ARCHIVES:
        (raw / archive).parent.mkdir(parents=True, exist_ok=True)
        (raw / archive).write_bytes(world.files[archive])
    digests = {"selection": _sha(_write_fetched(world, raw, config).encode())}
    meta = run_prepare(config)
    prepared = prepared_path(config.paths.data_dir)
    for path in sorted(prepared.rglob("*")):
        if not path.is_file():
            continue
        relative = str(path.relative_to(prepared))
        data = path.read_bytes()
        if not encoder_free:
            digests[relative] = _sha(data)
        elif path.suffix == ".jpg":
            digests[relative] = "jpg"
        elif relative == "prepare_meta.json":
            meta_json = json.loads(data)
            meta_json.pop("pillow_version")
            digests[relative] = _sha(canonical_json(meta_json).encode())
        elif relative in ("catalog_images.csv", "queries_mvr.csv", "queries_spin.csv"):
            digests[relative] = _sha(_csv_without(data.decode("utf-8"), ENCODER_COLUMNS).encode())
        else:
            digests[relative] = _sha(data)
    digests["fetch_manifest.csv"] = _sha((raw / MANIFEST_NAME).read_bytes())
    assert meta["counts"]["gallery_products"] > 0
    return digests
