"""Side-by-side examples: asset copies, the Markdown section and ``examples.html`` (DESIGN.md §7.1, §7.3, §10.4).

Everything shown comes from ``summary.json -> examples``. The only other input is the image files those entries
name: each is copied into ``report/assets/`` under a name made from its content, ``report.md`` links the copies and
``examples.html`` inlines them as data URIs, so the report directory works without ``data/``.
"""

from __future__ import annotations

import base64
import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import jinja2

from benchmark.config import EXAMPLE_BUCKETS, EXAMPLE_SYSTEMS
from benchmark.io_csv import write_bytes_atomic
from benchmark.report.formatting import ReportError, md_escape, table
from benchmark.report.limitations import correct_listing

ASSETS_DIR = "assets"
REFUSED_CAPTION = "[caption refused by the model]"
EMPTY_CAPTION = "[no caption]"
NO_RESULT = "no result"
BUCKET_LABELS = {bucket: f"{right} right, {wrong} wrong" for bucket, right, wrong in EXAMPLE_BUCKETS}
MIME_BY_SUFFIX = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}

def selection_rule(summary: Mapping[str, Any]) -> str:
    """The selection rule of DESIGN.md §7.1 with the quotas ``analyze`` used (``settings.report.examples``)."""
    quotas = summary["settings"]["report"]["examples"]
    shown = "; ".join(f"{BUCKET_LABELS[b]}: up to {quotas[b]}" for b in BUCKET_LABELS)
    return (
        "Queries with a transport failure are left out of every bucket (they are counted in the appendix). A refused "
        "caption stays eligible: refusing is real behaviour of A. \"Right\" means the right product was found first "
        "(Hit@1), \"wrong\" means it was not. Four buckets are filled in this order: B right and A wrong, A right and "
        "B wrong, C right and A wrong, A right and C wrong. Within a bucket the queries are shuffled with a fixed seed "
        "and taken in that order, skipping any query an earlier bucket already took, until the bucket's quota is filled "
        f"or the bucket is exhausted. Quotas ({shown}). Nothing is picked by hand."
    )


class Image(NamedTuple):
    """An example image: its file name in ``assets/`` (made from its content) and its bytes."""

    name: str
    data: bytes


def image_paths(examples: Sequence[Mapping[str, Any]]) -> list[str]:
    """Every image path the examples name, once each, in order of first use."""
    seen: dict[str, None] = {}
    for example in examples:
        seen.setdefault(example["query_image_path"])
        seen.setdefault(example["correct_image_path"])
        for system in EXAMPLE_SYSTEMS:
            for entry in example["top3"][system]:
                seen.setdefault(entry["image_path"])
    return list(seen)


def load_images(examples: Sequence[Mapping[str, Any]], base_dir: Path) -> dict[str, Image]:
    """Read every example image; returns ``path in summary.json -> Image``. Nothing is written.

    A relative path is read from ``base_dir`` (the repository root, DESIGN.md §10.4). ``ReportError`` for a path that
    does not exist or is not a JPEG or PNG file.
    """
    images: dict[str, Image] = {}
    for path in image_paths(examples):
        source = Path(path)
        if not source.is_absolute():
            source = base_dir / source
        suffix = source.suffix.lower()
        if suffix not in MIME_BY_SUFFIX:
            raise ReportError(f"example image {path}: expected a .jpg or .png file")
        try:
            data = source.read_bytes()
        except FileNotFoundError:
            raise ReportError(f"example image {source} does not exist; the report needs the images named in summary.json") from None
        images[path] = Image(hashlib.sha256(data).hexdigest()[:16] + suffix, data)
    return images


def write_assets(images: Mapping[str, Image], report_dir: Path) -> None:
    """Write the images into ``report_dir/assets``."""
    for image in images.values():
        write_bytes_atomic(report_dir / ASSETS_DIR, image.name, image.data)


def caption_text(example: Mapping[str, Any]) -> str:
    """The caption of A as shown: a refusal and an empty caption get their own marker."""
    if example["a_refused"]:
        return REFUSED_CAPTION
    return example["a_caption"] if example["a_caption"] else EMPTY_CAPTION


def caption_markdown(example: Mapping[str, Any]) -> str:
    """The caption for Markdown: the fixed markers as they are, a model's text escaped."""
    if example["a_refused"] or not example["a_caption"]:
        return caption_text(example)
    return md_escape(example["a_caption"])


def other_listings(example: Mapping[str, Any]) -> int:
    """How many other listings the query's group holds besides the one the photo belongs to (see ``correct_listing``)."""
    return int(example["group_size"]) - 1


def _label(name: str, relevant: bool) -> str:
    return f"{name} (correct)" if relevant else name


def examples_markdown(summary: Mapping[str, Any], images: Mapping[str, Image]) -> str:
    """The example section of ``report.md``: rule, bucket sizes, then each example with its three top-3 rows."""
    sizes, examples = summary["example_bucket_sizes"], summary["examples"]
    shown = {b: sum(1 for e in examples if e["bucket"] == b) for b in BUCKET_LABELS}
    lines = [
        selection_rule(summary),
        "",
        table(
            ["Bucket", "Queries in the bucket", "Shown"],
            [[BUCKET_LABELS[b], str(sizes[b]), str(shown[b])] for b in BUCKET_LABELS],
        ),
        "",
    ]
    if not examples:
        lines.append("No example qualified.")
    for number, example in enumerate(examples, start=1):
        correct = example["correct_item_name"]
        lines += [
            f"#### Example {number}: {BUCKET_LABELS[example['bucket']]} (`{example['query_id']}`)",
            "",
            f"Query photo: ![query photo]({ASSETS_DIR}/{images[example['query_image_path']].name})",
            "",
            f"Caption by A: {caption_markdown(example)}",
            "",
        ]
        rows = []
        for system in EXAMPLE_SYSTEMS:
            entries = example["top3"][system]
            cells = [
                f"![]({ASSETS_DIR}/{images[e['image_path']].name})<br>{md_escape(_label(e['item_name'], e['is_relevant']))}"
                for e in entries
            ]
            rows.append([system, *(cells or [NO_RESULT]), *([""] * (3 - max(len(cells), 1)))])
        lines += [table(["System", "1st", "2nd", "3rd"], rows), ""]
        note = f" Its group has {other_listings(example)} other listing(s)." if other_listings(example) > 0 else ""
        lines += [
            (f"Correct product ({correct_listing(summary['query_set'])}): {md_escape(correct)} "
            f"(`{example['correct_product_id']}`) "
            f"![]({ASSETS_DIR}/{images[example['correct_image_path']].name}).{note}"),
            "",
        ]
    return "\n".join(lines).rstrip("\n")


_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Examples: run {{ run_id }}</title>
<style>
body { font-family: sans-serif; margin: 2em; max-width: 70em; }
.example { border-top: 2px solid #888; margin-top: 2em; padding-top: 1em; }
.row { display: flex; gap: 1em; align-items: flex-start; margin: .5em 0; }
.slot { width: 12em; font-size: .9em; }
.slot img, .photo img { max-width: 12em; max-height: 12em; display: block; }
.correct { font-weight: bold; }
.none { color: #888; font-style: italic; }
</style>
</head>
<body>
<h1>Examples: run {{ run_id }}</h1>
<p>{{ rule }}</p>
<table border="1" cellpadding="4">
<tr><th>Bucket</th><th>Queries in the bucket</th><th>Shown</th></tr>
{% for bucket in buckets %}<tr><td>{{ bucket.label }}</td><td>{{ bucket.size }}</td><td>{{ bucket.shown }}</td></tr>
{% endfor %}</table>
{% if not examples %}<p>No example qualified.</p>{% endif %}
{% for example in examples %}
<div class="example">
<h2>Example {{ loop.index }}: {{ example.label }} <small>({{ example.query_id }})</small></h2>
<div class="photo"><img src="{{ example.query_uri }}" alt="query photo"></div>
<p>Caption by A: <q>{{ example.caption }}</q></p>
{% for system in example.systems %}<div class="row"><strong>{{ system.name }}</strong>
{% for slot in system.slots %}<div class="slot"><img src="{{ slot.uri }}" alt="">
<span{% if slot.relevant %} class="correct"{% endif %}>{{ slot.text }}</span></div>
{% else %}<div class="slot none">{{ no_result }}</div>
{% endfor %}</div>
{% endfor %}<p>Correct product ({{ correct_listing }}): {{ example.correct_name }} ({{ example.correct_id }})
{% if example.others %}<br>Its group has {{ example.others }} other listing(s).{% endif %}</p>
<div class="photo"><img src="{{ example.correct_uri }}" alt="correct product"></div>
</div>
{% endfor %}
</body>
</html>
"""

_ENVIRONMENT = jinja2.Environment(autoescape=True, undefined=jinja2.StrictUndefined, keep_trailing_newline=True)


def _data_uri(image: Image) -> str:
    mime = MIME_BY_SUFFIX[Path(image.name).suffix]
    return f"data:{mime};base64,{base64.b64encode(image.data).decode('ascii')}"


def examples_html(summary: Mapping[str, Any], images: Mapping[str, Image]) -> str:
    """``examples.html``: a self-contained page, thumbnails inlined from the images."""
    examples = summary["examples"]
    sizes = summary["example_bucket_sizes"]

    def uri(path: str) -> str:
        return _data_uri(images[path])

    context = {
        "run_id": summary["run_id"],
        "rule": selection_rule(summary),
        "no_result": NO_RESULT,
        "correct_listing": correct_listing(summary["query_set"]),
        "buckets": [
            {"label": BUCKET_LABELS[b], "size": sizes[b], "shown": sum(1 for e in examples if e["bucket"] == b)}
            for b in BUCKET_LABELS
        ],
        "examples": [
            {
                "label": BUCKET_LABELS[e["bucket"]],
                "query_id": e["query_id"],
                "query_uri": uri(e["query_image_path"]),
                "caption": caption_text(e),
                "systems": [
                    {
                        "name": system,
                        "slots": [
                            {"uri": uri(x["image_path"]), "text": x["item_name"], "relevant": x["is_relevant"]}
                            for x in e["top3"][system]
                        ],
                    }
                    for system in EXAMPLE_SYSTEMS
                ],
                "correct_name": e["correct_item_name"],
                "correct_id": e["correct_product_id"],
                "others": max(other_listings(e), 0),
                "correct_uri": uri(e["correct_image_path"]),
            }
            for e in examples
        ],
    }
    return _ENVIRONMENT.from_string(_HTML).render(context)
