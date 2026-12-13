"""Product document text (DESIGN.md §3.2).

Python cleans every value and passes exactly the variables of the contract to the template in
``config/doc_template.txt``; the template only orders clauses and omits empty ones. The rendered text is
NFC-normalised, whitespace-normalised and cut to the character and byte caps.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import jinja2

from benchmark.datasets.abo import Listing, english_values

_TRAILING_PERIODS = re.compile(r"[.\s]+$")


@dataclass(frozen=True)
class DocumentFields:
    """The cleaned values of one listing: the variable contract of the template plus ``lang_tags``."""

    item_name: str
    brand: str | None
    product_type: str | None  # every value, joined with ", "
    first_product_type: str | None  # the first value only (``products.jsonl``)
    color: str | None
    material: str | None
    model: str | None
    bullets: tuple[str, ...]
    lang_tags: Mapping[str, str]  # winning tag per tagged field that has an English tag


@dataclass(frozen=True)
class CappedText:
    text: str
    capped: bool


def clean_text(text: str) -> str:
    """NFC, whitespace runs collapsed to one space, ends trimmed, trailing periods removed."""
    normalised = " ".join(unicodedata.normalize("NFC", text).split())
    return _TRAILING_PERIODS.sub("", normalised)


def _entries(listing: Listing, field: str) -> list[Mapping[str, str]]:
    value = listing.raw_fields.get(field) or []
    if not isinstance(value, list):
        raise TypeError(f"{listing.product_id}: field {field!r} is not a list")
    return value


def _cleaned(values: Sequence[str]) -> tuple[str, ...]:
    return tuple(cleaned for cleaned in (clean_text(value) for value in values) if cleaned)


def _joined(values: Sequence[str]) -> str | None:
    return ", ".join(values) or None


def document_fields(listing: Listing, preference: Sequence[str]) -> DocumentFields | None:
    """Apply the language rule per field and clean the values; ``None`` when there is no English ``item_name``."""
    name = clean_text(listing.english_name) if listing.english_name is not None else ""
    if not name:
        return None
    tags: dict[str, str] = {}

    def tagged(field: str) -> tuple[str, ...]:
        tag, values = english_values(_entries(listing, field), preference)
        if tag is not None:
            tags[field] = tag
        return _cleaned(values)

    def untagged(field: str) -> tuple[str, ...]:
        return _cleaned([entry["value"] for entry in _entries(listing, field)])

    tags["item_name"] = english_values(_entries(listing, "item_name"), preference)[0] or ""
    brand, color, material = tagged("brand"), tagged("color"), tagged("material")
    model_name, bullets = tagged("model_name"), tagged("bullet_point")
    product_types = untagged("product_type")
    model = " ".join(part for part in (_joined(model_name), _joined(untagged("model_number"))) if part)
    return DocumentFields(
        item_name=name,
        brand=_joined(brand),
        product_type=_joined(product_types),
        first_product_type=product_types[0] if product_types else None,
        color=_joined(color),
        material=_joined(material),
        model=model or None,
        bullets=bullets,
        lang_tags=tags,
    )


def load_template(path: Path) -> jinja2.Template:
    """The document template, rendered with ``StrictUndefined`` and without HTML escaping."""
    environment = jinja2.Environment(undefined=jinja2.StrictUndefined, autoescape=False)
    return environment.from_string(path.read_text(encoding="utf-8"))


def render_document(template: jinja2.Template, fields: DocumentFields) -> str:
    """Render the (uncapped) document: the template output, NFC, whitespace normalised."""
    text = template.render(
        item_name=fields.item_name,
        brand=fields.brand,
        product_type=fields.product_type,
        color=fields.color,
        material=fields.material,
        model=fields.model,
        bullets=list(fields.bullets),
    )
    return " ".join(unicodedata.normalize("NFC", text).split())


def cap_text(text: str, char_cap: int, byte_cap: int) -> CappedText:
    """Cut to ``char_cap`` code points, then to ``byte_cap`` UTF-8 bytes at a code-point boundary, then
    trim trailing whitespace; ``capped`` is true when either cut applied."""
    capped = len(text) > char_cap
    text = text[:char_cap]
    encoded = text.encode("utf-8")
    if len(encoded) > byte_cap:
        cut = byte_cap
        while cut > 0 and encoded[cut] & 0xC0 == 0x80:  # a UTF-8 continuation byte: back up to the lead byte
            cut -= 1
        text, capped = encoded[:cut].decode("utf-8"), True
    return CappedText(text.rstrip(), capped)
