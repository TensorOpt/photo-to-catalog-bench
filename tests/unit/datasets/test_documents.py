"""Language rule, document text and caps (DESIGN.md §3.2, §9.4)."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import jinja2
import pytest

from benchmark.datasets.abo import (
    DOCUMENT_FIELDS,
    Listing,
    clean_text,
    english_values,
    read_listings,
)
from benchmark.datasets.documents import (
    CappedText,
    DocumentFields,
    cap_text,
    document_fields,
    load_template,
    render_document,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
PREFERENCE = ("en_US",)


def tagged(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"language_tag": tag, "value": value} for tag, value in pairs]


def listing_with(**raw: object) -> Listing:
    """A listing whose raw fields are ``raw``; ``item_name`` defaults to a US English name."""
    raw.setdefault("item_name", tagged(("en_US", "Chair")))
    names = raw["item_name"]
    assert isinstance(names, list)
    tag, values = english_values(names, PREFERENCE)
    english = (clean_text(values[0]) or None) if values else None
    return Listing("X@amazon.com", "X", "amazon.com", english, ("img",), None, None, item_name_tag=tag, raw_fields=raw)


def fields_of(**raw: object) -> DocumentFields:
    fields = document_fields(listing_with(**raw), PREFERENCE)
    assert fields is not None
    return fields


@pytest.fixture(scope="module")
def template() -> jinja2.Template:
    return load_template(REPO_ROOT / "config" / "doc_template.txt")


def render(template: jinja2.Template, **raw: object) -> str:
    return render_document(template, fields_of(**raw))


# --- language rule ---------------------------------------------------------------------------


def test_en_gb_beats_en_in() -> None:
    entries = tagged(("en_IN", "Indian"), ("en_GB", "British"))
    assert english_values(entries, PREFERENCE) == ("en_GB", ("British",))


def test_en_us_wins_whenever_present() -> None:
    entries = tagged(("en_GB", "British"), ("en_AU", "Aussie"), ("en_US", "American"), ("en_CA", "Canadian"))
    assert english_values(entries, PREFERENCE) == ("en_US", ("American",))


def test_bare_en_only_when_no_regional_english() -> None:
    assert english_values(tagged(("en", "Plain"), ("en_IN", "Indian")), PREFERENCE) == ("en_IN", ("Indian",))
    assert english_values(tagged(("en", "Plain"), ("de_DE", "Deutsch")), PREFERENCE) == ("en", ("Plain",))


def test_field_without_english_tag_has_no_values() -> None:
    assert english_values(tagged(("de_DE", "Stuhl")), PREFERENCE) == (None, ())


def test_bullets_come_only_from_the_winning_tag_in_order_without_duplicates() -> None:
    entries = tagged(
        ("en_IN", "indian one"), ("en_GB", "first"), ("en_GB", "second"), ("de_DE", "zwei"),
        ("en_GB", "first"), ("en_GB", "third"), ("en_IN", "indian two"),
    )  # fmt: skip
    assert english_values(entries, PREFERENCE) == ("en_GB", ("first", "second", "third"))


def test_document_fields_use_one_tag_per_field_and_record_the_winners() -> None:
    fields = fields_of(
        item_name=tagged(("en_IN", "Indian chair"), ("en_GB", "British chair")),
        brand=tagged(("de_DE", "Marke"), ("en_US", "Acme")),
        bullet_point=tagged(("en_GB", "Oak frame"), ("en_IN", "Indian bullet")),
        color=tagged(("fr_FR", "rouge")),
    )
    assert fields.item_name == "British chair"
    assert fields.brand == "Acme"
    assert fields.bullets == ("Oak frame",)
    assert fields.color is None
    assert dict(fields.lang_tags) == {"item_name": "en_GB", "brand": "en_US", "bullet_point": "en_GB"}


def test_no_english_item_name_gives_no_fields() -> None:
    assert document_fields(listing_with(item_name=tagged(("de_DE", "Stuhl"))), PREFERENCE) is None


def test_blank_item_name_after_cleaning_gives_no_fields() -> None:
    assert document_fields(listing_with(item_name=tagged(("en_US", " . "))), PREFERENCE) is None


def test_untagged_fields_use_their_values_in_source_order() -> None:
    fields = fields_of(
        product_type=[{"value": "CHAIR"}, {"value": "SEAT"}], model_number=[{"value": "M-1"}],
    )  # fmt: skip
    assert fields.product_type == "CHAIR, SEAT"
    assert fields.first_product_type == "CHAIR"
    assert fields.model == "M-1"
    assert "product_type" not in fields.lang_tags and "model_number" not in fields.lang_tags


def test_model_joins_name_and_number_with_a_space_or_uses_whichever_exists() -> None:
    both = fields_of(model_name=tagged(("en_US", "Oslo")), model_number=[{"value": "M-1"}])
    assert both.model == "Oslo M-1"
    assert fields_of(model_name=tagged(("en_US", "Oslo"))).model == "Oslo"
    assert fields_of().model is None


def test_multi_valued_fields_drop_exact_duplicates_and_empty_values() -> None:
    fields = fields_of(color=tagged(("en_US", "red"), ("en_US", "red"), ("en_US", "  "), ("en_US", "blue")))
    assert fields.color == "red, blue"


def test_every_document_field_is_known_to_the_listing_reader() -> None:
    assert set(DOCUMENT_FIELDS) == {
        "item_name", "brand", "product_type", "color", "material", "model_name", "model_number", "bullet_point",
    }  # fmt: skip


def test_read_listings_keeps_the_raw_document_fields(tmp_path: Path) -> None:
    import gzip
    import json

    row = {"item_id": "A", "domain_name": "amazon.com", "item_name": tagged(("en_US", "Chair")), "node": [1]}
    path = tmp_path / "listings_0.json.gz"
    path.write_bytes(gzip.compress((json.dumps(row) + "\n").encode()))
    (listing,) = read_listings(tmp_path, PREFERENCE)
    assert listing.raw_fields == {"item_name": row["item_name"]}


# --- cleaning --------------------------------------------------------------------------------


def test_clean_text_normalises_nfc_whitespace_and_trailing_periods() -> None:
    assert clean_text("  Oak \t frame  ... ") == "Oak frame"
    assert clean_text("café.") == unicodedata.normalize("NFC", "café") == "café"
    assert clean_text("e.g.") == "e.g"
    assert clean_text(". .") == ""


# --- template --------------------------------------------------------------------------------


def test_full_document_follows_the_clause_order(template: jinja2.Template) -> None:
    text = render(
        template,
        item_name=tagged(("en_US", "Oak Chair.")),
        brand=tagged(("en_US", "Acme")),
        product_type=[{"value": "CHAIR"}],
        color=tagged(("en_US", "red"), ("en_US", "blue")),
        material=tagged(("en_US", "oak")),
        model_name=tagged(("en_US", "Oslo")),
        model_number=[{"value": "M-1"}],
        bullet_point=tagged(("en_US", "Sturdy.")),
    )
    assert text == "Oak Chair. Brand: Acme. Type: CHAIR. Color: red, blue. Material: oak. Model: Oslo M-1. Sturdy."


def test_no_brand_and_only_model_number(template: jinja2.Template) -> None:
    text = render(template, model_number=[{"value": "M-1"}])
    assert "Brand:" not in text
    assert text == "Chair. Model: M-1."
    assert ".." not in text and ". ." not in text


def test_item_name_alone_ends_with_a_single_period(template: jinja2.Template) -> None:
    assert render(template, item_name=tagged(("en_US", "Chair..."))) == "Chair."


def test_bullets_are_joined_like_clauses(template: jinja2.Template) -> None:
    text = render(template, bullet_point=tagged(("en_US", "Oak frame."), ("en_US", "Easy assembly")))
    assert text == "Chair. Oak frame. Easy assembly."


def test_template_does_not_escape_markup(template: jinja2.Template) -> None:
    assert render(template, brand=tagged(("en_US", "Tom & Jerry <b>"))) == "Chair. Brand: Tom & Jerry <b>."


def test_template_rejects_a_variable_outside_the_contract(tmp_path: Path) -> None:
    path = tmp_path / "bad.txt"
    path.write_text("{{ item_name }} {{ surprise }}", encoding="utf-8")
    with pytest.raises(jinja2.UndefinedError):
        render_document(load_template(path), fields_of())


# --- caps ------------------------------------------------------------------------------------


def test_short_text_is_not_capped() -> None:
    assert cap_text("Chair.", 2000, 4096) == CappedText("Chair.", False)


def test_character_cap_cuts_at_a_code_point_and_sets_the_flag() -> None:
    result = cap_text("abé" * 10, 5, 4096)
    assert result.text == "abéab" and result.capped


def test_character_cap_trims_trailing_whitespace_without_flagging_by_itself() -> None:
    result = cap_text("abc def", 4, 4096)
    assert result.text == "abc" and result.capped
    assert cap_text("abc ", 10, 4096).capped is False


def test_two_thousand_three_byte_characters_are_cut_to_the_byte_cap() -> None:
    text = "中" * 2000  # 6,000 bytes, 2,000 code points: the character cap does not apply
    result = cap_text(text, 2000, 4096)
    encoded = result.text.encode("utf-8")
    assert result.capped
    assert len(encoded) <= 4096 and len(encoded) == 4095  # 1,365 whole characters
    assert result.text == "中" * 1365
    encoded.decode("utf-8")  # whole code points only


def test_byte_cap_never_splits_a_four_byte_character() -> None:
    result = cap_text("a" + "\U0001f600" * 10, 2000, 6)
    assert result.text == "a\U0001f600" and result.capped


def test_a_decomposed_accent_at_the_cut_is_not_split_after_nfc(template: jinja2.Template) -> None:
    name = "é" * 10  # decomposed: 20 code points, 10 after NFC
    document = render(template, item_name=tagged(("en_US", name)))
    assert document == "é" * 10 + "."
    capped = cap_text(document, 5, 4096)
    assert capped.text == "é" * 5 and capped.capped
    assert unicodedata.is_normalized("NFC", capped.text)
    assert "́" not in capped.text


def test_cut_is_a_prefix_of_the_input_and_idempotent() -> None:
    text = "word " * 1000
    once = cap_text(text, 2000, 4096)
    assert text.startswith(once.text)
    assert cap_text(once.text, 2000, 4096) == CappedText(once.text, False)


def test_duplicates_are_dropped_after_cleaning() -> None:
    assert english_values(tagged(("en_US", "Oak frame."), ("en_US", "Oak frame"), ("en_US", " . ")), PREFERENCE) == (
        "en_US", ("Oak frame",),
    )  # fmt: skip
    assert fields_of(bullet_point=tagged(("en_US", "Oak frame."), ("en_US", "Oak  frame"))).bullets == ("Oak frame",)
    assert fields_of(product_type=[{"value": "CHAIR."}, {"value": "CHAIR"}]).product_type == "CHAIR"
