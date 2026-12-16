"""Limitation texts that the main section and the appendix both show (DESIGN.md §8); one home for each text."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypeVar

from benchmark.report.formatting import ReportError

_T = TypeVar("_T")

#: DESIGN.md §8, "Query photos", by the run's query set.
QUERY_PHOTOS = {
    "mvr": (
        "The test photos are computer renders of the catalog products' 3D models, not photos taken by customers. A render "
        "shows the product sharp and fully visible, with the shape, colours and textures of its 3D model, and seldom a "
        "readable label or brand name. This probably flatters searching the catalog photos (B) and handicaps describing "
        "the photo (A), so B's lead over A may be smaller with real customer photos. The spin set (real studio photos) is "
        "a partial check, in a run of its own."
    ),
    "spin": (
        "The test photos are studio photos of the products on a turntable, not photos taken by customers: evenly lit, "
        "sharp, without clutter, and close in style to the catalog images, but taken from a side angle (45 to 135 "
        "degrees from the start of the turntable sequence); which side of the product that shows is not documented. The "
        "similar style probably flatters searching the catalog photos (B), the unusual angle may work against it."
    ),
    "customer": (
        "The test photos were posted by customers with their Amazon reviews. They were checked by an AI model before any "
        "search, and only photos in which the product can be recognised were kept, so the set is easier than everything "
        "customers would send. People who photograph a product for a review already own it and often show it in use or in "
        "its packaging; someone searching for a product may photograph it differently. The photos are public and may be in "
        "the training data of the models."
    ),
}

#: DESIGN.md §8, "Captions are not repeatable".
CAPTIONS_NOT_REPEATABLE = (
    "Current vision-language models of the major providers no longer offer a temperature setting, so the same photo gets "
    "a differently worded caption on each call, and A and A+R can return a different first product. The caption "
    "variability section shows how much, when it was measured."
)

#: DESIGN.md §8, "Re-listed copies count as wrong".
RELISTED_COPIES = (
    "Another listing of the same product that is not in its relevance group (for example a \"(Renewed)\" listing) is "
    "scored as a miss for every system."
)


#: DESIGN.md §7.1 item 4, §7.2: how the report names the listing that the query photo belongs to, by query set.
CORRECT_LISTING = {
    "mvr": "the listing the photo was made from",
    "spin": "the listing the photo was made from",
    "customer": "the listing the photo was posted for",
}

#: DESIGN.md §8, "Query count is limited", after the bold lead-in, by query set.
QUERY_COUNT = {
    "mvr": "by the number of ABO groups with 3D models. Small accuracy differences may be undetectable.",
    "spin": "by the number of ABO groups with 3D models. Small accuracy differences may be undetectable.",
    "customer": "to one photo per relevance group and about 1,000 photos in total. Small accuracy differences may be undetectable.",
}

#: DESIGN.md §8, the paragraph after the list; the second paragraph follows it only for ``customer``.
PHOTO_LICENCE = {
    "mvr": None,
    "spin": None,
    "customer": (
        "The query photos come from the Amazon Reviews 2023 dataset (McAuley Lab, UC San Diego), which states no licence. "
        "The rights stay with the people who took the photos. They are used here for research only; the photo set is not "
        "redistributed, and only the few examples above are shown."
    ),
}


def _for_query_set(texts: Mapping[str, _T], query_set: str) -> _T:
    """The entry of ``query_set`` in ``texts``; an unknown query set is an error."""
    try:
        return texts[query_set]
    except KeyError:
        raise ReportError(f"summary.json: unknown query set {query_set!r}; expected one of {sorted(texts)}") from None


def query_photo_limitation(query_set: str) -> str:
    """The query-photo limitation of ``query_set``; an unknown query set is an error."""
    return _for_query_set(QUERY_PHOTOS, query_set)


def correct_listing(query_set: str) -> str:
    """How the examples name the listing the photo belongs to."""
    return _for_query_set(CORRECT_LISTING, query_set)


def query_count_limitation(query_set: str) -> str:
    """The "Query count is limited" item of ``query_set``."""
    return f"**Query count is limited** {_for_query_set(QUERY_COUNT, query_set)}"


def photo_licence(query_set: str) -> str | None:
    """The paragraph about the rights to the query photos, or None when the set adds none."""
    return _for_query_set(PHOTO_LICENCE, query_set)
