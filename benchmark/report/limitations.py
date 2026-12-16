"""Limitation texts that the main section and the appendix both show (DESIGN.md §8); one home for each text."""

from __future__ import annotations

from benchmark.report.formatting import ReportError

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


def query_photo_limitation(query_set: str) -> str:
    """The query-photo limitation of ``query_set``; an unknown query set is an error."""
    try:
        return QUERY_PHOTOS[query_set]
    except KeyError:
        raise ReportError(f"summary.json: unknown query set {query_set!r}; expected one of {sorted(QUERY_PHOTOS)}") from None
