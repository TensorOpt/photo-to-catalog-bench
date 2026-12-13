"""The layout of ``data/raw/`` and the vocabulary of ``fetch_manifest.csv``: the one home (DESIGN.md §3.1, §3.7).

Every bucket key sits at the same relative path below ``data/raw/``; only renders, which fetch reads out of
the render archive, are written to ``renders/<3dmodel_id>/<env>/render_<n>.jpg``. ``abo``, ``fetch``,
``prepare`` and the test fixtures all take their keys, roots and manifest words from here.
"""

from __future__ import annotations

from pathlib import Path

#: The kinds of fetched object (the ``kind`` column of the manifest), in the order the absent counts are logged
#: (DESIGN.md §3.1, §10.4).
KIND_RENDER = "render"
KIND_SPIN_FRAME = "spin_frame"
KIND_ORIGINAL = "original"
KINDS = (KIND_RENDER, KIND_SPIN_FRAME, KIND_ORIGINAL)
#: The ``status`` column of the manifest: the object was fetched, or the bucket has no such object.
STATUS_OK = "ok"
STATUS_ABSENT = "absent"
STATUSES = (STATUS_OK, STATUS_ABSENT)

MANIFEST_NAME = "fetch_manifest.csv"
#: Where fetch saves every ``ListObjectsV2`` result and the render member index.
LISTINGS_CACHE_DIR = "s3_listings"

LISTINGS_ARCHIVE_KEY = "archives/abo-listings.tar"
SMALL_IMAGES_ARCHIVE_KEY = "archives/abo-images-small.tar"
METADATA_ARCHIVES = (LISTINGS_ARCHIVE_KEY, SMALL_IMAGES_ARCHIVE_KEY)
RENDER_ARCHIVE_KEY = "archives/abo-benchmark-material.tar"
MVR_KEY = "benchmarks/abo-mvr.csv.xz"
IMAGES_METADATA_KEY = "images/metadata/images.csv.gz"
SPINS_METADATA_KEY = "spins/metadata/spins.csv.gz"
#: Where the listings archive extracts to (``listings_*.json.gz``).
LISTINGS_DIR = "listings/metadata"

#: Image roots; the ``path`` of ``images.csv.gz`` is below ``images/small/`` and ``images/original/``, and the
#: ``path`` of ``spins.csv.gz`` below ``spins/original/``.
SMALL_IMAGE_ROOT = "images/small"
ORIGINAL_IMAGE_ROOT = "images/original"
SPIN_FRAME_ROOT = "spins/original"
RENDER_ROOT = "renders"
#: Root of the members of the render archive.
RENDER_MEMBER_ROOT = "abo-benchmark-material"


def raw_path(data_dir: Path) -> Path:
    """``data/raw/``: the only directory ``bench data fetch`` writes and ``bench data prepare`` reads."""
    return data_dir / "raw"


def prepared_path(data_dir: Path) -> Path:
    """``data/prepared/``: the only directory ``bench data prepare`` writes."""
    return data_dir / "prepared"


def original_key(path: str) -> str:
    """The key (and the path below ``data/raw/``) of an original image, from its ``images.csv.gz`` path."""
    return f"{ORIGINAL_IMAGE_ROOT}/{path}"


def spin_frame_key(path: str) -> str:
    """The key (and the path below ``data/raw/``) of a spin frame, from its ``spins.csv.gz`` path."""
    return f"{SPIN_FRAME_ROOT}/{path}"


def render_member_name(model_id: str, env_map: int, view_id: int) -> str:
    """The member of the render archive that holds a render."""
    return f"{RENDER_MEMBER_ROOT}/{model_id}/render/{env_map}/render_{view_id}.jpg"


def render_dest(model_id: str, env_map: int, view_id: int) -> str:
    """Where a fetched render goes below ``data/raw/``."""
    return f"{RENDER_ROOT}/{model_id}/{env_map}/render_{view_id}.jpg"
