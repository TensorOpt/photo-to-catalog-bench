"""The ``config.yaml`` and ``prices.yaml`` the tests build on.

``tests/fixtures/`` holds a frozen copy of the two shipped files with the owner's open placeholders in place (null
output dimension, billing unit and prices; the ``PIN_BEFORE_RUN`` VLM; null variant fields). Tests start from these,
not from the repository files, so what the owner fills in later (``DESIGN.md`` section 2 items 7 to 10, the VLM pin,
the prices) changes no test. Only the tests whose subject is the shipped files themselves read those
(``tests/unit/test_config.py``, ``tests/unit/test_repo_setup.py``), and ``test_fixture_files_have_the_shipped_shape``
keeps the copies' keys in step with the shipped files.
"""

from __future__ import annotations

from pathlib import Path

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"
FIXTURE_CONFIG = FIXTURE_DIR / "config.yaml"
FIXTURE_PRICES = FIXTURE_DIR / "prices.yaml"
