"""Fetch selections and prepare outputs of the synthetic world did not change when the shared rules got one home.

The digests were recorded from the code before the refactor (the selection, and every prepared file with the
sizes and hashes of re-encoded files left out, see ``golden.py``). A change that moves them changes what fetch downloads or what
prepare writes (DESIGN.md §3.1, §3.7) and needs a decision, not a new digest.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tests.unit.datasets.golden import SCENARIOS, scenario_digests
from tests.unit.datasets.world import World

#: scenario -> (digest of the fetch selection, digest of all digests of the scenario)
RECORDED = {
    "small_spin3": ("fd73b80e7627e69017a0241cffbff74e38b742cc3a5a4c3938b8940121a8934b",
                    "7d480ac86061f5b7c6231a49143b43a0f37e4dd440bf06ffbea2069fb8f3b544"),
    "small_spin_no_leak_check": ("0d753f9991c5acc193143c74cabd61e03c4d912b122c19eeb1e2190b5780b212",
                                 "445e6fcfaa2c43c928b5f8b4cde5dc51b5158a825ce34794359994056932dade"),
    "small_original_spin2": ("f565e1e9b5230d556ed2ffa2dd922ddc74e1556b56f7a472faeda538048d57f9",
                             "0c07ace96f1cd63fe83b186acabb6f9abb27c3a0e791d417172acbd7e6100b35"),
    "full_original_spin_off": ("aaecac3eea52a40d4855a2edd1accc30b9b9c51db72716513c9fa268f15c9c28",
                               "f0c309aa93582c1048abf4318dd322aea23c9fac40758d1ed7ea2f1c64445251"),
    "spin_off": ("23502d3f147d4b9f5a71d4b399a39acf699216fc450b2ccf0dad5304ed333dcf",
                 "c603e1bb781f137a68e7649697426e1358006794f6fdd8c7788974e9df61c2c3"),
}  # fmt: skip


@pytest.fixture(scope="module")
def world() -> World:
    return World.build()


def test_every_scenario_is_recorded() -> None:
    assert set(RECORDED) == set(SCENARIOS)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_selection_and_prepared_files_match_the_digests_recorded_before_the_refactor(
    name: str, world: World, tmp_path: Path
) -> None:
    digests = scenario_digests(world, tmp_path, name, encoder_free=True)
    overall = hashlib.sha256(json.dumps(digests, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert (digests["selection"], overall) == RECORDED[name]
