"""Fetch selections and prepare outputs of the synthetic world did not change when the shared rules got one home.

The digests were recorded from the code before the refactor (the selection, and every prepared file with the
JPEG-encoder columns left out, see ``golden.py``). A change that moves them changes what fetch downloads or what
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
                    "49cb268a5901492ea47373e737f67d7ca299f1e8086e894c6e96edf09564125c"),
    "small_spin_no_leak_check": ("0d753f9991c5acc193143c74cabd61e03c4d912b122c19eeb1e2190b5780b212",
                                 "d3f0bfe03d5711a5c3015e616c74cf9974eabb2cbf5b07b25e85be64d1895b24"),
    "small_original_spin2": ("f565e1e9b5230d556ed2ffa2dd922ddc74e1556b56f7a472faeda538048d57f9",
                             "e1048d05a33696a06bb0793bb005632150b366735026f99bc45872690e0df459"),
    "full_original_spin_off": ("aaecac3eea52a40d4855a2edd1accc30b9b9c51db72716513c9fa268f15c9c28",
                               "d9b2a0e27d36245523e7dd29d06dd5473fde33268d8655759205d0e276164726"),
    "spin_off": ("23502d3f147d4b9f5a71d4b399a39acf699216fc450b2ccf0dad5304ed333dcf",
                 "edcfe7eb08b3e52c8d2b09f8752161f631bb60f84caf63b25fddf09f78974a86"),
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
