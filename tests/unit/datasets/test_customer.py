"""``bench data customer``: selection, fetch and build of the customer photo query set (DESIGN.md §3.8).

Every request goes to a fake client; the suite guard of ``tests/conftest.py`` refuses the network anyway.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
from pathlib import Path

import pytest
from PIL import Image

from benchmark.common.determinism import derive_rng
from benchmark.config import ConfigError
from benchmark.datasets import customer
from benchmark.datasets.customer import (
    CUSTOMER_FETCH_WORKERS,
    CUSTOMER_MAX_QUERIES,
    PHOTO_HOSTS,
    CustomerError,
    build_customer,
    fetch_candidates,
    plan_walk,
    read_candidates,
    read_labels,
    read_matches,
)
from benchmark.datasets.prepare import query_id_of
from benchmark.datasets.prepared import PreparedDataError, read_queries
from tests.unit.datasets.customer_world import (
    LISTINGS,
    RESERVED,
    CustomerWorld,
    halves_jpeg,
    link,
    noise_jpeg,
    standard_rows,
)

SEED = 20261212


@pytest.fixture
def world(tmp_path: Path) -> CustomerWorld:
    return CustomerWorld(tmp_path)


def matches_of(world: CustomerWorld, rows: list[dict[str, object]] | None = None) -> list[customer.Match]:
    world.write_matches(rows if rows is not None else standard_rows())
    return read_matches(world.customer_raw / "matches")


def walk_of(world: CustomerWorld) -> tuple[customer.Candidate, ...]:
    return plan_walk(SEED, LISTINGS.items(), RESERVED, matches_of(world))


# --- constants -------------------------------------------------------------------------------


def test_the_constants_are_the_designed_ones() -> None:
    assert CUSTOMER_MAX_QUERIES == 1000 and CUSTOMER_FETCH_WORKERS == 8
    assert PHOTO_HOSTS == ("images-na.ssl-images-amazon.com", "m.media-amazon.com")


# --- matches ---------------------------------------------------------------------------------


def test_read_matches_keeps_only_asin_matches_in_file_order(world: CustomerWorld) -> None:
    world.write_matches([{"asin": "B", "urls": [link("b")]}], name="b.jsonl")
    world.write_matches([{"asin": "A", "urls": [link("a")]}, {"asin": "X", "urls": [link("x")], "asin_match": False}], name="a.jsonl")
    matches = read_matches(world.customer_raw / "matches")
    assert [(m.asin, m.urls) for m in matches] == [("A", (link("a"),)), ("B", (link("b"),))]


def test_read_matches_without_files_is_an_error(world: CustomerWorld) -> None:
    (world.customer_raw / "matches").mkdir(parents=True)
    with pytest.raises(CustomerError, match="no .*jsonl"):
        read_matches(world.customer_raw / "matches")


@pytest.mark.parametrize(
    "url",
    [
        "http://images-na.ssl-images-amazon.com/images/I/a.jpg",  # not https
        "https://evil.example.com/images/I/a.jpg",  # another host
        "https://m.media-amazon.com.evil.example.com/a.jpg",  # a look-alike host
        "https://user@m.media-amazon.com/a.jpg",  # credentials in the link
        "ftp://m.media-amazon.com/a.jpg",
        "not a url",
    ],
)
def test_read_matches_refuses_a_link_that_is_not_https_to_an_amazon_image_host(world: CustomerWorld, url: str) -> None:
    world.write_matches([{"asin": "A", "urls": [link("ok"), url]}])
    with pytest.raises(CustomerError, match=r"Office_Products\.jsonl:1"):
        read_matches(world.customer_raw / "matches")


def test_read_matches_accepts_both_hosts(world: CustomerWorld) -> None:
    world.write_matches([{"asin": "A", "urls": ["https://m.media-amazon.com/images/I/a.jpg", link("b")]}])
    assert len(read_matches(world.customer_raw / "matches")[0].urls) == 2


@pytest.mark.parametrize("line", ["{not json", "[1, 2]", '{"asin": "A", "asin_match": true}', '{"asin": 5, "asin_match": true, "urls": []}'])
def test_read_matches_names_a_bad_line(world: CustomerWorld, line: str) -> None:
    directory = world.customer_raw / "matches"
    directory.mkdir(parents=True)
    (directory / "x.jsonl").write_text(f'{{"asin": "A", "asin_match": true, "urls": []}}\n{line}\n', encoding="utf-8")
    with pytest.raises(CustomerError, match=r"x\.jsonl:2"):
        read_matches(directory)


# --- the walk --------------------------------------------------------------------------------


def test_the_walk_has_one_candidate_per_eligible_group(world: CustomerWorld) -> None:
    walk = walk_of(world)
    assert sorted(c.group_id for c in walk) == ["G1", "G2", "G3", "G4", "G5"]
    assert [c.position for c in walk] == [0, 1, 2, 3, 4]


def test_an_asin_in_two_groups_is_left_out(world: CustomerWorld) -> None:
    walk = walk_of(world)
    assert "G6" not in {c.group_id for c in walk}  # G6 has only A7, which lies in G5 and G6
    assert link("a7a") not in {c.url for c in walk}  # and A7's photo does not go to G5 either


def test_a_link_shared_by_two_groups_is_left_out_of_both(world: CustomerWorld) -> None:
    walk = {c.group_id: c for c in walk_of(world)}
    assert walk["G2"].url == link("g2a") and walk["G3"].url == link("g3a")
    assert link("shared34") not in {c.url for c in walk.values()}


def test_a_reserved_group_is_not_a_candidate(world: CustomerWorld) -> None:
    assert "GR" not in {c.group_id for c in walk_of(world)}


def test_a_group_whose_only_link_is_ambiguous_is_not_a_candidate(world: CustomerWorld) -> None:
    rows = [{"asin": "A3", "urls": [link("s")]}, {"asin": "A4", "urls": [link("s")]}]
    assert plan_walk(SEED, LISTINGS.items(), RESERVED, matches_of(world, rows)) == ()


def test_the_product_is_the_smallest_listing_of_the_asin_and_the_smallest_asin_of_the_link(world: CustomerWorld) -> None:
    rows = [{"asin": "A2", "urls": [link("only")]}, {"asin": "A1", "urls": [link("only")]}]
    (candidate,) = plan_walk(SEED, LISTINGS.items(), RESERVED, matches_of(world, rows))
    assert candidate.group_id == "G1" and candidate.asin == "A1"
    assert candidate.product_id == "A1@amazon.co.uk"  # "A1@amazon.co.uk" sorts before "A1@amazon.com"


def test_the_photo_is_drawn_from_the_sorted_links_with_the_seeded_generator(world: CustomerWorld) -> None:
    candidate = {c.group_id: c for c in walk_of(world)}["G1"]
    links = sorted([link("g1a"), link("g1b"), link("g1c")])
    assert candidate.url == links[int(derive_rng(SEED, "customer_photo", "G1").integers(len(links)))]


def test_the_groups_are_walked_in_the_seeded_permutation_of_the_sorted_groups(world: CustomerWorld) -> None:
    groups = ["G1", "G2", "G3", "G4", "G5"]
    expected = [groups[int(i)] for i in derive_rng(SEED, "customer_group_order").permutation(len(groups))]
    assert [c.group_id for c in walk_of(world)] == expected


def test_the_walk_does_not_depend_on_the_order_of_the_inputs(world: CustomerWorld) -> None:
    matches = matches_of(world)
    first = plan_walk(SEED, LISTINGS.items(), RESERVED, matches)
    listings = list(LISTINGS.items())
    shuffled_matches = [customer.Match(m.asin, tuple(reversed(m.urls))) for m in matches]
    random.Random(7).shuffle(listings)
    random.Random(8).shuffle(shuffled_matches)
    assert plan_walk(SEED, listings, list(RESERVED), shuffled_matches) == first


def test_another_seed_gives_another_walk(world: CustomerWorld) -> None:
    matches = matches_of(world)
    orders = {tuple(c.group_id for c in plan_walk(seed, LISTINGS.items(), RESERVED, matches)) for seed in range(8)}
    assert len(orders) > 1


def test_the_local_file_name_comes_from_the_position_only(world: CustomerWorld) -> None:
    candidate = customer.Candidate(7, "G1", "A1@amazon.com", "A1", link("../../etc/passwd?x=1"))
    assert candidate.file == "photos/00007.jpg"


# --- the second reader -----------------------------------------------------------------------


def test_the_second_reader_sample_is_a_seeded_draw_of_the_screened_positions() -> None:
    positions = list(range(300, 800))
    sample = customer.second_reader_sample(SEED, positions)
    assert len(sample) == 100 == customer.SECOND_READER_SIZE and sample == sorted(set(sample)) and set(sample) <= set(positions)
    permutation = derive_rng(SEED, "customer_second_reader").permutation(len(positions))
    assert sample == sorted(positions[int(i)] for i in permutation[:100])
    assert customer.second_reader_sample(SEED, reversed(positions)) == sample  # the order of the input does not matter
    assert customer.second_reader_sample(SEED + 1, positions) != sample


def test_the_second_reader_sample_is_all_of_a_short_screening() -> None:
    assert customer.second_reader_sample(SEED, [4, 2, 9]) == [2, 4, 9]
    assert customer.second_reader_sample(SEED, [], 5) == []


# --- fetch -----------------------------------------------------------------------------------


def fetch(world: CustomerWorld, count: int) -> dict[str, int]:
    return dict(fetch_candidates(world.config, count, client_factory=world.factory()))


def rows_of(world: CustomerWorld) -> list[dict[str, str]]:
    return read_candidates(world.customer_raw / "candidates.csv")


def test_fetch_writes_the_first_n_of_the_walk_and_the_photos(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    walk = walk_of(world)
    assert fetch(world, 3) == {"ok": 3, "absent": 0}
    rows = rows_of(world)
    assert [(r["position"], r["group_id"], r["product_id"], r["asin"], r["url"]) for r in rows] == [
        (str(c.position), c.group_id, c.product_id, c.asin, c.url) for c in walk[:3]
    ]
    assert all(r["status"] == "ok" and r["file"] == f"photos/{int(r['position']):05d}.jpg" for r in rows)
    for row in rows:
        assert (world.customer_raw / row["file"]).read_bytes() == world.table[row["url"]]
    assert sorted(p.name for p in (world.customer_raw / "photos").iterdir()) == ["00000.jpg", "00001.jpg", "00002.jpg"]


def test_a_larger_n_extends_and_leaves_the_earlier_rows_identical(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    fetch(world, 2)
    first = world.candidates_text()
    requests_before = list(world.requests)
    assert fetch(world, 5) == {"ok": 5, "absent": 0}
    assert world.candidates_text().splitlines()[: len(first.splitlines())] == first.splitlines()  # row for row
    assert len(rows_of(world)) == 5
    assert world.requests[: len(requests_before)] == requests_before
    assert len(world.requests) == 5  # the first two were not requested again


def test_a_smaller_or_equal_n_changes_nothing(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    fetch(world, 4)
    before = world.candidates_text()
    requests = len(world.requests)
    assert fetch(world, 2) == {"ok": 4, "absent": 0}
    assert world.candidates_text() == before and len(world.requests) == requests


def test_n_beyond_the_walk_stops_at_its_end(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    assert fetch(world, 99) == {"ok": 5, "absent": 0}


@pytest.mark.parametrize("status", [403, 404, 410])
def test_a_missing_photo_is_absent_and_has_no_file(world: CustomerWorld, status: int) -> None:
    world.serve(standard_rows())
    gone = walk_of(world)[1]
    world.table[gone.url] = status
    assert fetch(world, 3) == {"ok": 2, "absent": 1}
    row = rows_of(world)[1]
    assert row["status"] == "absent" and row["file"] == "photos/00001.jpg"
    assert not (world.customer_raw / row["file"]).exists()
    assert not list((world.customer_raw / "photos").glob("*.part*"))


def test_another_failure_keeps_the_rows_before_it_and_raises(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    walk = walk_of(world)
    world.table[walk[2].url] = 500
    with pytest.raises(CustomerError, match="1 of 5"):
        fetch(world, 5)
    assert [r["position"] for r in rows_of(world)] == ["0", "1"]
    assert (world.customer_raw / "photos" / "00003.jpg").is_file()  # later photos stay for the next call
    world.table[walk[2].url] = noise_jpeg(1)
    requests = len(world.requests)
    assert fetch(world, 5) == {"ok": 5, "absent": 0}
    assert len(world.requests) == requests + 1  # only the one that had failed was asked again


def test_a_cdn_that_keeps_refusing_stops_the_fetch(world: CustomerWorld, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(customer, "MAX_FETCH_FAILURES", 2)
    monkeypatch.setattr(customer, "CUSTOMER_FETCH_WORKERS", 1)
    world.serve(standard_rows(), default=429)
    with pytest.raises(CustomerError, match="refus"):
        fetch(world, 5)
    assert len(world.requests) == 2  # no hammering: the rest was not asked
    assert rows_of(world) == []


def test_a_photo_already_on_disk_is_not_downloaded_again_and_a_missing_one_is(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    fetch(world, 3)
    (world.customer_raw / "photos" / "00001.jpg").unlink()
    requests = len(world.requests)
    assert fetch(world, 3) == {"ok": 3, "absent": 0}
    assert len(world.requests) == requests + 1
    assert (world.customer_raw / "photos" / "00001.jpg").is_file()


def test_a_missing_file_fetched_again_that_is_now_absent_is_written_back(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    fetch(world, 3)
    gone = rows_of(world)[1]
    (world.customer_raw / gone["file"]).unlink()
    world.table[gone["url"]] = 404
    assert fetch(world, 3) == {"ok": 2, "absent": 1}
    assert [r["status"] for r in rows_of(world)] == ["ok", "absent", "ok"]


def test_a_changed_walk_refuses_to_extend_candidates(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    fetch(world, 2)
    world.serve([{"asin": "A3", "urls": [link("new")]}])  # other matches: the earlier rows no longer belong to the walk
    with pytest.raises(CustomerError, match="candidates.csv"):
        fetch(world, 3)


def test_fetch_needs_the_matches_and_a_finished_prepare(world: CustomerWorld) -> None:
    with pytest.raises(CustomerError, match="matches"):
        fetch(world, 1)
    world.serve(standard_rows())
    (world.prepared / "prepare_meta.json").unlink()
    with pytest.raises(PreparedDataError, match="prepare"):
        fetch(world, 1)


def test_fetch_uses_the_fixed_number_of_workers_and_closes_the_clients(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    made: list[int] = []
    factory = world.factory()

    def counting(number: int):  # type: ignore[no-untyped-def]
        made.append(number)
        return factory(number)

    fetch_candidates(world.config, 5, client_factory=counting)
    assert 1 <= len(made) <= CUSTOMER_FETCH_WORKERS


def test_read_candidates_checks_the_header(world: CustomerWorld) -> None:
    world.customer_raw.mkdir(parents=True, exist_ok=True)
    (world.customer_raw / "candidates.csv").write_text("position,group_id\n0,G1\n", encoding="utf-8")
    with pytest.raises(CustomerError, match="columns"):
        read_candidates(world.customer_raw / "candidates.csv")
    assert read_candidates(world.customer_raw / "absent.csv") == []


# --- labels ----------------------------------------------------------------------------------


def write_labels(world: CustomerWorld, rows: list[tuple[object, ...]], header: str = "position,group_id,label,rotation") -> Path:
    path = world.customer_raw / "labels.csv"
    world.customer_raw.mkdir(parents=True, exist_ok=True)
    path.write_text(header + "\n" + "".join(",".join(str(c) for c in row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture
def fetched(world: CustomerWorld) -> list[dict[str, str]]:
    world.serve(standard_rows())
    fetch(world, 5)
    return rows_of(world)


def good_labels(rows: list[dict[str, str]], label: str = "usable") -> list[tuple[object, ...]]:
    return [(r["position"], r["group_id"], label, 0) for r in rows]


def test_valid_labels_are_read(world: CustomerWorld, fetched: list[dict[str, str]]) -> None:
    rows = good_labels(fetched)[:3]
    rows[1] = (rows[1][0], rows[1][1], "person", 90)
    labels = read_labels(write_labels(world, rows), fetched)
    assert [(l.position, l.group_id, l.label, l.rotation) for l in labels] == [(0, fetched[0]["group_id"], "usable", 0), (1, fetched[1]["group_id"], "person", 90), (2, fetched[2]["group_id"], "usable", 0)]


def test_labels_may_stop_anywhere_in_the_walk(world: CustomerWorld, fetched: list[dict[str, str]]) -> None:
    assert len(read_labels(write_labels(world, good_labels(fetched)[:1]), fetched)) == 1


@pytest.mark.parametrize(
    ("mutate", "line", "text"),
    [
        (lambda rows: rows[1:], 2, "position 1"),  # starts at 1, not 0
        (lambda rows: [rows[0], rows[2]], 3, "position 2"),  # a gap
        (lambda rows: [rows[0], rows[0]], 3, "position 0"),  # a repeat
        (lambda rows: [rows[1], rows[0]], 2, "position 1"),  # out of order
        (lambda rows: [rows[0], (1, "WRONG", "usable", 0)], 3, "group"),
        (lambda rows: [rows[0], (1, rows[1][1], "great", 0)], 3, "label"),
        (lambda rows: [rows[0], (1, rows[1][1], "", 0)], 3, "label"),
        (lambda rows: [rows[0], (1, rows[1][1], "usable", 45)], 3, "rotation"),
        (lambda rows: [rows[0], (1, rows[1][1], "usable", 360)], 3, "rotation"),
        (lambda rows: [rows[0], (1, rows[1][1], "usable", "")], 3, "rotation"),
        (lambda rows: [rows[0], (1, rows[1][1], "usable", "left")], 3, "rotation"),
        (lambda rows: [rows[0], ("one", rows[1][1], "usable", 0)], 3, "position"),
        (lambda rows: [*rows, (5, "G1", "usable", 0)], 7, "position 5"),  # past the 5 candidates
        (lambda rows: [rows[0], (1, rows[1][1], "usable")], 3, "4 columns"),
    ],
)
def test_each_label_file_error_names_its_line(
    world: CustomerWorld, fetched: list[dict[str, str]], mutate, line: int, text: str  # type: ignore[no-untyped-def]
) -> None:
    rows = mutate(good_labels(fetched))
    path = write_labels(world, rows)
    with pytest.raises(CustomerError, match=rf"labels\.csv.*line {line}.*{text}"):
        read_labels(path, fetched)


def test_a_wrong_header_is_an_error(world: CustomerWorld, fetched: list[dict[str, str]]) -> None:
    path = write_labels(world, good_labels(fetched), header="position,group,label,rotation")
    with pytest.raises(CustomerError, match="line 1.*columns"):
        read_labels(path, fetched)


def test_an_empty_label_file_is_an_error(world: CustomerWorld, fetched: list[dict[str, str]]) -> None:
    with pytest.raises(CustomerError, match="no labels"):
        read_labels(write_labels(world, []), fetched)


def test_more_than_the_maximum_of_usable_photos_is_an_error(
    world: CustomerWorld, fetched: list[dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(customer, "CUSTOMER_MAX_QUERIES", 2)
    rows = good_labels(fetched)
    read_labels(write_labels(world, rows[:2]), fetched)  # exactly the maximum is fine
    with pytest.raises(CustomerError, match="line 4.*usable photo number 2"):
        read_labels(write_labels(world, rows[:3]), fetched)


def test_no_row_may_follow_the_last_allowed_usable_photo(
    world: CustomerWorld, fetched: list[dict[str, str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(customer, "CUSTOMER_MAX_QUERIES", 2)
    rows = good_labels(fetched)
    rows[2] = (rows[2][0], rows[2][1], "not_visible", 0)
    with pytest.raises(CustomerError, match="line 4.*usable photo number 2"):
        read_labels(write_labels(world, rows[:3]), fetched)
    assert len(read_labels(write_labels(world, rows[:2]), fetched)) == 2


def test_an_absent_photo_must_be_labelled_unreadable(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    world.table[walk_of(world)[0].url] = 404
    rows = fetch_candidates(world.config, 2, client_factory=world.factory())
    assert rows["absent"] == 1
    candidates = rows_of(world)
    with pytest.raises(CustomerError, match="line 2.*absent.*unreadable"):
        read_labels(write_labels(world, good_labels(candidates)), candidates)
    labels = [(candidates[0]["position"], candidates[0]["group_id"], "unreadable", 0), *good_labels(candidates)[1:]]
    assert len(read_labels(write_labels(world, labels), candidates)) == 2


# --- build -----------------------------------------------------------------------------------


def label_all(world: CustomerWorld, label: str = "usable", count: int = 5) -> list[dict[str, str]]:
    fetch(world, count)
    rows = rows_of(world)
    write_labels(world, good_labels(rows, label))
    return rows


def prepared_queries(world: CustomerWorld) -> list[dict[str, str]]:
    with (world.prepared / "queries_customer.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_build_writes_the_query_set_in_the_columns_of_the_prepared_contract(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    candidates = label_all(world)
    meta = build_customer(world.config)
    rows = prepared_queries(world)
    assert len(rows) == 5 == meta["queries"]
    by_group = {r["group_id"]: r for r in rows}
    for candidate in candidates:
        row = by_group[candidate["group_id"]]
        assert row["query_id"] == query_id_of("customer", candidate["group_id"]) and row["query_id"].startswith("customer-")
        assert row["product_id"] == candidate["product_id"] and row["role"] == "measured"
        assert row["source_path"] == f"customer_photos/{candidate['file']}"
        assert row["query_path"] == f"queries/customer/{row['query_id']}.jpg"
        assert (row["view_id"], row["env_map"], row["frame_index"], row["yaw_deg"]) == ("", "", "", "")
        data = (world.prepared / row["query_path"]).read_bytes()
        assert hashlib.sha512(data).hexdigest() == row["sha512"] and len(data) == int(row["bytes"])
        with Image.open(io.BytesIO(data)) as image:
            assert image.format == "JPEG" and image.size == (int(row["width"]), int(row["height"]))
    assert [r["query_id"] for r in rows] == sorted(r["query_id"] for r in rows)
    assert len(read_queries(world.prepared, "customer", "measured")) == 5


def test_build_resizes_to_the_query_long_side(world: CustomerWorld) -> None:
    world.serve(standard_rows(), default=noise_jpeg(3, (2000, 1000)))
    label_all(world)
    build_customer(world.config)
    assert {(r["width"], r["height"]) for r in prepared_queries(world)} == {(str(world.config.dataset.query_long_side), str(world.config.dataset.query_long_side // 2))}


@pytest.mark.parametrize(
    ("rotation", "top_left", "bottom_left"),
    [(0, "red", "red"), (90, "red", "blue"), (180, "blue", "blue"), (270, "blue", "red")],
)
def test_a_photo_is_rotated_clockwise_by_its_label(world: CustomerWorld, rotation: int, top_left: str, bottom_left: str) -> None:
    """Left half red, right half blue: turned 90 degrees clockwise the red half is on top; 270 puts it at the bottom."""
    world.serve(standard_rows(), default=halves_jpeg())
    rows = label_all(world)
    write_labels(world, [(r["position"], r["group_id"], "usable", rotation if r["position"] == "0" else 0) for r in rows])
    meta = build_customer(world.config)
    query = {r["group_id"]: r for r in prepared_queries(world)}[rows[0]["group_id"]]
    with Image.open(world.prepared / query["query_path"]) as image:
        rgb = image.convert("RGB")
        width, height = rgb.size
        assert (width, height) == ((32, 64) if rotation in (90, 270) else (64, 32))
        left_top, left_bottom = rgb.getpixel((width // 4, height // 4)), rgb.getpixel((width // 4, 3 * height // 4))

    def colour(pixel: tuple[int, int, int]) -> str:
        return "red" if pixel[0] > 200 and pixel[2] < 80 else "blue" if pixel[2] > 200 and pixel[0] < 80 else str(pixel)

    assert (colour(left_top), colour(left_bottom)) == (top_left, bottom_left)
    assert meta["rotated"] == (1 if rotation else 0)


def test_only_usable_photos_become_queries_and_every_label_is_counted(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    fetch(world, 5)
    rows = rows_of(world)
    labels = ["usable", "not_visible", "other_product", "person", "contents_only"]
    write_labels(world, [(r["position"], r["group_id"], label, 0) for r, label in zip(rows, labels, strict=True)])
    meta = build_customer(world.config)
    assert meta["queries"] == 1 and meta["screened"] == 5 and meta["candidate_groups"] == 5
    assert meta["labels"] == {"usable": 1, "not_visible": 1, "other_product": 1, "contents_only": 1, "person": 1, "unreadable": 0}
    assert [r["group_id"] for r in prepared_queries(world)] == [rows[0]["group_id"]]
    assert sorted(p.name for p in (world.prepared / "queries" / "customer").iterdir()) == [f"{prepared_queries(world)[0]['query_id']}.jpg"]


def test_a_photo_that_is_the_catalog_picture_is_dropped_as_phash_match(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    fetch(world, 5)
    rows = rows_of(world)
    copied = rows[1]
    (world.customer_raw / copied["file"]).write_bytes(world.catalog[copied["product_id"]])  # the shop's own picture
    write_labels(world, good_labels(rows))
    meta = build_customer(world.config)
    assert meta["phash_match"] == 1 and meta["queries"] == 4 and meta["labels"]["usable"] == 5
    assert copied["group_id"] not in {r["group_id"] for r in prepared_queries(world)}


def test_the_phash_check_sees_the_photo_after_its_rotation(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    fetch(world, 5)
    rows = rows_of(world)
    product = rows[0]["product_id"]
    catalog = Image.open(io.BytesIO(world.catalog[product])).convert("RGB")
    sideways = catalog.rotate(90, expand=True)  # counter-clockwise: the label sets it upright by 90 clockwise
    buffer = io.BytesIO()
    sideways.save(buffer, format="JPEG", quality=95)
    (world.customer_raw / rows[0]["file"]).write_bytes(buffer.getvalue())
    write_labels(world, [(rows[0]["position"], rows[0]["group_id"], "usable", 90), *good_labels(rows)[1:]])
    assert build_customer(world.config)["phash_match"] == 1


def test_a_usable_label_on_a_photo_that_cannot_be_decoded_is_an_error(world: CustomerWorld) -> None:
    world.serve(standard_rows(), default=b"this is not an image")
    label_all(world)
    with pytest.raises(CustomerError, match=r"labels\.csv line 2.*decode"):
        build_customer(world.config)


def test_the_build_is_byte_identical_and_leaves_the_files_of_prepare_alone(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    label_all(world)
    before = world.prepared_snapshot()
    meta = build_customer(world.config)
    first = world.prepared_snapshot()
    assert {k: v for k, v in first.items() if k in before} == before  # nothing of prepare changed
    new = sorted(set(first) - set(before))
    assert "queries_customer.csv" in new and "customer_meta.json" in new
    assert all(name in ("queries_customer.csv", "customer_meta.json") or name.startswith("queries/customer/") for name in new)
    build_customer(world.config)
    assert world.prepared_snapshot() == first
    assert json.loads((world.prepared / "customer_meta.json").read_text(encoding="utf-8")) == json.loads(json.dumps(meta))


def test_a_rebuild_with_fewer_labels_removes_the_queries_it_no_longer_has(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    rows = label_all(world)
    build_customer(world.config)
    write_labels(world, good_labels(rows)[:2])
    build_customer(world.config)
    assert len(prepared_queries(world)) == 2
    assert len(list((world.prepared / "queries" / "customer").iterdir())) == 2


def test_the_meta_records_the_seed_the_checksums_and_the_counts(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    label_all(world)
    meta = build_customer(world.config)
    assert meta["seed"] == SEED
    checksums = meta["source_checksums"]
    assert set(checksums) == {
        "matches/Office_Products.jsonl", "candidates.csv", "labels.csv", "catalog_images.csv", "products.jsonl", "queries_mvr.csv",
    }  # fmt: skip
    assert checksums["products.jsonl"] == hashlib.sha256((world.prepared / "products.jsonl").read_bytes()).hexdigest()
    assert checksums["labels.csv"] == hashlib.sha256((world.customer_raw / "labels.csv").read_bytes()).hexdigest()
    assert {k: meta[k] for k in ("candidate_groups", "screened", "phash_match", "rotated", "queries")} == {
        "candidate_groups": 5, "screened": 5, "phash_match": 0, "rotated": 0, "queries": 5,
    }  # fmt: skip


def test_build_refuses_candidates_that_are_not_the_start_of_the_walk(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    label_all(world)
    world.write_matches([{"asin": "A3", "urls": [link("changed")]}])
    with pytest.raises(CustomerError, match="candidates.csv"):
        build_customer(world.config)


def test_build_needs_labels_and_a_finished_prepare(world: CustomerWorld) -> None:
    world.serve(standard_rows())
    fetch(world, 2)
    with pytest.raises(CustomerError, match="labels.csv"):
        build_customer(world.config)
    write_labels(world, good_labels(rows_of(world)))
    (world.prepared / "catalog_images.csv").unlink()
    with pytest.raises(PreparedDataError, match="prepare"):
        build_customer(world.config)


def test_a_missing_customer_query_file_points_to_the_customer_build(world: CustomerWorld) -> None:
    with pytest.raises(PreparedDataError, match=r"bench data customer --build"):
        read_queries(world.prepared, "customer", "measured")
    with pytest.raises(PreparedDataError, match=r"bench data prepare"):
        read_queries(world.prepared, "spin", "measured")


def test_a_customer_query_set_is_known_to_the_config() -> None:
    from benchmark.config import QUERY_SETS

    assert QUERY_SETS == ("mvr", "spin", "customer") and issubclass(PreparedDataError, ConfigError)
