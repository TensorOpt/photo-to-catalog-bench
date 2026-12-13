"""Ranged reads of the HTTP client used by ``bench data fetch`` (DESIGN.md §3.1).

``get_bytes`` reads a small body (a listing page, a tar header) with the retry policy of §5.6;
``download(range_start=...)`` streams one byte range of a larger object (a render inside the archive)
with the same ``.part`` and resume rules as a whole-file download.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from benchmark.providers.inference import ProviderError
from tests.unit.datasets.bucket import bucket_handler
from tests.unit.test_http_client import TIMEOUT_S, Harness, Reply, Req

BLOB = bytes(range(256)) * 400  # 102,400 bytes
START, LENGTH = 7_000, 30_000


@pytest.fixture
def plain(request: pytest.FixtureRequest) -> Iterator[Harness]:
    h = Harness("http", lambda: request.getfixturevalue("tls"))
    yield h
    h.close()


def test_get_bytes_returns_the_body(plain: Harness) -> None:
    server = plain.server(bucket_handler({"a/b": BLOB}))
    assert plain.client().get_bytes(server.url("/a/b"), timeout_s=TIMEOUT_S) == BLOB


def test_get_bytes_with_a_range_returns_exactly_that_slice(plain: Harness) -> None:
    server = plain.server(bucket_handler({"obj": BLOB}))
    got = plain.client().get_bytes(server.url("/obj"), timeout_s=TIMEOUT_S, byte_range=(512, 1023))
    assert got == BLOB[512:1024]
    assert server.requests[0].headers["range"] == "bytes=512-1023"


def test_get_bytes_retries_a_cut_body_and_a_503(plain: Harness) -> None:
    calls: list[int] = []

    def handler(_req: Req) -> Reply:
        calls.append(1)
        if len(calls) == 1:
            return Reply(body=BLOB[:100], content_length=len(BLOB), close_after=True)
        return Reply(status=503, body=b"") if len(calls) == 2 else Reply(body=BLOB)

    server = plain.server(handler)
    assert plain.client().get_bytes(server.url("/obj"), timeout_s=TIMEOUT_S) == BLOB
    assert len(plain.sleeps) == 2  # one wait after the cut body, one after the 503


def test_get_bytes_a_range_request_answered_with_200_is_an_invalid_response(plain: Harness) -> None:
    server = plain.server(lambda _r: Reply(body=BLOB))  # ignores Range
    with pytest.raises(ProviderError) as info:
        plain.client().get_bytes(server.url("/obj"), timeout_s=TIMEOUT_S, byte_range=(0, 511))
    assert info.value.error_code == "invalid_response"


def test_get_bytes_a_206_for_another_range_is_an_invalid_response(plain: Harness) -> None:
    def handler(_r: Req) -> Reply:
        return Reply(status=206, body=BLOB[:512], headers={"Content-Range": f"bytes 1024-1535/{len(BLOB)}"})

    server = plain.server(handler)
    with pytest.raises(ProviderError) as info:
        plain.client().get_bytes(server.url("/obj"), timeout_s=TIMEOUT_S, byte_range=(0, 511))
    assert info.value.error_code == "invalid_response"


def test_get_bytes_404_is_not_retried(plain: Harness) -> None:
    server = plain.server(bucket_handler({}))
    with pytest.raises(ProviderError) as info:
        plain.client().get_bytes(server.url("/missing"), timeout_s=TIMEOUT_S)
    assert info.value.status == 404 and info.value.error_code == "http_404"
    assert len(server.requests) == 1 and plain.sleeps == []


def test_get_bytes_gives_up_after_the_retries(plain: Harness) -> None:
    server = plain.server(lambda _r: Reply(status=503, body=b""))
    with pytest.raises(ProviderError) as info:
        plain.client(max_retries=2).get_bytes(server.url("/obj"), timeout_s=TIMEOUT_S)
    assert info.value.error_code == "http_503" and len(server.requests) == 3


def test_ranged_download_writes_exactly_the_slice(plain: Harness, tmp_path: Path) -> None:
    server = plain.server(bucket_handler({"obj": BLOB}))
    dest = tmp_path / "slice.bin"
    plain.client().download(server.url("/obj"), dest, expected_size=LENGTH, timeout_s=TIMEOUT_S, range_start=START)
    assert dest.read_bytes() == BLOB[START : START + LENGTH]
    assert server.requests[0].headers["range"] == f"bytes={START}-{START + LENGTH - 1}"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["slice.bin"]


def test_ranged_download_short_stream_resumes_inside_the_range(plain: Harness, tmp_path: Path) -> None:
    cut = 4_000
    served = bucket_handler({"obj": BLOB})
    calls: list[int] = []

    def handler(req: Req) -> Reply:
        reply = served(req)
        calls.append(1)
        if len(calls) == 1:
            return Reply(status=206, body=reply.body[:cut], content_length=len(reply.body),
                         headers=reply.headers, close_after=True)  # fmt: skip
        return reply

    server = plain.server(handler)
    dest = tmp_path / "slice.bin"
    plain.client().download(server.url("/obj"), dest, expected_size=LENGTH, timeout_s=TIMEOUT_S, range_start=START)
    assert dest.read_bytes() == BLOB[START : START + LENGTH]
    assert [r.headers["range"] for r in server.requests] == [
        f"bytes={START}-{START + LENGTH - 1}",
        f"bytes={START + cut}-{START + LENGTH - 1}",
    ]


def test_ranged_download_resumes_an_existing_part_file(plain: Harness, tmp_path: Path) -> None:
    server = plain.server(bucket_handler({"obj": BLOB}))
    dest = tmp_path / "slice.bin"
    (tmp_path / "slice.bin.part").write_bytes(BLOB[START : START + 1000])
    plain.client().download(server.url("/obj"), dest, expected_size=LENGTH, timeout_s=TIMEOUT_S, range_start=START)
    assert dest.read_bytes() == BLOB[START : START + LENGTH]
    assert server.requests[0].headers["range"] == f"bytes={START + 1000}-{START + LENGTH - 1}"


def test_ranged_download_ignored_range_is_an_invalid_response(plain: Harness, tmp_path: Path) -> None:
    server = plain.server(lambda _r: Reply(body=BLOB))  # 200 with the whole object
    dest = tmp_path / "slice.bin"
    with pytest.raises(ProviderError) as info:
        plain.client().download(server.url("/obj"), dest, expected_size=LENGTH, timeout_s=TIMEOUT_S, range_start=START)
    assert info.value.error_code == "invalid_response"
    assert not dest.exists() and not (tmp_path / "slice.bin.part").exists()


def test_ranged_download_at_offset_zero_still_sends_a_range(plain: Harness, tmp_path: Path) -> None:
    server = plain.server(bucket_handler({"obj": BLOB}))
    dest = tmp_path / "head.bin"
    plain.client().download(server.url("/obj"), dest, expected_size=1000, timeout_s=TIMEOUT_S, range_start=0)
    assert dest.read_bytes() == BLOB[:1000]
    assert server.requests[0].headers["range"] == "bytes=0-999"


def test_get_bytes_a_206_with_the_wrong_length_is_an_invalid_response(plain: Harness) -> None:
    def handler(_r: Req) -> Reply:
        return Reply(status=206, body=BLOB[:100], headers={"Content-Range": f"bytes 0-511/{len(BLOB)}"})

    server = plain.server(handler)
    with pytest.raises(ProviderError) as info:
        plain.client().get_bytes(server.url("/obj"), timeout_s=TIMEOUT_S, byte_range=(0, 511))
    assert info.value.error_code == "invalid_response" and "100 bytes" in str(info.value)
