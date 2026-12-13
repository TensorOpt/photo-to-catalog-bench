"""A local stand-in for the public ABO bucket: ``ListObjectsV2`` pages and ranged object reads."""

from __future__ import annotations

import re
from collections.abc import Callable
from urllib.parse import parse_qs, unquote, urlsplit
from xml.sax.saxutils import escape

from tests.unit.test_http_client import Reply, Req

NS = "http://s3.amazonaws.com/doc/2006-03-01/"
RANGE = re.compile(r"bytes=(\d+)-(\d*)")


def bucket_handler(
    files: dict[str, bytes],
    *,
    page_size: int = 1000,
    interceptor: Callable[[Req], Reply | None] | None = None,
) -> Callable[[Req], Reply]:
    """Serve ``files``: ``GET /?list-type=2&prefix=...`` (paged) and ``GET /<key>`` with ``Range``.

    ``interceptor`` sees every request first and may answer it (to cut a stream, say).
    """

    def handler(req: Req) -> Reply:
        if interceptor is not None:
            replied = interceptor(req)
            if replied is not None:
                return replied
        parts = urlsplit(req.path)
        if parts.path == "/":
            return _listing(files, parse_qs(parts.query), page_size)
        key = unquote(parts.path.lstrip("/"))
        if key not in files:
            return Reply(status=404, body=b"<Error><Code>NoSuchKey</Code></Error>")
        blob = files[key]
        match = RANGE.fullmatch(req.headers.get("range", ""))
        if match is None:
            return Reply(body=blob)
        first = int(match.group(1))
        last = int(match.group(2)) if match.group(2) else len(blob) - 1
        if first >= len(blob):
            return Reply(status=416, body=b"", headers={"Content-Range": f"bytes */{len(blob)}"})
        last = min(last, len(blob) - 1)
        return Reply(
            status=206,
            body=blob[first : last + 1],
            headers={"Content-Range": f"bytes {first}-{last}/{len(blob)}"},
        )

    return handler


def _listing(files: dict[str, bytes], query: dict[str, list[str]], page_size: int) -> Reply:
    prefix = query.get("prefix", [""])[0]
    token = query.get("continuation-token", [""])[0]
    keys = sorted(k for k in files if k.startswith(prefix))
    start = int(token) if token else 0
    page = keys[start : start + page_size]
    truncated = start + page_size < len(keys)
    contents = "".join(
        f"<Contents><Key>{escape(k)}</Key><LastModified>2020-01-01T00:00:00.000Z</LastModified>"
        f'<ETag>&quot;etag-{len(files[k])}&quot;</ETag><Size>{len(files[k])}</Size>'
        "<StorageClass>STANDARD</StorageClass></Contents>"
        for k in page
    )
    next_token = f"<NextContinuationToken>{start + page_size}</NextContinuationToken>" if truncated else ""
    body = (
        f'<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="{NS}"><Name>abo</Name>'
        f"<Prefix>{escape(prefix)}</Prefix><KeyCount>{len(page)}</KeyCount><MaxKeys>1000</MaxKeys>"
        f"<IsTruncated>{'true' if truncated else 'false'}</IsTruncated>{next_token}{contents}</ListBucketResult>"
    )
    return Reply(body=body.encode(), headers={"Content-Type": "application/xml"})
