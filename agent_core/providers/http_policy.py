"""Transport defaults shared by the three HTTP providers."""
from __future__ import annotations

from importlib.util import find_spec
import math
import os
import re
from typing import Any


def http_client(transport: Any) -> Any:
    import httpx

    return httpx.AsyncClient(
        timeout=None, transport=transport,
        limits=httpx.Limits(keepalive_expiry=60.0),
        http2=(transport is None and os.getenv("POLARIS_HTTP2") == "1"
               and find_spec("h2") is not None),
    )


def retry_seconds(value: str) -> float | None:
    if not re.fullmatch(r"[0-9]+(?:[.][0-9]+)?", value):
        return None
    delay = float(value)
    return delay if math.isfinite(delay) else None
