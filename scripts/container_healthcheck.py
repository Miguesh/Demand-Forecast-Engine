"""Dependency-free liveness probe used by the production container."""

from __future__ import annotations

import http.client
import sys
from http import HTTPStatus


def main() -> int:
    """Return success only when the API liveness endpoint responds with HTTP 200."""
    connection = http.client.HTTPConnection("127.0.0.1", 8000, timeout=2)
    try:
        connection.request(
            "GET",
            "/health/live",
            headers={"Accept": "application/json", "User-Agent": "dfe-container-healthcheck"},
        )
        response = connection.getresponse()
        response.read(4096)
        if response.status != HTTPStatus.OK:
            print(f"liveness probe returned HTTP {response.status}", file=sys.stderr)
            return 1
    except OSError as exc:
        print(f"liveness probe failed: {exc}", file=sys.stderr)
        return 1
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
