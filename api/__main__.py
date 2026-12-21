"""Authoritative launcher ensuring uvicorn binds to the exact validated CORBEL_BIND_HOST."""

from __future__ import annotations

import os
import sys

import uvicorn

from core.auth import assert_dev_mode_safe, parse_dev_mode_flag


def _parse_port(raw_port: str | None) -> int:
    text = (raw_port or "").strip()
    if not text:
        return 8000
    if not text.isdigit():
        raise ValueError(f"Invalid CORBEL_PORT {raw_port!r}: must be an integer between 1 and 65535.")
    port = int(text)
    if not (1 <= port <= 65535):
        raise ValueError(f"Invalid CORBEL_PORT {port}: must be between 1 and 65535.")
    return port


def main() -> None:
    dev_mode = parse_dev_mode_flag(os.getenv("CORBEL_DEV_MODE", "false"))
    bind_host = os.getenv("CORBEL_BIND_HOST", "127.0.0.1").strip() or "127.0.0.1"
    port = _parse_port(os.getenv("CORBEL_PORT"))
    assert_dev_mode_safe(dev_mode=dev_mode, bind_host=bind_host, argv=sys.argv[1:])
    uvicorn.run("api.app:app", host=bind_host, port=port)


if __name__ == "__main__":
    main()
