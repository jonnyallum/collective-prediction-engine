"""Canonical JSON bytes and SHA-256 digests."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 JSON bytes. Raises ValueError on NaN/inf."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_hex(obj: Any) -> str:
    """SHA-256 hex digest of the canonical bytes of ``obj``."""
    return sha256_bytes(canonical_bytes(obj))
