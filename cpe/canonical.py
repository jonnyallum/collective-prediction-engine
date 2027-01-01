"""Canonical JSON bytes and SHA-256 digests."""
import hashlib
import json


def canonical_bytes(obj) -> bytes:
    """Sorted, compact, UTF-8 JSON; NaN/Infinity raise ValueError."""
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def digest(obj) -> str:
    return hashlib.sha256(canonical_bytes(obj)).hexdigest()
