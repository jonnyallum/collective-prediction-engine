"""Canonical JSON bytes and SHA-256 digests (stdlib only)."""
import dataclasses
import hashlib
import json
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from enum import Enum


def to_jsonable(o):
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return {f.name: to_jsonable(getattr(o, f.name)) for f in dataclasses.fields(o)}
    if isinstance(o, Enum):
        return o.value
    if isinstance(o, datetime):
        if o.utcoffset() is None:
            raise ValueError("naive datetime")
        return o.astimezone(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")
    if isinstance(o, timedelta):
        return o.total_seconds()
    if isinstance(o, Mapping):
        if not all(isinstance(k, str) for k in o):
            raise TypeError("mapping keys must be strings")
        return {k: to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if o is None or isinstance(o, (bool, int, float, str)):
        return o
    raise TypeError(f"not canonicalizable: {type(o).__name__}")


def canonical_json(o) -> bytes:
    """Sorted keys, compact separators, UTF-8; NaN/inf raise ValueError."""
    return json.dumps(
        to_jsonable(o), sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")


def digest(o) -> str:
    return hashlib.sha256(canonical_json(o)).hexdigest()
