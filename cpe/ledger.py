"""In-memory ledger: tenant isolation, idempotent retries, append-only forecasts, leakage checks."""
from .contracts import ContractError


class LedgerError(Exception):
    pass


class TenantError(LedgerError):
    pass


class ConflictError(LedgerError):
    pass


class LeakageError(LedgerError):
    pass


class MissingError(LedgerError):
    pass


class Ledger:
    """Record IDs are globally unique; an ID owned by another tenant is refused."""

    def __init__(self):
        self._s = {k: {} for k in ("pack", "request", "feature", "forecast", "outcome")}

    def get(self, kind, tenant_id, key):
        rec = self._s[kind].get(key)
        if rec is None:
            raise MissingError(f"{kind} {key!r} not found")
        if rec.tenant_id != tenant_id:
            raise TenantError(f"{kind} {key!r} belongs to another tenant")
        return rec

    def _seen(self, kind, key, rec):
        cur = self._s[kind].get(key)
        if cur is None:
            return None
        if cur.tenant_id != rec.tenant_id:
            raise TenantError(f"{kind} {key!r} belongs to another tenant")
        if cur.digest != rec.digest:
            raise ConflictError(f"{kind} {key!r} already exists with different content")
        return cur

    def _store(self, kind, key, rec):
        self._s[kind][key] = rec
        return rec

    def add_pack(self, p):
        key = (p.pack_id, p.version)
        return self._seen("pack", key, p) or self._store("pack", key, p)

    def add_request(self, r):
        if cur := self._seen("request", r.request_id, r):
            return cur
        p = self.get("pack", r.tenant_id, (r.pack_id, r.pack_version))
        if (p.target_type, p.options, p.horizon) != (r.target_type, r.options, r.horizon):
            raise ConflictError("request does not match its domain pack")
        return self._store("request", r.request_id, r)

    def add_feature(self, f):
        if cur := self._seen("feature", f.feature_id, f):
            return cur
        r = self.get("request", f.tenant_id, f.request_id)
        if f.available_at > r.observation_cutoff or f.available_at > r.issued_at:
            raise LeakageError("feature available after observation_cutoff/issued_at")
        return self._store("feature", f.feature_id, f)

    def history(self, tenant_id, request_id):
        self.get("request", tenant_id, request_id)
        fs = (f for f in self._s["forecast"].values() if f.request_id == request_id)
        return tuple(sorted(fs, key=lambda f: f.revision))

    def outcome_for(self, tenant_id, request_id):
        self.get("request", tenant_id, request_id)
        return next((o for o in self._s["outcome"].values() if o.request_id == request_id), None)

    def add_forecast(self, f):
        if cur := self._seen("forecast", f.forecast_id, f):
            return cur
        r = self.get("request", f.tenant_id, f.request_id)
        fields = ("pack_id", "pack_version", "target_type", "options", "horizon", "observation_cutoff")
        if any(getattr(f, n) != getattr(r, n) for n in fields):
            raise ConflictError("forecast does not match its request")
        nxt = len(self.history(f.tenant_id, f.request_id)) + 1
        if f.revision != nxt:
            raise ConflictError(f"next revision must be {nxt}")
        o = self.outcome_for(f.tenant_id, f.request_id)
        if o is not None and f.issued_at >= o.knowledge_time:
            raise LeakageError("forecast issued at/after the outcome was known")
        return self._store("forecast", f.forecast_id, f)

    def add_outcome(self, o):
        if cur := self._seen("outcome", o.outcome_id, o):
            return cur
        r = self.get("request", o.tenant_id, o.request_id)
        if o.resolved_option is not None and o.resolved_option not in r.options:
            raise ContractError("resolved_option is not one of the request options")
        if self.outcome_for(o.tenant_id, o.request_id) is not None:
            raise ConflictError("request already has an outcome")
        known_by = max([r.issued_at, r.observation_cutoff]
                       + [f.issued_at for f in self.history(o.tenant_id, o.request_id)])
        if o.knowledge_time <= known_by:
            raise LeakageError("outcome known at/before the request or a forecast was issued")
        return self._store("outcome", o.outcome_id, o)
