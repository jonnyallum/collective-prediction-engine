"""In-memory, append-only, tenant-isolated ledger."""


class LedgerError(Exception):
    pass


class LeakageError(LedgerError):
    pass


class TenantError(LedgerError):
    pass


class ConflictError(LedgerError):
    pass


class MissingError(LedgerError):
    pass


class Ledger:
    def __init__(self):
        self._s = {k: {} for k in ("request", "feature", "output", "forecast", "outcome")}
        self._last = {}
        self._outcome_for = {}

    def get(self, kind, tenant_id, key):
        obj = self._s[kind].get(key)
        if obj is None:
            raise MissingError(f"{kind} {key!r} not found")
        if obj.tenant_id != tenant_id:
            raise TenantError(f"{kind} {key!r} belongs to another tenant")
        return obj

    def revisions(self, tenant_id, forecast_id):
        out, rev = [], 1
        while (forecast_id, rev) in self._s["forecast"]:
            out.append(self.get("forecast", tenant_id, (forecast_id, rev)))
            rev += 1
        return tuple(out)

    def _put(self, kind, key, obj):
        old = self._s[kind].get(key)
        if old is None:
            self._s[kind][key] = obj
            return obj
        if old.tenant_id != obj.tenant_id:
            raise TenantError(f"{kind} {key!r} belongs to another tenant")
        if old.digest() != obj.digest():
            raise ConflictError(f"{kind} {key!r} already exists with different content")
        return old

    def add_request(self, r):
        return self._put("request", r.request_id, r)

    def add_output(self, o):
        self.get("request", o.tenant_id, o.request_id)
        return self._put("output", o.output_id, o)

    def add_feature(self, f):
        req = self.get("request", f.tenant_id, f.request_id)
        if f.available_at > req.observation_cutoff or f.available_at > req.issued_at:
            raise LeakageError(f"feature {f.feature_id!r} available after cutoff/issued_at")
        return self._put("feature", f.feature_id, f)

    def add_forecast(self, f):
        req = self.get("request", f.tenant_id, f.request_id)
        if f.observation_cutoff > req.observation_cutoff:
            raise LeakageError("forecast cutoff is later than the request cutoff")
        if set(f.options) != set(req.options):
            raise LedgerError("forecast options differ from request options")
        first = self._s["forecast"].get((f.forecast_id, 1))
        if first is not None:
            if first.tenant_id != f.tenant_id:
                raise TenantError(f"forecast {f.forecast_id!r} belongs to another tenant")
            if first.request_id != f.request_id:
                raise ConflictError("forecast revisions must share one request")
        key = (f.forecast_id, f.revision)
        if key not in self._s["forecast"]:
            if f.revision != self._last.get(f.forecast_id, 0) + 1:
                raise ConflictError("forecast revisions must be contiguous from 1")
            self._last[f.forecast_id] = f.revision
        return self._put("forecast", key, f)

    def add_outcome(self, o):
        first = self.get("forecast", o.tenant_id, (o.forecast_id, 1))
        if o.known_at <= first.issued_at:
            raise LeakageError("outcome was known at or before the forecast was issued")
        if o.option is not None and o.option not in first.options:
            raise LedgerError("outcome option is not a forecast option")
        prior = self._outcome_for.get(o.forecast_id)
        if prior is not None and prior != o.outcome_id:
            raise ConflictError(f"forecast {o.forecast_id!r} already has outcome {prior!r}")
        res = self._put("outcome", o.outcome_id, o)
        self._outcome_for[o.forecast_id] = o.outcome_id
        return res
