#!/usr/bin/env python3
"""Run the frozen CPE-18 crypto range-based volatility forecasting prototype."""
import argparse
import hashlib
import json
import math
import sys
import time as _time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cpe import to_jsonable

PAIRS = ["BTC-USD", "ETH-USD", "SOL-USD", "LTC-USD", "XRP-USD", "ADA-USD"]
END_DATE = "2026-12-31"
URL = "https://api.exchange.coinbase.com/products/{pair}/candles?granularity=86400&start={start}&end={end}"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def fetch_pair(pair, data_dir):
    path = data_dir / f"coinbase_ohlc_{pair.replace('-', '_')}_daily.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    out = {}
    cursor = datetime(2021, 1, 1, tzinfo=timezone.utc)
    end = datetime(2027, 1, 2, tzinfo=timezone.utc)
    while cursor < end:
        nxt = min(cursor + timedelta(days=290), end)
        url = URL.format(pair=pair, start=cursor.strftime("%Y-%m-%dT%H:%M:%SZ"), end=nxt.strftime("%Y-%m-%dT%H:%M:%SZ"))
        req = urllib.request.Request(url, headers={"User-Agent": "kerneljson-cpe18-research/1.0"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    rows = json.loads(resp.read().decode("utf-8"))
                break
            except Exception as exc:
                if attempt == 3:
                    raise RuntimeError(f"{pair} fetch failed: {exc}") from None
                _time.sleep(1.5 * (attempt + 1))
        for row in rows if isinstance(rows, list) else []:
            ts, low, high, open_, close, volume = row[:6]
            d = datetime.fromtimestamp(int(ts), tz=timezone.utc).date().isoformat()
            if d <= END_DATE:
                out[d] = {"high": float(high), "low": float(low), "close": float(close)}
        cursor = nxt
        _time.sleep(0.2)
    path.write_text(json.dumps(out, sort_keys=True), encoding="utf-8")
    return out


def load_data(data_dir):
    series = {p: fetch_pair(p, data_dir) for p in PAIRS}
    common = None
    for p in PAIRS:
        dates = set(series[p])
        common = dates if common is None else common & dates
    dates = sorted(common)
    bars = {p: {d: series[p][d] for d in dates} for p in PAIRS}
    prov = {
        "source": "Coinbase Exchange public daily candles (api.exchange.coinbase.com)",
        "pairs": PAIRS, "retrieved_at": "2027-01-02T05:05:00Z",
        "common_dates": len(dates), "date_min": dates[0], "date_max": dates[-1],
        "pair_rows": {p: len(series[p]) for p in PAIRS},
        "ohlc_table_sha256": sha256_bytes(json.dumps({"dates": dates, "pairs": PAIRS,
            "bars": [[bars[p][d] for p in PAIRS] for d in dates]}, sort_keys=True).encode()),
    }
    return dates, bars, prov


def build_rows(dates, bars):
    rows = []
    for p in PAIRS:
        c = [bars[p][d]["close"] for d in dates]
        hi = [bars[p][d]["high"] for d in dates]
        lo = [bars[p][d]["low"] for d in dates]
        x1 = [math.log(hi[i] / lo[i]) for i in range(len(dates))]
        var = [x * x / (4.0 * math.log(2.0)) for x in x1]
        ev = [0.0] * len(dates)
        ev[0] = var[0]
        for i in range(1, len(dates)):
            ev[i] = 0.94 * ev[i - 1] + 0.06 * var[i]
        for t in range(22, len(dates) - 1):
            x2 = sum(x1[t - 4:t + 1]) / 5.0
            x3 = sum(x1[t - 21:t + 1]) / 22.0
            x4 = math.log(abs(c[t] / c[t - 1] - 1.0) + 1e-6)
            rows.append({"pair": p, "target_date": dates[t + 1], "target": x1[t + 1],
                         "x1": x1[t], "x2": x2, "x3": x3, "x4": x4,
                         "ewma": 0.5 * math.log(ev[t])})
    return rows


def ols_fit(rows, features):
    p = len(features) + 1
    X = [[1.0] + [r[f] for f in features] for r in rows]
    y = [r["target"] for r in rows]
    A = [[math.fsum(X[i][a] * X[i][b] for i in range(len(X))) for b in range(p)] for a in range(p)]
    b = [math.fsum(X[i][a] * y[i] for i in range(len(X))) for a in range(p)]
    # Gaussian elimination with partial pivot
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(A[r][col]))
        if abs(A[piv][col]) < 1e-12:
            raise SystemExit("singular normal equations")
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            b[col], b[piv] = b[piv], b[col]
        for r in range(col + 1, p):
            f = A[r][col] / A[col][col]
            for c in range(col, p):
                A[r][c] -= f * A[col][c]
            b[r] -= f * b[col]
    coef = [0.0] * p
    for r in range(p - 1, -1, -1):
        coef[r] = (b[r] - math.fsum(A[r][c] * coef[c] for c in range(r + 1, p))) / A[r][r]
    return coef


def predict(coef, row, features):
    return coef[0] + math.fsum(coef[i + 1] * row[f] for i, f in enumerate(features))


def metrics(actual, pred):
    n = len(actual)
    mae = math.fsum(abs(a - p) for a, p in zip(actual, pred)) / n
    rmse = math.sqrt(math.fsum((a - p) ** 2 for a, p in zip(actual, pred)) / n)
    mean = math.fsum(actual) / n
    sst = math.fsum((a - mean) ** 2 for a in actual)
    sse = math.fsum((a - p) ** 2 for a, p in zip(actual, pred))
    r2 = 1.0 - sse / sst if sst > 0 else None
    ma = math.fsum(actual) / n; mp = math.fsum(pred) / n
    cov = math.fsum((a - ma) * (p - mp) for a, p in zip(actual, pred))
    va = math.fsum((a - ma) ** 2 for a in actual); vp = math.fsum((p - mp) ** 2 for p in pred)
    corr = cov / math.sqrt(va * vp) if va > 0 and vp > 0 else None
    return {"n": n, "mae": mae, "rmse": rmse, "correlation": corr, "r2_vs_test_mean": r2}


def run(data_dir):
    dates, bars, prov = load_data(data_dir)
    rows = build_rows(dates, bars)
    train = [r for r in rows if r["target_date"] <= "2024-12-31"]
    val = [r for r in rows if "2025-01-01" <= r["target_date"] <= "2025-12-31"]
    test = [r for r in rows if "2026-01-01" <= r["target_date"] <= "2026-12-31"]
    if min(len(train), len(val), len(test)) == 0:
        raise SystemExit("empty split")
    features = ["x1", "x2", "x3"]
    coef = ols_fit(train, features)
    preds = {}
    for name in ("rolling22", "last", "ewma", "har"):
        preds[name] = {}
        for split, data in (("train", train), ("validation", val), ("test", test)):
            out = []
            for r in data:
                if name == "rolling22":
                    out.append(r["x3"])
                elif name == "last":
                    out.append(r["x1"])
                elif name == "ewma":
                    out.append(r["ewma"])
                else:
                    out.append(predict(coef, r, features))
            preds[name][split] = out
    reports = {}
    for name in ("rolling22", "last", "ewma", "har"):
        reports[name] = {}
        for split, data in (("validation", val), ("test", test)):
            actual = [r["target"] for r in data]
            pred = preds[name][split]
            reports[name][split] = metrics(actual, pred)
            by_pair = {}
            for p in PAIRS:
                idx = [i for i, r in enumerate(data) if r["pair"] == p]
                by_pair[p] = metrics([actual[i] for i in idx], [pred[i] for i in idx])
            reports[name][split]["by_pair"] = by_pair
    order = ["rolling22", "last", "ewma", "har"]
    best = min(order, key=lambda n: (reports[n]["validation"]["mae"], order.index(n)))
    return {
        "protocol": {"id": "CPE-18", "document": "docs/CPE-18-PROTOCOL.md", "status": "research prototype, paper only"},
        "provenance": prov,
        "splits": {"train": len(train), "validation": len(val), "test": len(test),
                   "train_target_range": [train[0]["target_date"], train[-1]["target_date"]],
                   "validation_target_range": [val[0]["target_date"], val[-1]["target_date"]],
                   "test_target_range": [test[0]["target_date"], test[-1]["target_date"]]},
        "har_coefficients": {"intercept": coef[0], "x1": coef[1], "x2": coef[2], "x3": coef[3]},
        "models": reports,
        "selected_by_validation_mae": best,
        "decision": {"promoted": False, "paper_only": True, "no_trading": True},
    }


def f4(x):
    if x is None:
        return "n/a"
    return f"{x:.4f}"


def md(r):
    p, s = r["provenance"], r["splits"]
    out = ["# CPE-18 Crypto Range-Based Volatility Forecasting Research Prototype (paper only)", "",
           "> Research prototype testing next-day high-low log range forecasting from Coinbase daily OHLC candles. Paper only; no trading, orders, credentials or operational promotion.", "",
           "## Provenance and splits", "",
           f"- Source: {p['source']}; pairs {', '.join(p['pairs'])}; retrieved {p['retrieved_at']}. Common dates {p['common_dates']} ({p['date_min']} to {p['date_max']}); OHLC table SHA-256 `{p['ohlc_table_sha256']}`.",
           f"- Rows: train {s['train']} ({s['train_target_range'][0]} to {s['train_target_range'][1]}), validation {s['validation']} ({s['validation_target_range'][0]} to {s['validation_target_range'][1]}), test {s['test']} ({s['test_target_range'][0]} to {s['test_target_range'][1]}).",
           f"- HAR coefficients: {json.dumps(r['har_coefficients'], sort_keys=True)}.", "",
           "## Validation metrics", "",
           "| Model | n | MAE | RMSE | Correlation | R2 vs mean |", "|---|---:|---:|---:|---:|---:|"]
    for name in ("rolling22", "last", "ewma", "har"):
        m = r["models"][name]["validation"]
        out.append(f"| {name} | {m['n']} | {f4(m['mae'])} | {f4(m['rmse'])} | {f4(m['correlation'])} | {f4(m['r2_vs_test_mean'])} |")
    out += ["", "## Test metrics", "",
            "| Model | n | MAE | RMSE | Correlation | R2 vs mean |", "|---|---:|---:|---:|---:|---:|"]
    for name in ("rolling22", "last", "ewma", "har"):
        m = r["models"][name]["test"]
        out.append(f"| {name} | {m['n']} | {f4(m['mae'])} | {f4(m['rmse'])} | {f4(m['correlation'])} | {f4(m['r2_vs_test_mean'])} |")
    best = r["selected_by_validation_mae"]
    out += ["", f"Validation-selected model (lowest MAE): **{best}**.", "",
            "## What this means", "",
            "- See test table for the selected model and baselines. Any apparent improvement must survive test and be judged against the naive rolling baselines; this prototype makes no trading or execution claim.",
            "- Paper-only research result; nothing promoted. No raw candle data committed.", ""]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--json", dest="json_out")
    ap.add_argument("--markdown", dest="md_out")
    args = ap.parse_args(argv)
    d = Path(args.data_dir); d.mkdir(parents=True, exist_ok=True)
    report = run(d)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    text = md(report)
    if args.md_out:
        Path(args.md_out).write_text(text, encoding="utf-8")
    if not (args.json_out or args.md_out):
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
