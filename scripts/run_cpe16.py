#!/usr/bin/env python3
"""Run the frozen CPE-16 crypto time-series momentum research prototype."""
import argparse
import hashlib
import json
import math
import statistics
import sys
import time as _time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cpe import (TrialLedger, TrialRecord, cost_stress, family_dsr, performance_metrics,
                 probability_of_backtest_overfitting, to_jsonable)

PAIRS = ["BTC-USD", "ETH-USD", "SOL-USD", "LTC-USD", "XRP-USD", "ADA-USD"]
LOOKBACKS = [21, 63, 126, 252]
COST_BPS = 10
STRESS_BPS = (0.0, 10.0, 25.0, 50.0)
WARMUP = 365
VALIDATION = 720
END_DATE = date(2026, 12, 31)
URL = "https://api.exchange.coinbase.com/products/{pair}/candles?granularity=86400&start={start}&end={end}"


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def fetch_pair(pair, data_dir):
    path = data_dir / f"coinbase_{pair.replace('-', '_')}_daily.json"
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw
    out = {}
    cursor = datetime(2021, 1, 1, tzinfo=timezone.utc)
    end = datetime(2027, 1, 2, tzinfo=timezone.utc)
    while cursor < end:
        nxt = min(cursor + timedelta(days=290), end)
        url = URL.format(pair=pair, start=cursor.strftime("%Y-%m-%dT%H:%M:%SZ"), end=nxt.strftime("%Y-%m-%dT%H:%M:%SZ"))
        req = urllib.request.Request(url, headers={"User-Agent": "kerneljson-cpe16-research/1.0"})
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
            out[d] = {"close": float(close), "volume": float(volume)}
        cursor = nxt
        _time.sleep(0.2)
    path.write_text(json.dumps(out, sort_keys=True), encoding="utf-8")
    return out


def load_data(data_dir):
    series = {p: fetch_pair(p, data_dir) for p in PAIRS}
    common = None
    for p in PAIRS:
        dates = {d for d in series[p] if d <= END_DATE.isoformat()}
        common = dates if common is None else common & dates
    dates = sorted(common)
    closes = [[series[p][d]["close"] for p in PAIRS] for d in dates]
    provenance = {
        "source": "Coinbase Exchange public daily candles (api.exchange.coinbase.com)",
        "pairs": PAIRS,
        "retrieved_at": "2027-01-02T04:00:00Z",
        "common_dates": len(dates),
        "date_min": dates[0], "date_max": dates[-1],
        "pair_rows": {p: len([d for d in series[p] if d <= END_DATE.isoformat()]) for p in PAIRS},
        "close_table_sha256": sha256_bytes(json.dumps({"dates": dates, "pairs": PAIRS, "closes": closes}, sort_keys=True).encode()),
    }
    return dates, closes, provenance


def sample_moments(returns):
    n = len(returns)
    mean = math.fsum(returns) / n
    m2 = math.fsum((r - mean) ** 2 for r in returns) / n
    sd = math.sqrt(m2)
    if sd == 0:
        return 0.0, 3.0
    m3 = math.fsum((r - mean) ** 3 for r in returns) / n
    m4 = math.fsum((r - mean) ** 4 for r in returns) / n
    return m3 / sd ** 3, m4 / sd ** 4


def backtest(dates, closes, lookback):
    """Return dict of date-> gross return/turnover for all days where a next-day return exists."""
    n = len(dates)
    n_assets = len(PAIRS)
    prev_w = [0.0] * n_assets
    rows = []
    for t in range(WARMUP, n - 1):
        active = [i for i in range(n_assets) if closes[t][i] / closes[t - lookback][i] - 1.0 > 0.0]
        w = [0.0] * n_assets
        if active:
            for i in active:
                w[i] = 1.0 / len(active)
        turnover = math.fsum(abs(w[i] - prev_w[i]) for i in range(n_assets))
        r_next = [closes[t + 1][i] / closes[t][i] - 1.0 for i in range(n_assets)]
        gross = math.fsum(w[i] * r_next[i] for i in range(n_assets))
        rows.append({"date": dates[t + 1], "gross": gross, "turnover": turnover})
        prev_w = w
    return rows


def net_returns(rows, cost_bps):
    return [r["gross"] - r["turnover"] * cost_bps / 10000.0 for r in rows]


def split_rows(rows):
    if len(rows) < VALIDATION + 30:
        raise SystemExit(f"not enough rows after warmup: {len(rows)}")
    return rows[:VALIDATION], rows[VALIDATION:]


def buy_hold_benchmark(dates, closes):
    n_assets = len(PAIRS)
    t0 = WARMUP
    w = [1.0 / n_assets] * n_assets
    out = []
    for t in range(t0, len(dates) - 1):
        r = [closes[t + 1][i] / closes[t][i] - 1.0 for i in range(n_assets)]
        port = math.fsum(w[i] * r[i] for i in range(n_assets))
        out.append({"date": dates[t + 1], "return": port})
        w = [w[i] * (1.0 + r[i]) / (1.0 + port) for i in range(n_assets)]
    return out


def metric_dict(metrics):
    return {k: v for k, v in metrics.items()}


def run(data_dir):
    dates, closes, provenance = load_data(data_dir)
    rows_by_L = {L: backtest(dates, closes, L) for L in LOOKBACKS}
    val_rows = {}
    test_rows = {}
    for L in LOOKBACKS:
        v, te = split_rows(rows_by_L[L])
        val_rows[L], test_rows[L] = v, te
    val_metrics = {}
    for L in LOOKBACKS:
        val_ret = net_returns(val_rows[L], COST_BPS)
        m = performance_metrics(val_ret, periods_per_year=365)
        val_metrics[L] = {"net_returns_bps": COST_BPS, "metrics": metric_dict(m)}
    # select highest validation annualised Sharpe; ties choose smaller L
    best_L = None
    best_sharpe = -math.inf
    for L in LOOKBACKS:
        s = val_metrics[L]["metrics"]["sharpe_ratio"]
        score = -math.inf if s is None else s
        if score > best_sharpe + 1e-12 or (abs(score - best_sharpe) <= 1e-12 and (best_L is None or L < best_L)):
            best_L, best_sharpe = L, score
    # trial ledger and DSR on validation trials
    ledger = TrialLedger()
    for L in LOOKBACKS:
        val_ret = net_returns(val_rows[L], COST_BPS)
        mean = math.fsum(val_ret) / len(val_ret)
        sd = statistics.stdev(val_ret)
        sharpe = mean / sd if sd > 0 else 0.0
        skew, kurt = sample_moments(val_ret)
        ledger.register(TrialRecord(f"crypto-tsmom-L{L}", "crypto-tsmom", f"TSMOM lookback {L} on six Coinbase pairs",
                                    sha256_bytes(json.dumps({"L": L, "cost_bps": COST_BPS}).encode()), sharpe,
                                    len(val_ret), skew, kurt))
    dsr = family_dsr(ledger, "crypto-tsmom", f"crypto-tsmom-L{best_L}")
    # PBO on 720 x 4 validation net-return matrix
    pbo_matrix = [net_returns(val_rows[L], COST_BPS) for L in LOOKBACKS]
    pbo = probability_of_backtest_overfitting(pbo_matrix, n_blocks=8)

    selected_test_rows = test_rows[best_L]
    gross_test = [r["gross"] for r in selected_test_rows]
    turnover_test = [r["turnover"] for r in selected_test_rows]
    stress = cost_stress(gross_test, turnover_test, STRESS_BPS, periods_per_year=365)
    stress_json = [{"cost_bps": row["cost_bps"], **{k: v for k, v in row.items() if k != "cost_bps"}} for row in stress]
    # equal-weight buy-and-hold benchmark over the same test date span
    bench_all = buy_hold_benchmark(dates, closes)
    test_start_date = selected_test_rows[0]["date"]
    bench_test = [r["return"] for r in bench_all if r["date"] >= test_start_date]
    # align benchmark to exact selected test dates
    by_date = {r["date"]: r["return"] for r in bench_all}
    bench_test = [by_date[r["date"]] for r in selected_test_rows]
    bench_metrics = metric_dict(performance_metrics(bench_test, periods_per_year=365))
    test_metrics_by_L = {}
    for L in LOOKBACKS:
        te = test_rows[L]
        test_metrics_by_L[L] = metric_dict(performance_metrics(net_returns(te, COST_BPS), periods_per_year=365))

    return {
        "protocol": {"id": "CPE-16", "document": "docs/CPE-16-PROTOCOL.md", "status": "research prototype, paper only"},
        "provenance": provenance,
        "strategy": {"universe": PAIRS, "kind": "long/flat spot-only time-series momentum, daily equal weight among active",
                     "lookbacks": LOOKBACKS, "base_cost_bps": COST_BPS,
                     "warmup_observations": WARMUP, "validation_observations": VALIDATION,
                     "test_observations": len(selected_test_rows), "validation_start": val_rows[best_L][0]["date"],
                     "validation_end": val_rows[best_L][-1]["date"], "test_start": selected_test_rows[0]["date"],
                     "test_end": selected_test_rows[-1]["date"]},
        "validation": {"metrics_by_lookback_at_10bps": {str(L): val_metrics[L] for L in LOOKBACKS},
                       "selected_lookback": best_L},
        "test": {"selected_lookback": best_L, "cost_stress": stress_json,
                 "metrics_by_lookback_at_10bps": {str(L): test_metrics_by_L[L] for L in LOOKBACKS},
                 "buy_hold_equal_weight": bench_metrics},
        "multiple_testing": {"trial_ledger": {"family": "crypto-tsmom", "n_trials": len(LOOKBACKS)},
                             "family_dsr_selected": to_jsonable(dsr),
                             "pbo_validation": to_jsonable(pbo)},
        "decision": {"promoted": False, "paper_only": True, "no_trading": True},
    }


def f4(x):
    return "n/a" if x is None else f"{x:.4f}"


def md(report):
    p, s = report["provenance"], report["strategy"]
    out = ["# CPE-16 Crypto Time-Series Momentum Research Prototype (paper only)", "",
           "> Research prototype exercising CPE performance, cost-stress, trial-ledger/DSR and PBO tools on public Coinbase daily candles. Not a live strategy and not investment advice; no trading, orders, credentials or promotion.", "",
           "## Provenance", "",
           f"- Source: {p['source']}; pairs {', '.join(p['pairs'])}; retrieved {p['retrieved_at']}.",
           f"- Common dates: {p['common_dates']} ({p['date_min']} to {p['date_max']}); close table SHA-256 `{p['close_table_sha256']}`.",
           f"- Pair rows: {p['pair_rows']}; raw responses not committed to the repository.", "",
           "## Strategy and windows", "",
           f"- {s['kind']}; lookbacks {s['lookbacks']}; base cost {s['base_cost_bps']} bps per turnover unit; no shorting/leverage/derivatives.",
           f"- Warmup {s['warmup_observations']}; validation {s['validation_observations']} ({s['validation_start']} to {s['validation_end']}); test {s['test_observations']} ({s['test_start']} to {s['test_end']}).",
           f"- Selected lookback on validation annualised Sharpe: **{report['validation']['selected_lookback']}**.", "",
           "## Validation metrics at 10 bps", "",
           "| Lookback | n | Total return | Ann. return | Ann. vol | Sharpe | Max DD |", "|---:|---:|---:|---:|---:|---:|---:|"]
    for L, v in report["validation"]["metrics_by_lookback_at_10bps"].items():
        m = v["metrics"]
        out.append(f"| {L} | {m['n_periods']} | {f4(m['total_return'])} | {f4(m['annualized_return'])} | {f4(m['annualized_volatility'])} | {f4(m['sharpe_ratio'])} | {f4(m['max_drawdown'])} |")
    out += ["", "## Test cost stress for selected lookback", "",
            "| Cost bps | n | Total return | Ann. return | Ann. vol | Sharpe | Max DD | Calmar |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in report["test"]["cost_stress"]:
        out.append(f"| {row['cost_bps']:.0f} | {row['n_periods']} | {f4(row['total_return'])} | {f4(row['annualized_return'])} | {f4(row['annualized_volatility'])} | {f4(row['sharpe_ratio'])} | {f4(row['max_drawdown'])} | {f4(row['calmar_ratio'])} |")
    out += ["", "## Test metrics by lookback at 10 bps (exploratory, not selected)", "",
            "| Lookback | Total return | Ann. return | Ann. vol | Sharpe | Max DD |", "|---:|---:|---:|---:|---:|---:|"]
    for L, m in report["test"]["metrics_by_lookback_at_10bps"].items():
        out.append(f"| {L} | {f4(m['total_return'])} | {f4(m['annualized_return'])} | {f4(m['annualized_volatility'])} | {f4(m['sharpe_ratio'])} | {f4(m['max_drawdown'])} |")
    b = report["test"]["buy_hold_equal_weight"]
    out += ["", f"Buy-and-hold equal-weight benchmark over the same test dates (gross): total return {f4(b['total_return'])}, annualised return {f4(b['annualized_return'])}, annualised vol {f4(b['annualized_volatility'])}, Sharpe {f4(b['sharpe_ratio'])}, max drawdown {f4(b['max_drawdown'])}.", "",
            "## Multiple-testing diagnostics (validation only)", "",
            f"- Trial ledger: {report['multiple_testing']['trial_ledger']['n_trials']} lookbacks counted in family `crypto-tsmom`.",
            f"- DSR for selected lookback: {f4(report['multiple_testing']['family_dsr_selected']['deflated_sharpe_ratio'])} (expected max Sharpe {f4(report['multiple_testing']['family_dsr_selected']['expected_max_sharpe'])}).",
            f"- PBO on 720 x 4 validation net-return matrix, 8 blocks: {f4(report['multiple_testing']['pbo_validation']['pbo'])} across {report['multiple_testing']['pbo_validation']['n_combinations']} splits.", "",
            "## Decision", "",
            "- Paper-only research prototype, **not promoted**, no trading or orders. Judge any apparent edge against costs, the equal-weight benchmark, DSR and PBO; a negative result is valid.", ""]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--json", dest="json_out")
    ap.add_argument("--markdown", dest="md_out")
    args = ap.parse_args(argv)
    data_dir = Path(args.data_dir); data_dir.mkdir(parents=True, exist_ok=True)
    report = run(data_dir)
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
