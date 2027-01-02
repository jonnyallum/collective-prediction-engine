#!/usr/bin/env python3
"""Run the frozen CPE-19 volatility calibration/interval follow-up to CPE-18."""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_cpe18 import PAIRS, build_rows, load_data, metrics, ols_fit, predict  # noqa: E402


def percentile(sorted_values, q):
    pos = (len(sorted_values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def linfit(xs, ys):
    n = len(xs)
    mx, my = math.fsum(xs) / n, math.fsum(ys) / n
    den = math.fsum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return my, 0.0
    b = math.fsum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return my - b * mx, b


def run(data_dir):
    dates, bars, prov = load_data(data_dir)
    rows = build_rows(dates, bars)
    train = [r for r in rows if r["target_date"] <= "2024-12-31"]
    val = [r for r in rows if "2025-01-01" <= r["target_date"] <= "2025-12-31"]
    test = [r for r in rows if "2026-01-01" <= r["target_date"] <= "2026-12-31"]
    features = ["x1", "x2", "x3"]
    coef = ols_fit(train, features)
    def hp(data): return [predict(coef, r, features) for r in data]
    hv, ht = hp(val), hp(test)
    av, at = [r["target"] for r in val], [r["target"] for r in test]
    resid = sorted(a - p for a, p in zip(av, hv))
    q10, q25, q75, q90 = (percentile(resid, q) for q in (0.10, 0.25, 0.75, 0.90))
    def interval(preds, lo, hi):
        lows = [p + lo for p in preds]; highs = [p + hi for p in preds]
        widths = [h - l for l, h in zip(lows, highs)]
        covered = sum(1 for a, l, h in zip(at, lows, highs) if l <= a <= h)
        # Winkler score at alpha=0.2 (80% interval)
        score = 0.0
        for a, l, h in zip(at, lows, highs):
            pen = 0.0 if l <= a <= h else (2.0 / 0.2) * (l - a if a < l else a - h)
            score += (h - l) + pen
        return {"nominal": None, "n": len(at), "coverage": covered / len(at),
                "avg_width": math.fsum(widths) / len(widths), "mean_winkler": score / len(at)}
    int80 = interval(ht, q10, q90); int80["nominal"] = 0.80
    int50 = interval(ht, q25, q75); int50["nominal"] = 0.50
    # validation calibration for HAR
    a_har, b_har = linfit(hv, av)
    ht_cal = [a_har + b_har * p for p in ht]
    # corrected EWMA scale and validation calibration
    const = math.log(2.0 * math.sqrt(math.log(2.0)))
    wv = [r["ewma"] + const for r in val]
    wt = [r["ewma"] + const for r in test]
    a_e, b_e = linfit(wv, av)
    et_cal = [a_e + b_e * w for w in wt]
    return {
        "protocol": {"id": "CPE-19", "document": "docs/CPE-19-PROTOCOL.md", "status": "exploratory post-hoc, paper only"},
        "provenance": prov,
        "splits": {"train": len(train), "validation": len(val), "test": len(test)},
        "har": {"coefficients": {"intercept": coef[0], "x1": coef[1], "x2": coef[2], "x3": coef[3]},
                "validation_calibration": {"intercept": a_har, "slope": b_har},
                "test_raw": metrics(at, ht), "test_calibrated": metrics(at, ht_cal),
                "interval_residual_quantiles": {"q10": q10, "q25": q25, "q75": q75, "q90": q90},
                "test_interval_50": int50, "test_interval_80": int80},
        "ewma_corrected": {"scale_constant": const,
                           "validation_calibration": {"intercept": a_e, "slope": b_e},
                           "test_calibrated": metrics(at, et_cal)},
        "decision": {"promoted": False, "paper_only": True, "no_trading": True},
    }


def f4(x):
    return "n/a" if x is None else f"{x:.4f}"


def md(r):
    h = r["har"]
    out = ["# CPE-19 Volatility Calibration, Intervals and Corrected EWMA (exploratory post-hoc)", "",
           "> Exploratory post-hoc follow-up to CPE-18 on the same Coinbase daily OHLC data. Paper only; no trading, orders, credentials or promotion.", "",
           "## HAR calibration and test scores (2026, n=%d)" % r["splits"]["test"], "",
           f"- Raw HAR test: MAE {f4(h['test_raw']['mae'])}, RMSE {f4(h['test_raw']['rmse'])}, correlation {f4(h['test_raw']['correlation'])}, R2 {f4(h['test_raw']['r2_vs_test_mean'])}.",
           f"- Validation-calibrated HAR (actual = {f4(h['validation_calibration']['intercept'])} + {f4(h['validation_calibration']['slope'])} * pred) test: MAE {f4(h['test_calibrated']['mae'])}, RMSE {f4(h['test_calibrated']['rmse'])}, correlation {f4(h['test_calibrated']['correlation'])}, R2 {f4(h['test_calibrated']['r2_vs_test_mean'])}.",
           f"- Validation residual quantiles q10={f4(h['interval_residual_quantiles']['q10'])}, q25={f4(h['interval_residual_quantiles']['q25'])}, q75={f4(h['interval_residual_quantiles']['q75'])}, q90={f4(h['interval_residual_quantiles']['q90'])}.", "",
           "## Test interval coverage", "",
           "| Nominal | Empirical coverage | Avg width | Mean Winkler score |", "|---:|---:|---:|---:|",
           f"| 50% | {f4(h['test_interval_50']['coverage'])} | {f4(h['test_interval_50']['avg_width'])} | n/a |",
           f"| 80% | {f4(h['test_interval_80']['coverage'])} | {f4(h['test_interval_80']['avg_width'])} | {f4(h['test_interval_80']['mean_winkler'])} |", "",
           "## Corrected EWMA baseline", "",
           f"- Scale constant {f4(r['ewma_corrected']['scale_constant'])}; validation calibration actual = {f4(r['ewma_corrected']['validation_calibration']['intercept'])} + {f4(r['ewma_corrected']['validation_calibration']['slope'])} * w.",
           f"- Test calibrated EWMA: MAE {f4(r['ewma_corrected']['test_calibrated']['mae'])}, RMSE {f4(r['ewma_corrected']['test_calibrated']['rmse'])}, correlation {f4(r['ewma_corrected']['test_calibrated']['correlation'])}, R2 {f4(r['ewma_corrected']['test_calibrated']['r2_vs_test_mean'])}.", "",
           "## What this means", "",
           "- Residual-quantile intervals test whether HAR range forecasts are usable as uncertainty intervals; coverage near nominal and the Winkler score quantify that. Validation calibration shows whether the raw HAR level is biased for 2026.",
           "- Corrected EWMA now uses the proper log-range scale and validation calibration; it is a fairer volatility baseline than CPE-18's mis-specified EWMA. This remains paper-only research; no execution or promotion.", ""]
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
