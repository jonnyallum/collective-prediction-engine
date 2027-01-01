#!/usr/bin/env python3
"""Run the exploratory CPE-03b calibrated football evaluation (docs/CPE-03B-PROTOCOL.md).

Usage: python scripts/run_cpe03b.py [CSV] [MANIFEST] [--json OUT.json] [--markdown OUT.md]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_cpe03 import (DEFAULT_CSV, DEFAULT_MANIFEST, TEST_START, VALIDATION_START,  # noqa: E402
                       load_manifest)
from cpe import load_fixture_csv, qualify_calibrated_football  # noqa: E402

PROTOCOL = {
    "id": "CPE-03b", "document": "docs/CPE-03B-PROTOCOL.md", "status": "exploratory",
    "alpha_grid": "0.00..0.50 step 0.01", "alpha_selection": "validation log loss, ties to smaller alpha",
    "base_rates": "train empirical 1X2 rates", "thresholds": "same as CPE-03",
}


def run(csv_path, manifest_path):
    manifest, raw = load_manifest(manifest_path)
    if not manifest.approved:
        raise SystemExit("manifest is not approved; refusing to score")
    ingest = load_fixture_csv(Path(csv_path).read_bytes(), manifest)
    if ingest.exclusions:
        raise SystemExit(f"{len(ingest.exclusions)} excluded rows; protocol requires zero")
    report = qualify_calibrated_football(ingest.fixtures, VALIDATION_START, TEST_START)
    report["protocol"] = PROTOCOL
    report["provenance"] = {
        "source_id": manifest.source_id, "source_commit": raw.get("source_commit"),
        "csv_sha256": manifest.csv_sha256, "row_count": len(ingest.fixtures),
        "exclusions": len(ingest.exclusions), "manifest_digest": ingest.manifest_digest,
        "provenance_digest": ingest.provenance_digest,
    }
    return report


def _f(x):
    return f"{x:.4f}"


def markdown(report):
    p, s, pr = report["provenance"], report["splits"], report["protocol"]
    out = ["# CPE-03b Calibrated Football Evaluation (exploratory)", "", f"> {report['note']}", "",
           "## Protocol", f"- {pr['id']} ({pr['status']}), see `{pr['document']}`",
           f"- Alpha grid {pr['alpha_grid']}; selection: {pr['alpha_selection']}",
           f"- Base rates: {pr['base_rates']}; thresholds: {pr['thresholds']}",
           f"- Data: commit `{p['source_commit']}`, CSV SHA-256 `{p['csv_sha256']}`, "
           f"rows {p['row_count']}, exclusions {p['exclusions']}",
           f"- Splits: train {s['train']}, validation {s['validation']}, test {s['test']}", "",
           "## Selected alpha", "", "| Model | Alpha | Validation log loss |", "|---|---|---|"]
    for name, c in report["calibrators"].items():
        out.append(f"| {name} | {c['alpha']:.2f} | {_f(c['validation_log_loss'])} |")
    rates = next(iter(report["calibrators"].values()))["base_rates"]
    out.append("")
    out.append("Base rates: " + ", ".join(f"{k} {_f(v)}" for k, v in rates.items()))
    for part in ("validation", "test"):
        out += ["", f"## {part.capitalize()} metrics", "",
                "| Model | n | Brier | Log loss | Accuracy | ECE |", "|---|---|---|---|---|---|"]
        for name, m in report["models"].items():
            r = m[part]
            out.append(f"| {name} | {r['n']} | {_f(r['brier'])} | {_f(r['log_loss'])} "
                       f"| {_f(r['accuracy'])} | {_f(r['ece'])} |")
    out += ["", "## Calibrated test reliability (top-label, 10 bins)"]
    for name, m in report["models"].items():
        if name.endswith("_calibrated"):
            out += ["", f"### {name}", "", "| Bin | n | Mean confidence | Accuracy |", "|---|---|---|---|"]
            out += [f"| {b['lower']:.1f}-{b['upper']:.1f} | {b['n']} | {_f(b['mean_confidence'])} "
                    f"| {_f(b['accuracy'])} |" for b in m["test"]["reliability"] if b["n"]]
    out += ["", "## Bootstrap vs frequency baseline (test, paired Brier difference)", "",
            "| Model | Brier diff (baseline - model) | 95% CI | Calibration |", "|---|---|---|---|"]
    for name, c in report["comparisons"].items():
        b = c["brier_difference_bootstrap"]
        out.append(f"| {name} | {b['mean_difference']:+.5f} | "
                   f"[{b['ci_lower']:+.5f}, {b['ci_upper']:+.5f}] | "
                   f"{'pass' if c['calibration_pass'] else 'fail'} |")
    first = next(iter(report["comparisons"].values()))["brier_difference_bootstrap"]
    out += ["", f"{first['resamples']} paired resamples, seed {first['seed']}; "
            "positive difference means the model is better.", "", "## Exploratory decisions"]
    for name, c in report["comparisons"].items():
        verdict = "criteria met" if c["exploratory_criteria_met"] else "criteria not met"
        out.append(f"- **{name}: {verdict}, not promoted** - " + "; ".join(c["reasons"]))
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", nargs="?", default=DEFAULT_CSV)
    ap.add_argument("manifest", nargs="?", default=DEFAULT_MANIFEST)
    ap.add_argument("--json", dest="json_out")
    ap.add_argument("--markdown", dest="md_out")
    args = ap.parse_args(argv)
    report = run(args.csv, args.manifest)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
    text = markdown(report)
    if args.md_out:
        Path(args.md_out).write_text(text, encoding="utf-8")
    if not (args.json_out or args.md_out):
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
