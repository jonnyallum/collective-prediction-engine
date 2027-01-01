#!/usr/bin/env python3
"""Run the exploratory CPE-04 collective augmentation evaluation (docs/CPE-04-PROTOCOL.md).

Usage: python scripts/run_cpe04.py [CSV] [MANIFEST] [--json OUT.json] [--markdown OUT.md]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_cpe03 import (DEFAULT_CSV, DEFAULT_MANIFEST, TEST_START, VALIDATION_START,  # noqa: E402
                       load_manifest)
from cpe import load_fixture_csv, qualify_collective_football  # noqa: E402

PROTOCOL = {
    "id": "CPE-04", "document": "docs/CPE-04-PROTOCOL.md", "status": "exploratory",
    "model": "linear mixture or logarithmic pool of Elo, Dixon-Coles and form+Elo logistic, "
             "then temperature, then shrinkage to train base rates",
    "grid": "weights simplex step 0.25 plus equal, gamma 0.5..1.5 step 0.1, "
            "alpha 0..0.30 step 0.05",
    "selection": "validation log loss only, ties to earliest candidate in grid order",
    "thresholds": "ECE<=0.03 and no n>=30 bin gap>0.10; bootstrap 2000 resamples, seed 20270101",
}


def run(csv_path, manifest_path):
    manifest, raw = load_manifest(manifest_path)
    if not manifest.approved:
        raise SystemExit("manifest is not approved; refusing to score")
    ingest = load_fixture_csv(Path(csv_path).read_bytes(), manifest)
    if ingest.exclusions:
        raise SystemExit(f"{len(ingest.exclusions)} excluded rows; protocol requires zero")
    report = qualify_collective_football(ingest.fixtures, VALIDATION_START, TEST_START)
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
    p, s, pr, sel = report["provenance"], report["splits"], report["protocol"], report["selected"]
    out = ["# CPE-04 Collective Augmentation Evaluation (exploratory)", "",
           f"> {report['note']}", "",
           "## Protocol", f"- {pr['id']} ({pr['status']}), see `{pr['document']}`",
           f"- Model: {pr['model']}", f"- Grid: {pr['grid']}",
           f"- Selection: {pr['selection']}; thresholds: {pr['thresholds']}",
           f"- Data: commit `{p['source_commit']}`, CSV SHA-256 `{p['csv_sha256']}`, "
           f"rows {p['row_count']}, exclusions {p['exclusions']}",
           f"- Splits: train {s['train']}, validation {s['validation']}, test {s['test']}", "",
           "## Selected parameters", ""]
    out += [f"- {n}: {v}" for n, v in sel["specialists"].items()]
    out += [f"- Aggregation family: {sel['family']}",
            f"- Weights (elo, dixon_coles, form_logistic): {sel['w']}",
            f"- Gamma: {sel['gamma']:.2f}; alpha: {sel['alpha']:.2f}",
            f"- Collective validation log loss: {_f(sel['validation_log_loss'])}"]
    for part in ("validation", "test"):
        out += ["", f"## {part.capitalize()} metrics", "",
                "| Model | n | Brier | Log loss | Accuracy | ECE |", "|---|---|---|---|---|---|"]
        for name, m in report["models"].items():
            r = m[part]
            out.append(f"| {name} | {r['n']} | {_f(r['brier'])} | {_f(r['log_loss'])} "
                       f"| {_f(r['accuracy'])} | {_f(r['ece'])} |")
    out += ["", "## Test reliability (top-label, 10 bins)"]
    for name, m in report["models"].items():
        if name != "frequency":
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
