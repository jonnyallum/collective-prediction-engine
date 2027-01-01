#!/usr/bin/env python3
"""Run the frozen CPE-03 football qualification (docs/CPE-03-PROTOCOL.md).

Usage: python scripts/run_cpe03.py [CSV] [MANIFEST] [--json OUT.json] [--markdown OUT.md]
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cpe import SourceManifest, load_fixture_csv, qualify_football  # noqa: E402

DEFAULT_CSV = ROOT / "data/raw/openfootball_epl_2010_2025.csv"
DEFAULT_MANIFEST = ROOT / "data/raw/openfootball_epl_2010_2025.manifest.json"
VALIDATION_START = datetime.fromisoformat("2020-07-01T00:00:00+00:00")
TEST_START = datetime.fromisoformat("2023-07-01T00:00:00+00:00")
MANIFEST_FIELDS = ("source_id", "title", "uri", "licence_name", "licence_url", "csv_sha256",
                   "schema_version", "approved", "row_count")


def load_manifest(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    kwargs = {k: raw[k] for k in MANIFEST_FIELDS}
    kwargs["retrieved_at"] = datetime.fromisoformat(raw["retrieved_at"].replace("Z", "+00:00"))
    return SourceManifest(**kwargs), raw


def run(csv_path, manifest_path):
    manifest, raw = load_manifest(manifest_path)
    if not manifest.approved:
        raise SystemExit("manifest is not approved; refusing to score")
    ingest = load_fixture_csv(Path(csv_path).read_bytes(), manifest)
    if ingest.exclusions:
        raise SystemExit(f"{len(ingest.exclusions)} excluded rows; protocol requires zero")
    report = qualify_football(ingest.fixtures, VALIDATION_START, TEST_START)
    report["provenance"] = {
        "source_id": manifest.source_id, "title": manifest.title, "uri": manifest.uri,
        "source_commit": raw.get("source_commit"), "licence": manifest.licence_name,
        "csv_sha256": manifest.csv_sha256, "row_count": len(ingest.fixtures),
        "exclusions": len(ingest.exclusions), "manifest_digest": ingest.manifest_digest,
        "provenance_digest": ingest.provenance_digest,
    }
    return report


def _f(x):
    return f"{x:.4f}"


def markdown(report):
    p, s = report["provenance"], report["splits"]
    out = ["# CPE-03 Football Qualification Report", "", "## Provenance",
           f"- Source: {p['title']} (`{p['source_id']}`), commit `{p['source_commit']}`",
           f"- Licence: {p['licence']}",
           f"- CSV SHA-256: `{p['csv_sha256']}`; rows {p['row_count']}; exclusions {p['exclusions']}",
           f"- Manifest digest: `{p['manifest_digest']}`",
           f"- Provenance digest: `{p['provenance_digest']}`", "",
           "## Splits",
           f"- Train: {s['train']} (before {s['validation_start']})",
           f"- Validation: {s['validation']} (until {s['test_start']})",
           f"- Test: {s['test']}", "",
           "## Metrics", "",
           "| Model | Split | n | Brier | Log loss | Accuracy | ECE |", "|---|---|---|---|---|---|---|"]
    for name, m in report["models"].items():
        for part in ("validation", "test"):
            r = m[part]
            out.append(f"| {name} | {part} | {r['n']} | {_f(r['brier'])} | {_f(r['log_loss'])} "
                       f"| {_f(r['accuracy'])} | {_f(r['ece'])} |")
    out += ["", "## Test reliability (top-label, 10 bins)"]
    for name, m in report["models"].items():
        out += ["", f"### {name}", "", "| Bin | n | Mean confidence | Accuracy |", "|---|---|---|---|"]
        out += [f"| {b['lower']:.1f}-{b['upper']:.1f} | {b['n']} | {_f(b['mean_confidence'])} "
                f"| {_f(b['accuracy'])} |" for b in m["test"]["reliability"] if b["n"]]
    out += ["", "## Challengers vs frequency baseline (test)", "",
            "| Challenger | Lower Brier | Lower log loss | Brier diff (baseline - challenger) "
            "| 95% CI | Calibration | Accepted |", "|---|---|---|---|---|---|---|"]
    for name, c in report["comparisons"].items():
        b = c["brier_difference_bootstrap"]
        out.append(f"| {name} | {c['lower_brier']} | {c['lower_log_loss']} | "
                   f"{b['mean_difference']:+.5f} | [{b['ci_lower']:+.5f}, {b['ci_upper']:+.5f}] | "
                   f"{'pass' if c['calibration_pass'] else 'fail'} | "
                   f"{'ACCEPTED' if c['accepted'] else 'REJECTED'} |")
    first = next(iter(report["comparisons"].values()))["brier_difference_bootstrap"]
    out += ["", f"Bootstrap: {first['resamples']} paired resamples over test fixtures, "
            f"seed {first['seed']}; positive difference means the challenger is better.", "",
            "## Decisions"]
    for name, c in report["comparisons"].items():
        out.append(f"- **{name}: {'ACCEPTED' if c['accepted'] else 'REJECTED'}** - "
                   + "; ".join(c["reasons"]))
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
