#!/usr/bin/env python3
"""Run the CPE-05 retrospective shadow-ledger mechanics simulation (docs/CPE-05-PROTOCOL.md).

Usage: python scripts/run_cpe05.py [CSV] [MANIFEST] [--json OUT.json] [--markdown OUT.md]
"""
import argparse
import json
import sys
from datetime import timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_cpe03 import ROOT, TEST_START, VALIDATION_START, load_manifest  # noqa: E402
from cpe import (RESULTS, ChronologicalSplit, CollectiveAggregator, FootballError,  # noqa: E402
                 FrequencyBaseline, ShadowForecast, ShadowLedger, UpcomingFixture, digest,
                 load_fixture_csv, result_of, to_jsonable, tune_elo)
from cpe.qualify import BASELINE  # noqa: E402
from cpe.qualify_calibrated import _base_rates  # noqa: E402
from cpe.qualify_collective import COLLECTIVE, SPECIALISTS  # noqa: E402
from cpe.qualify_dc import tune_dixon_coles  # noqa: E402
from cpe.qualify_form import tune_form  # noqa: E402

DEFAULT_CSV = ROOT / "data/raw/openfootball_championship_2010_2025.csv"
DEFAULT_MANIFEST = ROOT / "data/raw/openfootball_championship_2010_2025.manifest.json"
MODEL_VERSION = "cpe04-frozen"
CAVEAT = ("Retrospective mechanics simulation over an already-observed holdout using the frozen "
          "CPE-04 collective pipeline; not a new fresh-performance claim and not prospective "
          "evidence. Scores should reproduce the CPE-04c result. Advisory only: no bets, trades, "
          "automatic weight promotion or operational decisions.")


def run(csv_path, manifest_path):
    manifest, raw = load_manifest(manifest_path)
    if not manifest.approved:
        raise SystemExit("manifest is not approved; refusing to score")
    ingest = load_fixture_csv(Path(csv_path).read_bytes(), manifest)
    if ingest.exclusions:
        raise SystemExit(f"{len(ingest.exclusions)} excluded rows; protocol requires zero")
    split = ChronologicalSplit.from_fixtures(ingest.fixtures, VALIDATION_START, TEST_START)
    if not (split.train and split.validation and split.test):
        raise FootballError("train, validation and test splits must all be non-empty")
    val = [result_of(f) for f in split.validation]
    baseline = FrequencyBaseline(smoothing=1).fit(split.train)
    tuned = {"elo": tune_elo(split.train, split.validation, val),
             "dixon_coles": tune_dixon_coles(split.train, split.validation, val),
             "form_logistic": tune_form(split.train, split.validation, val)}
    agg = CollectiveAggregator().fit(
        [[tuned[n]["model"].predict(f) for f in split.validation] for n in SPECIALISTS], val,
        RESULTS, _base_rates(split.train))  # validation only
    weights = dict(zip(SPECIALISTS, agg.w))
    ledger = ShadowLedger(weights)
    model_digests = {BASELINE: digest({"smoothing": 1.0}),
                     COLLECTIVE: digest({"aggregator": agg.summary(),
                                         "specialists": {n: tuned[n]["params"]
                                                         for n in SPECIALISTS}})}
    vid = ledger.current_version.version_id
    for f in split.test:  # chronological
        up = UpcomingFixture(f.fixture_id, f.kickoff, f.home_team, f.away_team)
        base = baseline.predict(f)
        coll = agg.predict([tuned[n]["model"].predict(f) for n in SPECIALISTS])
        for label, probs in ((BASELINE, base), (COLLECTIVE, coll)):
            ledger.issue(ShadowForecast(
                up, label, MODEL_VERSION, probs, base, f.kickoff - timedelta(hours=1),
                f.kickoff - timedelta(seconds=1), vid, model_digests[label],
                manifest.csv_sha256, ingest.provenance_digest))
        ledger.resolve(f.fixture_id, "RESOLVED", f.kickoff + timedelta(hours=3), f)
    return to_jsonable({
        "protocol": {"id": "CPE-05", "document": "docs/CPE-05-PROTOCOL.md",
                     "status": "retrospective-simulation", "model_version": MODEL_VERSION,
                     "issued_at": "kickoff - 1s", "observation_cutoff": "kickoff - 1h"},
        "caveat": CAVEAT,
        "provenance": {
            "source_id": manifest.source_id, "source_commit": raw.get("source_commit"),
            "csv_sha256": manifest.csv_sha256, "row_count": len(ingest.fixtures),
            "exclusions": len(ingest.exclusions), "manifest_digest": ingest.manifest_digest,
            "provenance_digest": ingest.provenance_digest},
        "splits": {"train": len(split.train), "validation": len(split.validation),
                   "test": len(split.test)},
        "selected": {**agg.summary(), "specialists": {n: tuned[n]["params"] for n in SPECIALISTS}},
        "versions": ledger.versions,
        "proposals": len(ledger.proposals),
        "counts": {"forecasts": len(ledger.forecasts), "outcomes": len(ledger.outcomes)},
        "models": ledger.score(),
    })


def _f(x):
    return f"{x:.4f}"


def markdown(report):
    p, s, sel = report["provenance"], report["splits"], report["selected"]
    out = ["# CPE-05 Shadow Ledger Retrospective Simulation", "", f"> {report['caveat']}", "",
           "## Provenance",
           f"- Data: commit `{p['source_commit']}`, CSV SHA-256 `{p['csv_sha256']}`, "
           f"rows {p['row_count']}, exclusions {p['exclusions']}",
           f"- Manifest digest `{p['manifest_digest']}`; provenance digest `{p['provenance_digest']}`",
           f"- Splits: train {s['train']}, validation {s['validation']}, test {s['test']}", "",
           "## Selected collective (frozen CPE-04 pipeline)", ""]
    out += [f"- {n}: {v}" for n, v in sel["specialists"].items()]
    out += [f"- Family: {sel['family']}; weights {sel['w']}; gamma {sel['gamma']:.2f}; "
            f"alpha {sel['alpha']:.2f}; validation log loss {_f(sel['validation_log_loss'])}",
            "", "## Weight version history", ""]
    out += [f"- {v['version_id']} (parent {v['parent_id']}, {v['action']}): {v['weights']} "
            f"digest `{v['digest']}`" for v in report["versions"]]
    out += [f"- Proposals: {report['proposals']}; no automatic promotion", "",
            "## Counts", f"- Forecasts {report['counts']['forecasts']}, "
            f"outcomes {report['counts']['outcomes']}", "",
            "## Scores (RESOLVED and LATE only)", "",
            "| Model | n | Brier | Log loss | Accuracy | ECE | Status counts |",
            "|---|---|---|---|---|---|---|"]
    for name, m in report["models"].items():
        r = m["metrics"]
        out.append(f"| {name} | {r['n']} | {_f(r['brier'])} | {_f(r['log_loss'])} | "
                   f"{_f(r['accuracy'])} | {_f(r['ece'])} | {m['counts']} |")
    for name, m in report["models"].items():
        out += ["", f"### Reliability: {name}", "",
                "| Bin | n | Mean confidence | Accuracy |", "|---|---|---|---|"]
        out += [f"| {b['lower']:.1f}-{b['upper']:.1f} | {b['n']} | {_f(b['mean_confidence'])} "
                f"| {_f(b['accuracy'])} |" for b in m["metrics"]["reliability"] if b["n"]]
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
