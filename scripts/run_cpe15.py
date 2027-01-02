#!/usr/bin/env python3
"""Run the frozen CPE-15 Championship closing-market benchmark.

Usage:
  python scripts/run_cpe15.py --data-dir DIR [--json OUT.json] [--markdown OUT.md]

The raw football-data.co.uk season CSVs are read from DIR:
  E1_2526.csv  (English Championship 2025-26)
  E1_2627.csv  (English Championship 2026-27 through 29/12/2026)
They are not committed to the repository.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_cpe03 import DEFAULT_CSV as DEFAULT_HISTORY_CSV, DEFAULT_MANIFEST as DEFAULT_HISTORY_MANIFEST, load_manifest  # noqa: E402
from cpe import (CollectiveAggregator, DixonColesModel, EloModel, Fixture, FormLogisticModel,  # noqa: E402
                 FrequencyBaseline, RESULTS, evaluate, load_fixture_csv, log_pool,
                 paired_bootstrap_brier_diff, to_jsonable)

PROTOCOL = {
    "id": "CPE-15", "document": "docs/CPE-15-PROTOCOL.md", "status": "retrospective exploratory",
    "purpose": "Benchmark frozen CPE-04c collective pipeline against de-vigged average bookmaker odds "
               "on Championship 2025-26 and 2026-27, with a scalar log-linear market+model pool.",
}
ALIASES = {
    "Birmingham": "Birmingham City FC", "Blackburn": "Blackburn Rovers FC",
    "Bolton": "Bolton Wanderers FC", "Bristol City": "Bristol City FC",
    "Burnley": "Burnley FC", "Cardiff": "Cardiff City FC",
    "Charlton": "Charlton Athletic FC", "Coventry": "Coventry City FC",
    "Derby": "Derby County FC", "Hull": "Hull City AFC",
    "Ipswich": "Ipswich Town FC", "Leicester": "Leicester City FC",
    "Lincoln": "Lincoln City FC", "Middlesbrough": "Middlesbrough FC",
    "Millwall": "Millwall FC", "Norwich": "Norwich City FC",
    "Oxford": "Oxford United FC", "Portsmouth": "Portsmouth FC",
    "Preston": "Preston North End FC", "QPR": "Queens Park Rangers FC",
    "Sheffield United": "Sheffield United FC", "Sheffield Weds": "Sheffield Wednesday FC",
    "Southampton": "Southampton FC", "Stoke": "Stoke City FC",
    "Swansea": "Swansea City AFC", "Watford": "Watford FC",
    "West Brom": "West Bromwich Albion FC", "West Ham": "West Ham United FC",
    "Wolves": "Wolverhampton Wanderers FC", "Wrexham": "Wrexham AFC",
}
SEASON_FILES = {
    "2025-26": ("E1_2526.csv", "https://www.football-data.co.uk/mmz4281/2526/E1.csv"),
    "2026-27": ("E1_2627.csv", "https://www.football-data.co.uk/mmz4281/2627/E1.csv"),
}
TZ = ZoneInfo("Europe/London")
RESAMPLES = 2000
SEED = 20270101
W_GRID = [round(i / 20, 2) for i in range(21)]
FROZEN_BASE_RATES = {"home": 0.42595108695652173, "draw": 0.280570652173913, "away": 0.29347826086956524}

ELO_PARAMS = {"initial_rating": 1500.0, "home_advantage": 50.0, "k_factor": 10.0, "draw_base": 0.32}
DC_PARAMS = {"rho": 0.0, "half_life_days": 1095, "smoothing": 2.0, "max_iter": 200, "tol": 1e-9, "max_goals": 10}
FORM_PARAMS = {"l2": 0.1, "max_iter": 400, "lr": 0.5}
WEIGHTS = (0.25, 0.25, 0.5)
GAMMA = 1.0
ALPHA = 0.0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_kickoff(date_s, time_s):
    dt = datetime.strptime(f"{date_s.strip()} {time_s.strip()}", "%d/%m/%Y %H:%M")
    return dt.replace(tzinfo=TZ).astimezone(ZoneInfo("UTC"))


def read_market_csv(path, season):
    raw = list(csv.DictReader(open(path, encoding="utf-8-sig", newline="")))
    fixtures, odds, exclusions = [], {}, []
    for i, r in enumerate(raw, 1):
        short_h, short_a = r.get("HomeTeam", "").strip(), r.get("AwayTeam", "").strip()
        if short_h not in ALIASES or short_a not in ALIASES:
            exclusions.append({"row": i, "reason": "unmapped_team"})
            continue
        try:
            hg, ag = int(r["FTHG"]), int(r["FTAG"])
            oh, od, oa = float(r["AvgH"]), float(r["AvgD"]), float(r["AvgA"])
            if not all(math.isfinite(x) and x > 1.0 for x in (oh, od, oa)):
                raise ValueError("odds")
            kickoff = parse_kickoff(r["Date"], r["Time"])
        except Exception:
            exclusions.append({"row": i, "reason": "invalid_score_odds_or_time"})
            continue
        fid = f"FD-E1-{season.replace('-', '')}-{i:03d}"
        home, away = ALIASES[short_h], ALIASES[short_a]
        fixtures.append(Fixture(fid, kickoff, home, away, hg, ag))
        odds[fid] = {"home": oh, "draw": od, "away": oa}
    fixtures.sort(key=lambda f: (f.kickoff, f.fixture_id))
    return fixtures, odds, exclusions


def devig(odds):
    implied = {k: 1.0 / odds[k] for k in RESULTS}
    total = math.fsum(implied.values())
    return {k: implied[k] / total for k in RESULTS}


def fit_pipeline(history):
    elo = EloModel(**ELO_PARAMS).fit(history)
    dc = DixonColesModel(**DC_PARAMS).fit(history)
    form = FormLogisticModel(**FORM_PARAMS).fit(history)
    freq = FrequencyBaseline(smoothing=1.0).fit(history)
    sample = list(history[-100:])
    agg = CollectiveAggregator(families=("linear",), weights=(WEIGHTS,),
                               gammas=(GAMMA,), alphas=(ALPHA,))
    sample_preds = [[elo.predict(f) for f in sample], [dc.predict(f) for f in sample],
                    [form.predict(f) for f in sample]]
    agg.fit(sample_preds,
            [("home" if f.home_goals > f.away_goals else "away" if f.home_goals < f.away_goals else "draw")
             for f in sample], RESULTS, FROZEN_BASE_RATES)
    return {"elo": elo, "dc": dc, "form": form, "freq": freq, "agg": agg}


def predict_all(pipeline, fixtures, odds):
    preds = {k: [] for k in ("frequency", "elo", "dixon_coles", "form_logistic", "collective", "market")}
    for f in fixtures:
        e, d, fm = pipeline["elo"].predict(f), pipeline["dc"].predict(f), pipeline["form"].predict(f)
        preds["frequency"].append(dict(pipeline["freq"].predict(f)))
        preds["elo"].append(dict(e))
        preds["dixon_coles"].append(dict(d))
        preds["form_logistic"].append(dict(fm))
        preds["collective"].append(dict(pipeline["agg"].predict((e, d, fm))))
        preds["market"].append(devig(odds[f.fixture_id]))
    return preds


def metrics(report):
    return {"n": report.n, "brier": report.brier, "log_loss": report.log_loss,
            "accuracy": report.accuracy, "ece": report.ece}


def percentile(sorted_values, q):
    pos = (len(sorted_values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def paired_log_loss_diff(market_preds, challenger_preds, actuals):
    n = len(actuals)
    diffs = []
    for m, c, a in zip(market_preds, challenger_preds, actuals):
        diffs.append(-math.log(max(c[a], 1e-15)) - (-math.log(max(m[a], 1e-15))))
    rng = random.Random(SEED)
    boots = sorted(math.fsum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(RESAMPLES))
    return {"mean_difference": math.fsum(diffs) / n, "ci_lower": percentile(boots, 0.025),
            "ci_upper": percentile(boots, 0.975), "resamples": RESAMPLES, "seed": SEED,
            "interpretation": "challenger minus market log loss; negative means challenger better"}


def comparison(market_preds, challenger_preds, actuals):
    brier = paired_bootstrap_brier_diff(market_preds, challenger_preds, actuals, RESULTS, RESAMPLES, SEED)
    return {"brier_baseline_minus_challenger": to_jsonable(brier),
            "log_loss_challenger_minus_market": paired_log_loss_diff(market_preds, challenger_preds, actuals)}


def select_market_weight(preds, actuals):
    best_w, best_ll = None, math.inf
    rows = []
    for w in W_GRID:
        pooled = [log_pool(m, c, w) for m, c in zip(preds["collective"], preds["market"])]
        ll = evaluate(pooled, actuals, RESULTS).log_loss
        rows.append({"market_weight": w, "log_loss": ll})
        if ll < best_ll - 1e-12 or (abs(ll - best_ll) <= 1e-12 and best_w is not None and w > best_w):
            best_w, best_ll = w, ll
    return best_w, best_ll, rows


def season_report(preds, actuals, market_weight):
    models = {}
    for name in ("frequency", "elo", "dixon_coles", "form_logistic", "collective", "market"):
        models[name] = metrics(evaluate(preds[name], actuals, RESULTS))
    combined = [log_pool(m, c, market_weight) for m, c in zip(preds["collective"], preds["market"])]
    fixed = [log_pool(m, c, 0.5) for m, c in zip(preds["collective"], preds["market"])]
    models["combined_selected_weight"] = metrics(evaluate(combined, actuals, RESULTS))
    models["combined_fixed_050"] = metrics(evaluate(fixed, actuals, RESULTS))
    comparisons = {
        "collective_vs_market": comparison(preds["market"], preds["collective"], actuals),
        "combined_selected_vs_market": comparison(preds["market"], combined, actuals),
        "combined_fixed_050_vs_market": comparison(preds["market"], fixed, actuals),
    }
    return {"n": len(actuals), "models": models, "comparisons_vs_market": comparisons}, combined


def run(data_dir, history_csv, history_manifest):
    data_dir = Path(data_dir)
    manifest, raw_manifest = load_manifest(history_manifest)
    if not manifest.approved:
        raise SystemExit("historical manifest is not approved")
    ingest = load_fixture_csv(Path(history_csv).read_bytes(), manifest)
    if ingest.exclusions:
        raise SystemExit("historical data has exclusions")
    historical = sorted(ingest.fixtures, key=lambda f: (f.kickoff, f.fixture_id))
    if len(historical) != 7196:
        raise SystemExit(f"expected 7196 historical fixtures, got {len(historical)}")

    market = {}
    provenance_seasons = {}
    for season, (filename, url) in SEASON_FILES.items():
        path = data_dir / filename
        fixtures, odds, exclusions = read_market_csv(path, season)
        market[season] = {"fixtures": fixtures, "odds": odds}
        provenance_seasons[season] = {
            "url": url, "file": filename, "sha256": sha256_file(path), "rows_read": len(fixtures) + len(exclusions),
            "scored": len(fixtures), "exclusions": exclusions,
            "date_min": min(f.kickoff for f in fixtures).isoformat(),
            "date_max": max(f.kickoff for f in fixtures).isoformat(),
        }
        if season == "2025-26" and len(fixtures) != 552:
            raise SystemExit(f"expected 552 complete 2025-26 matches, got {len(fixtures)}")

    pipe_2526 = fit_pipeline(historical)
    preds_2526 = predict_all(pipe_2526, market["2025-26"]["fixtures"], market["2025-26"]["odds"])
    actuals_2526 = [("home" if f.home_goals > f.away_goals else "away" if f.home_goals < f.away_goals else "draw")
                    for f in market["2025-26"]["fixtures"]]
    selected_w, selected_ll, grid_rows = select_market_weight(preds_2526, actuals_2526)
    report_2526, _ = season_report(preds_2526, actuals_2526, selected_w)

    history_2627 = sorted(list(historical) + market["2025-26"]["fixtures"], key=lambda f: (f.kickoff, f.fixture_id))
    pipe_2627 = fit_pipeline(history_2627)
    preds_2627 = predict_all(pipe_2627, market["2026-27"]["fixtures"], market["2026-27"]["odds"])
    actuals_2627 = [("home" if f.home_goals > f.away_goals else "away" if f.home_goals < f.away_goals else "draw")
                    for f in market["2026-27"]["fixtures"]]
    report_2627, combined_2627 = season_report(preds_2627, actuals_2627, selected_w)

    # Report whether the frozen collective or combined challenger beats market on 2026-27.
    def beats(c):
        b = c["brier_baseline_minus_challenger"]
        l = c["log_loss_challenger_minus_market"]
        return b["ci_lower"] > 0 and l["ci_upper"] < 0

    report = {
        "protocol": PROTOCOL,
        "provenance": {
            "historical_csv_sha256": manifest.csv_sha256,
            "historical_source_commit": raw_manifest.get("source_commit"),
            "historical_rows": len(historical),
            "historical_manifest_digest": ingest.manifest_digest,
            "team_aliases": ALIASES,
            "team_aliases_digest": __import__("cpe").digest(ALIASES),
            "retrieved_at": "2027-01-02T02:45:00Z",
            "seasons": provenance_seasons,
        },
        "model": {"pipeline": "frozen CPE-04c season-start rolling refit",
                  "elo": ELO_PARAMS, "dixon_coles": DC_PARAMS, "form_logistic": FORM_PARAMS,
                  "weights": list(WEIGHTS), "gamma": GAMMA, "alpha": ALPHA,
                  "base_rates": FROZEN_BASE_RATES},
        "market_weight_selection": {"season": "2025-26", "grid": W_GRID,
                                    "selected": selected_w, "selected_log_loss": selected_ll,
                                    "grid_results": grid_rows},
        "seasons": {"2025-26": report_2526, "2026-27": report_2627},
        "decision": {
            "retrospective_exploratory": True,
            "collective_beats_market_2026_27": beats(report_2627["comparisons_vs_market"]["collective_vs_market"]),
            "combined_selected_beats_market_2026_27": beats(report_2627["comparisons_vs_market"]["combined_selected_vs_market"]),
            "combined_fixed_050_beats_market_2026_27": beats(report_2627["comparisons_vs_market"]["combined_fixed_050_vs_market"]),
            "no_betting_or_promotion": True,
        },
    }
    return report


def f4(x):
    return f"{x:.4f}"


def sign(x):
    return f"{x:+.5f}"


def markdown(report):
    p, mw = report["provenance"], report["market_weight_selection"]
    out = ["# CPE-15 Championship Closing-Market Benchmark (retrospective exploratory)", "",
           "> Retrospective benchmark on already-observed seasons; protocol frozen after incidental sight of four 2026-27 scorelines. Not a fresh unseen holdout and not prospective evidence. Advisory research only: no betting, stakes or operational promotion.", "",
           "## Provenance", "",
           f"- Historical model data: OpenFootball Championship 2010/11-2024/25, commit `{p['historical_source_commit']}`, CSV SHA-256 `{p['historical_csv_sha256']}`, rows {p['historical_rows']}.",
           f"- Team alias table digest `{p['team_aliases_digest']}`; retrieved `{p['retrieved_at']}`.", ""]
    for season, sp in p["seasons"].items():
        out.append(f"- {season}: `{sp['url']}` SHA-256 `{sp['sha256']}`, rows read {sp['rows_read']}, scored {sp['scored']}, exclusions {len(sp['exclusions'])}, range {sp['date_min']} to {sp['date_max']}.")
    out += ["", "## Frozen model", "",
            f"- Pipeline: {report['model']['pipeline']}. Elo {report['model']['elo']}; Dixon-Coles {report['model']['dixon_coles']}; form {report['model']['form_logistic']}.",
            f"- Collective: linear weights {report['model']['weights']}, gamma {report['model']['gamma']}, alpha {report['model']['alpha']}; market de-vig proportional.",
            f"- Market weight selected on 2025-26 only: **{mw['selected']}** (mean log loss {f4(mw['selected_log_loss'])} over 21-point grid 0.00-1.00).", ""]
    for season in ("2025-26", "2026-27"):
        s = report["seasons"][season]
        out += [f"## {season} metrics (n={s['n']})", "",
                "| Model | n | Brier | Log loss | Accuracy | ECE |", "|---|---:|---:|---:|---:|---:|"]
        for name, v in s["models"].items():
            out.append(f"| {name} | {v['n']} | {f4(v['brier'])} | {f4(v['log_loss'])} | {f4(v['accuracy'])} | {f4(v['ece'])} |")
        out += ["", f"### Paired comparisons vs market ({season})", "",
                "| Challenger | Brier diff (market - challenger) + 95% CI | Log-loss diff (challenger - market) + 95% CI |",
                "|---|---|---|"]
        for name, c in s["comparisons_vs_market"].items():
            b = c["brier_baseline_minus_challenger"]
            l = c["log_loss_challenger_minus_market"]
            out.append(f"| {name} | {sign(b['mean_difference'])} [{sign(b['ci_lower'])}, {sign(b['ci_upper'])}] | {sign(l['mean_difference'])} [{sign(l['ci_lower'])}, {sign(l['ci_upper'])}] |")
        out.append("")
    d = report["decision"]
    out += ["## Decision", "",
            f"- Collective beats market on 2026-27 by both Brier and log-loss 95% CI: **{d['collective_beats_market_2026_27']}**",
            f"- Combined with selected market weight beats market on 2026-27 by both CIs: **{d['combined_selected_beats_market_2026_27']}**",
            f"- Combined with fixed 0.50 market weight beats market on 2026-27 by both CIs: **{d['combined_fixed_050_beats_market_2026_27']}**",
            "- Retrospective exploratory benchmark only. No betting, stake, deployment or operational promotion.", ""]
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--history-csv", default=str(DEFAULT_HISTORY_CSV))
    ap.add_argument("--history-manifest", default=str(DEFAULT_HISTORY_MANIFEST))
    ap.add_argument("--json", dest="json_out")
    ap.add_argument("--markdown", dest="md_out")
    args = ap.parse_args(argv)
    report = run(args.data_dir, args.history_csv, args.history_manifest)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    text = markdown(report)
    if args.md_out:
        Path(args.md_out).write_text(text, encoding="utf-8")
    if not (args.json_out or args.md_out):
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
