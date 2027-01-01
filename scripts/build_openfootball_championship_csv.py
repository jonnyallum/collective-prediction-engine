#!/usr/bin/env python3
"""Build pinned CC0 English Championship fixture CSV from openfootball/football.json (available seasons)."""
import csv, hashlib, io, json, sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

SOURCE_REPO = "https://github.com/openfootball/football.json"
SOURCE_COMMIT = "968ca0175b30f684414ef1e71b8aafd840823fc4"
SEASONS = ["2010-11", "2011-12", "2012-13", "2013-14", "2014-15", "2015-16",
           "2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
COLUMNS = ["fixture_id", "kickoff_utc", "home_team", "away_team", "home_goals", "away_goals", "status", "source_record_id"]
RETRIEVED_AT = "2027-01-01T18:30:00Z"
TZ = ZoneInfo("Europe/London")

def sha(data): return hashlib.sha256(data).hexdigest()

def kickoff(date, time):
    return datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M").replace(tzinfo=TZ).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def main():
    if len(sys.argv) != 3: raise SystemExit("usage: build_openfootball_championship_csv.py <checkout> <output-dir>")
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    head = (root / ".git/HEAD").read_text(encoding="utf-8").strip()
    commit = head if len(head) == 40 else None
    if commit != SOURCE_COMMIT:
        ref = root / ".git/refs/heads/master"
        if ref.exists(): commit = ref.read_text(encoding="utf-8").strip()
        else:
            for line in (root / ".git/packed-refs").read_text(encoding="utf-8").splitlines():
                if line.endswith(" refs/heads/master"): commit = line.split()[0]; break
    if commit != SOURCE_COMMIT: raise SystemExit(f"source checkout is not at {SOURCE_COMMIT}")
    rows, source_files = [], []
    for season in SEASONS:
        p = root / season / "en.2.json"; raw = p.read_bytes()
        source_files.append({"path": f"{season}/en.2.json", "sha256": sha(raw)})
        matches = json.loads(raw.decode("utf-8")).get("matches")
        expected = 557 if season in ("2021-22", "2022-23", "2023-24", "2024-25") else 552
        if not isinstance(matches, list) or len(matches) != expected: raise SystemExit(f"{season}: expected {expected} matches")
        for i, m in enumerate(matches, 1):
            ft = (m.get("score") or {}).get("ft")
            if not (isinstance(ft, list) and len(ft) == 2 and all(isinstance(x, int) for x in ft)): raise SystemExit(f"{season} match {i}: missing ft")
            if not m.get("date") or not m.get("time") or not m.get("team1") or not m.get("team2"): raise SystemExit(f"{season} match {i}: missing field")
            rows.append({"fixture_id": f"OF-EC-{season.replace('-', '')}-{i:03d}", "kickoff_utc": kickoff(m["date"], m["time"]),
                         "home_team": m["team1"].strip(), "away_team": m["team2"].strip(),
                         "home_goals": str(ft[0]), "away_goals": str(ft[1]), "status": "completed",
                         "source_record_id": f"openfootball:football.json@{SOURCE_COMMIT}:{season}/en.2.json#{i}"})
    rows.sort(key=lambda r: (r["kickoff_utc"], r["fixture_id"]))
    buf = io.StringIO(newline=""); w = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n"); w.writeheader(); w.writerows(rows)
    data = buf.getvalue().encode("utf-8"); out.mkdir(parents=True, exist_ok=True)
    (out / "openfootball_championship_2010_2025.csv").write_bytes(data)
    manifest = {"source_id": "openfootball-football-json-championship-2010-2025", "title": "OpenFootball English Championship available seasons 2010/11-2024/25",
                "uri": f"{SOURCE_REPO}/tree/{SOURCE_COMMIT}", "licence_name": "CC0 1.0 Universal (public domain dedication)",
                "licence_url": f"{SOURCE_REPO}/blob/{SOURCE_COMMIT}/LICENSE.md", "retrieved_at": RETRIEVED_AT,
                "csv_sha256": sha(data), "schema_version": "cpe-football-csv/1", "approved": True, "row_count": len(rows),
                "source_repository": SOURCE_REPO, "source_commit": SOURCE_COMMIT, "source_files": source_files,
                "season_range": [SEASONS[0], SEASONS[-1]], "timezone_conversion": "Europe/London local date/time from source -> UTC",
                "exclusions": ["2016/17 and 2017/18 absent from source; not included"]}
    (out / "openfootball_championship_2010_2025.manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"rows": len(rows), "seasons": len(SEASONS), "csv_sha256": manifest["csv_sha256"]}, indent=2))

if __name__ == "__main__": main()
