#!/usr/bin/env python3
"""Build the pinned CC0 EPL 2010/11-2024/25 fixture CSV from openfootball/football.json.

Usage: python scripts/build_openfootball_epl_csv.py <football.json checkout> <output-dir>

The source checkout must be at SOURCE_COMMIT. Only the 15 complete Premier League seasons
through 2024/25 are included. Local UK kickoff times are converted to UTC with Europe/London.
"""
import csv
import hashlib
import io
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

SOURCE_REPO = "https://github.com/openfootball/football.json"
SOURCE_COMMIT = "968ca0175b30f684414ef1e71b8aafd840823fc4"
SEASONS = [
    "2010-11", "2011-12", "2012-13", "2013-14", "2014-15",
    "2015-16", "2016-17", "2017-18", "2018-19", "2019-20",
    "2020-21", "2021-22", "2022-23", "2023-24", "2024-25",
]
COLUMNS = [
    "fixture_id", "kickoff_utc", "home_team", "away_team",
    "home_goals", "away_goals", "status", "source_record_id",
]
RETRIEVED_AT = "2027-01-01T16:25:00Z"
UK = ZoneInfo("Europe/London")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def kickoff_utc(date: str, time: str) -> str:
    dt = datetime.strptime(f"{date} {time}", "%Y-%m-%d %H:%M").replace(tzinfo=UK)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: build_openfootball_epl_csv.py <football.json checkout> <output-dir>")
    root = Path(sys.argv[1])
    out = Path(sys.argv[2])
    if not (root / ".git").exists():
        raise SystemExit("source checkout missing")
    # Verify checked-out commit if git metadata is present.
    head = (root / ".git" / "HEAD").read_text(encoding="utf-8").strip()
    commit = head if len(head) == 40 else None
    if commit != SOURCE_COMMIT:
        # A shallow checkout's HEAD is a ref; resolve via packed-refs if needed.
        ref = (root / ".git" / "refs" / "heads" / "master")
        if ref.exists():
            commit = ref.read_text(encoding="utf-8").strip()
        else:
            packed = root / ".git" / "packed-refs"
            if packed.exists():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if line.endswith(" refs/heads/master"):
                        commit = line.split()[0]
                        break
    if commit != SOURCE_COMMIT:
        raise SystemExit(f"source checkout is not at {SOURCE_COMMIT}")
    license_path = root / "LICENSE.md"
    if not license_path.exists():
        raise SystemExit("source LICENSE.md missing")

    rows = []
    source_files = []
    for season in SEASONS:
        p = root / season / "en.1.json"
        if not p.exists():
            raise SystemExit(f"missing {p}")
        raw = p.read_bytes()
        source_files.append({"path": f"{season}/en.1.json", "sha256": sha256_bytes(raw)})
        doc = json.loads(raw.decode("utf-8"))
        matches = doc.get("matches")
        if not isinstance(matches, list) or len(matches) != 380:
            raise SystemExit(f"{season}: expected 380 matches")
        for i, m in enumerate(matches, 1):
            ft = (m.get("score") or {}).get("ft")
            if not (isinstance(ft, list) and len(ft) == 2 and all(isinstance(x, int) for x in ft)):
                raise SystemExit(f"{season} match {i}: missing full-time score")
            if not m.get("date") or not m.get("time") or not m.get("team1") or not m.get("team2"):
                raise SystemExit(f"{season} match {i}: missing required field")
            rows.append({
                "fixture_id": f"OF-{season.replace('-', '')}-{i:03d}",
                "kickoff_utc": kickoff_utc(m["date"], m["time"]),
                "home_team": m["team1"].strip(),
                "away_team": m["team2"].strip(),
                "home_goals": str(ft[0]),
                "away_goals": str(ft[1]),
                "status": "completed",
                "source_record_id": f"openfootball:football.json@{SOURCE_COMMIT}:{season}/en.1.json#{i}",
            })
    rows.sort(key=lambda r: (r["kickoff_utc"], r["fixture_id"]))
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    csv_bytes = buf.getvalue().encode("utf-8")
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "openfootball_epl_2010_2025.csv"
    csv_path.write_bytes(csv_bytes)
    shutil.copyfile(license_path, out / "openfootball_football_json_LICENSE.md")
    manifest = {
        "source_id": "openfootball-football-json-epl-2010-2025",
        "title": "OpenFootball English Premier League 2010/11-2024/25",
        "uri": f"{SOURCE_REPO}/tree/{SOURCE_COMMIT}",
        "licence_name": "CC0 1.0 Universal (public domain dedication)",
        "licence_url": f"{SOURCE_REPO}/blob/{SOURCE_COMMIT}/LICENSE.md",
        "retrieved_at": RETRIEVED_AT,
        "csv_sha256": sha256_bytes(csv_bytes),
        "schema_version": "cpe-football-csv/1",
        "approved": True,
        "row_count": len(rows),
        "source_repository": SOURCE_REPO,
        "source_commit": SOURCE_COMMIT,
        "source_files": source_files,
        "season_range": [SEASONS[0], SEASONS[-1]],
        "timezone_conversion": "Europe/London local date/time from source -> UTC",
        "exclusions": [],
    }
    (out / "openfootball_epl_2010_2025.manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps({
        "rows": len(rows), "seasons": len(SEASONS), "csv_sha256": manifest["csv_sha256"],
        "manifest": "openfootball_epl_2010_2025.manifest.json",
        "first": rows[0]["kickoff_utc"], "last": rows[-1]["kickoff_utc"],
    }, indent=2))


if __name__ == "__main__":
    main()
