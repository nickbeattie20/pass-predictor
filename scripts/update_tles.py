"""Download fresh TLEs into the repo root (run by GitHub Actions several times a day).

Tries Celestrak first (with retries, since it sometimes times out from
GitHub's servers), then falls back to a public TLE mirror. Only overwrites a
file when the download is a valid TLE that is newer than the saved one, so a
bad or stale response never replaces a good saved file.
"""
import sys
import time
from pathlib import Path

import requests

NORAD_IDS = [59051, 57166, 25544]  # METEOR M2-4, METEOR M2-3, ISS
ROOT = Path(__file__).resolve().parent.parent
HEADERS = {"User-Agent": "pass-predictor (github.com/nickbeattie20/pass-predictor)"}


def epoch(line1):
    """TLE epoch as a sortable float (YYDDD.fraction -> years since 2000 * 1000 + day)."""
    yy, day = int(line1[18:20]), float(line1[20:32])
    year = 2000 + yy if yy < 57 else 1900 + yy
    return year * 1000 + day


def check(lines, norad_id):
    if len(lines) < 3 or not lines[-2].startswith("1 ") or not lines[-1].startswith("2 "):
        raise ValueError(f"not a TLE: {' | '.join(lines)[:80]!r}")
    if int(lines[-2][2:7]) != norad_id:
        raise ValueError(f"wrong satellite in response: {lines[-2][:20]!r}")
    return lines[-3:]


def from_celestrak(norad_id):
    url = f"https://celestrak.org/NORAD/elements/gp.php?CATNR={norad_id}&FORMAT=TLE"
    r = requests.get(url, headers=HEADERS, timeout=(10, 30))
    r.raise_for_status()
    return check([l.rstrip() for l in r.text.strip().splitlines()], norad_id)


def from_mirror(norad_id):
    # tle.ivanstanojevic.me republishes Celestrak's data as JSON
    r = requests.get(f"https://tle.ivanstanojevic.me/api/tle/{norad_id}",
                     headers=HEADERS, timeout=(10, 30))
    r.raise_for_status()
    d = r.json()
    return check([d["name"].strip(), d["line1"].strip(), d["line2"].strip()], norad_id)


SOURCES = [("celestrak", from_celestrak), ("celestrak", from_celestrak),
           ("celestrak", from_celestrak), ("mirror", from_mirror), ("mirror", from_mirror)]

failed = 0
for norad_id in NORAD_IDS:
    path = ROOT / f"{norad_id}.tle"
    errors = []
    for attempt, (name, fetch) in enumerate(SOURCES):
        if attempt:
            time.sleep(min(5 * attempt, 15))
        try:
            lines = fetch(norad_id)
            break
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}")
    else:
        failed += 1
        print(f"{norad_id}: FAILED ({'; '.join(errors)}), keeping existing file")
        continue

    old = path.read_text().splitlines() if path.exists() else []
    if len(old) >= 3 and old[1].startswith("1 ") and epoch(old[1]) >= epoch(lines[1]):
        print(f"{norad_id}: saved TLE is already current ({lines[0].strip()}, via {name})")
        continue
    path.write_text("\n".join(lines) + "\n")
    print(f"{norad_id}: updated ({lines[0].strip()}, via {name})")

sys.exit(1 if failed == len(NORAD_IDS) else 0)
