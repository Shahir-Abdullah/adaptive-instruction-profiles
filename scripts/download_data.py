"""Download the three public datasets into data/raw/.

    python scripts/download_data.py            # all datasets
    python scripts/download_data.py oulad uci  # a subset

Raw files are git-ignored so the repository stays small and each licence is
respected. Sources:
  * OULAD (CC BY 4.0) - Kuzilek, Hlosta and Zdrahal (2017), UCI repository id 349
  * UCI Student Performance (CC BY 4.0) - Cortez and Silva (2008), UCI id 320
  * ASSISTments 2009-2010 Skill Builder, *corrected* file (free for research;
    cite https://sites.google.com/site/assistmentsdata/home/2009-2010-assistment-data/skill-builder-data-2009-2010)
"""

from __future__ import annotations

import hashlib
import io
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

OULAD_URL = "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip"
UCI_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
ASSIST_DRIVE_ID = "1NNXHFRxcArrU0ZJSb9BIL56vmUt5FhlE"
ASSIST_URL = f"https://drive.usercontent.google.com/download?id={ASSIST_DRIVE_ID}&export=download&confirm=t"
ASSIST_SHA256 = "162ef8d2d28bcbfea6591a282994062bd8d5eaa00636544292a0d268dca6e5da"


def _get(url: str) -> bytes:
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0)) or None
        buf = io.BytesIO()
        with tqdm(total=total, unit="B", unit_scale=True, desc=url.split("/")[-1][:40]) as bar:
            for chunk in r.iter_content(1 << 20):
                buf.write(chunk)
                bar.update(len(chunk))
    return buf.getvalue()


def _extract_all(blob: bytes, dest: Path) -> None:
    """Extract a zip, recursing into nested zips (the UCI archive nests one)."""
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            data = zf.read(name)
            if name.lower().endswith(".zip"):
                _extract_all(data, dest)
            else:
                out = dest / Path(name).name
                out.write_bytes(data)


def download_oulad() -> None:
    dest = RAW / "oulad"
    if (dest / "studentVle.csv").exists():
        print("OULAD already present")
        return
    dest.mkdir(parents=True, exist_ok=True)
    _extract_all(_get(OULAD_URL), dest)
    print("OULAD ->", sorted(p.name for p in dest.iterdir()))


def download_uci() -> None:
    dest = RAW / "uci"
    if (dest / "student-por.csv").exists():
        print("UCI already present")
        return
    dest.mkdir(parents=True, exist_ok=True)
    _extract_all(_get(UCI_URL), dest)
    print("UCI ->", sorted(p.name for p in dest.iterdir()))


def download_assistments() -> None:
    dest = RAW / "assistments"
    out = dest / "skill_builder_data_corrected.csv"
    if out.exists():
        print("ASSISTments already present")
        return
    dest.mkdir(parents=True, exist_ok=True)
    blob = _get(ASSIST_URL)
    if blob[:2] == b"PK":  # sometimes served zipped
        _extract_all(blob, dest)
    else:
        out.write_bytes(blob)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    status = "matches" if digest == ASSIST_SHA256 else "DIFFERS from"
    print(f"ASSISTments sha256 {digest[:12]}... {status} the published checksum")


DOWNLOADERS = {"oulad": download_oulad, "uci": download_uci, "assistments": download_assistments}


def main(argv: list[str]) -> None:
    names = argv or list(DOWNLOADERS)
    for n in names:
        DOWNLOADERS[n]()


if __name__ == "__main__":
    main(sys.argv[1:])
