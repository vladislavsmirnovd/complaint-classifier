"""Download the CFPB complaint data.

Why two sources?
  On 2026-08-14 the CFPB stopped publishing complaint narratives. The live export
  (complaints.csv.zip) still has every complaint and its labels, but no text column.
  The text lives in the official FOIA Reading Room archive: 21 zip files with the old
  full-export schema (including "Consumer complaint narrative") covering complaints
  received 2011-12-01 .. 2026-08-14. That archive is our modelling source.

Usage:
  python data/download.py              # narratives archive (~1.4 GB zipped)
  python data/download.py --current    # also the live export (labels only, ~6 GB)
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config, path  # noqa: E402


def download(url: str, dest: Path, chunk: int = 1 << 20) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        done = 0
        with open(tmp, "wb") as f:
            for block in r.iter_content(chunk):
                f.write(block)
                done += len(block)
                if total:
                    print(f"\r  {dest.name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.rename(dest)


def fetch_and_unzip(url: str, zip_path: Path, force: bool) -> None:
    csv_path = zip_path.with_suffix(".csv")
    if csv_path.exists() and not force:
        print(f"[download] {csv_path.name} present, skipping")
        return
    if not zip_path.exists() or force:
        download(url, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(zip_path.parent)
    print(f"[download] extracted {csv_path.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    ap.add_argument("--current", action="store_true", help="also fetch the live export (no narratives)")
    args = ap.parse_args()
    cfg = load_config()["data"]

    out_dir = path("narratives_dir")
    for name in cfg["archive_files"]:
        fetch_and_unzip(cfg["archive_base_url"] + name, out_dir / name, args.force)

    if args.current:
        fetch_and_unzip(cfg["current_url"], path("current_zip"), args.force)


if __name__ == "__main__":
    main()
