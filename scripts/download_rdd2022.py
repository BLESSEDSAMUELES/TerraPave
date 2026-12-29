#!/usr/bin/env python3
"""
Download selected countries of RDD2022 from the authors' figshare release.

The release is a single 13.3 GB zip that holds one uncompressed zip per country, so each
country is a contiguous byte range. This script fetches only the requested ranges and extracts
their training files (zipfile verifies every file's CRC-32). It is resumable: run the same
command again and it continues from the last complete chunk.

Usage:
    python scripts/download_rdd2022.py --out data/RDD2022
    python scripts/download_rdd2022.py --out data/RDD2022 --countries Japan
"""

import argparse
import io
import struct
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

URL = "https://ndownloader.figshare.com/files/38030910"
# Road-level imagery. Norway (~10 GB) and China_Drone (top-down) are left out by default.
DEFAULT_COUNTRIES = ["Japan", "India", "Czech", "United_States", "China_MotorBike"]
TAIL_SIZE = 65536
LOCAL_HEADER_SIZE = 30


def fetch_range(start, end, attempts=8):
    """Return bytes [start, end) and the total resource size, retrying transient failures."""
    error = None
    for attempt in range(attempts):
        try:
            request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end - 1}"})
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206:
                    raise OSError(f"server ignored the range request (HTTP {response.status})")
                total = int(response.headers["Content-Range"].rsplit("/", 1)[1])
                data = response.read()
            if len(data) != min(end, total) - start:
                raise OSError("truncated response")
            return data, total
        except OSError as exc:
            error = exc
            time.sleep(min(30, 2**attempt))
    raise OSError(f"bytes {start}-{end} failed after {attempts} attempts: {error}")


class TailFile(io.RawIOBase):
    """Presents the last part of a remote file at its real offsets, enough for zipfile's index."""

    def __init__(self, tail, total):
        self.tail, self.total, self.pos = tail, total, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + {0: 0, 1: self.pos, 2: self.total}[whence]
        return self.pos

    def readinto(self, buffer):
        start = self.pos - (self.total - len(self.tail))
        if start < 0:
            raise OSError("read outside the downloaded index")
        chunk = self.tail[start : start + len(buffer)]
        buffer[: len(chunk)] = chunk
        self.pos += len(chunk)
        return len(chunk)


def load_index():
    """Return {country: ZipInfo} for the per-country zips inside the release."""
    _, total = fetch_range(0, 1)
    tail, _ = fetch_range(max(0, total - TAIL_SIZE), total)
    countries = {}
    for info in zipfile.ZipFile(TailFile(tail, total)).infolist():
        path = PurePosixPath(info.filename)
        if path.suffix == ".zip":
            if info.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"{info.filename} is compressed; cannot fetch it by range")
            countries[path.stem] = info
    return countries


def download_country(info, target, workers, chunk_bytes):
    """Fetch one country zip into `target`, appending after whatever is already there."""
    header, _ = fetch_range(info.header_offset, info.header_offset + LOCAL_HEADER_SIZE)
    if header[:4] != b"PK\x03\x04":
        raise ValueError(f"bad local header for {info.filename}")
    base = info.header_offset + LOCAL_HEADER_SIZE + sum(struct.unpack("<HH", header[26:30]))

    have = target.stat().st_size if target.exists() else 0
    if have:
        print(f"  resuming at {have / 1e6:.0f} MB")
    spans = [(base + a, base + min(a + chunk_bytes, info.file_size)) for a in range(have, info.file_size, chunk_bytes)]
    done, started, reported = 0, time.time(), time.time()
    # map() yields chunks in order, so the file on disk is always a valid prefix to resume from.
    pool = ThreadPoolExecutor(workers)
    try:
        with target.open("ab") as handle:
            for data, _ in pool.map(lambda span: fetch_range(*span), spans):
                handle.write(data)
                handle.flush()
                done += len(data)
                if time.time() - reported > 15:
                    reported = time.time()
                    rate = done / (reported - started)
                    left = info.file_size - have - done
                    print(
                        f"  {(have + done) / 1e6:.0f}/{info.file_size / 1e6:.0f} MB  "
                        f"{rate / 1e6:.2f} MB/s  ETA {left / rate / 60:.0f} min",
                        flush=True,
                    )
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def extract_training_files(archive_path, country, out):
    """Extract <country>/train/** and return the number of files written."""
    with zipfile.ZipFile(archive_path) as archive:
        members = [
            m
            for m in archive.infolist()
            if not m.is_dir() and PurePosixPath(m.filename).parts[:2] == (country, "train")
        ]
        if not members:
            raise ValueError(f"no {country}/train files in {archive_path}")
        for member in members:
            archive.extract(member, out)
    return len(members)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/RDD2022")
    parser.add_argument("--countries", nargs="+", default=DEFAULT_COUNTRIES)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--chunk-mb", type=float, default=8.0, help="Size of each range request")
    parser.add_argument("--dry-run", action="store_true", help="Only report what would be downloaded")
    args = parser.parse_args(argv)

    out = Path(args.out)
    index = load_index()
    unknown = sorted(set(args.countries) - set(index))
    if unknown:
        parser.error(f"unknown countries {unknown}; available: {sorted(index)}")
    for country in args.countries:
        print(f"{country:16s} {index[country].file_size / 1e6:8.1f} MB")
    print(f"{'total':16s} {sum(index[c].file_size for c in args.countries) / 1e6:8.1f} MB", flush=True)
    if args.dry_run:
        return 0

    out.mkdir(parents=True, exist_ok=True)
    for country in args.countries:
        marker = out / f".{country}.done"
        if marker.exists():
            print(f"{country}: already downloaded")
            continue
        print(f"{country}: downloading", flush=True)
        partial = out / f"{country}.zip.part"
        try:
            download_country(index[country], partial, args.workers, max(1, int(args.chunk_mb * 1e6)))
        except OSError as exc:
            print(f"{exc}\nRun the same command again to resume.")
            return 1
        try:
            count = extract_training_files(partial, country, out)
        except zipfile.BadZipFile as exc:
            partial.unlink()
            print(f"{country}: corrupt download removed ({exc}). Run the same command again.")
            return 1
        partial.unlink()
        marker.touch()
        print(f"{country}: extracted {count} training files", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
