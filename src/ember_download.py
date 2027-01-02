"""Download a sample of EMBER2024 (Win32 + Win64): extracted features and labels only, no binaries.

The dataset is one zip per type and split, holding one JSON-lines file per week. Only the start of each weekly
file is fetched (HTTP range requests), so every week is covered without downloading the full 21 GB.
Data goes outside the repo (EMBER_DIR, default ~/datasets/ember2024). Finished weeks are skipped on re-run.
Run from the project root:  python src/ember_download.py"""
import gzip
import io
import json
import os
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://huggingface.co/datasets/joyce8/EMBER2024/resolve/main/"
OUT = Path(os.environ.get("EMBER_DIR", Path.home() / "datasets" / "ember2024")) / "raw"
TOTAL = {"train": {"Win32": 75_000, "Win64": 25_000}, "test": {"Win32": 18_750, "Win64": 6_250}}  # 3:1 as published
DROP = ("caps", "ttps", "mbc")  # capability tags, not model inputs
CHUNK = 1_000_000


def get(url, start, end):
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": "research-client"})
            with urllib.request.urlopen(req, timeout=60) as r:
                assert r.status == 206, r.status  # never fall back to downloading the whole file
                return r.read(), int(r.headers["Content-Range"].split("/")[1])
        except (OSError, AssertionError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


class Remote(io.RawIOBase):
    """Just enough of a seekable file for zipfile to read the central directory."""

    def __init__(self, url):
        self.url, self.pos, self.size = url, 0, get(url, 0, 0)[1]

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        data = get(self.url, self.pos, self.pos + n - 1)[0] if n else b""
        self.pos += len(data)
        return data


def fetch_week(url, info, want, dest):
    if dest.exists():
        return 0
    head = get(url, info.header_offset + 26, info.header_offset + 29)[0]
    pos = info.header_offset + 30 + sum(struct.unpack("<HH", head))
    end = pos + info.compress_size
    unzip, buf, rows, used = zlib.decompressobj(-15), b"", [], 0
    while len(rows) < want and pos < end:
        data = get(url, pos, min(pos + CHUNK, end) - 1)[0]
        pos += len(data)
        used += len(data)
        *lines, buf = (buf + unzip.decompress(data)).split(b"\n")
        for line in lines:
            row = json.loads(line)
            if row.get("label") in (0, 1) and len(rows) < want:
                rows.append({k: v for k, v in row.items() if k not in DROP})
    tmp = dest.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    tmp.replace(dest)
    return used


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        for split, types in TOTAL.items():
            for kind, total in types.items():
                url = f"{BASE}{kind}_{split}.zip"
                with zipfile.ZipFile(Remote(url)) as z:
                    weeks = z.infolist()
                want = total // len(weeks)
                used = sum(pool.map(lambda i: fetch_week(url, i, want, OUT / f"{i.filename}.gz"), weeks))
                print(f"{kind} {split}: {len(weeks)} weeks x {want} rows, {used / 1e6:.0f} MB downloaded", flush=True)


if __name__ == "__main__":
    main()
