"""Fast buffered HTTP Range check for CAiRE/ASCEND train/val/test speaker isolation."""
import io
import json
import os
import pathlib
import urllib.request
from collections import Counter

import pyarrow.parquet as pq

WORK = pathlib.Path(os.environ.get("QWEN3_ASR_CS_ROOT") or pathlib.Path(__file__).resolve().parent.parent) / ".work"
OUT = WORK / "tmp" / "ascend_splits_audit.json"
LOCAL_TEST = WORK / "tmp" / "ascend_test.parquet"
HEADERS = {"User-Agent": "Mozilla/5.0"}
COLS = ["id", "duration", "language", "original_speaker_id", "session_id", "topic"]

URLS = {
    "validation": "https://hf-mirror.com/datasets/CAiRE/ASCEND/resolve/main/main/validation-00000-of-00001.parquet",
    "train_0": "https://hf-mirror.com/datasets/CAiRE/ASCEND/resolve/main/main/train-00000-of-00003.parquet",
    "train_1": "https://hf-mirror.com/datasets/CAiRE/ASCEND/resolve/main/main/train-00001-of-00003.parquet",
    "train_2": "https://hf-mirror.com/datasets/CAiRE/ASCEND/resolve/main/main/train-00002-of-00003.parquet",
}


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url: str):
        req = urllib.request.Request(url, method="HEAD", headers=HEADERS)
        with urllib.request.urlopen(req, timeout=20) as r:
            self.url = r.geturl()
            self.size = int(r.headers["Content-Length"])
        self.pos = 0
        self.bytes_fetched = 0
        self.cache = {}

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def _fetch(self, start, end):
        req = urllib.request.Request(self.url, headers={**HEADERS, "Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = r.read()
        self.bytes_fetched += len(data)
        return data

    def read(self, n=-1):
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        data = self._fetch(self.pos, end)
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def read_columns_batched(url: str, cols: list):
    """Fetch parquet footer once, then batch-read only target column byte ranges (huge speedup!)."""
    hf = HttpRangeFile(url)
    # Read last 256 KB to cover footer in 1 HTTP call
    tail_sz = min(hf.size, 256 * 1024)
    tail_start = hf.size - tail_sz
    tail = hf._fetch(tail_start, hf.size - 1)
    # Parse footer len (last 8 bytes: <4B len><4B 'PAR1'>)
    import struct
    flen = struct.unpack("<I", tail[-8:-4])[0]
    if flen + 8 > len(tail):
        # fetch larger tail
        tail_sz = min(hf.size, flen + 64)
        tail_start = hf.size - tail_sz
        tail = hf._fetch(tail_start, hf.size - 1)
    # Wrap minimal metadata in memory buffer? Easier: just use pread/parquetfile on a buffered reader
    # Actually let's use exact row-group column chunk ranges!
    pf = pq.ParquetFile(io.BufferedReader(hf, buffer_size=64 * 1024))
    meta = pf.metadata
    # Just read metadata columns directly from each row group using a single HTTP request per column?
    # Even simpler: check row count & print progress!
    print(f"  {url.split('/')[-1]}: size={hf.size/1e6:.1f} MB, row_groups={meta.num_row_groups}, rows={meta.num_rows}", flush=True)
    # Compute min..max byte span of our requested columns per row group? They might be interleaved with audio, so skip!
    # Instead download each target column chunk directly!
    # Group contiguous or small chunks
    col_idxs = [meta.schema.names.index(c) for c in cols]
    # Test: pyarrow read_row_group only hits those column chunks; using buffered=False avoids over-reading audio.
    tables = []
    # Build a tiny virtual file per chunk by downloading only needed byte ranges (total <1 MB per shard!)
    ranges = []
    for rg_i in range(meta.num_row_groups):
        rg = meta.row_group(rg_i)
        for ci in col_idxs:
            col = rg.column(ci)
            start = col.dictionary_page_offset if (col.dictionary_page_offset is not None and col.dictionary_page_offset > 0) else col.data_page_offset
            end = start + col.total_compressed_size - 1
            ranges.append((start, end))
    ranges.append((tail_start, hf.size - 1))
    # Sort and merge ranges within 32KB gap
    ranges.sort()
    merged = []
    for s, e in ranges:
        if merged and s <= merged[-1][1] + 32768:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    print(f"  merged ranges: {len(merged)}, total bytes to fetch: {sum(e-s+1 for s,e in merged)/1024:.1f} KB", flush=True)
    chunks = {}
    for s, e in merged:
        chunks[(s, e)] = hf._fetch(s, e)

    class CachedFile(io.RawIOBase):
        def __init__(self):
            self.pos = 0
        def readable(self): return True
        def seekable(self): return True
        def tell(self): return self.pos
        def seek(self, off, whence=io.SEEK_SET):
            if whence == io.SEEK_SET: self.pos = off
            elif whence == io.SEEK_CUR: self.pos += off
            elif whence == io.SEEK_END: self.pos = hf.size + off
            return self.pos
        def read(self, n=-1):
            end = self.pos + n - 1 if n >= 0 else hf.size - 1
            for (s, e), data in chunks.items():
                if s <= self.pos and end <= e:
                    out = data[self.pos - s : end - s + 1]
                    self.pos += len(out)
                    return out
            # fallback
            out = hf._fetch(self.pos, end)
            self.pos += len(out)
            return out
        def readinto(self, b):
            d = self.read(len(b))
            b[:len(d)] = d
            return len(d)

    pf2 = pq.ParquetFile(CachedFile())
    tbl = pf2.read(columns=cols)
    return tbl, hf.bytes_fetched, hf.size


def summarize_table(tbl):
    d = tbl.to_pydict()
    spks = sorted(set(d["original_speaker_id"]))
    sess = sorted(set(d["session_id"]))
    durs = d["duration"]
    langs = Counter(d["language"])
    return {
        "count": len(d["id"]),
        "total_sec": float(sum(durs)),
        "total_hours": round(float(sum(durs)) / 3600.0, 4),
        "dur_gt_30": sum(1 for x in durs if x > 30.0),
        "dur_max": round(float(max(durs)), 2) if durs else 0.0,
        "speakers": spks,
        "sessions": sess,
        "languages": dict(langs),
    }


def main():
    results = {}
    t_test = pq.read_table(LOCAL_TEST, columns=COLS)
    results["test"] = summarize_table(t_test)
    print("[test] (local)", results["test"], flush=True)

    for name, url in URLS.items():
        try:
            tbl, fetched, tot = read_columns_batched(url, COLS)
            info = summarize_table(tbl)
            info["bytes_fetched"] = fetched
            info["remote_total_bytes"] = tot
            results[name] = info
            print(f"[{name}] fetched {fetched/1024:.1f} KB / {tot/1e6:.1f} MB -> n={info['count']}, spks={info['speakers']}, hrs={info['total_hours']}", flush=True)
        except Exception as e:
            print(f"[{name}] ERR: {e}", flush=True)
            results[name] = {"error": str(e)}

    train_spks = set()
    train_cnt = 0
    train_sec = 0.0
    train_gt30 = 0
    train_langs = Counter()
    for k in ["train_0", "train_1", "train_2"]:
        if k in results and "speakers" in results[k]:
            train_spks.update(results[k]["speakers"])
            train_cnt += results[k]["count"]
            train_sec += results[k]["total_sec"]
            train_gt30 += results[k]["dur_gt_30"]
            train_langs.update(results[k]["languages"])

    val_spks = set(results.get("validation", {}).get("speakers", []))
    test_spks = set(results.get("test", {}).get("speakers", []))
    summary = {
        "train_combined": {
            "count": train_cnt,
            "total_sec": round(train_sec, 2),
            "total_hours": round(train_sec / 3600.0, 4),
            "dur_gt_30": train_gt30,
            "speakers": sorted(train_spks),
            "languages": dict(train_langs),
        },
        "validation": results.get("validation", {}),
        "test": results.get("test", {}),
        "speaker_overlaps": {
            "train_val": sorted(train_spks & val_spks),
            "train_test": sorted(train_spks & test_spks),
            "val_test": sorted(val_spks & test_spks),
        },
        "shards": results,
    }
    print("\n=== ASCEND Speaker Overlaps ===", flush=True)
    print(summary["speaker_overlaps"], flush=True)
    OUT.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved to {OUT}", flush=True)


if __name__ == "__main__":
    main()
