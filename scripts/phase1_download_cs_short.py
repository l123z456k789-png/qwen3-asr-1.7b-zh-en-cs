"""Multi-threaded resumable downloader for BAAI/CS-Dialogue short_wav.tar.gz00..18 from ModelScope."""
import json
import os
import pathlib
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

WORK = pathlib.Path(os.environ.get("QWEN3_ASR_CS_ROOT") or pathlib.Path(__file__).resolve().parent.parent) / ".work"
DL_DIR = WORK / "raw" / "cs_dialogue" / "archives"
LOG_PATH = WORK / "logs" / "cs_dialogue_download.log"
HEAD_JSON = WORK / "tmp" / "phase1_head_sizes.json"

DL_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; qwen3-asr-cs-phase1)"}


def log(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def download_one(item: dict, max_retries: int = 8) -> dict:
    rel_path = item["path"]
    expected = int(item.get("size", 0))
    url = f"https://modelscope.cn/datasets/BAAI/CS-Dialogue/resolve/master/{rel_path}"
    fname = pathlib.Path(rel_path).name
    dest = DL_DIR / fname
    part = DL_DIR / (fname + ".part")

    if dest.exists() and (expected == 0 or dest.stat().st_size == expected):
        return {"file": fname, "status": "skipped_exists", "bytes": dest.stat().st_size, "sec": 0.0}

    t0 = time.time()
    for attempt in range(1, max_retries + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            if expected > 0 and have == expected:
                part.replace(dest)
                return {"file": fname, "status": "completed_from_part", "bytes": expected, "sec": time.time() - t0}
            if expected > 0 and have > expected:
                part.unlink(missing_ok=True)
                have = 0

            headers = dict(HEADERS)
            if have > 0:
                headers["Range"] = f"bytes={have}-"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                status = resp.status
                mode = "ab" if (have > 0 and status == 206) else "wb"
                if mode == "wb":
                    have = 0
                with part.open(mode) as out:
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        have += len(chunk)
            if expected == 0 or have == expected:
                part.replace(dest)
                sec = time.time() - t0
                spd = have / max(sec, 0.01) / 1e6
                log(f"DONE {fname}: {have/1e6:.2f} MB in {sec:.1f}s ({spd:.2f} MB/s)")
                return {"file": fname, "status": "ok", "bytes": have, "sec": sec}
            else:
                log(f"SHORT {fname} attempt {attempt}: got {have}/{expected}, retrying...")
        except Exception as e:
            log(f"ERR {fname} attempt {attempt}: {e}")
            time.sleep(min(2 * attempt, 15))
    return {"file": fname, "status": "failed", "bytes": part.stat().st_size if part.exists() else 0, "sec": time.time() - t0}


def main():
    if HEAD_JSON.exists():
        data = json.loads(HEAD_JSON.read_text(encoding="utf-8"))
        items = sorted(data.get("short_wav", []), key=lambda x: x["path"])
    else:
        items = [{"path": f"data/short_wav/short_wav.tar.gz{i:02d}", "size": 0} for i in range(19)]

    total_expected = sum(int(x.get("size", 0)) for x in items)
    log(f"START CS-Dialogue short_wav download: {len(items)} parts, expected {total_expected/1e9:.3f} GB, workers=4")
    t_all = time.time()
    results = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(download_one, it) for it in items]
        for fut in as_completed(futs):
            results.append(fut.result())
    elapsed = time.time() - t_all
    ok = [r for r in results if r["status"] in ("ok", "skipped_exists", "completed_from_part")]
    failed = [r for r in results if r["status"] == "failed"]
    tot_bytes = sum(r["bytes"] for r in ok)
    log(f"FINISH: ok={len(ok)}/{len(items)}, failed={len(failed)}, bytes={tot_bytes:,} ({tot_bytes/1e9:.3f} GB), elapsed={elapsed:.1f}s, avg={tot_bytes/max(elapsed,0.1)/1e6:.2f} MB/s")
    summary = {
        "ok": len(ok),
        "failed": failed,
        "total_bytes": tot_bytes,
        "elapsed_sec": elapsed,
        "results": sorted(results, key=lambda x: x["file"]),
    }
    (WORK / "tmp" / "cs_download_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
