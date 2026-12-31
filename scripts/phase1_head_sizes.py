import json
import os
import pathlib
import urllib.request
from concurrent.futures import ThreadPoolExecutor

WORK = pathlib.Path(os.environ.get("QWEN3_ASR_CS_ROOT") or pathlib.Path(__file__).resolve().parent.parent) / ".work"
TMP = WORK / "tmp"
IDX_OUT = WORK / "raw" / "cs_dialogue" / "index"
HEADERS = {"User-Agent": "Mozilla/5.0"}


def head_size(url: str):
    req = urllib.request.Request(url, method="HEAD", headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, int(r.headers.get("Content-Length", 0)), r.geturl()
    except Exception as e:
        return 0, 0, str(e)


def probe_item(item):
    kind, name, url = item
    st, sz, final = head_size(url)
    return kind, name, st, sz, final


def main():
    items = []
    for i in range(19):
        fn = f"data/short_wav/short_wav.tar.gz{i:02d}"
        items.append(("short_wav", fn, f"https://modelscope.cn/datasets/BAAI/CS-Dialogue/resolve/master/{fn}"))
    for i in range(31):
        fn = f"data/long_wav/long_wav.tar.gz{i:02d}"
        items.append(("long_wav", fn, f"https://modelscope.cn/datasets/BAAI/CS-Dialogue/resolve/master/{fn}"))
    for i in range(9):
        fn = f"Emilia-YODAS/ZH/ZH-B{i:06d}.tar"
        items.append(("emilia_zh", fn, f"https://modelscope.cn/datasets/Amphion/Emilia-Dataset/resolve/master/{fn}"))
    for i in range(10):
        fn = f"Emilia-YODAS/EN/EN-B{i:06d}.tar"
        items.append(("emilia_en", fn, f"https://modelscope.cn/datasets/Amphion/Emilia-Dataset/resolve/master/{fn}"))

    results = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        for kind, name, st, sz, final in ex.map(probe_item, items):
            results.setdefault(kind, []).append({"path": name, "status": st, "size": sz, "final_url": final})

    for kind in ["short_wav", "long_wav", "emilia_zh", "emilia_en"]:
        rows = sorted(results.get(kind, []), key=lambda x: x["path"])
        ok = [r for r in rows if r["status"] == 200]
        tot = sum(r["size"] for r in ok)
        print(f"[{kind}] ok={len(ok)}/{len(rows)}, total={tot:,} bytes ({tot/1e9:.3f} GB)")
        for r in rows[:3]:
            print("  ", r["path"], r["status"], f"{r['size']/1e6:.2f} MB")
        if len(rows) > 3:
            print("   ...", rows[-1]["path"], rows[-1]["status"], f"{rows[-1]['size']/1e6:.2f} MB")

    # Retry long_wav/train.txt
    try:
        req = urllib.request.Request(
            "https://modelscope.cn/datasets/BAAI/CS-Dialogue/resolve/master/data/index/long_wav/train.txt",
            headers=HEADERS,
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            data = r.read()
        dest = IDX_OUT / "data/index/long_wav/train.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        print(f"RETRY long_wav/train.txt OK: {len(data):,} bytes")
    except Exception as e:
        print(f"RETRY long_wav/train.txt ERR: {e}")

    (TMP / "phase1_head_sizes.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
