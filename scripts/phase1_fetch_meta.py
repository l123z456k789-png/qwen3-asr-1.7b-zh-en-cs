import json
import os
import pathlib
import urllib.parse
import urllib.request

WORK = pathlib.Path(os.environ.get("QWEN3_ASR_CS_ROOT") or pathlib.Path(__file__).resolve().parent.parent) / ".work"
IDX_OUT = WORK / "raw" / "cs_dialogue" / "index"
TMP = WORK / "tmp"
IDX_OUT.mkdir(parents=True, exist_ok=True)
TMP.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; qwen3-asr-cs-phase1)"}


def get_json(url: str):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def ms_tree(ds_id: str, root: str = ""):
    q = urllib.parse.urlencode({"Revision": "master", "Root": root})
    # Try v1 dataset files API (supports Root)
    url = f"https://modelscope.cn/api/v1/datasets/{ds_id}/repo/files?{q}"
    return get_json(url)


def ms_dl(ds_id: str, filepath: str, dest: pathlib.Path):
    url = f"https://modelscope.cn/datasets/{ds_id}/resolve/master/{urllib.parse.quote(filepath, safe='/')}"
    req = urllib.request.Request(url, headers=HEADERS)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(req, timeout=30) as r:
        data = r.read()
    dest.write_bytes(data)
    return len(data)


def main():
    print("=== 1. Querying ModelScope dataset ID & trees for BAAI/CS-Dialogue ===")
    # Check both api forms
    cs_info = {}
    for ep in [
        "https://modelscope.cn/api/v1/datasets/BAAI/CS-Dialogue",
        "https://modelscope.cn/api/v1/datasets/BAAI/CS-Dialogue/repo/files?Revision=master&Recursive=True",
    ]:
        try:
            res = get_json(ep)
            print(f"OK {ep} -> keys={list(res.keys())}, Code={res.get('Code')}")
            cs_info[ep] = res
        except Exception as e:
            print(f"ERR {ep} -> {e}")

    # Query short_wav and long_wav specifically
    for root in ["", "data", "data/short_wav", "data/long_wav", "data/index"]:
        try:
            res = ms_tree("BAAI/CS-Dialogue", root)
            files = res.get("Data", {}).get("Files", []) if isinstance(res.get("Data"), dict) else []
            total = sum(f.get("Size", 0) for f in files if f.get("Type") == "blob")
            print(f"[CS-Dialogue root='{root}'] items={len(files)}, blob_bytes={total:,} ({total/1e9:.3f} GB)")
            for f in files[:6]:
                print("  ", f.get("Type"), f.get("Path"), f.get("Size"))
            if len(files) > 6:
                print("   ... last:", files[-1].get("Type"), files[-1].get("Path"), files[-1].get("Size"))
            cs_info[f"tree:{root}"] = files
        except Exception as e:
            print(f"ERR tree '{root}': {e}")

    (TMP / "cs_ms_tree_full.json").write_text(json.dumps(cs_info, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== 2. Downloading CS-Dialogue index files from ModelScope ===")
    index_files = [
        "README.md",
        "data/index/total_information/Information_Index.txt",
        "data/index/short_wav/train/text",
        "data/index/short_wav/train/wav.scp",
        "data/index/short_wav/dev/text",
        "data/index/short_wav/dev/wav.scp",
        "data/index/short_wav/test/text",
        "data/index/short_wav/test/wav.scp",
        "data/index/long_wav/train.txt",
        "data/index/long_wav/dev.txt",
        "data/index/long_wav/test.txt",
    ]
    for fp in index_files:
        dest = IDX_OUT / fp
        try:
            sz = ms_dl("BAAI/CS-Dialogue", fp, dest)
            print(f"  DL {fp}: {sz:,} bytes")
        except Exception as e:
            print(f"  ERR {fp}: {e}")

    print("\n=== 3. Querying ModelScope tree for Amphion/Emilia-Dataset Emilia-YODAS ===")
    emilia_trees = {}
    for root in ["Emilia-YODAS/ZH", "Emilia-YODAS/EN"]:
        try:
            res = ms_tree("Amphion/Emilia-Dataset", root)
            files = res.get("Data", {}).get("Files", []) if isinstance(res.get("Data"), dict) else []
            tars = [f for f in files if f.get("Path", "").endswith(".tar")]
            total = sum(f.get("Size", 0) for f in tars)
            print(f"[Emilia root='{root}'] files={len(files)}, tars={len(tars)}, total={total/1e9:.2f} GB")
            for f in tars[:5]:
                print("  ", f.get("Path"), f"{f.get('Size',0)/1e9:.3f} GB")
            emilia_trees[root] = tars
        except Exception as e:
            print(f"ERR Emilia '{root}': {e}")
    (TMP / "emilia_ms_trees.json").write_text(json.dumps(emilia_trees, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
