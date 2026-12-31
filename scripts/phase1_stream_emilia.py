"""Stream-extract bounded Emilia-YODAS ZH & EN subsets from ModelScope without downloading full repo.

Strict targets:
  - ZH: ~18 hours (dnsmos >= 3.2, 2.0 <= duration <= 28.0, non-empty punctuated text)
  - EN: ~18 hours (dnsmos >= 3.2, 2.0 <= duration <= 28.0, non-empty punctuated text)
Stores raw mp3/flac/wav + jsonl manifests in <PROJECT_ROOT>/.work/raw/emilia_yodas/
Supports resuming by tracking completed shards & accumulated duration.
"""
import io
import json
import os
import pathlib
import re
import tarfile
import time
import urllib.request

WORK = pathlib.Path(os.environ.get("QWEN3_ASR_CS_ROOT") or pathlib.Path(__file__).resolve().parent.parent) / ".work"
OUT_ROOT = WORK / "raw" / "emilia_yodas"
LOG_PATH = WORK / "logs" / "emilia_stream.log"
SUMMARY_PATH = WORK / "tmp" / "emilia_extract_summary.json"

OUT_ROOT.mkdir(parents=True, exist_ok=True)
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; qwen3-asr-cs-phase1)"}
TARGET_SEC = 18.0 * 3600.0  # 18 hours each
DNSMOS_MIN = 3.2
DUR_MIN = 2.0
DUR_MAX = 28.0
PUNCT_RE = re.compile(r"[。！？，、；：,.!?;:]")


def log(msg: str):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def extract_lang(lang: str, max_shards: int = 30):
    lang_dir = OUT_ROOT / lang
    audio_dir = lang_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = lang_dir / "manifest.jsonl"
    state_path = lang_dir / "state.json"

    state = {"completed_shards": [], "total_sec": 0.0, "count": 0, "scanned_items": 0, "rejected_dnsmos": 0, "rejected_dur": 0, "rejected_text": 0}
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))

    if state["total_sec"] >= TARGET_SEC:
        log(f"[{lang}] Already reached target: {state['total_sec']/3600:.2f}h ({state['count']} items)")
        return state

    t0 = time.time()
    # We stream each tar directly over HTTP (mode="r|"), NEVER saving the full tar to disk!
    # Keep track of pending audio/json pairs by stem within the tar.
    with manifest_path.open("a", encoding="utf-8") as mf:
        for idx in range(max_shards):
            if state["total_sec"] >= TARGET_SEC:
                break
            shard_name = f"{lang}-B{idx:06d}.tar"
            if shard_name in state["completed_shards"]:
                continue

            url = f"https://modelscope.cn/datasets/Amphion/Emilia-Dataset/resolve/master/Emilia-YODAS/{lang}/{shard_name}"
            log(f"[{lang}] Streaming {shard_name} (current={state['total_sec']/3600:.2f}h / {TARGET_SEC/3600:.1f}h) ...")
            shard_t0 = time.time()
            shard_kept = 0
            shard_sec = 0.0
            pending_json = {}
            pending_audio = {}
            bytes_read_approx = 0

            # Retry shard on transient network drop up to 3 times if 0 kept from it? Actually skip dupes via seen_ids
            seen_in_shard = set()
            req = urllib.request.Request(url, headers=HEADERS)
            try:
                with urllib.request.urlopen(req, timeout=45) as resp:
                    if resp.status != 200:
                        log(f"[{lang}] {shard_name} HTTP {resp.status}, stopping shard loop.")
                        break
                    with tarfile.open(fileobj=resp, mode="r|") as tf:
                        for member in tf:
                            if not member.isfile():
                                continue
                            bytes_read_approx += member.size
                            fobj = tf.extractfile(member)
                            if fobj is None:
                                continue
                            raw_bytes = fobj.read()
                            p = pathlib.PurePosixPath(member.name)
                            stem = p.stem
                            ext = p.suffix.lower()
                            if ext == ".json":
                                try:
                                    pending_json[stem] = json.loads(raw_bytes.decode("utf-8"))
                                except Exception:
                                    continue
                            elif ext in (".mp3", ".flac", ".wav", ".ogg", ".m4a"):
                                pending_audio[stem] = (ext, raw_bytes)
                            else:
                                continue

                            if stem in pending_json and stem in pending_audio:
                                meta = pending_json.pop(stem)
                                aext, abytes = pending_audio.pop(stem)
                                state["scanned_items"] += 1

                                # Check filter criteria
                                dnsmos = float(meta.get("dnsmos", 0.0) or 0.0)
                                dur = float(meta.get("duration", 0.0) or 0.0)
                                text = (meta.get("text") or "").strip()

                                if dnsmos < DNSMOS_MIN:
                                    state["rejected_dnsmos"] += 1
                                    continue
                                if dur < DUR_MIN or dur > DUR_MAX:
                                    state["rejected_dur"] += 1
                                    continue
                                if not text or not PUNCT_RE.search(text):
                                    state["rejected_text"] += 1
                                    continue

                                uid = meta.get("id") or f"{lang}_{stem}"
                                # Source video/speaker group id for leak-free split:
                                # Emilia-YODAS ids typically look like ZH_B000000_S00001_W000001
                                grp = re.sub(r"_W\d+$", "", uid)
                                out_file = audio_dir / f"{shard_name[:-4]}_{stem}{aext}"
                                out_file.write_bytes(abytes)
                                rec = {
                                    "uid": uid,
                                    "group_id": grp,
                                    "shard": shard_name,
                                    "audio_path": str(out_file),
                                    "duration": dur,
                                    "dnsmos": dnsmos,
                                    "language": lang,
                                    "text": text,
                                    "speaker": meta.get("speaker", grp),
                                }
                                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                shard_kept += 1
                                shard_sec += dur
                                state["total_sec"] += dur
                                state["count"] += 1

                                if shard_kept % 500 == 0:
                                    mf.flush()
                                    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
                                    log(f"[{lang}]   progress: {state['total_sec']/3600:.2f}h ({state['count']} kept, scanned={state['scanned_items']})")

                                if state["total_sec"] >= TARGET_SEC:
                                    log(f"[{lang}] Target {TARGET_SEC/3600:.2f}h reached mid-shard {shard_name}!")
                                    break
                mf.flush()
                if state["total_sec"] < TARGET_SEC:
                    state["completed_shards"].append(shard_name)
                state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
                dt = time.time() - shard_t0
                log(f"[{lang}] Finished {shard_name}: kept={shard_kept} (+{shard_sec/3600:.2f}h), streamed~{bytes_read_approx/1e6:.1f} MB in {dt:.1f}s -> total={state['total_sec']/3600:.2f}h")
            except urllib.error.HTTPError as e:
                log(f"[{lang}] HTTP error on {shard_name}: {e}")
                if e.code == 404:
                    break
            except Exception as e:
                log(f"[{lang}] Stream error on {shard_name}: {e}")
                mf.flush()
                state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
                break

    state["elapsed_sec"] = time.time() - t0
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def main():
    import sys
    langs = sys.argv[1:] if len(sys.argv) > 1 else ["ZH", "EN"]
    summary = {}
    if SUMMARY_PATH.exists():
        summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    for lang in langs:
        max_shards = 9 if lang == "ZH" else 20
        summary[lang] = extract_lang(lang, max_shards=max_shards)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"Emilia extraction summary saved to {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
