"""Post-download audio duration audit + <FIL/> audio-vs-text verification on CS-Dialogue short_wav.

1. Measures exact WAV durations across train / dev / test using wave header (super fast, no full decode!).
2. Checks <=30s ratio, >30s counts, total hours per split and per tag (<CN>/<MIX>/<EN>).
3. Verifies <FIL/> semantics against actual audio by running local Qwen3-ASR-1.7B on 10 <FIL/> clips
   to see what acoustic filler sounds (嗯/呃/uh/um/etc.) actually sit at the <FIL/> positions!
"""
import json
import os
import pathlib
import wave
from collections import Counter, defaultdict

import numpy as np

WORK = pathlib.Path(os.environ.get("QWEN3_ASR_CS_ROOT") or pathlib.Path(__file__).resolve().parent.parent) / ".work"
RAW_CS = WORK / "raw" / "cs_dialogue"
IDX = RAW_CS / "index"
EXTRACTED = RAW_CS / "extracted"
OUT_JSON = WORK / "tmp" / "cs_audio_audit.json"


def wav_duration_fast(p: pathlib.Path) -> float:
    with wave.open(str(p), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate) if rate > 0 else 0.0


def main():
    # Parse Information_Index.txt
    meta = {}
    info_lines = (IDX / "data/index/total_information/Information_Index.txt").read_text(encoding="utf-8").splitlines()
    for line in info_lines[1:]:
        parts = line.split("\t")
        if len(parts) < 9:
            continue
        wav_id = parts[6]
        uid = wav_id[:-4] if wav_id.endswith(".wav") else wav_id
        meta[uid] = {"spk": parts[0], "tag": parts[7], "topic": parts[5], "region": parts[3], "gender": parts[1]}

    # Locate root containing short_wav/WAVE
    wave_root = None
    for cand in [EXTRACTED, EXTRACTED / "short_wav", EXTRACTED / "data"]:
        if (cand / "WAVE").is_dir():
            wave_root = cand.parent if cand.name == "short_wav" else cand
            break
    if (EXTRACTED / "short_wav" / "WAVE").is_dir():
        wave_root = EXTRACTED
    print(f"Detected wave_root: {wave_root}")

    stats = {}
    fil_candidates = []
    missing_total = 0

    for split in ["train", "dev", "test"]:
        wav_map = {}
        for line in (IDX / f"data/index/short_wav/{split}/wav.scp").read_text(encoding="utf-8").splitlines():
            uid, rel = line.split(" ", 1)
            wav_map[uid] = rel.strip()
        txt_map = {}
        for line in (IDX / f"data/index/short_wav/{split}/text").read_text(encoding="utf-8").splitlines():
            uid, txt = line.split(" ", 1)
            txt_map[uid] = txt

        durs = []
        tag_dur = defaultdict(float)
        tag_cnt = Counter()
        missing = 0
        gt30 = 0
        lt1 = 0
        bad_wav = 0

        for uid, rel in wav_map.items():
            # rel is like short_wav/WAVE/C0/ZH-CN_U0001_S0/ZH-CN_U0001_S0_2.wav
            p = EXTRACTED / rel
            if not p.exists():
                # fallback without leading short_wav/
                p2 = EXTRACTED / rel.removeprefix("short_wav/")
                p = p2 if p2.exists() else p
            if not p.exists():
                missing += 1
                continue
            try:
                d = wav_duration_fast(p)
            except Exception:
                bad_wav += 1
                continue
            durs.append(d)
            tag = meta.get(uid, {}).get("tag", "UNK")
            tag_dur[tag] += d
            tag_cnt[tag] += 1
            if d > 30.0:
                gt30 += 1
            if d < 1.0:
                lt1 += 1
            if (
                split == "train"
                and tag == "<MIX>"
                and "<FIL/>" in txt_map.get(uid, "")
                and 3.0 <= d <= 12.0
                and txt_map[uid].count("<FIL/>") >= 1
                and "嗯" not in txt_map[uid]
                and "呃" not in txt_map[uid]
                and len(fil_candidates) < 15
            ):
                fil_candidates.append({"uid": uid, "wav": str(p), "duration": round(d, 2), "ref_text": txt_map[uid]})

        missing_total += missing
        arr = np.array(durs, dtype=np.float64) if durs else np.array([0.0])
        stats[split] = {
            "expected_count": len(wav_map),
            "found_count": len(durs),
            "missing": missing,
            "bad_wav": bad_wav,
            "total_sec": round(float(arr.sum()), 2),
            "total_hours": round(float(arr.sum()) / 3600.0, 3),
            "dur_mean": round(float(arr.mean()), 2),
            "dur_p50": round(float(np.percentile(arr, 50)), 2),
            "dur_p90": round(float(np.percentile(arr, 90)), 2),
            "dur_p99": round(float(np.percentile(arr, 99)), 2),
            "dur_max": round(float(arr.max()), 2),
            "le_30s_count": int((arr <= 30.0).sum()),
            "le_30s_pct": round(float((arr <= 30.0).mean()) * 100.0, 3),
            "gt_30s_count": gt30,
            "lt_1s_count": lt1,
            "tag_counts": dict(tag_cnt),
            "tag_hours": {k: round(v / 3600.0, 3) for k, v in tag_dur.items()},
        }
        print(f"[{split}] found={len(durs)}/{len(wav_map)} missing={missing} hrs={stats[split]['total_hours']} max={stats[split]['dur_max']}s <=30s={stats[split]['le_30s_pct']}% (>30s={gt30}) tags_h={stats[split]['tag_hours']}")

    # Run Qwen3-ASR-1.7B on 8 <FIL/> clips to acoustically confirm what <FIL/> replaced!
    fil_probe = []
    if fil_candidates:
        try:
            import torch
            from qwen_asr import Qwen3ASRModel

            model_dir = str(WORK / "models" / "Qwen3-ASR-1.7B")
            print(f"\nLoading local Qwen3-ASR-1.7B from {model_dir} to probe 10 <FIL/> clips...")
            asr = Qwen3ASRModel.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="cuda:0")
            clips = fil_candidates[:10]
            for c in clips:
                res = asr.transcribe(audio=c["wav"], language="Chinese")
                hyp = res[0].text if isinstance(res, list) else str(res)
                fil_probe.append({**c, "asr_hyp": hyp})
                print(f"  [{c['uid']} | {c['duration']}s]\n    REF: {c['ref_text']}\n    ASR: {hyp}")
            del asr
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"ASR probe error: {e}")

    out = {"splits": stats, "missing_total": missing_total, "fil_audio_probe": fil_probe}
    OUT_JSON.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved CS audio audit to {OUT_JSON}")


if __name__ == "__main__":
    main()
