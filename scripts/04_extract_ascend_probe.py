"""Extract 50 code-switching utterances from CAiRE/ASCEND test parquet into .work/probe_eval/.
Also creates a concatenated ~28s real code-switching WAV for Step 2 8GB VRAM benchmarking.
"""
import io
import json
import os
import re
import wave
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

WORK = Path(os.environ.get("QWEN3_ASR_CS_ROOT") or Path(__file__).resolve().parent.parent) / ".work"
PARQUET_PATH = WORK / "tmp" / "ascend_test.parquet"
OUT_DIR = WORK / "probe_eval"
WAV_DIR = OUT_DIR / "wavs"

ZH_RE = re.compile(r"[\u4e00-\u9fff]")
EN_RE = re.compile(r"[A-Za-z]{2,}")


def resample_linear(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    if orig_sr == target_sr:
        return audio.astype(np.float32)
    duration = len(audio) / orig_sr
    new_len = int(round(duration * target_sr))
    old_x = np.linspace(0.0, 1.0, len(audio), endpoint=False)
    new_x = np.linspace(0.0, 1.0, new_len, endpoint=False)
    return np.interp(new_x, old_x, audio).astype(np.float32)


def main():
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(PARQUET_PATH)
    print("Columns:", table.column_names, "Rows:", table.num_rows)

    rows = table.to_pylist()
    cs_candidates = []
    for i, r in enumerate(rows):
        text = str(r.get("transcription", "") or r.get("text", "")).strip()
        lang = str(r.get("language", ""))
        dur = float(r.get("duration", 0.0) or 0.0)
        # Keep genuine ZH+EN mixed utterances
        zh_cnt = len(ZH_RE.findall(text))
        en_words = EN_RE.findall(text)
        if lang.lower() in ("mixed", "zh-en", "code-switch", "code-switching") or (zh_cnt >= 2 and len(en_words) >= 1):
            if zh_cnt >= 2 and len(en_words) >= 1:
                cs_candidates.append((i, r, text, dur, zh_cnt, en_words))

    print(f"Found {len(cs_candidates)} ZH+EN code-switching candidates")

    # Sort to prefer rich mixed sentences (not just 1 tiny word, decent duration 2s-15s)
    def score(item):
        _, _, text, dur, zh_cnt, en_words = item
        ok_dur = 1 if 1.5 <= dur <= 18.0 else 0
        return (ok_dur, min(len(en_words), 5), min(zh_cnt, 15))

    cs_candidates.sort(key=score, reverse=True)
    selected = cs_candidates[:50]
    # Restore natural index order for readability
    selected.sort(key=lambda x: x[0])

    manifest = []
    all_audio = []
    all_texts = []
    for idx, (orig_i, r, text, dur, zh_cnt, en_words) in enumerate(selected):
        audio_obj = r["audio"]
        raw_bytes = audio_obj.get("bytes")
        if raw_bytes is None:
            continue
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav16 = resample_linear(wav, sr, 16000)
        out_wav = WAV_DIR / f"ascend_{idx:03d}.wav"
        sf.write(str(out_wav), wav16, 16000, subtype="PCM_16")
        actual_dur = len(wav16) / 16000.0
        manifest.append({
            "id": f"ascend_{idx:03d}",
            "orig_row": orig_i,
            "wav_path": str(out_wav),
            "duration_s": round(actual_dur, 3),
            "language_label": str(r.get("language", "")),
            "reference": text,
            "en_words": en_words,
        })
        all_audio.append((actual_dur, wav16, text))

    manifest_path = OUT_DIR / "manifest.jsonl"
    with open(manifest_path, "w", encoding="utf-8") as f:
        for item in manifest:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Build a ~28s real code-switching audio file for Step 2 VRAM benchmark
    pause = np.zeros(int(0.25 * 16000), dtype=np.float32)
    chunks = []
    texts = []
    total_s = 0.0
    for d, w, t in all_audio:
        if total_s >= 26.0:
            break
        if total_s + d > 29.5 and total_s >= 24.0:
            continue
        chunks.append(w)
        chunks.append(pause)
        texts.append(t)
        total_s += d + 0.25

    long_wav = np.concatenate(chunks)
    if len(long_wav) > 29 * 16000:
        long_wav = long_wav[:29 * 16000]
    long_wav_path = OUT_DIR / "long_cs_28s.wav"
    sf.write(str(long_wav_path), long_wav, 16000, subtype="PCM_16")
    long_meta = {
        "wav_path": str(long_wav_path),
        "duration_s": round(len(long_wav) / 16000.0, 3),
        "num_segments": len(texts),
        "reference": " ".join(texts),
    }
    (OUT_DIR / "long_cs_28s.json").write_text(json.dumps(long_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(manifest)} probe samples to {manifest_path}")
    print(f"Saved long benchmark WAV ({long_meta['duration_s']}s) to {long_wav_path}")
    print("First 3 references:")
    for m in manifest[:3]:
        print(" ", m["id"], f"({m['duration_s']}s):", m["reference"])


if __name__ == "__main__":
    main()
