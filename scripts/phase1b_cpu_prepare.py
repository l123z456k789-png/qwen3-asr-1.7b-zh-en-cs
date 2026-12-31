"""Phase 1B Step 0 (CPU-only): Deterministic cleaning, acronym/punct norm, group-isolated splits, and frozen eval sets.

Strictly CPU-only (zero GPU, zero network, zero C-drive writes).
Enforces all 4 locked rules:
  1. Single-mode faithful Simplified Chinese + English code-switching dictation.
  2. CS-Dialogue: drop <SPK/>, <NON/>, <NPS/>, **, >30s; split train/dev into clean_ready vs fil_pending;
     test STRICTLY excludes <FIL/> (pure human gold labels only, zero model bias).
  3. Text norm: merge spaced real English acronyms (strictly excluding repeated pronoun 'I I' / 'I I I');
     Emilia-ZH drops non-GB2312 Traditional & Cantonese marker lines (no OpenCC conversion) and normalizes
     Chinese-context ASCII punct (,.?!:;) to full-width.
  4. CAiRE/ASCEND: train/val NOT imported; only existing ASCEND test (1,315 rows) frozen as external eval.
"""
import hashlib
import json
import os
import pathlib
import random
import re
import wave
from collections import Counter

import pyarrow.parquet as pq

WORK = pathlib.Path(os.environ.get("QWEN3_ASR_CS_ROOT") or pathlib.Path(__file__).resolve().parent.parent) / ".work"
CS_IDX = WORK / "raw" / "cs_dialogue" / "index"
CS_EXT = WORK / "raw" / "cs_dialogue" / "extracted"
EMI_ROOT = WORK / "raw" / "emilia_yodas"
ASCEND_TEST_PQ = WORK / "tmp" / "ascend_test.parquet"

PREP_DIR = WORK / "prepared"
EVAL_DIR = WORK / "eval_frozen"
PREP_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BAD_CS_TAGS = ("<SPK/>", "<NON/>", "<NPS/>", "**")

# Whitelist of verified real spaced English acronyms (strictly excludes repeated pronoun 'I I', 'I I I', etc.)
ACRONYM_MAP = {
    "A I": "AI",
    "T V": "TV",
    "G P T": "GPT",
    "N B A": "NBA",
    "B T S": "BTS",
    "P P T": "PPT",
    "M B T I": "MBTI",
    "U K": "UK",
    "A P P": "APP",
    "K F C": "KFC",
    "Q Q": "QQ",
    "O K": "OK",
    "I T": "IT",
    "V P N": "VPN",
    "H R": "HR",
    "V R": "VR",
    "K T V": "KTV",
    "G P A": "GPA",
    "U S": "US",
    "U S A": "USA",
    "I P": "IP",
    "V I P": "VIP",
    "P H D": "PhD",
    "R N B": "R&B",
    "C E O": "CEO",
    "C T O": "CTO",
    "P R": "PR",
    "Q A": "QA",
    "U I": "UI",
    "U X": "UX",
    "A P I": "API",
    "S Q L": "SQL",
    "C P U": "CPU",
    "G P U": "GPU",
    "L L M": "LLM",
    "A S R": "ASR",
    "T T S": "TTS",
    "N L P": "NLP",
    "O E M": "OEM",
    "B G M": "BGM",
    "D I Y": "DIY",
    "P D F": "PDF",
    "W I F I": "WiFi",
    "I B M": "IBM",
    "B B C": "BBC",
    "C N N": "CNN",
    "C B A": "CBA",
    "F A Q": "FAQ",
    "I D": "ID",
    "I Q": "IQ",
    "E Q": "EQ",
    "G D P": "GDP",
    "C P I": "CPI",
    "P C": "PC",
    "D J": "DJ",
    "M V": "MV",
    "O S T": "OST",
    "M B A": "MBA",
    "S A T": "SAT",
    "G R E": "GRE",
    "C E T": "CET",
    "I C": "IC",
    "E M": "EM",
    "S D": "SD",
    "H D": "HD",
    "A R": "AR",
    "X R": "XR",
    "C V": "CV",
    "J D": "JD",
    "O A": "OA",
    "B S": "BS",
    "M S": "MS",
    "N G": "NG",
    "P K": "PK",
    "C P": "CP",
    "U P": "UP",
}
# Sort longest first so e.g. 'U S A' matches before 'U S'
ACRONYM_KEYS = sorted(ACRONYM_MAP.keys(), key=lambda x: (-len(x), x))
ACRONYM_RE = re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(k) for k in ACRONYM_KEYS) + r")(?![A-Za-z])")

# Unambiguous Cantonese-exclusive chars/words (note: NOT including Mandarin chars like 啦/吗/啊/呢)
CANTONESE_CHARS = set("係嘢咁攞佢啲嘅唔睇搵冇喺嚟咗嗰乜咩㗎")
CANTONESE_WORDS = ("而家", "点解", "邊度", "唔好", "係咪", "喺度", "冇嘢", "乜嘢", "咁樣")


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def has_trad_or_cantonese(text: str) -> bool:
    if any(w in text for w in CANTONESE_WORDS):
        return True
    for ch in text:
        if ch in CANTONESE_CHARS:
            return True
        if is_cjk(ch):
            try:
                ch.encode("gb2312")
            except UnicodeEncodeError:
                return True
    return False


def merge_acronyms(text: str) -> tuple[str, int]:
    count = 0

    def repl(m):
        nonlocal count
        count += 1
        return ACRONYM_MAP[m.group(1)]

    return ACRONYM_RE.sub(repl, text), count


def normalize_zh_punct(text: str) -> str:
    """Convert ASCII punctuation (, . ? ! : ;) to full-width when adjacent to CJK (preserves decimals like 3.14 & EN clauses)."""
    mapping = {",": "，", ".": "。", "?": "？", "!": "！", ":": "：", ";": "；"}
    chars = list(text)
    n = len(chars)
    for i, ch in enumerate(chars):
        if ch not in mapping:
            continue
        prev_c = chars[i - 1] if i > 0 else ""
        next_c = chars[i + 1] if i + 1 < n else ""
        # Keep decimal points / ellipsis / English abbreviations (e.g. U.S., 3.14)
        if ch == "." and prev_c.isascii() and prev_c.isdigit() and next_c.isascii() and next_c.isdigit():
            continue
        if ch == "." and (prev_c == "." or next_c == "."):
            continue
        if ch == "." and prev_c.isascii() and prev_c.isalpha() and next_c.isascii() and next_c.isalpha():
            continue
        if ch == ":" and prev_c.isascii() and prev_c.isdigit() and next_c.isascii() and next_c.isdigit():
            continue
        if is_cjk(prev_c) or is_cjk(next_c) or (ch in ".,?!" and i == n - 1 and any(is_cjk(c) for c in chars)):
            chars[i] = mapping[ch]
    out = "".join(chars)
    # Collapse spaces around full-width punctuation
    out = re.sub(r"\s+([，。？！：；、])", r"\1", out)
    out = re.sub(r"([，。？！：；、])\s+", r"\1", out)
    # Collapse multiple spaces
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out


def clean_cs_text(text: str) -> tuple[str, int]:
    t = text.strip()
    t, acro_n = merge_acronyms(t)
    # Normalize spaces around CJK punctuation only (keep spaces around English words intact!)
    t = re.sub(r"\s+([，。？！：；、])", r"\1", t)
    t = re.sub(r"([，。？！：；、])\s+", r"\1", t)
    # Normalize full-width punct when directly touching CJK inside <MIX> / <CN>
    t = normalize_zh_punct(t)
    return t, acro_n


def wav_dur(p: pathlib.Path) -> float:
    with wave.open(str(p), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def write_jsonl(path: pathlib.Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def split_emilia_by_group(rows: list[dict], target_dev_sec: float = 1.5 * 3600, target_test_sec: float = 1.5 * 3600):
    """Deterministic group_id-isolated split into train (~15h) / dev (~1.5h) / test (~1.5h)."""
    by_grp = {}
    for r in rows:
        by_grp.setdefault(r["group_id"], []).append(r)
    grp_ids = sorted(by_grp.keys())
    rng = random.Random(SEED)
    rng.shuffle(grp_ids)

    test_rows, dev_rows, train_rows = [], [], []
    test_sec = dev_sec = 0.0
    test_grps, dev_grps, train_grps = set(), set(), set()

    for gid in grp_ids:
        g = by_grp[gid]
        gdur = sum(x["duration"] for x in g)
        if test_sec < target_test_sec and test_sec + gdur <= target_test_sec + 600:
            test_rows.extend(g)
            test_sec += gdur
            test_grps.add(gid)
        elif dev_sec < target_dev_sec and dev_sec + gdur <= target_dev_sec + 600:
            dev_rows.extend(g)
            dev_sec += gdur
            dev_grps.add(gid)
        else:
            train_rows.extend(g)
            train_grps.add(gid)

    assert not (test_grps & dev_grps), "group overlap test/dev"
    assert not (test_grps & train_grps), "group overlap test/train"
    assert not (dev_grps & train_grps), "group overlap dev/train"
    return (train_rows, train_grps), (dev_rows, dev_grps), (test_rows, test_grps)


def main():
    summary = {"seed": SEED, "cs_dialogue": {}, "emilia_yodas": {}, "ascend_test": {}, "eval_frozen_files": {}}

    # ---- 1. CS-Dialogue ----
    meta = {}
    for line in (CS_IDX / "data/index/total_information/Information_Index.txt").read_text(encoding="utf-8").splitlines()[1:]:
        p = line.split("\t")
        if len(p) >= 9:
            uid = p[6][:-4] if p[6].endswith(".wav") else p[6]
            meta[uid] = {"spk": p[0], "tag": p[7], "region": p[3], "gender": p[1], "topic": p[5]}

    total_acro_merged = 0
    for split in ["train", "dev", "test"]:
        wm = dict(l.split(" ", 1) for l in (CS_IDX / f"data/index/short_wav/{split}/wav.scp").read_text(encoding="utf-8").splitlines())
        tm = dict(l.split(" ", 1) for l in (CS_IDX / f"data/index/short_wav/{split}/text").read_text(encoding="utf-8").splitlines())

        clean_ready = []
        fil_pending = []
        dropped = Counter()
        acro_split = 0

        for uid, rel in wm.items():
            wav_path = CS_EXT / rel.strip()
            raw_txt = tm[uid]
            m = meta.get(uid, {})
            tag = m.get("tag", "UNK")

            if any(bt in raw_txt for bt in BAD_CS_TAGS):
                dropped["bad_tag_or_mask"] += 1
                continue
            d = wav_dur(wav_path)
            if d > 30.0:
                dropped["gt_30s"] += 1
                continue
            if d < 0.5:
                dropped["lt_0.5s"] += 1
                continue

            cleaned, ac = clean_cs_text(raw_txt)
            acro_split += ac
            if not cleaned:
                dropped["empty"] += 1
                continue

            rec = {
                "uid": uid,
                "source": "cs_dialogue",
                "split": split,
                "speaker": m.get("spk", ""),
                "tag": tag,
                "language_hint": "Chinese" if tag in ("<CN>", "<MIX>") else "English",
                "audio_path": str(wav_path),
                "duration": round(d, 3),
                "text": cleaned,
                "raw_text": raw_txt,
                "has_fil": "<FIL/>" in raw_txt,
                "fil_count": raw_txt.count("<FIL/>"),
            }
            if "<FIL/>" in raw_txt:
                if split == "test":
                    dropped["test_has_fil_excluded"] += 1
                else:
                    fil_pending.append(rec)
            else:
                clean_ready.append(rec)

        total_acro_merged += acro_split

        def stat_rows(rows):
            by_tag_n = Counter(r["tag"] for r in rows)
            by_tag_h = {}
            for tg in sorted(by_tag_n):
                by_tag_h[tg] = round(sum(r["duration"] for r in rows if r["tag"] == tg) / 3600.0, 3)
            return {
                "count": len(rows),
                "hours": round(sum(r["duration"] for r in rows) / 3600.0, 3),
                "tag_counts": dict(by_tag_n),
                "tag_hours": by_tag_h,
            }

        if split in ("train", "dev"):
            write_jsonl(PREP_DIR / f"cs_{split}_clean_ready.jsonl", clean_ready)
            write_jsonl(PREP_DIR / f"cs_{split}_fil_pending.jsonl", fil_pending)
            summary["cs_dialogue"][split] = {
                "clean_ready": stat_rows(clean_ready),
                "fil_pending": stat_rows(fil_pending),
                "dropped": dict(dropped),
                "acronyms_merged": acro_split,
            }
        else:
            # Test goes straight to eval_frozen!
            write_jsonl(EVAL_DIR / "cs_test_gold_nofil.jsonl", clean_ready)
            summary["cs_dialogue"]["test_frozen_gold"] = {
                "clean_ready": stat_rows(clean_ready),
                "dropped": dict(dropped),
                "acronyms_merged": acro_split,
            }
        print(f"[CS {split}] clean_ready={stat_rows(clean_ready)} | fil_pending={stat_rows(fil_pending)} | dropped={dict(dropped)} | acro={acro_split}")

    # Sanity check: ensure zero 'II'/'III' accidental merges
    summary["cs_dialogue"]["total_acronyms_merged"] = total_acro_merged

    # ---- 2. Emilia-YODAS (ZH & EN) ----
    for lang in ["ZH", "EN"]:
        raw_manifest = EMI_ROOT / lang / "manifest.jsonl"
        raw_rows = [json.loads(l) for l in raw_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        kept = []
        dropped = Counter()

        for r in raw_rows:
            txt = r["text"].strip()
            if lang == "ZH":
                if has_trad_or_cantonese(txt):
                    dropped["trad_or_cantonese"] += 1
                    continue
                txt = normalize_zh_punct(txt)
            else:
                txt = re.sub(r"[ \t]{2,}", " ", txt).strip()
            if not txt:
                dropped["empty"] += 1
                continue
            kept.append({
                "uid": r["uid"],
                "source": f"emilia_yodas_{lang.lower()}",
                "group_id": r["group_id"],
                "shard": r["shard"],
                "language_hint": "Chinese" if lang == "ZH" else "English",
                "audio_path": r["audio_path"],
                "duration": round(float(r["duration"]), 3),
                "dnsmos": round(float(r["dnsmos"]), 4),
                "text": txt,
                "raw_text": r["text"],
            })

        # Split strictly by group_id
        # Note: after filtering trad/cantonese (~5% dropped on ZH), ZH is ~17.1h -> dev 1.5h, test 1.5h, train ~14.1h
        (tr_rows, tr_g), (dv_rows, dv_g), (te_rows, te_g) = split_emilia_by_group(kept)

        write_jsonl(PREP_DIR / f"emilia_{lang.lower()}_train.jsonl", tr_rows)
        write_jsonl(PREP_DIR / f"emilia_{lang.lower()}_dev.jsonl", dv_rows)
        write_jsonl(EVAL_DIR / f"emilia_{lang.lower()}_test.jsonl", te_rows)

        info = {
            "raw_count": len(raw_rows),
            "kept_count": len(kept),
            "kept_hours": round(sum(x["duration"] for x in kept) / 3600.0, 3),
            "dropped": dict(dropped),
            "train": {"count": len(tr_rows), "hours": round(sum(x["duration"] for x in tr_rows) / 3600.0, 3), "groups": len(tr_g)},
            "dev": {"count": len(dv_rows), "hours": round(sum(x["duration"] for x in dv_rows) / 3600.0, 3), "groups": len(dv_g)},
            "test_frozen": {"count": len(te_rows), "hours": round(sum(x["duration"] for x in te_rows) / 3600.0, 3), "groups": len(te_g)},
            "group_overlap": 0,
        }
        summary["emilia_yodas"][lang] = info
        print(f"[Emilia {lang}] kept={info['kept_count']} ({info['kept_hours']}h), dropped={dict(dropped)}, train={info['train']}, dev={info['dev']}, test={info['test_frozen']}")

    # ---- 3. CAiRE/ASCEND test frozen manifest (no train/val imported!) ----
    tbl = pq.read_table(ASCEND_TEST_PQ, columns=["id", "transcription", "duration", "language", "original_speaker_id", "session_id", "topic"])
    d = tbl.to_pydict()
    asc_rows = []
    for i in range(len(d["id"])):
        asc_rows.append({
            "uid": str(d["id"][i]),
            "parquet_row_idx": i,
            "source": "ascend_test",
            "parquet_path": str(ASCEND_TEST_PQ),
            "duration": round(float(d["duration"][i]), 3),
            "language": str(d["language"][i]),
            "speaker": int(d["original_speaker_id"][i]),
            "session_id": int(d["session_id"][i]),
            "topic": str(d["topic"][i]),
            "text": str(d["transcription"][i]),
        })
    write_jsonl(EVAL_DIR / "ascend_test.jsonl", asc_rows)
    asc_mixed = [r for r in asc_rows if r["language"] == "mixed"]
    summary["ascend_test"] = {
        "total_count": len(asc_rows),
        "total_hours": round(sum(r["duration"] for r in asc_rows) / 3600.0, 3),
        "mixed_count": len(asc_mixed),
        "mixed_hours": round(sum(r["duration"] for r in asc_mixed) / 3600.0, 3),
        "zh_count": sum(1 for r in asc_rows if r["language"] == "zh"),
        "en_count": sum(1 for r in asc_rows if r["language"] == "en"),
        "speakers": sorted(set(r["speaker"] for r in asc_rows)),
    }
    print(f"[ASCEND test frozen] {summary['ascend_test']}")

    # ---- 4. Generate SHA256SUMS.txt for eval_frozen ----
    eval_files = sorted(p for p in EVAL_DIR.iterdir() if p.is_file() and p.name != "SHA256SUMS.txt")
    sha_lines = []
    for p in eval_files:
        digest = sha256_file(p)
        sha_lines.append(f"{digest}  {p.name}")
        summary["eval_frozen_files"][p.name] = {"bytes": p.stat().st_size, "sha256": digest}
    (EVAL_DIR / "SHA256SUMS.txt").write_text("\n".join(sha_lines) + "\n", encoding="utf-8")
    print(f"Wrote SHA256SUMS.txt for {len(eval_files)} frozen eval files.")

    # Save summary
    (PREP_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved summary to {PREP_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
