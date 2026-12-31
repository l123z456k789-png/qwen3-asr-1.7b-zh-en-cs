"""Stage A1: Resumable base Qwen3-ASR-1.7B inference + strict closed-whitelist <FIL/> slot backfill."""
import argparse
import difflib
import json
import pathlib
import random
import re
import time
import unicodedata
from collections import Counter

from asr_eval_utils import (
    DEFAULT_MODEL_DIR,
    WORK,
    BatchedQwen3ASR,
    levenshtein,
    load_audio_16k,
    load_jsonl,
)

PREP_DIR = WORK / "prepared"
LOG_PATH = WORK / "logs" / "stage_a1_fil.log"
INPUT_JSONL = PREP_DIR / "cs_train_fil_pending.jsonl"
CACHE_ASR_JSONL = PREP_DIR / "cache_cs_train_fil_asr.jsonl"
ACCEPTED_JSONL = PREP_DIR / "cs_train_fil_accepted.jsonl"
REJECTED_JSONL = PREP_DIR / "cs_train_fil_rejected.jsonl"
REPORT_JSON = PREP_DIR / "stage_a1_fil_report.json"

CN_MIX_FILLERS = {
    "呃", "嗯", "嗯哼", "啊", "额", "哦", "哎", "唉", "诶", "唔", "呵",
    "呃呃", "嗯嗯", "呃啊", "嗯啊", "uh", "um", "er", "ah", "hmm", "mm",
}
EN_FILLERS = {"uh", "um", "er", "ah", "hmm", "mm", "oh", "eh", "uhm", "呃", "嗯"}

STRIP_PUNCT_RE = re.compile(r"[\s，。？！、；：“”‘’（）【】《》—…·￥～,.?!;:\"'()\[\]{}\-—–_/]+")
MIX_ASCII_COMMA_RE = re.compile(r"(?<=[A-Za-z0-9]),(?=\s*[\u4e00-\u9fff])")
CJK_SET_RE = re.compile(r"[\u4e00-\u9fff]")


def tokenize_with_spans(text: str) -> list[tuple[str, int, int]]:
    """Tokenize into normalized (unit, orig_char_start, orig_char_end) spans."""
    spans = []
    cur_chars = []
    cur_start = None
    cur_end = None
    for idx, ch in enumerate(text):
        nch = unicodedata.normalize("NFKC", ch).lower()
        # Handle rare multi-char NFKC expansion by checking primary properties
        if len(nch) == 1 and "\u4e00" <= nch <= "\u9fff":
            if cur_chars:
                spans.append(("".join(cur_chars), cur_start, cur_end))
                cur_chars = []
                cur_start = None
            spans.append((nch, idx, idx + 1))
        elif nch and all(c.isalnum() or c == "'" for c in nch):
            if not cur_chars:
                cur_start = idx
            cur_chars.append(nch)
            cur_end = idx + 1
        else:
            if cur_chars:
                spans.append(("".join(cur_chars), cur_start, cur_end))
                cur_chars = []
                cur_start = None
    if cur_chars:
        spans.append(("".join(cur_chars), cur_start, cur_end))
    return spans


def is_cjk_char(ch: str) -> bool:
    return bool(ch) and ("\u4e00" <= ch <= "\u9fff")


def is_ascii_alnum(ch: str) -> bool:
    return bool(ch) and ch.isascii() and ch.isalnum()


def reconstruct_filled_text(parts: list[str], fillers: list[str]) -> str:
    """Insert verified fillers strictly into <FIL/> slots without altering human gold content words."""
    out = parts[0]
    for filler, nxt in zip(fillers, parts[1:]):
        left_ch = out.rstrip()[-1] if out.rstrip() else ""
        right_ch = nxt.lstrip()[0] if nxt.lstrip() else ""
        f_is_ascii = bool(re.fullmatch(r"[A-Za-z]+", filler))
        f_is_cjk = all(is_cjk_char(c) for c in filler)

        # Spacing before filler
        need_left_sp = False
        if out and not out[-1].isspace():
            if f_is_ascii and (is_ascii_alnum(left_ch) or is_cjk_char(left_ch)):
                need_left_sp = True
            elif f_is_cjk and is_ascii_alnum(left_ch):
                need_left_sp = True
        if need_left_sp:
            out += " "
        out += filler

        # Spacing after filler
        if nxt and not nxt[0].isspace():
            if f_is_ascii and (is_ascii_alnum(right_ch) or is_cjk_char(right_ch)):
                out += " "
            elif f_is_cjk and is_ascii_alnum(right_ch):
                out += " "
        out += nxt

    # Minimal punctuation/space hygiene only (never change words)
    out = MIX_ASCII_COMMA_RE.sub("，", out)
    out = re.sub(r"\s+([，。？！：；、])", r"\1", out)
    out = re.sub(r"([，。？！：；、])\s+", r"\1", out)
    out = re.sub(r"，{2,}", "，", out)
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    return out


def align_one(item: dict, asr_text: str) -> tuple[bool, dict]:
    orig = item["text"]
    tag = item["tag"]
    whitelist = EN_FILLERS if tag == "<EN>" else CN_MIX_FILLERS

    parts = orig.split("<FIL/>")
    n_slots = len(parts) - 1
    if n_slots <= 0:
        return False, {"reject_reason": "no_fil_tag", "slot_details": []}

    gold_units = []
    slot_boundaries = []
    for seg_idx, seg in enumerate(parts):
        seg_spans = tokenize_with_spans(seg)
        gold_units.extend([u for u, _, _ in seg_spans])
        if seg_idx < n_slots:
            slot_boundaries.append(len(gold_units))

    hyp_spans = tokenize_with_spans(asr_text)
    hyp_units = [u for u, _, _ in hyp_spans]

    if not gold_units:
        return False, {"reject_reason": "empty_gold", "slot_details": []}
    if not hyp_units:
        return False, {"reject_reason": "empty_asr", "slot_details": []}

    align_mer = levenshtein(gold_units, hyp_units) / max(1, len(gold_units))
    if align_mer > 0.35:
        return False, {
            "reject_reason": "high_mer",
            "align_mer": round(align_mer, 4),
            "slot_details": [],
        }

    sm = difflib.SequenceMatcher(None, gold_units, hyp_units, autojunk=False)
    gold_to_hyp = {}
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            gold_to_hyp[blk.a + k] = blk.b + k

    fillers = []
    slot_details = []
    for s_idx, b in enumerate(slot_boundaries):
        if b == 0:
            c_l = 0
            m_l = -1
            d_l = 0
        else:
            m_l = None
            d_l = None
            for back in range(1, 4):
                gi = b - back
                if gi < 0:
                    break
                if gi in gold_to_hyp:
                    m_l = gold_to_hyp[gi]
                    d_l = back
                    break
            if m_l is None:
                return False, {
                    "reject_reason": "anchor_fail",
                    "align_mer": round(align_mer, 4),
                    "slot_details": slot_details + [{"slot": s_idx, "reason": "left_anchor_missing"}],
                }
            c_l = hyp_spans[m_l][2]

        if b == len(gold_units):
            c_r = len(asr_text)
            m_r = len(hyp_units)
            d_r = 0
        else:
            m_r = None
            d_r = None
            for fwd in range(0, 3):
                gi = b + fwd
                if gi >= len(gold_units):
                    break
                if gi in gold_to_hyp:
                    m_r = gold_to_hyp[gi]
                    d_r = fwd + 1
                    break
            if m_r is None:
                return False, {
                    "reject_reason": "anchor_fail",
                    "align_mer": round(align_mer, 4),
                    "slot_details": slot_details + [{"slot": s_idx, "reason": "right_anchor_missing"}],
                }
            c_r = hyp_spans[m_r][1]

        if m_l >= m_r or c_l > c_r:
            return False, {
                "reject_reason": "anchor_fail",
                "align_mer": round(align_mer, 4),
                "slot_details": slot_details + [{"slot": s_idx, "reason": "inverted_anchors", "m_l": m_l, "m_r": m_r}],
            }

        raw_span = asr_text[c_l:c_r]
        cand = STRIP_PUNCT_RE.sub("", raw_span).strip()
        if not cand:
            return False, {
                "reject_reason": "empty_slot",
                "align_mer": round(align_mer, 4),
                "slot_details": slot_details + [{"slot": s_idx, "raw_span": raw_span, "cand": cand}],
            }
        if cand.lower() not in whitelist:
            return False, {
                "reject_reason": "non_filler_span",
                "align_mer": round(align_mer, 4),
                "slot_details": slot_details + [{"slot": s_idx, "raw_span": raw_span, "cand": cand, "d_l": d_l, "d_r": d_r}],
            }

        fillers.append(cand)
        slot_details.append({"slot": s_idx, "cand": cand, "raw_span": raw_span, "d_l": d_l, "d_r": d_r})

    filled_text = reconstruct_filled_text(parts, fillers)
    assert "<FIL/>" not in filled_text, f"Residual <FIL/> in {item['uid']}"
    return True, {
        "filled_text": filled_text,
        "filled_slots": fillers,
        "slot_details": slot_details,
        "align_mer": round(align_mer, 4),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--align-only", action="store_true")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    args = parser.parse_args()

    items = load_jsonl(INPUT_JSONL)
    print(f"[A1] Loaded {len(items)} pending <FIL/> train rows", flush=True)

    if not args.align_only:
        engine = BatchedQwen3ASR(args.model_dir)
        print(f"[A1] Loaded base model in {engine.load_time_s}s", flush=True)
        engine.infer_dataset_resumable(
            items=items,
            load_wav_fn=lambda x: load_audio_16k(x["audio_path"]),
            out_jsonl=CACHE_ASR_JSONL,
            log_path=LOG_PATH,
            language_fn=lambda x: "English" if x["tag"] == "<EN>" else "Chinese",
            context_fn=lambda x: "",
            label="stage_a1_fil_asr",
            log_every=250,
        )
        engine.close()

    asr_rows = load_jsonl(CACHE_ASR_JSONL)
    asr_map = {r["uid"]: r["hyp"] for r in asr_rows}
    assert len(asr_map) == len(items), f"ASR cache incomplete: {len(asr_map)}/{len(items)}"

    accepted = []
    rejected = []
    by_tag = {t: {"total": 0, "total_sec": 0.0, "accepted": 0, "accepted_sec": 0.0, "rejected": 0, "rejected_sec": 0.0, "reject_reasons": Counter()} for t in ("<MIX>", "<CN>", "<EN>")}
    filler_freq = Counter()
    max_anchor_dist = Counter()

    for item in items:
        tag = item["tag"]
        dur = float(item["duration"])
        by_tag[tag]["total"] += 1
        by_tag[tag]["total_sec"] += dur
        asr_text = asr_map[item["uid"]]

        ok, info = align_one(item, asr_text)
        if ok:
            rec = dict(item)
            rec["orig_fil_text"] = item["text"]
            rec["text"] = info["filled_text"]
            rec["filled_slots"] = info["filled_slots"]
            rec["align_mer"] = info["align_mer"]
            rec["has_fil"] = False
            rec["fil_backfilled"] = True
            accepted.append(rec)

            by_tag[tag]["accepted"] += 1
            by_tag[tag]["accepted_sec"] += dur
            for fl in info["filled_slots"]:
                filler_freq[fl.lower()] += 1
            for sd in info["slot_details"]:
                max_anchor_dist[max(sd.get("d_l", 0), sd.get("d_r", 0))] += 1
        else:
            rec = dict(item)
            rec["asr_text"] = asr_text
            rec["reject_reason"] = info["reject_reason"]
            rec["align_mer"] = info.get("align_mer")
            rec["slot_details"] = info.get("slot_details", [])
            rejected.append(rec)

            by_tag[tag]["rejected"] += 1
            by_tag[tag]["rejected_sec"] += dur
            by_tag[tag]["reject_reasons"][info["reject_reason"]] += 1

    with ACCEPTED_JSONL.open("w", encoding="utf-8") as f:
        for r in accepted:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with REJECTED_JSONL.open("w", encoding="utf-8") as f:
        for r in rejected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    rng = random.Random(42)
    acc_sample_src = accepted[:]
    rej_sample_src = rejected[:]
    rng.shuffle(acc_sample_src)
    rng.shuffle(rej_sample_src)

    # Prefer showing rich <MIX> examples too (15 MIX + 10 others if available)
    acc_mix = [r for r in acc_sample_src if r["tag"] == "<MIX>"]
    acc_oth = [r for r in acc_sample_src if r["tag"] != "<MIX>"]
    acc_samples = (acc_mix[:15] + acc_oth[:10])[:25]

    rej_mix = [r for r in rej_sample_src if r["tag"] == "<MIX>"]
    rej_oth = [r for r in rej_sample_src if r["tag"] != "<MIX>"]
    rej_samples = (rej_mix[:9] + rej_oth[:6])[:15]

    summary_by_tag = {}
    for t, st in by_tag.items():
        summary_by_tag[t] = {
            "total_count": st["total"],
            "total_hours": round(st["total_sec"] / 3600.0, 3),
            "accepted_count": st["accepted"],
            "accepted_hours": round(st["accepted_sec"] / 3600.0, 3),
            "accepted_pct_count": round(100.0 * st["accepted"] / max(1, st["total"]), 2),
            "accepted_pct_hours": round(100.0 * st["accepted_sec"] / max(1e-6, st["total_sec"]), 2),
            "rejected_count": st["rejected"],
            "rejected_hours": round(st["rejected_sec"] / 3600.0, 3),
            "reject_reasons": dict(st["reject_reasons"].most_common()),
        }

    total_acc_sec = sum(float(r["duration"]) for r in accepted)
    total_rej_sec = sum(float(r["duration"]) for r in rejected)
    report = {
        "total_pending": len(items),
        "total_accepted": len(accepted),
        "total_accepted_hours": round(total_acc_sec / 3600.0, 3),
        "total_rejected": len(rejected),
        "total_rejected_hours": round(total_rej_sec / 3600.0, 3),
        "by_tag": summary_by_tag,
        "filler_freq": dict(filler_freq.most_common(30)),
        "max_anchor_dist_slots": dict(sorted(max_anchor_dist.items())),
        "sample_accepted_25": [
            {
                "uid": r["uid"],
                "tag": r["tag"],
                "duration": r["duration"],
                "orig_fil_text": r["orig_fil_text"],
                "filled_text": r["text"],
                "asr_text": asr_map[r["uid"]],
                "filled_slots": r["filled_slots"],
                "align_mer": r["align_mer"],
            }
            for r in acc_samples
        ],
        "sample_rejected_15": [
            {
                "uid": r["uid"],
                "tag": r["tag"],
                "duration": r["duration"],
                "reject_reason": r["reject_reason"],
                "orig_fil_text": r["text"],
                "asr_text": r["asr_text"],
                "align_mer": r["align_mer"],
                "slot_details": r["slot_details"],
            }
            for r in rej_samples
        ],
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[A1] DONE accepted={len(accepted)} ({report['total_accepted_hours']}h) rejected={len(rejected)} ({report['total_rejected_hours']}h)", flush=True)
    for t, st in summary_by_tag.items():
        print(f"  {t}: {st['accepted_count']}/{st['total_count']} ({st['accepted_pct_count']}%, {st['accepted_hours']}h/{st['total_hours']}h) rejects={st['reject_reasons']}", flush=True)
    print(f"  Top fillers: {filler_freq.most_common(12)}", flush=True)
    print(f"  Report saved to {REPORT_JSON}", flush=True)


if __name__ == "__main__":
    main()
