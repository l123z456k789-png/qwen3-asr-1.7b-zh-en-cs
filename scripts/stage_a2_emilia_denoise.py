"""Stage A2: Resumable base Qwen3-ASR-1.7B consensus denoising audit on Emilia-ZH and Emilia-EN train pools."""
import argparse
import json
import pathlib
import random
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from asr_eval_utils import (
    DEFAULT_MODEL_DIR,
    WORK,
    BatchedQwen3ASR,
    has_foreign_script,
    has_repeat_loop,
    levenshtein,
    load_audio_16k,
    load_jsonl,
    tokenize_chars,
    tokenize_mixed,
)
from phase1b_cpu_prepare import has_trad_or_cantonese

PREP_DIR = WORK / "prepared"
LOG_PATH = WORK / "logs" / "stage_a2_emilia.log"

ZH_IN = PREP_DIR / "emilia_zh_train.jsonl"
EN_IN = PREP_DIR / "emilia_en_train.jsonl"
ZH_CACHE = PREP_DIR / "cache_emilia_zh_asr.jsonl"
EN_CACHE = PREP_DIR / "cache_emilia_en_asr.jsonl"
ZH_SCORED = PREP_DIR / "emilia_zh_scored.jsonl"
EN_SCORED = PREP_DIR / "emilia_en_scored.jsonl"
REPORT_JSON = PREP_DIR / "stage_a2_emilia_report.json"

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
EN_WORD_RE = re.compile(r"[A-Za-z]{2,}")


def bucket_name(err: float) -> str:
    if err == 0.0:
        return "==0"
    if err <= 0.05:
        return "(0, 0.05]"
    if err <= 0.10:
        return "(0.05, 0.10]"
    if err <= 0.15:
        return "(0.10, 0.15]"
    if err <= 0.25:
        return "(0.15, 0.25]"
    return ">0.25"


BUCKET_ORDER = ["==0", "(0, 0.05]", "(0.05, 0.10]", "(0.10, 0.15]", "(0.15, 0.25]", ">0.25"]


def score_dataset(items: list[dict], asr_map: dict[str, str], is_zh: bool, out_path: pathlib.Path):
    scored = []
    buckets = {
        b: {"count": 0, "sec": 0.0, "sanity_pass_count": 0, "sanity_pass_sec": 0.0, "digit_pass": 0, "cs_pass": 0}
        for b in BUCKET_ORDER
    }
    flag_counts = {"is_empty": 0, "has_repeat_loop": 0, "has_foreign_script": 0, "has_trad_or_cantonese": 0}

    with out_path.open("w", encoding="utf-8") as f:
        for item in items:
            emilia_text = item["text"]
            qwen_text = asr_map[item["uid"]]
            dur = float(item["duration"])

            ref_c = tokenize_chars(emilia_text)
            hyp_c = tokenize_chars(qwen_text)
            cer = levenshtein(ref_c, hyp_c) / max(1, len(ref_c))

            ref_t = tokenize_mixed(emilia_text)
            hyp_t = tokenize_mixed(qwen_text)
            mer = levenshtein(ref_t, hyp_t) / max(1, len(ref_t))

            primary_err = cer if is_zh else mer

            is_empty = not qwen_text.strip()
            rep = has_repeat_loop(qwen_text)
            foreign = has_foreign_script(qwen_text)
            trad_yue = has_trad_or_cantonese(qwen_text) if is_zh else False
            has_dig_em = any(c.isdigit() for c in emilia_text)
            has_dig_qw = any(c.isdigit() for c in qwen_text)
            is_cs = bool(CJK_RE.search(qwen_text) and EN_WORD_RE.search(qwen_text))

            if is_empty:
                flag_counts["is_empty"] += 1
            if rep:
                flag_counts["has_repeat_loop"] += 1
            if foreign:
                flag_counts["has_foreign_script"] += 1
            if trad_yue:
                flag_counts["has_trad_or_cantonese"] += 1

            sanity_pass = (not is_empty) and (not rep) and (not foreign) and (not trad_yue)
            b = bucket_name(primary_err)
            buckets[b]["count"] += 1
            buckets[b]["sec"] += dur
            if sanity_pass:
                buckets[b]["sanity_pass_count"] += 1
                buckets[b]["sanity_pass_sec"] += dur
                if has_dig_qw or has_dig_em:
                    buckets[b]["digit_pass"] += 1
                if is_cs:
                    buckets[b]["cs_pass"] += 1

            rec = dict(item)
            rec["emilia_text"] = emilia_text
            rec["qwen_text"] = qwen_text
            rec["cer"] = round(cer, 4)
            rec["mer_or_wer"] = round(mer, 4)
            rec["primary_err"] = round(primary_err, 4)
            rec["bucket"] = b
            rec["is_empty"] = is_empty
            rec["has_repeat_loop"] = rep
            rec["has_foreign_script"] = foreign
            rec["has_trad_or_cantonese"] = trad_yue
            rec["has_digit_emilia"] = has_dig_em
            rec["has_digit_qwen"] = has_dig_qw
            rec["is_code_switch"] = is_cs
            rec["sanity_pass"] = sanity_pass
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            scored.append(rec)

    rng = random.Random(42)
    low = [r for r in scored if 0.0 < r["primary_err"] <= 0.06 and r["sanity_pass"]]
    mid = [r for r in scored if 0.06 < r["primary_err"] <= 0.15 and r["sanity_pass"]]
    rng.shuffle(low)
    rng.shuffle(mid)
    diff_pairs = []
    for grp_name, pool in [("0<err<=0.06", low[:10]), ("0.06<err<=0.15", mid[:10])]:
        for r in pool:
            diff_pairs.append({
                "band": grp_name,
                "uid": r["uid"],
                "duration": r["duration"],
                "cer": r["cer"],
                "mer_or_wer": r["mer_or_wer"],
                "emilia_text": r["emilia_text"],
                "qwen_text": r["qwen_text"],
            })

    bucket_summary = {
        b: {
            "count": buckets[b]["count"],
            "hours": round(buckets[b]["sec"] / 3600.0, 3),
            "sanity_pass_count": buckets[b]["sanity_pass_count"],
            "sanity_pass_hours": round(buckets[b]["sanity_pass_sec"] / 3600.0, 3),
            "digit_sanity_pass_count": buckets[b]["digit_pass"],
            "cs_sanity_pass_count": buckets[b]["cs_pass"],
        }
        for b in BUCKET_ORDER
    }
    return {
        "total_count": len(scored),
        "total_hours": round(sum(float(r["duration"]) for r in scored) / 3600.0, 3),
        "primary_metric": "cer" if is_zh else "wer/mer",
        "flag_counts": flag_counts,
        "buckets": bucket_summary,
        "diff_pairs_20": diff_pairs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    args = parser.parse_args()

    zh_items = load_jsonl(ZH_IN)
    en_items = load_jsonl(EN_IN)
    print(f"[A2] Loaded emilia_zh={len(zh_items)}, emilia_en={len(en_items)}", flush=True)

    if not args.score_only:
        engine = BatchedQwen3ASR(args.model_dir)
        print(f"[A2] Loaded base model in {engine.load_time_s}s", flush=True)
        engine.infer_dataset_resumable(
            items=zh_items,
            load_wav_fn=lambda x: load_audio_16k(x["audio_path"]),
            out_jsonl=ZH_CACHE,
            log_path=LOG_PATH,
            language_fn=lambda x: "Chinese",
            context_fn=lambda x: "",
            label="stage_a2_emilia_zh",
            log_every=250,
        )
        engine.infer_dataset_resumable(
            items=en_items,
            load_wav_fn=lambda x: load_audio_16k(x["audio_path"]),
            out_jsonl=EN_CACHE,
            log_path=LOG_PATH,
            language_fn=lambda x: "English",
            context_fn=lambda x: "",
            label="stage_a2_emilia_en",
            log_every=250,
        )
        engine.close()

    zh_map = {r["uid"]: r["hyp"] for r in load_jsonl(ZH_CACHE)}
    en_map = {r["uid"]: r["hyp"] for r in load_jsonl(EN_CACHE)}
    assert len(zh_map) == len(zh_items), f"ZH cache incomplete: {len(zh_map)}/{len(zh_items)}"
    assert len(en_map) == len(en_items), f"EN cache incomplete: {len(en_map)}/{len(en_items)}"

    zh_rep = score_dataset(zh_items, zh_map, is_zh=True, out_path=ZH_SCORED)
    en_rep = score_dataset(en_items, en_map, is_zh=False, out_path=EN_SCORED)

    report = {"emilia_zh": zh_rep, "emilia_en": en_rep}
    REPORT_JSON.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for name, rep in [("ZH", zh_rep), ("EN", en_rep)]:
        print(f"[A2] {name} ({rep['primary_metric']}): total={rep['total_count']} ({rep['total_hours']}h) flags={rep['flag_counts']}", flush=True)
        for b, st in rep["buckets"].items():
            print(f"  {b:14s}: n={st['count']:4d} ({st['hours']:5.2f}h) pass={st['sanity_pass_count']:4d} ({st['sanity_pass_hours']:5.2f}h) dig={st['digit_sanity_pass_count']:3d} cs={st['cs_sanity_pass_count']:3d}", flush=True)
    print(f"[A2] Report saved to {REPORT_JSON}", flush=True)


if __name__ == "__main__":
    main()
