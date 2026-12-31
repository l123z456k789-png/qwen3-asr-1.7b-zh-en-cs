"""Stage B1: Build balanced, text-hygienic Run 1 train/val datasets + train-only hotword glossary."""
import json
import os
import pathlib
import random
import re
from collections import Counter, defaultdict

from asr_eval_utils import EVAL_FROZEN_DIR, WORK, load_jsonl, verify_eval_frozen_sha256

PREP_DIR = WORK / "prepared"
SEED = 42

TRAIN_OUT = PREP_DIR / "train_run1.jsonl"
VAL_LOSS_OUT = PREP_DIR / "val_loss_run1.jsonl"
VAL_DECODE_OUT = PREP_DIR / "val_decode_fast.jsonl"
GLOSSARY_OUT = PREP_DIR / "hotword_glossary.json"
SUMMARY_OUT = PREP_DIR / "stage_b1_dataset_summary.json"

EXTRA_ACRONYMS = {
    "U C L A": "UCLA",
    "U C L": "UCL",
    "M I T": "MIT",
}
EXTRA_ACR_RE = re.compile(
    r"(?<![A-Za-z])(" + "|".join(re.escape(k) for k in sorted(EXTRA_ACRONYMS.keys(), key=len, reverse=True)) + r")(?![A-Za-z])"
)
MIX_ASCII_COMMA_RE = re.compile(r"(?<=[A-Za-z0-9]),(?=\s*[\u4e00-\u9fff])")
CJK_SPACE_CJK_RE = re.compile(r"([\u4e00-\u9fff])[ \t]+([\u4e00-\u9fff])")
BAD_TAG_RE = re.compile(r"<FIL/>|<SPK/>|<NON/>|<NPS/>|\*\*")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
EN_WORD_RE = re.compile(r"[A-Za-z]{4,}")
CN_TERM_RE = re.compile(r"[\u4e00-\u9fff]{2,4}")

EN_STOPWORDS = {
    "that", "this", "with", "from", "have", "were", "been", "they", "them", "their",
    "what", "when", "where", "which", "would", "could", "should", "about", "there",
    "here", "just", "like", "know", "think", "really", "very", "more", "some", "also",
    "into", "than", "then", "will", "your", "only", "because", "yeah", "okay", "well",
    "want", "going", "actually", "maybe", "doing", "does", "done", "even", "much", "many",
    "good", "time", "make", "take", "need", "feel", "mean", "said", "says", "something",
    "other", "people", "things", "thing", "first", "right", "always", "never", "still",
    "over", "after", "before", "being", "through", "between", "while", "these", "those",
    "every", "such", "same", "back", "down", "around", "again", "both", "each", "most",
    "little", "great", "kind", "sure", "pretty", "quite", "used", "using", "come", "came",
}
CN_SKIP_WORDS = {
    "就是", "然后", "那个", "这个", "我觉得", "其实", "因为", "所以", "但是", "还是",
    "可以", "没有", "不是", "如果", "时候", "现在", "我们", "你们", "他们", "什么",
    "怎么", "这样", "那样", "比较", "非常", "特别", "感觉", "知道", "应该", "可能",
    "自己", "一个", "一些", "一点", "的话", "对吧", "是吧", "哈哈", "嗯嗯", "呃呃",
}


def polish_cs_text(text: str) -> str:
    t = text.strip()
    t = EXTRA_ACR_RE.sub(lambda m: EXTRA_ACRONYMS[m.group(1)], t)
    t = MIX_ASCII_COMMA_RE.sub("，", t)
    while True:
        nt = CJK_SPACE_CJK_RE.sub(r"\1\2", t)
        if nt == t:
            break
        t = nt
    t = re.sub(r"\s+([，。？！：；、])", r"\1", t)
    t = re.sub(r"([，。？！：；、])\s+", r"\1", t)
    t = re.sub(r"，{2,}", "，", t)
    t = re.sub(r"[ \t]{2,}", " ", t).strip()
    return t


def polish_emilia_en_text(text: str) -> str:
    t = text.replace("«", '"').replace("»", '"')
    t = re.sub(r"[ \t]{2,}", " ", t).strip()
    return t


def assign_target_lang(text: str) -> str:
    return "Chinese" if CJK_RE.search(text) else "English"


def norm_path(p: str | None) -> str:
    return os.path.normcase(os.path.normpath(p)) if p else ""


def round_robin_by_group(rows: list[dict], target_n: int, rng: random.Random) -> list[dict]:
    if target_n <= 0 or not rows:
        return []
    by_grp = defaultdict(list)
    for r in rows:
        by_grp[r["group_id"]].append(r)
    gids = sorted(by_grp.keys())
    rng.shuffle(gids)
    for g in gids:
        rng.shuffle(by_grp[g])
    picked = []
    idx = 0
    while len(picked) < target_n:
        progressed = False
        for g in gids:
            if idx < len(by_grp[g]):
                picked.append(by_grp[g][idx])
                progressed = True
                if len(picked) >= target_n:
                    break
        if not progressed:
            break
        idx += 1
    return picked


def make_record(r: dict, bucket: str, text: str) -> dict:
    return {
        "uid": r["uid"],
        "bucket": bucket,
        "source": r["source"],
        "tag": r.get("tag"),
        "speaker": r.get("speaker"),
        "group_id": r.get("group_id"),
        "audio_path": r["audio_path"],
        "duration": round(float(r["duration"]), 4),
        "text": text,
        "target_lang": assign_target_lang(text),
        "has_digit": any(c.isdigit() for c in text),
        "fil_backfilled": bool(r.get("fil_backfilled", False)),
    }


def write_jsonl(path: pathlib.Path, rows: list[dict]):
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def summarize_rows(rows: list[dict]) -> dict:
    by_bucket = defaultdict(lambda: {"count": 0, "sec": 0.0, "digits": 0, "lang_zh": 0, "lang_en": 0})
    for r in rows:
        st = by_bucket[r["bucket"]]
        st["count"] += 1
        st["sec"] += float(r["duration"])
        if r["has_digit"]:
            st["digits"] += 1
        if r["target_lang"] == "Chinese":
            st["lang_zh"] += 1
        else:
            st["lang_en"] += 1
    total_sec = sum(float(r["duration"]) for r in rows)
    return {
        "total_count": len(rows),
        "total_hours": round(total_sec / 3600.0, 3),
        "total_digits": sum(1 for r in rows if r["has_digit"]),
        "target_lang_zh": sum(1 for r in rows if r["target_lang"] == "Chinese"),
        "target_lang_en": sum(1 for r in rows if r["target_lang"] == "English"),
        "by_bucket": {
            b: {
                "count": st["count"],
                "hours": round(st["sec"] / 3600.0, 3),
                "hour_pct": round(100.0 * st["sec"] / max(1e-6, total_sec), 2),
                "digits": st["digits"],
                "target_zh": st["lang_zh"],
                "target_en": st["lang_en"],
            }
            for b, st in sorted(by_bucket.items())
        },
    }


def assert_clean_and_no_leak(name: str, rows: list[dict], frozen_sets: dict):
    seen_uid = set()
    for r in rows:
        assert r["uid"] not in seen_uid, f"Duplicate uid in {name}: {r['uid']}"
        seen_uid.add(r["uid"])
        assert not str(r["source"]).lower().startswith("ascend"), f"ASCEND leaked into {name}: {r['uid']}"
        assert not BAD_TAG_RE.search(r["text"]), f"Residual bad tag in {name}/{r['uid']}: {r['text']}"
        assert r["text"].strip(), f"Empty text in {name}/{r['uid']}"
        dur = float(r["duration"])
        assert 0.3 <= dur <= 30.05, f"Out-of-range duration {dur} in {name}/{r['uid']}"
        ap = pathlib.Path(r["audio_path"])
        assert ap.exists(), f"Missing audio file in {name}/{r['uid']}: {ap}"
        np_ap = norm_path(r["audio_path"])

        if r["source"] == "cs_dialogue":
            assert r["speaker"] not in frozen_sets["cs_spks"], f"CS speaker leak in {name}: {r['speaker']}"
            assert r["uid"] not in frozen_sets["cs_uids"], f"CS uid leak in {name}: {r['uid']}"
            assert np_ap not in frozen_sets["cs_paths"], f"CS path leak in {name}: {ap}"
        elif r["source"] == "emilia_yodas_zh":
            assert r["group_id"] not in frozen_sets["ez_grps"], f"EZ group leak in {name}: {r['group_id']}"
            assert r["uid"] not in frozen_sets["ez_uids"], f"EZ uid leak in {name}: {r['uid']}"
            assert np_ap not in frozen_sets["ez_paths"], f"EZ path leak in {name}: {ap}"
        elif r["source"] == "emilia_yodas_en":
            assert r["group_id"] not in frozen_sets["ee_grps"], f"EE group leak in {name}: {r['group_id']}"
            assert r["uid"] not in frozen_sets["ee_uids"], f"EE uid leak in {name}: {r['uid']}"
            assert np_ap not in frozen_sets["ee_paths"], f"EE path leak in {name}: {ap}"


def main():
    verify_eval_frozen_sha256(EVAL_FROZEN_DIR)
    rng = random.Random(SEED)

    # Load frozen eval keys solely for leak-guard assertions
    cs_test = load_jsonl(EVAL_FROZEN_DIR / "cs_test_gold_nofil.jsonl")
    ez_test = load_jsonl(EVAL_FROZEN_DIR / "emilia_zh_test.jsonl")
    ee_test = load_jsonl(EVAL_FROZEN_DIR / "emilia_en_test.jsonl")
    frozen_sets = {
        "cs_spks": {r["speaker"] for r in cs_test},
        "cs_uids": {r["uid"] for r in cs_test},
        "cs_paths": {norm_path(r.get("audio_path")) for r in cs_test},
        "ez_grps": {r["group_id"] for r in ez_test},
        "ez_uids": {r["uid"] for r in ez_test},
        "ez_paths": {norm_path(r.get("audio_path")) for r in ez_test},
        "ee_grps": {r["group_id"] for r in ee_test},
        "ee_uids": {r["uid"] for r in ee_test},
        "ee_paths": {norm_path(r.get("audio_path")) for r in ee_test},
    }

    # Load prepared train pools
    cs_clean = load_jsonl(PREP_DIR / "cs_train_clean_ready.jsonl")
    cs_fil = load_jsonl(PREP_DIR / "cs_train_fil_accepted.jsonl")
    ez_scored = load_jsonl(PREP_DIR / "emilia_zh_scored.jsonl")
    ee_scored = load_jsonl(PREP_DIR / "emilia_en_scored.jsonl")

    train_rows = []

    # 1. CS-Dialogue <MIX> (100%)
    for r in cs_clean:
        if r["tag"] == "<MIX>":
            train_rows.append(make_record(r, "cs_mix_clean", polish_cs_text(r["text"])))
    for r in cs_fil:
        if r["tag"] == "<MIX>":
            train_rows.append(make_record(r, "cs_mix_fil", polish_cs_text(r["text"])))

    # 2. CS-Dialogue <CN> (length-balanced)
    cn_fil = [r for r in cs_fil if r["tag"] == "<CN>"]
    cn_cl_long = [r for r in cs_clean if r["tag"] == "<CN>" and float(r["duration"]) >= 2.5]
    cn_cl_short = [r for r in cs_clean if r["tag"] == "<CN>" and float(r["duration"]) < 2.5]
    rng.shuffle(cn_fil)
    rng.shuffle(cn_cl_long)
    rng.shuffle(cn_cl_short)
    for r in cn_fil[:1200]:
        train_rows.append(make_record(r, "cs_cn_fil", polish_cs_text(r["text"])))
    for r in cn_cl_long[:1200]:
        train_rows.append(make_record(r, "cs_cn_clean", polish_cs_text(r["text"])))
    for r in cn_cl_short[:400]:
        train_rows.append(make_record(r, "cs_cn_clean", polish_cs_text(r["text"])))

    # 3. CS-Dialogue <EN>
    en_fil = [r for r in cs_fil if r["tag"] == "<EN>"]
    en_cl_long = [r for r in cs_clean if r["tag"] == "<EN>" and float(r["duration"]) >= 2.5]
    en_cl_short = [r for r in cs_clean if r["tag"] == "<EN>" and float(r["duration"]) < 2.5]
    rng.shuffle(en_cl_long)
    rng.shuffle(en_cl_short)
    for r in en_fil:
        train_rows.append(make_record(r, "cs_en_fil", polish_cs_text(r["text"])))
    for r in en_cl_long[:1000]:
        train_rows.append(make_record(r, "cs_en_clean", polish_cs_text(r["text"])))
    for r in en_cl_short[:250]:
        train_rows.append(make_record(r, "cs_en_clean", polish_cs_text(r["text"])))

    # 4. Emilia-ZH Self-Replay (qwen_text, sanity_pass & cer <= 0.12)
    ez_elig = [r for r in ez_scored if r["sanity_pass"] and float(r["cer"]) <= 0.12]
    ez_must = [r for r in ez_elig if r["is_code_switch"] or r["has_digit_qwen"] or r["has_digit_emilia"]]
    ez_must_uids = {r["uid"] for r in ez_must}
    ez_rest = [r for r in ez_elig if r["uid"] not in ez_must_uids]
    ez_picked = list(ez_must) + round_robin_by_group(ez_rest, max(0, 1600 - len(ez_must)), rng)
    for r in ez_picked:
        txt = r["qwen_text"].strip()
        train_rows.append(make_record(r, "emilia_zh_replay", txt))

    # 5. Emilia-EN Replay (emilia_text, sanity_pass & primary_err <= 0.05 & not ending with ',')
    ee_elig = [
        r for r in ee_scored
        if r["sanity_pass"] and float(r["primary_err"]) <= 0.05 and not r["emilia_text"].rstrip().endswith(",")
    ]
    ee_must = [r for r in ee_elig if r["has_digit_emilia"]]
    ee_must_uids = {r["uid"] for r in ee_must}
    ee_rest = [r for r in ee_elig if r["uid"] not in ee_must_uids]
    ee_picked = list(ee_must) + round_robin_by_group(ee_rest, max(0, 1300 - len(ee_must)), rng)
    for r in ee_picked:
        txt = polish_emilia_en_text(r["emilia_text"])
        train_rows.append(make_record(r, "emilia_en_replay", txt))

    # Check if any residual tags slipped through (e.g. in rare qwen_text) — filter strictly
    train_rows = [r for r in train_rows if not BAD_TAG_RE.search(r["text"]) and r["text"].strip()]
    rng.shuffle(train_rows)

    # Validation pools (strictly dev!)
    cs_dev = load_jsonl(PREP_DIR / "cs_dev_clean_ready.jsonl")
    ez_dev = load_jsonl(PREP_DIR / "emilia_zh_dev.jsonl")
    ee_dev = load_jsonl(PREP_DIR / "emilia_en_dev.jsonl")

    dev_mix = [r for r in cs_dev if r["tag"] == "<MIX>"]
    dev_cn_long = [r for r in cs_dev if r["tag"] == "<CN>" and float(r["duration"]) >= 2.0]
    dev_cn_short = [r for r in cs_dev if r["tag"] == "<CN>" and float(r["duration"]) < 2.0]
    dev_en_long = [r for r in cs_dev if r["tag"] == "<EN>" and float(r["duration"]) >= 2.0]
    dev_en_short = [r for r in cs_dev if r["tag"] == "<EN>" and float(r["duration"]) < 2.0]
    rng.shuffle(dev_cn_long)
    rng.shuffle(dev_cn_short)
    rng.shuffle(dev_en_long)
    rng.shuffle(dev_en_short)

    val_loss_rows = (
        [make_record(r, "cs_dev_mix", polish_cs_text(r["text"])) for r in dev_mix]
        + [make_record(r, "cs_dev_cn", polish_cs_text(r["text"])) for r in dev_cn_long[:150] + dev_cn_short[:50]]
        + [make_record(r, "cs_dev_en", polish_cs_text(r["text"])) for r in dev_en_long[:120] + dev_en_short[:30]]
        + [make_record(r, "emilia_zh_dev", r["text"].strip()) for r in round_robin_by_group(ez_dev, 164, rng)]
        + [make_record(r, "emilia_en_dev", polish_emilia_en_text(r["text"])) for r in round_robin_by_group(ee_dev, 164, rng)]
    )

    dev_mix_sub = dev_mix[:]
    rng.shuffle(dev_mix_sub)
    val_decode_rows = (
        [make_record(r, "cs_dev_mix", polish_cs_text(r["text"])) for r in dev_mix_sub[:160]]
        + [make_record(r, "emilia_zh_dev", r["text"].strip()) for r in round_robin_by_group(ez_dev, 80, rng)]
        + [make_record(r, "emilia_en_dev", polish_emilia_en_text(r["text"])) for r in round_robin_by_group(ee_dev, 80, rng)]
    )

    # Hard assertions: zero leakage, zero bad tags, all files exist
    assert_clean_and_no_leak("train_run1", train_rows, frozen_sets)
    assert_clean_and_no_leak("val_loss_run1", val_loss_rows, frozen_sets)
    assert_clean_and_no_leak("val_decode_fast", val_decode_rows, frozen_sets)

    # Cross-check train vs dev isolation
    tr_cs_spks = {r["speaker"] for r in train_rows if r["source"] == "cs_dialogue"}
    dv_cs_spks = {r["speaker"] for r in val_loss_rows if r["source"] == "cs_dialogue"}
    tr_ez_grps = {r["group_id"] for r in train_rows if r["source"] == "emilia_yodas_zh"}
    dv_ez_grps = {r["group_id"] for r in val_loss_rows if r["source"] == "emilia_yodas_zh"}
    tr_ee_grps = {r["group_id"] for r in train_rows if r["source"] == "emilia_yodas_en"}
    dv_ee_grps = {r["group_id"] for r in val_loss_rows if r["source"] == "emilia_yodas_en"}
    assert not (tr_cs_spks & dv_cs_spks), "train/dev CS speaker overlap"
    assert not (tr_ez_grps & dv_ez_grps), "train/dev EZ group overlap"
    assert not (tr_ee_grps & dv_ee_grps), "train/dev EE group overlap"

    # Extract train-only hotword glossary (zero peek at frozen eval!)
    en_cnt = Counter()
    cn_cnt = Counter()
    for r in train_rows:
        for w in EN_WORD_RE.findall(r["text"]):
            if w.lower() not in EN_STOPWORDS:
                en_cnt[w] += 1
        # Keep short domain-like CN tokens (only from ZH/MIX rows, skip common filler/function chunks)
        if r["target_lang"] == "Chinese":
            for seg in re.split(r"[，。？！：；、\sA-Za-z0-9,.?!;:\"'()\[\]]+", r["text"]):
                if 2 <= len(seg) <= 4 and seg not in CN_SKIP_WORDS:
                    cn_cnt[seg] += 1
    en_terms = [w for w, _ in en_cnt.most_common(2500)]
    cn_terms = [w for w, c in cn_cnt.most_common(500) if c >= 2]
    glossary = {"en_terms": en_terms, "cn_terms": cn_terms}

    write_jsonl(TRAIN_OUT, train_rows)
    write_jsonl(VAL_LOSS_OUT, val_loss_rows)
    write_jsonl(VAL_DECODE_OUT, val_decode_rows)
    GLOSSARY_OUT.write_text(json.dumps(glossary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save 10 polished CS <MIX> FIL samples for audit sanity
    fil_samples = [
        {"uid": r["uid"], "target_lang": r["target_lang"], "text": r["text"]}
        for r in train_rows if r["bucket"] == "cs_mix_fil"
    ][:8]

    summary = {
        "seed": SEED,
        "train_run1": summarize_rows(train_rows),
        "val_loss_run1": summarize_rows(val_loss_rows),
        "val_decode_fast": summarize_rows(val_decode_rows),
        "emilia_zh_elig_pool": len(ez_elig),
        "emilia_zh_must_kept": len(ez_must),
        "emilia_en_elig_pool": len(ee_elig),
        "emilia_en_must_kept": len(ee_must),
        "glossary_counts": {"en_terms": len(en_terms), "cn_terms": len(cn_terms)},
        "leakage_assertions": "PASS (0 overlaps vs eval_frozen and train vs dev)",
        "sample_polished_fil_mix": fil_samples,
    }
    SUMMARY_OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[B1] train_run1     : n={summary['train_run1']['total_count']} ({summary['train_run1']['total_hours']}h) digits={summary['train_run1']['total_digits']} zh/en={summary['train_run1']['target_lang_zh']}/{summary['train_run1']['target_lang_en']}")
    for b, st in summary["train_run1"]["by_bucket"].items():
        print(f"    {b:18s}: n={st['count']:4d} ({st['hours']:5.2f}h, {st['hour_pct']:5.1f}%) dig={st['digits']:3d} zh/en={st['target_zh']}/{st['target_en']}")
    print(f"[B1] val_loss_run1  : n={summary['val_loss_run1']['total_count']} ({summary['val_loss_run1']['total_hours']}h)")
    print(f"[B1] val_decode_fast: n={summary['val_decode_fast']['total_count']} ({summary['val_decode_fast']['total_hours']}h)")
    print(f"[B1] glossary       : EN={len(en_terms)}, CN={len(cn_terms)}")
    print(f"[B1] leakage check  : {summary['leakage_assertions']}")
    print(f"[B1] Saved summary to {SUMMARY_OUT}")


if __name__ == "__main__":
    main()
