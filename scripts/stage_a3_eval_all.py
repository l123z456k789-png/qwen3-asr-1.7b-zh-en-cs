"""Stage A3 / B-eval: Unified 4-exam evaluation suite on frozen .work/eval_frozen/ benchmarks."""
import argparse
import hashlib
import json
import pathlib
import random
import re
import time

from asr_eval_utils import (
    DEFAULT_MODEL_DIR,
    EVAL_FROZEN_DIR,
    AscendAudioReader,
    BatchedQwen3ASR,
    compute_suite_metrics,
    load_audio_16k,
    load_jsonl,
    verify_eval_frozen_sha256,
)

FIXED_DISTRACTORS = ["Kubernetes", "TensorRT", "PostgreSQL", "PyTorch", "HuggingFace"]
EN_STOPWORDS = {
    "that", "this", "with", "from", "have", "were", "been", "they", "them", "their",
    "what", "when", "where", "which", "would", "could", "should", "about", "there",
    "here", "just", "like", "know", "think", "really", "very", "more", "some", "also",
    "into", "than", "then", "will", "your", "only", "because", "yeah", "okay", "well",
    "want", "going", "actually", "maybe", "doing", "does", "done", "even", "much", "many",
    "good", "time", "make", "take", "need", "feel", "mean", "said", "says", "something",
}
EN_CONTENT_RE = re.compile(r"[A-Za-z]{4,}")


def build_hotword_context(item: dict) -> tuple[str, list[str], list[str]]:
    """Deterministic per-row context: up to 2 real EN content words + non-overlapping fixed distractors."""
    ref = item["text"]
    ref_lower = ref.lower()
    seed = int(hashlib.md5(item["uid"].encode("utf-8")).hexdigest()[:8], 16)
    rng = random.Random(seed)

    seen = set()
    cands = []
    for w in EN_CONTENT_RE.findall(ref):
        wl = w.lower()
        if wl in EN_STOPWORDS or wl in seen:
            continue
        seen.add(wl)
        cands.append(w)
    rng.shuffle(cands)
    true_words = cands[:2]

    distractors = [d for d in FIXED_DISTRACTORS if d.lower() not in ref_lower]
    all_hw = true_words + distractors
    rng.shuffle(all_hw)
    return ", ".join(all_hw), true_words, distractors


def compute_hotword_metrics(records: list[dict]) -> dict:
    m = compute_suite_metrics(records)
    halluc_utts = 0
    halluc_hits = 0
    halluc_by_word = {}
    true_hits = 0
    true_total = 0
    for r in records:
        hyp_l = r["hyp"].lower()
        dlist = r.get("distractors", [])
        any_h = False
        for d in dlist:
            if d.lower() in hyp_l:
                any_h = True
                halluc_hits += 1
                halluc_by_word[d] = halluc_by_word.get(d, 0) + 1
        if any_h:
            halluc_utts += 1
        for tw in r.get("true_hotwords", []):
            true_total += 1
            if tw.lower() in hyp_l:
                true_hits += 1

    m["distractor_hallucination_utts"] = halluc_utts
    m["distractor_hallucination_rate_pct"] = round(100.0 * halluc_utts / max(1, len(records)), 3)
    m["distractor_total_hits"] = halluc_hits
    m["distractor_hits_by_word"] = halluc_by_word
    m["true_hotword_recall_pct"] = round(100.0 * true_hits / max(1, true_total), 3) if true_total > 0 else None
    m["true_hotword_hits"] = true_hits
    m["true_hotword_total"] = true_total
    return m


def pick_representative_errors(records: list[dict], k: int = 10) -> list[dict]:
    from asr_eval_utils import CJK_CHAR_RE, levenshtein, tokenize_mixed

    scored = []
    for r in records:
        rt = tokenize_mixed(r["ref"])
        ht = tokenize_mixed(r["hyp"])
        ld = levenshtein(rt, ht)
        mer = ld / max(1, len(rt))
        ref_cjk = len(CJK_CHAR_RE.findall(r["ref"]))
        hyp_cjk = len(CJK_CHAR_RE.findall(r["hyp"]))
        is_swallow = (ref_cjk >= 2) and (hyp_cjk == 0 or hyp_cjk < 0.3 * ref_cjk)
        is_mis_en = (r.get("detected_lang", "").lower() == "english")
        scored.append((is_swallow, is_mis_en, mer, ld, ref_cjk, hyp_cjk, r))

    scored.sort(key=lambda x: (int(x[0]), int(x[1]), x[2], x[3]), reverse=True)
    out = []
    for is_swallow, is_mis_en, mer, ld, rc, hc, r in scored[:k]:
        out.append({
            "uid": r["uid"],
            "duration": r.get("duration", 0.0),
            "detected_lang": r.get("detected_lang", ""),
            "is_swallow_zh": is_swallow,
            "ref_cjk": rc,
            "hyp_cjk": hc,
            "mer": round(mer, 4),
            "ref": r["ref"],
            "hyp": r["hyp"],
        })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--lora-dir", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--log-path", required=True)
    args = parser.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = pathlib.Path(args.log_path)

    # Pre-eval SHA256 hard check
    sha_pre = verify_eval_frozen_sha256(EVAL_FROZEN_DIR)
    print(f"[EVAL:{args.tag}] Pre-eval frozen SHA256 OK ({len(sha_pre)} files)", flush=True)

    cs_test = load_jsonl(EVAL_FROZEN_DIR / "cs_test_gold_nofil.jsonl")
    cs_zh_mix = [r for r in cs_test if r["tag"] in ("<MIX>", "<CN>")]
    cs_mix = [r for r in cs_test if r["tag"] == "<MIX>"]

    asc_test = load_jsonl(EVAL_FROZEN_DIR / "ascend_test.jsonl")
    asc_zh_mix = [r for r in asc_test if r["language"] in ("mixed", "zh")]
    asc_reader = AscendAudioReader(asc_test[0]["parquet_path"])

    emi_zh_test = load_jsonl(EVAL_FROZEN_DIR / "emilia_zh_test.jsonl")
    emi_en_test = load_jsonl(EVAL_FROZEN_DIR / "emilia_en_test.jsonl")

    # Precompute hotword metadata
    hw_meta = {}
    for r in cs_mix:
        hw_meta[r["uid"]] = build_hotword_context(r)

    engine = BatchedQwen3ASR(args.model_dir, lora_dir=args.lora_dir)
    print(f"[EVAL:{args.tag}] Model loaded in {engine.load_time_s}s", flush=True)
    mask_proc = engine.get_logit_mask_v2()
    mask_stats = engine.get_logit_mask_stats()

    t0 = time.perf_counter()

    # 1. cs_test_bare
    engine.infer_dataset_resumable(
        items=cs_test, load_wav_fn=lambda x: load_audio_16k(x["audio_path"]),
        out_jsonl=out_dir / "cs_test_bare.jsonl", log_path=log_path,
        language_fn=lambda x: None, context_fn=lambda x: "",
        label=f"{args.tag}:cs_bare", log_every=400,
    )
    # 2. cs_test_force_zh (<MIX> + <CN>)
    engine.infer_dataset_resumable(
        items=cs_zh_mix, load_wav_fn=lambda x: load_audio_16k(x["audio_path"]),
        out_jsonl=out_dir / "cs_test_force_zh.jsonl", log_path=log_path,
        language_fn=lambda x: "Chinese", context_fn=lambda x: "",
        label=f"{args.tag}:cs_force_zh", log_every=400,
    )
    # 3. cs_test_mix_hotwords (<MIX>)
    engine.infer_dataset_resumable(
        items=cs_mix, load_wav_fn=lambda x: load_audio_16k(x["audio_path"]),
        out_jsonl=out_dir / "cs_test_mix_hotwords.jsonl", log_path=log_path,
        language_fn=lambda x: None, context_fn=lambda x: hw_meta[x["uid"]][0],
        extra_fields_fn=lambda x, dl, tx, rg: {
            "true_hotwords": hw_meta[x["uid"]][1],
            "distractors": hw_meta[x["uid"]][2],
        },
        label=f"{args.tag}:cs_mix_hotwords", log_every=200,
    )
    # 4. cs_test_mix_logit_mask (<MIX>)
    engine.infer_dataset_resumable(
        items=cs_mix, load_wav_fn=lambda x: load_audio_16k(x["audio_path"]),
        out_jsonl=out_dir / "cs_test_mix_logit_mask.jsonl", log_path=log_path,
        language_fn=lambda x: None, context_fn=lambda x: "",
        logits_processor=mask_proc,
        label=f"{args.tag}:cs_mix_mask_v2", log_every=200,
    )
    # 5. ascend_test_bare
    engine.infer_dataset_resumable(
        items=asc_test, load_wav_fn=lambda x: asc_reader.get(int(x["parquet_row_idx"])),
        out_jsonl=out_dir / "ascend_test_bare.jsonl", log_path=log_path,
        language_fn=lambda x: None, context_fn=lambda x: "",
        label=f"{args.tag}:ascend_bare", log_every=300,
    )
    # 6. ascend_test_force_zh (mixed + zh)
    engine.infer_dataset_resumable(
        items=asc_zh_mix, load_wav_fn=lambda x: asc_reader.get(int(x["parquet_row_idx"])),
        out_jsonl=out_dir / "ascend_test_force_zh.jsonl", log_path=log_path,
        language_fn=lambda x: "Chinese", context_fn=lambda x: "",
        label=f"{args.tag}:ascend_force_zh", log_every=300,
    )
    # 7. emilia_zh_test_bare
    engine.infer_dataset_resumable(
        items=emi_zh_test, load_wav_fn=lambda x: load_audio_16k(x["audio_path"]),
        out_jsonl=out_dir / "emilia_zh_test_bare.jsonl", log_path=log_path,
        language_fn=lambda x: None, context_fn=lambda x: "",
        label=f"{args.tag}:emilia_zh_bare", log_every=200,
    )
    # 8. emilia_zh_test_force_zh
    engine.infer_dataset_resumable(
        items=emi_zh_test, load_wav_fn=lambda x: load_audio_16k(x["audio_path"]),
        out_jsonl=out_dir / "emilia_zh_test_force_zh.jsonl", log_path=log_path,
        language_fn=lambda x: "Chinese", context_fn=lambda x: "",
        label=f"{args.tag}:emilia_zh_force_zh", log_every=200,
    )
    # 9. emilia_en_test_bare
    engine.infer_dataset_resumable(
        items=emi_en_test, load_wav_fn=lambda x: load_audio_16k(x["audio_path"]),
        out_jsonl=out_dir / "emilia_en_test_bare.jsonl", log_path=log_path,
        language_fn=lambda x: None, context_fn=lambda x: "",
        label=f"{args.tag}:emilia_en_bare", log_every=200,
    )

    elapsed = round(time.perf_counter() - t0, 1)
    engine.close()

    # Aggregate metrics
    cs_bare_recs = load_jsonl(out_dir / "cs_test_bare.jsonl")
    cs_fzh_recs = load_jsonl(out_dir / "cs_test_force_zh.jsonl")
    cs_hw_recs = load_jsonl(out_dir / "cs_test_mix_hotwords.jsonl")
    cs_mask_recs = load_jsonl(out_dir / "cs_test_mix_logit_mask.jsonl")
    asc_bare_recs = load_jsonl(out_dir / "ascend_test_bare.jsonl")
    asc_fzh_recs = load_jsonl(out_dir / "ascend_test_force_zh.jsonl")
    ez_bare_recs = load_jsonl(out_dir / "emilia_zh_test_bare.jsonl")
    ez_fzh_recs = load_jsonl(out_dir / "emilia_zh_test_force_zh.jsonl")
    ee_bare_recs = load_jsonl(out_dir / "emilia_en_test_bare.jsonl")

    cs_bare_mix = [r for r in cs_bare_recs if r.get("tag") == "<MIX>"]
    asc_bare_mix = [r for r in asc_bare_recs if r.get("language") == "mixed"]

    summary = {
        "tag": args.tag,
        "model_dir": args.model_dir,
        "lora_dir": args.lora_dir,
        "eval_elapsed_s": elapsed,
        "logit_mask_v2_stats": mask_stats,
        "suites": {
            "cs_test_bare": {
                "overall": compute_suite_metrics(cs_bare_recs),
                "MIX": compute_suite_metrics(cs_bare_mix),
                "CN": compute_suite_metrics([r for r in cs_bare_recs if r.get("tag") == "<CN>"]),
                "EN": compute_suite_metrics([r for r in cs_bare_recs if r.get("tag") == "<EN>"]),
            },
            "cs_test_force_zh": {
                "MIX": compute_suite_metrics([r for r in cs_fzh_recs if r.get("tag") == "<MIX>"]),
                "CN": compute_suite_metrics([r for r in cs_fzh_recs if r.get("tag") == "<CN>"]),
            },
            "cs_test_mix_hotwords": compute_hotword_metrics(cs_hw_recs),
            "cs_test_mix_logit_mask": compute_suite_metrics(cs_mask_recs),
            "ascend_test_bare": {
                "overall": compute_suite_metrics(asc_bare_recs),
                "mixed": compute_suite_metrics(asc_bare_mix),
                "zh": compute_suite_metrics([r for r in asc_bare_recs if r.get("language") == "zh"]),
                "en": compute_suite_metrics([r for r in asc_bare_recs if r.get("language") == "en"]),
            },
            "ascend_test_force_zh": {
                "mixed": compute_suite_metrics([r for r in asc_fzh_recs if r.get("language") == "mixed"]),
                "zh": compute_suite_metrics([r for r in asc_fzh_recs if r.get("language") == "zh"]),
            },
            "emilia_zh_test_bare": compute_suite_metrics(ez_bare_recs),
            "emilia_zh_test_force_zh": compute_suite_metrics(ez_fzh_recs),
            "emilia_en_test_bare": compute_suite_metrics(ee_bare_recs),
        },
        "worst_cs_mix_bare_examples_10": pick_representative_errors(cs_bare_mix, 10),
        "worst_ascend_mixed_bare_examples_10": pick_representative_errors(asc_bare_mix, 10),
    }

    # Post-eval SHA256 hard check
    sha_post = verify_eval_frozen_sha256(EVAL_FROZEN_DIR)
    assert sha_pre == sha_post, "Frozen eval SHA256 changed during evaluation!"
    summary["frozen_sha256_verified"] = True

    sum_path = out_dir / "summary_metrics.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Concise summary printout
    s = summary["suites"]
    print(f"\n=== SUMMARY [{args.tag}] ({elapsed}s) ===", flush=True)
    print(f"cs_test MIX bare     : MER={s['cs_test_bare']['MIX']['mer_pct']}% CER={s['cs_test_bare']['MIX']['cer_pct']}% EN_rec={s['cs_test_bare']['MIX']['en_word_recall_pct']}% mis_EN={s['cs_test_bare']['MIX']['lang_misclass_en_pct']}% swallow={s['cs_test_bare']['MIX']['swallow_zh_pct']}%", flush=True)
    print(f"cs_test MIX force_zh : MER={s['cs_test_force_zh']['MIX']['mer_pct']}% CER={s['cs_test_force_zh']['MIX']['cer_pct']}% EN_rec={s['cs_test_force_zh']['MIX']['en_word_recall_pct']}%", flush=True)
    print(f"cs_test MIX hotwords : MER={s['cs_test_mix_hotwords']['mer_pct']}% EN_rec={s['cs_test_mix_hotwords']['en_word_recall_pct']}% dist_halluc={s['cs_test_mix_hotwords']['distractor_hallucination_rate_pct']}%", flush=True)
    print(f"cs_test MIX mask_v2  : MER={s['cs_test_mix_logit_mask']['mer_pct']}% foreign={s['cs_test_mix_logit_mask']['foreign_script_utts']}", flush=True)
    print(f"cs_test CN bare/fzh  : CER={s['cs_test_bare']['CN']['cer_pct']}% / {s['cs_test_force_zh']['CN']['cer_pct']}%", flush=True)
    print(f"cs_test EN bare      : WER/MER={s['cs_test_bare']['EN']['mer_pct']}%", flush=True)
    print(f"ascend mixed bare    : MER={s['ascend_test_bare']['mixed']['mer_pct']}% CER={s['ascend_test_bare']['mixed']['cer_pct']}% EN_rec={s['ascend_test_bare']['mixed']['en_word_recall_pct']}% mis_EN={s['ascend_test_bare']['mixed']['lang_misclass_en_pct']}% swallow={s['ascend_test_bare']['mixed']['swallow_zh_pct']}%", flush=True)
    print(f"ascend mixed force_zh: MER={s['ascend_test_force_zh']['mixed']['mer_pct']}% CER={s['ascend_test_force_zh']['mixed']['cer_pct']}% EN_rec={s['ascend_test_force_zh']['mixed']['en_word_recall_pct']}%", flush=True)
    print(f"emilia_zh bare/fzh   : CER={s['emilia_zh_test_bare']['cer_pct']}% (dig={s['emilia_zh_test_bare']['digit_subset']['digit_span_recall_pct']}%) / {s['emilia_zh_test_force_zh']['cer_pct']}%", flush=True)
    print(f"emilia_en bare       : WER/MER={s['emilia_en_test_bare']['mer_pct']}% (dig={s['emilia_en_test_bare']['digit_subset']['digit_span_recall_pct']}%)", flush=True)
    print(f"Saved: {sum_path}", flush=True)


if __name__ == "__main__":
    main()
