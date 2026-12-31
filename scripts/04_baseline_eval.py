"""Step 4: Original Qwen3-ASR-1.7B 4-mode baseline evaluation on 50 CAiRE/ASCEND CS utterances.
Modes:
  1. bare: language=None, context=""
  2. force_zh: language="Chinese", context=""
  3. hotwords: language=None, context=<extracted EN/domain words from utterance>
  4. logit_mask: language=None, context="", with Logit Mask whitelist (ZH+EN+digits+punct/code+special+CJK UTF-8 lead bytes)
"""
import json
import os
import re
import time
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import LogitsProcessor, LogitsProcessorList

WORK = Path(os.environ.get("QWEN3_ASR_CS_ROOT") or Path(__file__).resolve().parent.parent) / ".work"
MODEL_DIR = WORK / "models" / "Qwen3-ASR-1.7B"
MANIFEST_PATH = WORK / "probe_eval" / "manifest.jsonl"
OUT_JSON = WORK / "tmp" / "baseline_eval_4modes.json"

CJK_PUNCT = set("，。？！、；：“”‘’（）【】《》—…·￥～〈〉「」『』〔〕－．：；，！？")
ASCII_OK = set(chr(c) for c in range(0x20, 0x7F)) | {"\n", "\r", "\t"}

# Script detectors for hallucination/garbage check
KO_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")
JA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
RU_RE = re.compile(r"[\u0400-\u04ff]")
TH_RE = re.compile(r"[\u0e00-\u0e7f]")
AR_RE = re.compile(r"[\u0600-\u06ff]")


def is_allowed_char(ch: str) -> bool:
    if ch in ASCII_OK or ch in CJK_PUNCT:
        return True
    cp = ord(ch)
    # CJK Unified Ideographs + Extension A
    if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
        return True
    return False


def build_whitelist_mask(tokenizer, vocab_size: int):
    """Build boolean tensor [vocab_size] allowing ZH + EN + digits + punct/code + special tokens
    + UTF-8 byte-fallback pieces that could form valid CJK / CJK punctuation.
    """
    allowed = torch.zeros(vocab_size, dtype=torch.bool)

    # Always keep critical special/control tokens (>= 151643)
    essential_specials = [151643, 151644, 151645, 151669, 151670, 151676, 151704]
    for tid in essential_specials:
        if tid < vocab_size:
            allowed[tid] = True

    # Build Qwen2 byte decoder table to inspect raw UTF-8 bytes of incomplete fragments
    def bytes_to_unicode():
        bs = (
            list(range(ord("!"), ord("~") + 1))
            + list(range(ord("¡"), ord("¬") + 1))
            + list(range(ord("®"), ord("ÿ") + 1))
        )
        cs = bs[:]
        n = 0
        for b in range(2**8):
            if b not in bs:
                bs.append(b)
                cs.append(2**8 + n)
                n += 1
        return {chr(c): b for b, c in zip(bs, cs)}

    uni2byte = bytes_to_unicode()
    raw_vocab = tokenizer.get_vocab()
    id_to_piece = {tid: piece for piece, tid in raw_vocab.items()}

    n_clean_ok = 0
    n_byte_fallback_ok = 0
    n_blocked = 0
    blocked_samples = {"ko": [], "ja": [], "ru": [], "th": []}

    for tid in range(min(vocab_size, 151643)):
        piece = id_to_piece.get(tid)
        if piece is None:
            n_blocked += 1
            continue
        try:
            raw_bytes = bytes(uni2byte[ch] for ch in piece)
        except KeyError:
            # Non-byte-level fallback
            s = tokenizer.decode([tid], skip_special_tokens=False)
            if s and all(is_allowed_char(c) for c in s):
                allowed[tid] = True
                n_clean_ok += 1
            else:
                n_blocked += 1
            continue

        try:
            s = raw_bytes.decode("utf-8")
            # Complete valid UTF-8 token
            if s and all(is_allowed_char(c) for c in s):
                allowed[tid] = True
                n_clean_ok += 1
            else:
                n_blocked += 1
                if len(blocked_samples["ko"]) < 3 and KO_RE.search(s):
                    blocked_samples["ko"].append((tid, s))
                elif len(blocked_samples["ja"]) < 3 and JA_RE.search(s):
                    blocked_samples["ja"].append((tid, s))
                elif len(blocked_samples["ru"]) < 3 and RU_RE.search(s):
                    blocked_samples["ru"].append((tid, s))
                elif len(blocked_samples["th"]) < 3 and TH_RE.search(s):
                    blocked_samples["th"].append((tid, s))
        except UnicodeDecodeError:
            # Incomplete UTF-8 fragment (e.g., byte-level split of a CJK char or CJK punct).
            # CRITICAL CS FIX: Qwen2 BPE merges leading ASCII (often space 0x20!) with the first
            # 1-2 UTF-8 bytes of a CJK character (e.g. 'ĠæĪ' = 0x20 0xE6 0x88 for ' 我').
            # Split off any valid ASCII prefix and any valid complete CJK prefix, then inspect the trailing tail!
            if not raw_bytes:
                n_blocked += 1
                continue
            ok_frag = False
            i = 0
            n = len(raw_bytes)
            # Consume valid leading continuation bytes (rare) or valid complete ASCII/UTF-8 chars
            if 0x80 <= raw_bytes[0] <= 0xBF:
                while i < n and 0x80 <= raw_bytes[i] <= 0xBF and i < 2:
                    i += 1
            prefix_ok = True
            while i < n:
                b = raw_bytes[i]
                if b < 0x80:
                    ch = chr(b)
                    if not (ch in ASCII_OK):
                        prefix_ok = False
                        break
                    i += 1
                elif i + 3 <= n and (b & 0xF0) == 0xE0:
                    try:
                        ch = raw_bytes[i:i+3].decode("utf-8")
                        if not is_allowed_char(ch):
                            prefix_ok = False
                            break
                        i += 3
                    except UnicodeDecodeError:
                        break
                else:
                    # Check trailing incomplete bytes starting at i
                    break
            tail = raw_bytes[i:]
            if prefix_ok:
                if len(tail) == 0:
                    ok_frag = True
                else:
                    b0 = tail[0]
                    if 0xE4 <= b0 <= 0xE9 or b0 == 0xEF:
                        ok_frag = (len(tail) <= 2)
                    elif b0 == 0xE3 and (len(tail) == 1 or tail[1] == 0x80):
                        ok_frag = True
                    elif b0 == 0xE2 and (len(tail) == 1 or tail[1] in (0x80, 0x81)):
                        ok_frag = True
            if ok_frag:
                allowed[tid] = True
                n_byte_fallback_ok += 1
            else:
                n_blocked += 1

    # Double-check critical strings survive encoding -> mask check
    sanity = {}
    for test_s in [
        "language Chinese<asr_text>你好，PyTorch LoRA v2.0！",
        "language English<asr_text>Hello world, API/SDK `foo_bar()` = 42%",
        "language <asr_text>所以我的parents是chemistry老师。",
    ]:
        ids = tokenizer.encode(test_s, add_special_tokens=False)
        missing = [i for i in ids if not bool(allowed[i])]
        sanity[test_s] = {"n_tokens": len(ids), "blocked_ids": missing}

    stats = {
        "vocab_size": vocab_size,
        "allowed_total": int(allowed.sum().item()),
        "blocked_total": int((~allowed).sum().item()),
        "allowed_pct": round(100.0 * int(allowed.sum().item()) / vocab_size, 2),
        "n_clean_ok": n_clean_ok,
        "n_byte_fallback_ok": n_byte_fallback_ok,
        "n_essential_specials": len(essential_specials),
        "blocked_samples": blocked_samples,
        "sanity_checks": sanity,
    }
    return allowed, stats


class WhitelistLogitsProcessor(LogitsProcessor):
    def __init__(self, allowed_mask: torch.Tensor, device: str = "cuda"):
        self.disallowed_mask = (~allowed_mask).to(device)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.disallowed_mask.device != scores.device:
            self.disallowed_mask = self.disallowed_mask.to(scores.device)
        scores[:, self.disallowed_mask] = float("-inf")
        return scores


# --- Mixed ZH/EN MER (Mixed Error Rate) & CER calculation ---
def tokenize_mixed(text: str):
    """Standard code-switching MER tokenization: each CJK char is 1 token, each EN/num word is 1 token."""
    text = unicodedata.normalize("NFKC", text).lower()
    # Strip punctuation and extra whitespace
    tokens = []
    cur = []
    for ch in text:
        if "\u4e00" <= ch <= "\u9fff":
            if cur:
                tokens.append("".join(cur))
                cur = []
            tokens.append(ch)
        elif ch.isalnum() or ch == "'":
            cur.append(ch)
        else:
            if cur:
                tokens.append("".join(cur))
                cur = []
    if cur:
        tokens.append("".join(cur))
    return tokens


def tokenize_chars(text: str):
    text = unicodedata.normalize("NFKC", text).lower()
    return [ch for ch in text if ("\u4e00" <= ch <= "\u9fff") or ch.isalnum()]


def levenshtein(a, b) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        ai = a[i - 1]
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if ai == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def count_foreign_script(text: str) -> dict:
    return {
        "ko": len(KO_RE.findall(text)),
        "ja": len(JA_RE.findall(text)),
        "ru": len(RU_RE.findall(text)),
        "th": len(TH_RE.findall(text)),
        "ar": len(AR_RE.findall(text)),
    }


def extract_transcript(raw_output: str):
    lang = ""
    text = raw_output
    if "<asr_text>" in raw_output:
        left, right = raw_output.split("<asr_text>", 1)
        lang = left.replace("language", "").strip()
        text = right
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    return lang, text


@torch.no_grad()
def infer_one(model, processor, wav_np: np.ndarray, language=None, context: str = "", logits_processor=None, max_new_tokens: int = 256):
    # Match native Qwen3-ASR prompt format verbatim
    prefix = (
        f"<|im_start|>system\n{context}<|im_end|>\n"
        f"<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    if language:
        prefix += f"language {language}<asr_text>"

    inputs = processor(text=[prefix], audio=[wav_np], return_tensors="pt", padding=True)
    input_ids = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)
    input_features = inputs["input_features"].to(model.device, dtype=torch.bfloat16)
    feature_attention_mask = inputs["feature_attention_mask"].to(model.device)

    gen_kwargs = dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        input_features=input_features,
        feature_attention_mask=feature_attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        eos_token_id=[151645, 151643],
        pad_token_id=151643,
        use_cache=True,
    )
    if logits_processor is not None:
        gen_kwargs["logits_processor"] = logits_processor

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_ids = model.thinker.generate(**gen_kwargs)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    gen_ids = out_ids[0, input_ids.shape[1]:]
    raw_gen = processor.tokenizer.decode(gen_ids, skip_special_tokens=False)
    if language:
        detected_lang = language
        text = raw_gen.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    else:
        detected_lang, text = extract_transcript(raw_gen)
    return detected_lang, text, raw_gen, dt


def compute_en_recall(ref_words, hyp_text):
    hl = hyp_text.lower()
    if not ref_words:
        return 0, 0
    hits = sum(1 for w in ref_words if w.lower() in hl)
    return hits, len(ref_words)


def main():
    from qwen_asr import Qwen3ASRModel

    samples = [json.loads(line) for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Loaded {len(samples)} ASCEND code-switching samples", flush=True)

    wrapper = Qwen3ASRModel.from_pretrained(
        str(MODEL_DIR),
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    )
    model = wrapper.model
    processor = wrapper.processor
    model.eval()

    # Build Logit Mask whitelist
    vocab_size = model.thinker.lm_head.weight.shape[0]
    allowed_mask, mask_stats = build_whitelist_mask(processor.tokenizer, vocab_size)
    print(f"Logit Mask stats: allowed {mask_stats['allowed_total']}/{vocab_size} ({mask_stats['allowed_pct']}%)")
    print("Sanity checks:", json.dumps(mask_stats["sanity_checks"], ensure_ascii=False))
    wl_proc = LogitsProcessorList([WhitelistLogitsProcessor(allowed_mask, device="cuda:0")])

    # Preload WAVs
    wavs = []
    for s in samples:
        w, sr = sf.read(s["wav_path"], dtype="float32")
        assert sr == 16000
        wavs.append(w)

    modes = [
        ("1_bare", lambda s: (None, "", None)),
        ("2_force_zh", lambda s: ("Chinese", "", None)),
        ("3_hotwords", lambda s: (None, ", ".join(s["en_words"][:5]), None)),
        ("4_logit_mask", lambda s: (None, "", wl_proc)),
    ]

    summary = {}
    per_sample = {s["id"]: {"reference": s["reference"], "duration_s": s["duration_s"], "en_words": s["en_words"]} for s in samples}

    # Warmup once
    w_lang, w_hyp, w_raw, w_dt = infer_one(model, processor, wavs[0], language=None, context="")
    print(f"[warmup] dt={w_dt:.2f}s lang={w_lang!r} hyp={w_hyp!r} raw={w_raw!r}", flush=True)

    for mode_name, cfg_fn in modes:
        mer_err, mer_tot = 0, 0
        cer_err, cer_tot = 0, 0
        en_hit, en_tot = 0, 0
        times = []
        foreign_hits = 0
        foreign_chars = {"ko": 0, "ja": 0, "ru": 0, "th": 0, "ar": 0}
        for idx_s, (s, w) in enumerate(zip(samples, wavs), 1):
            lang, ctx, lp = cfg_fn(s)
            det_lang, hyp, raw_gen, dt = infer_one(model, processor, w, language=lang, context=ctx, logits_processor=lp)
            times.append(dt)
            if idx_s == 1 or idx_s % 10 == 0 or idx_s == len(samples):
                print(f"  [{mode_name}] {idx_s}/{len(samples)} last={dt:.2f}s hyp={hyp[:40]!r}", flush=True)

            ref_m = tokenize_mixed(s["reference"])
            hyp_m = tokenize_mixed(hyp)
            mer_err += levenshtein(ref_m, hyp_m)
            mer_tot += max(1, len(ref_m))

            ref_c = tokenize_chars(s["reference"])
            hyp_c = tokenize_chars(hyp)
            cer_err += levenshtein(ref_c, hyp_c)
            cer_tot += max(1, len(ref_c))

            eh, et = compute_en_recall(s["en_words"], hyp)
            en_hit += eh
            en_tot += et

            fc = count_foreign_script(hyp)
            if any(v > 0 for v in fc.values()):
                foreign_hits += 1
                for k, v in fc.items():
                    foreign_chars[k] += v

            per_sample[s["id"]][mode_name] = {
                "lang": det_lang,
                "hyp": hyp,
                "time_s": round(dt, 3),
                "en_hit": f"{eh}/{et}",
                "foreign": fc if any(v > 0 for v in fc.values()) else {},
            }

        summary[mode_name] = {
            "n_samples": len(samples),
            "MER_pct": round(100.0 * mer_err / max(1, mer_tot), 2),
            "CER_pct": round(100.0 * cer_err / max(1, cer_tot), 2),
            "EN_word_recall_pct": round(100.0 * en_hit / max(1, en_tot), 2),
            "en_hits": f"{en_hit}/{en_tot}",
            "mean_time_s": round(float(np.mean(times)), 3),
            "median_time_s": round(float(np.median(times)), 3),
            "foreign_script_utts": foreign_hits,
            "foreign_script_chars": foreign_chars,
        }
        print(f"[{mode_name}] MER={summary[mode_name]['MER_pct']}% CER={summary[mode_name]['CER_pct']}% EN_recall={summary[mode_name]['EN_word_recall_pct']}% ({en_hit}/{en_tot}) avg={summary[mode_name]['mean_time_s']}s foreign_utts={foreign_hits}", flush=True)
        # Incremental save after each mode
        OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps({"mask_stats": mask_stats, "summary": summary, "samples": list(per_sample.values())}, ensure_ascii=False, indent=2), encoding="utf-8")

    out = {
        "mask_stats": mask_stats,
        "summary": summary,
        "samples": list(per_sample.values()),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved 4-mode baseline results to", OUT_JSON)


if __name__ == "__main__":
    main()
