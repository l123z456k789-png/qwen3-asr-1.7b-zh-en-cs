"""Shared fast audio loader, batched resumable Qwen3-ASR inference, Logit Mask v2, and unified metrics."""
import argparse
import gc
import hashlib
import io
import json
import math
import os
import pathlib
import re
import time
import unicodedata
from collections import Counter
from typing import Callable, Optional

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import LogitsProcessor, LogitsProcessorList

WORK = pathlib.Path(os.environ.get("QWEN3_ASR_CS_ROOT") or pathlib.Path(__file__).resolve().parent.parent) / ".work"
EVAL_FROZEN_DIR = WORK / "eval_frozen"
DEFAULT_MODEL_DIR = WORK / "models" / "Qwen3-ASR-1.7B"
MAX_AUDIO_SAMPLES = 480000  # 30.0s @ 16kHz

CJK_PUNCT = set("，。？！、；：“”‘’（）【】《》—…·￥～〈〉「」『』〔〕－．：；，！？")
ASCII_OK = set(chr(c) for c in range(0x20, 0x7F)) | {"\n", "\r", "\t"}

KO_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")
JA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
RU_RE = re.compile(r"[\u0400-\u04ff]")
TH_RE = re.compile(r"[\u0e00-\u0e7f]")
AR_RE = re.compile(r"[\u0600-\u06ff]")
UNK_RE = re.compile(r"\[UNK\]")
EN_WORD_RE = re.compile(r"[a-z]{2,}")
DIGIT_SPAN_RE = re.compile(r"\d+")
CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


def load_audio_16k(path: str | pathlib.Path) -> np.ndarray:
    """Fast 16kHz mono float32 loader using soundfile + polyphase resampling."""
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != 16000:
        g = math.gcd(16000, sr)
        wav = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
    else:
        wav = wav.astype(np.float32, copy=False)
    np.clip(wav, -1.0, 1.0, out=wav)
    if wav.shape[0] > MAX_AUDIO_SAMPLES:
        wav = wav[:MAX_AUDIO_SAMPLES]
    return np.ascontiguousarray(wav, dtype=np.float32)


class AscendAudioReader:
    """On-demand reader for audio bytes stored inside CAiRE/ASCEND parquet."""

    def __init__(self, parquet_path: str | pathlib.Path):
        self.parquet_path = pathlib.Path(parquet_path)
        tbl = pq.read_table(str(self.parquet_path), columns=["audio"])
        self._col = tbl["audio"]

    def get(self, row_idx: int) -> np.ndarray:
        obj = self._col[row_idx].as_py()
        raw_bytes = obj["bytes"]
        wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            g = math.gcd(16000, sr)
            wav = resample_poly(wav, 16000 // g, sr // g).astype(np.float32)
        else:
            wav = wav.astype(np.float32, copy=False)
        np.clip(wav, -1.0, 1.0, out=wav)
        if wav.shape[0] > MAX_AUDIO_SAMPLES:
            wav = wav[:MAX_AUDIO_SAMPLES]
        return np.ascontiguousarray(wav, dtype=np.float32)


def load_ascend_audio_map(parquet_path: str | pathlib.Path) -> dict[int, np.ndarray]:
    reader = AscendAudioReader(parquet_path)
    return {i: reader.get(i) for i in range(len(reader._col))}


def is_allowed_char(ch: str) -> bool:
    if ch in ASCII_OK or ch in CJK_PUNCT:
        return True
    cp = ord(ch)
    if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
        return True
    return False


def build_whitelist_mask(tokenizer, vocab_size: int):
    """Logit Mask v2: ZH + EN + digits + punct/code + special tokens + prefix-aware CJK byte fragments."""
    allowed = torch.zeros(vocab_size, dtype=torch.bool)
    essential_specials = [151643, 151644, 151645, 151669, 151670, 151676, 151704]
    for tid in essential_specials:
        if tid < vocab_size:
            allowed[tid] = True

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

    for tid in range(min(vocab_size, 151643)):
        piece = id_to_piece.get(tid)
        if piece is None:
            n_blocked += 1
            continue
        try:
            raw_bytes = bytes(uni2byte[ch] for ch in piece)
        except KeyError:
            s = tokenizer.decode([tid], skip_special_tokens=False)
            if s and all(is_allowed_char(c) for c in s):
                allowed[tid] = True
                n_clean_ok += 1
            else:
                n_blocked += 1
            continue

        try:
            s = raw_bytes.decode("utf-8")
            if s and all(is_allowed_char(c) for c in s):
                allowed[tid] = True
                n_clean_ok += 1
            else:
                n_blocked += 1
        except UnicodeDecodeError:
            if not raw_bytes:
                n_blocked += 1
                continue
            ok_frag = False
            i = 0
            n = len(raw_bytes)
            if 0x80 <= raw_bytes[0] <= 0xBF:
                while i < n and 0x80 <= raw_bytes[i] <= 0xBF and i < 2:
                    i += 1
            prefix_ok = True
            while i < n:
                b = raw_bytes[i]
                if b < 0x80:
                    if chr(b) not in ASCII_OK:
                        prefix_ok = False
                        break
                    i += 1
                elif i + 3 <= n and (b & 0xF0) == 0xE0:
                    try:
                        ch = raw_bytes[i:i + 3].decode("utf-8")
                        if not is_allowed_char(ch):
                            prefix_ok = False
                            break
                        i += 3
                    except UnicodeDecodeError:
                        break
                else:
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

    stats = {
        "vocab_size": vocab_size,
        "allowed_total": int(allowed.sum().item()),
        "blocked_total": int((~allowed).sum().item()),
        "allowed_pct": round(100.0 * int(allowed.sum().item()) / vocab_size, 2),
        "n_clean_ok": n_clean_ok,
        "n_byte_fallback_ok": n_byte_fallback_ok,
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


def extract_transcript(raw_output: str) -> tuple[str, str]:
    lang = ""
    text = raw_output
    if "<asr_text>" in raw_output:
        left, right = raw_output.split("<asr_text>", 1)
        lang = left.replace("language", "").strip()
        text = right
    text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    return lang, text


def strip_eval_markers(text: str) -> str:
    return UNK_RE.sub(" ", text)


def tokenize_mixed(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", strip_eval_markers(text)).lower()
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


def tokenize_chars(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", strip_eval_markers(text)).lower()
    return [ch for ch in text if ("\u4e00" <= ch <= "\u9fff") or ch.isalnum()]


def extract_en_words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", strip_eval_markers(text)).lower()
    return EN_WORD_RE.findall(text)


def levenshtein(a, b) -> int:
    n, m = len(a), len(b)
    if n == 0:
        return m
    if m == 0:
        return n
    if n < m:
        a, b = b, a
        n, m = m, n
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


def has_foreign_script(text: str) -> bool:
    return any(count_foreign_script(text).values())


def has_repeat_loop(text: str, min_span: int = 3, min_repeats: int = 6) -> bool:
    """True if any span of >=3 chars or >=3 tokens repeats consecutively >=6 times."""
    s = re.sub(r"\s+", "", text)
    if len(s) >= min_span * min_repeats:
        if re.search(r"(.{" + str(min_span) + r",24}?)\1{" + str(min_repeats - 1) + r",}", s):
            return True
    toks = tokenize_mixed(text)
    n = len(toks)
    if n >= min_span * min_repeats:
        for k in range(min_span, min(16, n // min_repeats + 1)):
            for i in range(0, n - k * min_repeats + 1):
                pat = toks[i:i + k]
                ok = True
                for r in range(1, min_repeats):
                    if toks[i + r * k:i + (r + 1) * k] != pat:
                        ok = False
                        break
                if ok:
                    return True
    return False


def compute_suite_metrics(records: list[dict]) -> dict:
    n = len(records)
    if n == 0:
        return {"n": 0}
    total_sec = sum(float(r.get("duration", 0.0)) for r in records)
    mer_dist = 0
    mer_ref_len = 0
    cer_dist = 0
    cer_ref_len = 0
    en_hits = 0
    en_total = 0
    lang_dist = Counter()
    lang_en_cnt = 0
    cjk_ge2 = 0
    swallow_zh = 0
    zero_cjk = 0
    foreign_utts = 0
    empty_cnt = 0
    repeat_cnt = 0

    # Digit subset
    dig_n = 0
    dig_cer_dist = 0
    dig_cer_len = 0
    dig_mer_dist = 0
    dig_mer_len = 0
    dig_span_hits = 0
    dig_span_total = 0

    for r in records:
        ref = r["ref"]
        hyp = r["hyp"]
        dlang = r.get("detected_lang", "") or ""
        lang_dist[dlang] += 1
        if dlang.lower() == "english":
            lang_en_cnt += 1

        if not hyp.strip():
            empty_cnt += 1
        if has_repeat_loop(hyp):
            repeat_cnt += 1
        if has_foreign_script(hyp):
            foreign_utts += 1

        ref_t = tokenize_mixed(ref)
        hyp_t = tokenize_mixed(hyp)
        ld_m = levenshtein(ref_t, hyp_t)
        mer_dist += ld_m
        mer_ref_len += len(ref_t)

        ref_c = tokenize_chars(ref)
        hyp_c = tokenize_chars(hyp)
        ld_c = levenshtein(ref_c, hyp_c)
        cer_dist += ld_c
        cer_ref_len += len(ref_c)

        ref_en = extract_en_words(ref)
        hyp_en = extract_en_words(hyp)
        if ref_en:
            en_hits += sum((Counter(ref_en) & Counter(hyp_en)).values())
            en_total += len(ref_en)

        ref_cjk_cnt = len(CJK_CHAR_RE.findall(ref))
        hyp_cjk_cnt = len(CJK_CHAR_RE.findall(hyp))
        if ref_cjk_cnt >= 2:
            cjk_ge2 += 1
            if hyp_cjk_cnt == 0:
                zero_cjk += 1
                swallow_zh += 1
            elif hyp_cjk_cnt < 0.3 * ref_cjk_cnt:
                swallow_zh += 1

        ref_digs = DIGIT_SPAN_RE.findall(ref)
        if ref_digs:
            dig_n += 1
            dig_cer_dist += ld_c
            dig_cer_len += len(ref_c)
            dig_mer_dist += ld_m
            dig_mer_len += len(ref_t)
            hyp_digs = DIGIT_SPAN_RE.findall(hyp)
            dig_span_hits += sum((Counter(ref_digs) & Counter(hyp_digs)).values())
            dig_span_total += len(ref_digs)

    out = {
        "n": n,
        "total_hours": round(total_sec / 3600.0, 4),
        "mer_pct": round(100.0 * mer_dist / max(1, mer_ref_len), 3),
        "mer_errors": mer_dist,
        "mer_ref_tokens": mer_ref_len,
        "cer_pct": round(100.0 * cer_dist / max(1, cer_ref_len), 3),
        "cer_errors": cer_dist,
        "cer_ref_chars": cer_ref_len,
        "en_word_recall_pct": round(100.0 * en_hits / max(1, en_total), 3) if en_total > 0 else None,
        "en_hits": en_hits,
        "en_total": en_total,
        "pred_lang_dist": dict(lang_dist.most_common()),
        "lang_misclass_en_pct": round(100.0 * lang_en_cnt / n, 3),
        "cjk_ge2_count": cjk_ge2,
        "swallow_zh_count": swallow_zh,
        "swallow_zh_pct": round(100.0 * swallow_zh / max(1, cjk_ge2), 3) if cjk_ge2 > 0 else None,
        "zero_cjk_count": zero_cjk,
        "zero_cjk_pct": round(100.0 * zero_cjk / max(1, cjk_ge2), 3) if cjk_ge2 > 0 else None,
        "foreign_script_utts": foreign_utts,
        "empty_hyp_count": empty_cnt,
        "repeat_loop_count": repeat_cnt,
        "digit_subset": {
            "n": dig_n,
            "cer_pct": round(100.0 * dig_cer_dist / max(1, dig_cer_len), 3) if dig_n > 0 else None,
            "mer_pct": round(100.0 * dig_mer_dist / max(1, dig_mer_len), 3) if dig_n > 0 else None,
            "digit_span_recall_pct": round(100.0 * dig_span_hits / max(1, dig_span_total), 3) if dig_span_total > 0 else None,
            "digit_span_hits": dig_span_hits,
            "digit_span_total": dig_span_total,
        },
    }
    return out


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_eval_frozen_sha256(eval_dir: pathlib.Path = EVAL_FROZEN_DIR) -> dict:
    sums_path = eval_dir / "SHA256SUMS.txt"
    assert sums_path.exists(), f"Missing {sums_path}"
    results = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, fname = line.split(None, 1)
        fname = fname.strip()
        fp = eval_dir / fname
        assert fp.exists(), f"Frozen eval file missing: {fp}"
        actual = sha256_file(fp)
        assert actual == expected, f"SHA256 MISMATCH for {fname}: expected={expected} actual={actual}"
        results[fname] = actual
    assert len(results) == 4, f"Expected 4 frozen eval files, got {len(results)}"
    return results


def build_prompt(context: str = "", language: Optional[str] = None) -> str:
    prefix = (
        f"<|im_start|>system\n{context}<|im_end|>\n"
        f"<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
        f"<|im_start|>assistant\n"
    )
    if language:
        prefix += f"language {language}<asr_text>"
    return prefix


class BatchedQwen3ASR:
    def __init__(self, model_dir: str | pathlib.Path = DEFAULT_MODEL_DIR, lora_dir: Optional[str | pathlib.Path] = None):
        from qwen_asr import Qwen3ASRModel

        self.model_dir = str(model_dir)
        self.lora_dir = str(lora_dir) if lora_dir else None
        t0 = time.perf_counter()
        self.wrapper = Qwen3ASRModel.from_pretrained(
            self.model_dir,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        )
        if self.lora_dir:
            from peft import PeftModel
            self.wrapper.model = PeftModel.from_pretrained(self.wrapper.model, self.lora_dir)
        self.model = self.wrapper.model
        self.processor = self.wrapper.processor
        self.model.eval()
        self.processor.tokenizer.padding_side = "left"
        if self.processor.tokenizer.pad_token_id is None:
            self.processor.tokenizer.pad_token_id = 151643
        self.load_time_s = round(time.perf_counter() - t0, 2)
        self._mask_cache = None

    def get_logit_mask_v2(self) -> LogitsProcessorList:
        if self._mask_cache is None:
            vocab_size = self.model.config.get_text_config().vocab_size
            allowed, stats = build_whitelist_mask(self.processor.tokenizer, vocab_size)
            self._mask_cache = (LogitsProcessorList([WhitelistLogitsProcessor(allowed, device="cuda:0")]), stats)
        return self._mask_cache[0]

    def get_logit_mask_stats(self) -> dict:
        if self._mask_cache is None:
            self.get_logit_mask_v2()
        return self._mask_cache[1]

    @torch.inference_mode()
    def infer_batch(
        self,
        wavs: list[np.ndarray],
        languages: list[Optional[str]],
        contexts: list[str],
        logits_processor=None,
        max_new_tokens: int = 256,
    ) -> list[tuple[str, str, str]]:
        prefixes = [build_prompt(ctx, lang) for ctx, lang in zip(contexts, languages)]
        inputs = self.processor(text=prefixes, audio=wavs, return_tensors="pt", padding=True)
        input_ids = inputs["input_ids"].to("cuda:0")
        attention_mask = inputs["attention_mask"].to("cuda:0")
        input_features = inputs["input_features"].to("cuda:0", dtype=torch.bfloat16)
        feature_attention_mask = inputs["feature_attention_mask"].to("cuda:0")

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

        thinker = self.model.base_model.model.thinker if self.lora_dir else self.model.thinker
        out_ids = thinker.generate(**gen_kwargs)
        gen_ids = out_ids[:, input_ids.shape[1]:].detach().cpu()

        results = []
        for idx, lang in enumerate(languages):
            raw_gen = self.processor.tokenizer.decode(gen_ids[idx], skip_special_tokens=False)
            if lang:
                det_lang = lang
                txt = raw_gen.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
            else:
                det_lang, txt = extract_transcript(raw_gen)
            results.append((det_lang, txt, raw_gen))
        del inputs, input_ids, attention_mask, input_features, feature_attention_mask, out_ids, gen_ids
        return results

    def _infer_with_oom_split(
        self,
        sub_items: list[dict],
        wavs: list[np.ndarray],
        langs: list[Optional[str]],
        ctxs: list[str],
        logits_processor,
        max_new_tokens: int,
    ) -> list[tuple[str, str, str]]:
        try:
            return self.infer_batch(wavs, langs, ctxs, logits_processor=logits_processor, max_new_tokens=max_new_tokens)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if len(sub_items) == 1:
                raise
            mid = len(sub_items) // 2
            left = self._infer_with_oom_split(
                sub_items[:mid], wavs[:mid], langs[:mid], ctxs[:mid], logits_processor, max_new_tokens
            )
            right = self._infer_with_oom_split(
                sub_items[mid:], wavs[mid:], langs[mid:], ctxs[mid:], logits_processor, max_new_tokens
            )
            return left + right

    def infer_dataset_resumable(
        self,
        items: list[dict],
        load_wav_fn: Callable[[dict], np.ndarray],
        out_jsonl: pathlib.Path,
        log_path: pathlib.Path,
        language_fn: Callable[[dict], Optional[str]],
        context_fn: Callable[[dict], str],
        logits_processor=None,
        max_new_tokens_fn: Optional[Callable[[dict], int]] = None,
        extra_fields_fn: Optional[Callable[[dict, str, str, str], dict]] = None,
        label: str = "eval",
        log_every: int = 200,
    ) -> int:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        done_uids = set()
        if out_jsonl.exists():
            with out_jsonl.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        done_uids.add(obj["uid"])
                    except Exception:
                        continue

        remaining = [x for x in items if x["uid"] not in done_uids]
        total = len(items)
        with log_path.open("a", encoding="utf-8") as lf:
            msg = f"[{time.strftime('%H:%M:%S')}] [{label}] total={total}, already_done={len(done_uids)}, remaining={len(remaining)}"
            lf.write(msg + "\n")
            lf.flush()
            print(msg, flush=True)

        if not remaining:
            return len(done_uids)

        remaining.sort(key=lambda x: float(x.get("duration", 0.0)))

        t_start = time.perf_counter()
        processed = 0
        audio_sec_done = 0.0
        last_logged = 0

        idx = 0
        batch_num = 0
        with out_jsonl.open("a", encoding="utf-8") as out_f, log_path.open("a", encoding="utf-8") as lf:
            while idx < len(remaining):
                # Strict <=5.5 GiB VRAM tiers on Windows WDDM
                dur0 = float(remaining[idx].get("duration", 0.0))
                if dur0 <= 6.0:
                    target_bs = 12
                elif dur0 <= 15.0:
                    target_bs = 6
                else:
                    target_bs = 2
                cand = remaining[idx:idx + target_bs]
                max_d = max(float(x.get("duration", 0.0)) for x in cand)
                if max_d > 15.0 and len(cand) > 2:
                    cand = cand[:2]
                elif max_d > 6.0 and len(cand) > 6:
                    cand = cand[:6]
                max_d = max(float(x.get("duration", 0.0)) for x in cand)

                wavs = [load_wav_fn(x) for x in cand]
                langs = [language_fn(x) for x in cand]
                ctxs = [context_fn(x) for x in cand]
                if max_new_tokens_fn is not None:
                    mnt = max(max_new_tokens_fn(x) for x in cand)
                else:
                    mnt = 352 if max_d > 18.0 else 256

                preds = self._infer_with_oom_split(cand, wavs, langs, ctxs, logits_processor, mnt)
                for item, (det_lang, txt, raw_gen), ctx_used, lang_used in zip(cand, preds, ctxs, langs):
                    rec = {
                        "uid": item["uid"],
                        "duration": item.get("duration", 0.0),
                        "ref": item["text"],
                        "hyp": txt,
                        "detected_lang": det_lang,
                        "raw_gen": raw_gen,
                        "forced_lang": lang_used,
                        "context": ctx_used,
                    }
                    if "tag" in item:
                        rec["tag"] = item["tag"]
                    if "language" in item:
                        rec["language"] = item["language"]
                    if "group_id" in item:
                        rec["group_id"] = item["group_id"]
                    if extra_fields_fn is not None:
                        rec.update(extra_fields_fn(item, det_lang, txt, raw_gen))
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out_f.flush()

                idx += len(cand)
                batch_num += 1
                processed += len(cand)
                audio_sec_done += sum(float(x.get("duration", 0.0)) for x in cand)

                if batch_num % 8 == 0:
                    torch.cuda.empty_cache()

                if processed - last_logged >= log_every or idx == len(remaining):
                    elapsed = max(1e-6, time.perf_counter() - t_start)
                    ups = processed / elapsed
                    rtf_x = audio_sec_done / elapsed
                    alloc_gib = torch.cuda.memory_allocated() / (1024**3)
                    peak_gib = torch.cuda.max_memory_reserved() / (1024**3)
                    msg = (
                        f"[{time.strftime('%H:%M:%S')}] [{label}] {len(done_uids) + processed}/{total} "
                        f"({ups:.2f} utts/s, {rtf_x:.1f}x RT, alloc={alloc_gib:.2f} peak_resv={peak_gib:.2f} GiB)"
                    )
                    lf.write(msg + "\n")
                    lf.flush()
                    print(msg, flush=True)
                    last_logged = processed

        torch.cuda.empty_cache()
        return len(done_uids) + processed

    def close(self):
        del self.model, self.wrapper
        gc.collect()
        torch.cuda.empty_cache()


def load_jsonl(path: pathlib.Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_self_test():
    """Verify bs=1 vs bs=8 equivalence, throughput, and VRAM on 12 varied-duration <MIX> dev samples."""
    dev_path = WORK / "prepared" / "cs_dev_clean_ready.jsonl"
    mix = [r for r in load_jsonl(dev_path) if r["tag"] == "<MIX>"]
    mix.sort(key=lambda r: float(r["duration"]))
    # Pick 12 evenly spaced varied durations
    idxs = [int(i * (len(mix) - 1) / 11) for i in range(12)]
    sample = [mix[i] for i in idxs]
    print(f"Self-test durations: {[round(float(x['duration']), 2) for x in sample]}")

    wavs = [load_audio_16k(x["audio_path"]) for x in sample]
    langs = [None] * len(sample)
    ctxs = [""] * len(sample)

    engine = BatchedQwen3ASR(DEFAULT_MODEL_DIR)
    print(f"Loaded base model in {engine.load_time_s}s")
    torch.cuda.reset_peak_memory_stats()

    # Warmup bs=1
    _ = engine.infer_batch([wavs[0]], [None], [""], max_new_tokens=64)
    torch.cuda.synchronize()

    # Run bs=1 sequential
    t0 = time.perf_counter()
    res_bs1 = []
    for i in range(len(sample)):
        res_bs1.append(engine.infer_batch([wavs[i]], [None], [""], max_new_tokens=256)[0])
    torch.cuda.synchronize()
    dt_bs1 = time.perf_counter() - t0

    # Run bs=8 (8 + 4)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    res_bs8 = engine.infer_batch(wavs[:8], langs[:8], ctxs[:8], max_new_tokens=256)
    res_bs8 += engine.infer_batch(wavs[8:], langs[8:], ctxs[8:], max_new_tokens=256)
    torch.cuda.synchronize()
    dt_bs8 = time.perf_counter() - t0
    peak_gib = torch.cuda.max_memory_reserved() / (1024**3)

    exact = 0
    for i, (r1, r8) in enumerate(zip(res_bs1, res_bs8)):
        same = (r1[0] == r8[0] and r1[1] == r8[1])
        if same:
            exact += 1
        else:
            print(f"  DIFF #{i} ({sample[i]['duration']:.2f}s):\n    bs1=({r1[0]}) {r1[1]}\n    bs8=({r8[0]}) {r8[1]}")

    m1 = compute_suite_metrics([{"ref": sample[i]["text"], "hyp": res_bs1[i][1], "detected_lang": res_bs1[i][0], "duration": sample[i]["duration"]} for i in range(len(sample))])
    m8 = compute_suite_metrics([{"ref": sample[i]["text"], "hyp": res_bs8[i][1], "detected_lang": res_bs8[i][0], "duration": sample[i]["duration"]} for i in range(len(sample))])
    total_dur = sum(float(x["duration"]) for x in sample)

    print(f"exact_match={exact}/12")
    print(f"bs=1: {dt_bs1:.2f}s ({len(sample)/dt_bs1:.2f} utts/s, {total_dur/dt_bs1:.1f}x RT), MER={m1['mer_pct']}%")
    print(f"bs=8: {dt_bs8:.2f}s ({len(sample)/dt_bs8:.2f} utts/s, {total_dur/dt_bs8:.1f}x RT), MER={m8['mer_pct']}%, peak_resv={peak_gib:.2f} GiB")
    print(f"MER diff={abs(m1['mer_pct'] - m8['mer_pct']):.3f}%")

    # Also test MP3 resampling speed & eval SHA256
    sums = verify_eval_frozen_sha256()
    print(f"Frozen eval SHA256 verified OK: {len(sums)} files")
    engine.close()

    assert exact >= 10 and abs(m1["mer_pct"] - m8["mer_pct"]) <= 0.3, "Self-test equivalence failed!"
    assert peak_gib <= 6.5, f"Peak VRAM too high: {peak_gib:.2f} GiB"
    print("SELF-TEST PASSED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
