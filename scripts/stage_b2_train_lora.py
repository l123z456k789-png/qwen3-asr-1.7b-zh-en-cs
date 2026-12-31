"""Stage B2: LoRA SFT on RTX 5060 (BF16 frozen audio_tower + target-only lm_head CE + exact token-norm grad accum + dynamic hotwords + live dev decode)."""
import argparse
import gc
import hashlib
import json
import math
import pathlib
import random
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model

from asr_eval_utils import (
    DEFAULT_MODEL_DIR,
    WORK,
    build_prompt,
    compute_suite_metrics,
    extract_transcript,
    load_audio_16k,
    load_jsonl,
)

PREP_DIR = WORK / "prepared"
TRAIN_PATH = PREP_DIR / "train_run1.jsonl"
VAL_LOSS_PATH = PREP_DIR / "val_loss_run1.jsonl"
VAL_DECODE_PATH = PREP_DIR / "val_decode_fast.jsonl"
GLOSSARY_PATH = PREP_DIR / "hotword_glossary.json"

CKPT_ROOT = WORK / "checkpoints" / "run1"
LOG_PATH = WORK / "logs" / "stage_b2_train.log"
METRICS_JSONL = WORK / "logs" / "stage_b2_train_metrics.jsonl"

LORA_REGEX = r"thinker\.model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
EXPECTED_TRAINABLE = 17_432_576

EN_CONTENT_RE = re.compile(r"[A-Za-z]{4,}")
EN_STOPWORDS = {
    "that", "this", "with", "from", "have", "were", "been", "they", "them", "their",
    "what", "when", "where", "which", "would", "could", "should", "about", "there",
    "here", "just", "like", "know", "think", "really", "very", "more", "some", "also",
    "into", "than", "then", "will", "your", "only", "because", "yeah", "okay", "well",
    "want", "going", "actually", "maybe", "doing", "does", "done", "even", "much", "many",
    "good", "time", "make", "take", "need", "feel", "mean", "said", "says", "something",
}


def log_line(msg: str, log_path: pathlib.Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts_msg = f"[{time.strftime('%H:%M:%S')}] {msg}"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(ts_msg + "\n")
        f.flush()
    print(ts_msg, flush=True)


def append_metric(rec: dict):
    METRICS_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with METRICS_JSONL.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()


def format_hotword_context(terms: list[str], rng: random.Random) -> str:
    r = rng.random()
    if r < 0.50:
        return ", ".join(terms)
    elif r < 0.75:
        return "热词：" + ", ".join(terms)
    else:
        return "\n".join(terms)


def build_dynamic_context(item: dict, epoch: int, seed: int, glossary: dict) -> str:
    """65% bare / 20% mixed pos+neg / 15% pure neg distractors (deterministic per (seed, epoch, uid))."""
    h = hashlib.md5(f"{seed}:{epoch}:{item['uid']}".encode("utf-8")).hexdigest()[:8]
    rng = random.Random(int(h, 16))
    p = rng.random()
    if p < 0.65:
        return ""

    text = item["text"]
    text_l = text.lower()
    all_dist_pool = glossary["en_terms"] + glossary["cn_terms"]

    def sample_neg(k: int) -> list[str]:
        negs = []
        seen = set()
        tries = 0
        while len(negs) < k and tries < k * 10:
            tries += 1
            cand = rng.choice(all_dist_pool)
            cl = cand.lower()
            if cl in seen or cl in text_l:
                continue
            seen.add(cl)
            negs.append(cand)
        return negs

    if p < 0.85:
        # 20%: mixed positive + negative
        seen_t = set()
        pos_cands = []
        for w in EN_CONTENT_RE.findall(text):
            wl = w.lower()
            if wl not in EN_STOPWORDS and wl not in seen_t:
                seen_t.add(wl)
                pos_cands.append(w)
        if pos_cands:
            rng.shuffle(pos_cands)
            n_pos = rng.randint(1, min(3, len(pos_cands)))
            terms = pos_cands[:n_pos] + sample_neg(rng.randint(4, 7))
        else:
            # Pure CN row without EN words: pure distractors
            terms = sample_neg(rng.randint(4, 7))
    else:
        # 15%: pure negative distractors
        terms = sample_neg(rng.randint(4, 8))

    if not terms:
        return ""
    rng.shuffle(terms)
    return format_hotword_context(terms, rng)


def prepare_single_inputs(processor, wav: np.ndarray, context: str, target_lang: str, target_text: str, device="cuda:0", dtype=torch.bfloat16):
    prefix = build_prompt(context=context, language=None)
    pref_inputs = processor(text=[prefix], audio=[wav], return_tensors="pt", padding=True)
    prompt_ids = pref_inputs["input_ids"][0]
    target_str = f"language {target_lang}<asr_text>{target_text}<|im_end|>"
    target_ids = processor.tokenizer.encode(target_str, add_special_tokens=False)
    target_tensor = torch.tensor(target_ids, dtype=prompt_ids.dtype)

    input_ids = torch.cat([prompt_ids, target_tensor], dim=0).unsqueeze(0).to(device)
    attention_mask = torch.ones_like(input_ids, device=device)
    labels = torch.full_like(input_ids, -100)
    labels[0, prompt_ids.shape[0]:] = target_tensor.to(device)

    input_features = pref_inputs["input_features"].to(device=device, dtype=dtype)
    feature_attention_mask = pref_inputs["feature_attention_mask"].to(device=device)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "input_features": input_features,
        "feature_attention_mask": feature_attention_mask,
        "labels": labels,
    }, len(target_ids)


def forward_target_only_ce(thinker, batch):
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    input_features = batch["input_features"]
    feature_attention_mask = batch["feature_attention_mask"]
    labels = batch["labels"]

    with torch.no_grad():
        audio_features = thinker.get_audio_features(
            input_features,
            feature_attention_mask=feature_attention_mask,
        )

    inputs_embeds = thinker.get_input_embeddings()(input_ids)
    audio_features = audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
    audio_mask = thinker.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds)
    inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_features)

    if torch.is_grad_enabled():
        inputs_embeds.requires_grad_(True)

    delta0 = (1 - attention_mask).sum(dim=-1).unsqueeze(1)
    position_ids, rope_deltas = thinker.get_rope_index(attention_mask)
    rope_deltas = rope_deltas - delta0

    outputs = thinker.model(
        attention_mask=attention_mask,
        position_ids=position_ids,
        inputs_embeds=inputs_embeds,
        use_cache=False,
    )
    hidden_states = outputs[0]

    shift_h = hidden_states[:, :-1, :]
    shift_l = labels[:, 1:]
    valid_mask = shift_l != -100
    valid_h = shift_h[valid_mask]
    valid_l = shift_l[valid_mask]
    valid_logits = thinker.lm_head(valid_h)
    loss = F.cross_entropy(valid_logits.float(), valid_l)
    return loss, int(valid_l.numel())


def get_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / max(1, warmup_steps)
    progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


@torch.inference_mode()
def run_validation(model, thinker, processor, val_loss_items, val_decode_items, wav_cache_loss, wav_cache_decode, step: int, log_path: pathlib.Path) -> dict:
    t0 = time.perf_counter()
    model.eval()
    thinker.audio_tower.eval()
    thinker.model.gradient_checkpointing_disable()
    processor.tokenizer.padding_side = "left"

    # 1. Exact dev CE loss (token-weighted across val_loss_items)
    loss_sum = 0.0
    tok_sum = 0
    for item in val_loss_items:
        wav = wav_cache_loss[item["uid"]]
        batch, n_tgt = prepare_single_inputs(processor, wav, "", item["target_lang"], item["text"])
        loss, nt = forward_target_only_ce(thinker, batch)
        loss_sum += float(loss.item()) * nt
        tok_sum += nt
    val_ce = loss_sum / max(1, tok_sum)

    # 2. Fast batched decode (bare mode, language=None, context="")
    sorted_items = sorted(val_decode_items, key=lambda x: float(x["duration"]))
    recs = []
    idx = 0
    while idx < len(sorted_items):
        d0 = float(sorted_items[idx]["duration"])
        bs = 16 if d0 <= 6.0 else (8 if d0 <= 15.0 else 4)
        cand = sorted_items[idx:idx + bs]
        max_d = max(float(x["duration"]) for x in cand)
        if max_d > 15.0 and len(cand) > 4:
            cand = cand[:4]
        elif max_d > 6.0 and len(cand) > 8:
            cand = cand[:8]
        max_d = max(float(x["duration"]) for x in cand)

        wavs = [wav_cache_decode[x["uid"]] for x in cand]
        prefixes = [build_prompt("", None) for _ in cand]
        inputs = processor(text=prefixes, audio=wavs, return_tensors="pt", padding=True)
        input_ids = inputs["input_ids"].to("cuda:0")
        attention_mask = inputs["attention_mask"].to("cuda:0")
        input_features = inputs["input_features"].to("cuda:0", dtype=torch.bfloat16)
        feature_attention_mask = inputs["feature_attention_mask"].to("cuda:0")
        mnt = 352 if max_d > 18.0 else 256

        try:
            out_ids = thinker.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                input_features=input_features,
                feature_attention_mask=feature_attention_mask,
                max_new_tokens=mnt,
                do_sample=False,
                eos_token_id=[151645, 151643],
                pad_token_id=151643,
                use_cache=True,
            )
            gen_ids = out_ids[:, input_ids.shape[1]:]
            for x, gid in zip(cand, gen_ids):
                raw_gen = processor.tokenizer.decode(gid, skip_special_tokens=False)
                det_lang, hyp = extract_transcript(raw_gen)
                recs.append({
                    "uid": x["uid"],
                    "bucket": x["bucket"],
                    "duration": x["duration"],
                    "ref": x["text"],
                    "hyp": hyp,
                    "detected_lang": det_lang,
                })
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            # Fallback bs=1 for this slice
            for x in cand:
                wv = wav_cache_decode[x["uid"]]
                inp = processor(text=[build_prompt("", None)], audio=[wv], return_tensors="pt", padding=True)
                iid = inp["input_ids"].to("cuda:0")
                am = inp["attention_mask"].to("cuda:0")
                ifeat = inp["input_features"].to("cuda:0", dtype=torch.bfloat16)
                fam = inp["feature_attention_mask"].to("cuda:0")
                oid = thinker.generate(
                    input_ids=iid, attention_mask=am, input_features=ifeat, feature_attention_mask=fam,
                    max_new_tokens=352 if float(x["duration"]) > 18.0 else 256,
                    do_sample=False, eos_token_id=[151645, 151643], pad_token_id=151643, use_cache=True,
                )
                raw_gen = processor.tokenizer.decode(oid[0, iid.shape[1]:], skip_special_tokens=False)
                det_lang, hyp = extract_transcript(raw_gen)
                recs.append({
                    "uid": x["uid"], "bucket": x["bucket"], "duration": x["duration"],
                    "ref": x["text"], "hyp": hyp, "detected_lang": det_lang,
                })
        idx += len(cand)

    m_mix = compute_suite_metrics([r for r in recs if r["bucket"] == "cs_dev_mix"])
    m_ez = compute_suite_metrics([r for r in recs if r["bucket"] == "emilia_zh_dev"])
    m_ee = compute_suite_metrics([r for r in recs if r["bucket"] == "emilia_en_dev"])

    # Restore train mode cleanly
    thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    thinker.audio_tower.eval()
    torch.cuda.empty_cache()

    dt = round(time.perf_counter() - t0, 1)
    res = {
        "step": step,
        "val_ce": round(val_ce, 5),
        "val_tokens": tok_sum,
        "val_cs_mix_bare_mer": m_mix.get("mer_pct", 0.0),
        "val_cs_mix_bare_cer": m_mix.get("cer_pct", 0.0),
        "val_cs_mix_en_rec": m_mix.get("en_word_recall_pct"),
        "val_cs_mix_mis_en": m_mix.get("lang_misclass_en_pct", 0.0),
        "val_cs_mix_swallow": m_mix.get("swallow_zh_pct", 0.0),
        "val_emilia_zh_cer": m_ez.get("cer_pct", 0.0),
        "val_emilia_en_wer": m_ee.get("mer_pct", 0.0),
        "val_elapsed_s": dt,
    }
    en_rec_v = res["val_cs_mix_en_rec"] if res["val_cs_mix_en_rec"] is not None else -1.0
    log_line(
        f"[VAL step={step:04d}] ce={val_ce:.4f} mix_MER={res['val_cs_mix_bare_mer']:.2f}% mis_EN={res['val_cs_mix_mis_en']:.1f}% "
        f"swallow={res['val_cs_mix_swallow']:.2f}% EN_rec={en_rec_v:.2f}% "
        f"EZ_CER={res['val_emilia_zh_cer']:.2f}% EE_WER={res['val_emilia_en_wer']:.2f}% ({dt}s)",
        log_path,
    )
    return res


def save_checkpoint(model, optimizer, state: dict, ckpt_dir: pathlib.Path, keep_full_opt: int = 2):
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(ckpt_dir))
    torch.save(optimizer.state_dict(), str(ckpt_dir / "optimizer.pt"))
    (ckpt_dir / "trainer_state.json").write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    # Prune old optimizer.pt to keep disk tidy (keep lightweight adapter weights!)
    all_ckpts = sorted([p for p in ckpt_dir.parent.iterdir() if p.is_dir() and p.name.startswith("step_")])
    if len(all_ckpts) > keep_full_opt:
        for old in all_ckpts[:-keep_full_opt]:
            op = old / "optimizer.pt"
            if op.exists():
                op.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--ckpt-root", default=str(CKPT_ROOT))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--resume", default="auto")
    parser.add_argument("--log-path", default=str(LOG_PATH))
    args = parser.parse_args()

    ckpt_root = pathlib.Path(args.ckpt_root)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_path = pathlib.Path(args.log_path)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    train_items = load_jsonl(TRAIN_PATH)
    val_loss_items = load_jsonl(VAL_LOSS_PATH)
    val_decode_items = load_jsonl(VAL_DECODE_PATH)
    glossary = json.loads(GLOSSARY_PATH.read_text(encoding="utf-8"))

    # Preload validation audio into RAM (small: ~1100 clips ~100MB float32!)
    log_line(f"Loading train={len(train_items)}, val_loss={len(val_loss_items)}, val_decode={len(val_decode_items)} ...", log_path)
    wav_cache_loss = {x["uid"]: load_audio_16k(x["audio_path"]) for x in val_loss_items}
    wav_cache_decode = {x["uid"]: wav_cache_loss[x["uid"]] if x["uid"] in wav_cache_loss else load_audio_16k(x["audio_path"]) for x in val_decode_items}

    from qwen_asr import Qwen3ASRModel

    wrapper = Qwen3ASRModel.from_pretrained(
        args.model_dir,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    )
    model = wrapper.model
    processor = wrapper.processor

    # Freeze EVERYTHING first
    for p in model.parameters():
        p.requires_grad_(False)

    # Check resume
    resume_ckpt = None
    if args.smoke_steps == 0 and args.resume == "auto":
        cands = sorted([p for p in ckpt_root.iterdir() if p.is_dir() and p.name.startswith("step_") and (p / "optimizer.pt").exists() and (p / "trainer_state.json").exists()])
        if cands:
            resume_ckpt = cands[-1]

    if resume_ckpt is not None:
        log_line(f"Resuming LoRA from {resume_ckpt}", log_path)
        model = PeftModel.from_pretrained(model, str(resume_ckpt), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05, bias="none", target_modules=LORA_REGEX,
        )
        model = get_peft_model(model, lora_cfg)

    thinker = model.base_model.model.thinker
    audio_trainable = sum(p.numel() for n, p in model.named_parameters() if "audio_tower" in n and p.requires_grad)
    decoder_trainable = sum(p.numel() for n, p in model.named_parameters() if "thinker.model.layers" in n and p.requires_grad)
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert audio_trainable == 0, f"audio_tower leaked trainable params: {audio_trainable}"
    assert total_trainable == decoder_trainable == EXPECTED_TRAINABLE, f"Unexpected trainable count: {total_trainable} vs {EXPECTED_TRAINABLE}"
    log_line(f"LoRA verified: audio_trainable={audio_trainable}, decoder_trainable={decoder_trainable}", log_path)

    thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    thinker.audio_tower.eval()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)

    # Precompute epoch macro-batches
    batches_by_epoch = []
    for ep in range(args.epochs):
        ep_items = train_items[:]
        ep_rng = random.Random(args.seed + ep)
        ep_rng.shuffle(ep_items)
        ep_batches = []
        for i in range(0, len(ep_items), args.grad_accum):
            chunk = ep_items[i:i + args.grad_accum]
            if len(chunk) < 16 and len(ep_batches) > 0:
                continue
            ep_batches.append(chunk)
        batches_by_epoch.append(ep_batches)

    steps_per_epoch = len(batches_by_epoch[0])
    total_steps = sum(len(b) for b in batches_by_epoch)
    warmup_steps = max(1, int(round(0.05 * total_steps)))
    log_line(f"Schedule: epochs={args.epochs}, steps_per_epoch={steps_per_epoch}, total_steps={total_steps}, warmup={warmup_steps}, lr={args.lr}, grad_accum={args.grad_accum}", log_path)

    global_step = 0
    start_epoch = 0
    start_batch_idx = 0
    base_dev = None
    best_score = float("inf")
    best_step = -1
    no_improve_evals = 0
    consec_nan = 0
    eval_history = []

    if resume_ckpt is not None:
        st = json.loads((resume_ckpt / "trainer_state.json").read_text(encoding="utf-8"))
        optimizer.load_state_dict(torch.load(str(resume_ckpt / "optimizer.pt"), map_location="cuda:0"))
        global_step = int(st["global_step"])
        start_epoch = int(st["next_epoch"])
        start_batch_idx = int(st["next_batch_idx"])
        base_dev = st["base_dev"]
        best_score = float(st["best_score"])
        best_step = int(st["best_step"])
        no_improve_evals = int(st["no_improve_evals"])
        eval_history = st.get("eval_history", [])
        log_line(f"Restored state: step={global_step}, next=ep{start_epoch}/b{start_batch_idx}, best_step={best_step} score={best_score:.3f}", log_path)

    # Smoke-test mode (Step 0 eval on tiny slice + 3 optimizer steps)
    if args.smoke_steps > 0:
        log_line(f"=== SMOKE TEST ({args.smoke_steps} steps) ===", log_path)
        smoke_dec = (
            [x for x in val_decode_items if x["bucket"] == "cs_dev_mix"][:8]
            + [x for x in val_decode_items if x["bucket"] == "emilia_zh_dev"][:8]
            + [x for x in val_decode_items if x["bucket"] == "emilia_en_dev"][:8]
        )
        smoke_val = run_validation(
            model, thinker, processor,
            val_loss_items[:40], smoke_dec,
            wav_cache_loss, wav_cache_decode, step=0, log_path=log_path,
        )
        torch.cuda.reset_peak_memory_stats()
        for s in range(args.smoke_steps):
            ts = time.perf_counter()
            mb = batches_by_epoch[0][s]
            wavs = [load_audio_16k(x["audio_path"]) for x in mb]
            ctxs = [build_dynamic_context(x, 0, args.seed, glossary) for x in mb]
            tids_lens = [len(processor.tokenizer.encode(f"language {x['target_lang']}<asr_text>{x['text']}<|im_end|>", add_special_tokens=False)) for x in mb]
            tot_tok = max(1, sum(tids_lens))

            lr_cur = get_lr(s, total_steps, args.lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_cur
            optimizer.zero_grad(set_to_none=True)
            loss_acc = 0.0
            for x, wv, cx in zip(mb, wavs, ctxs):
                batch, nt = prepare_single_inputs(processor, wv, cx, x["target_lang"], x["text"])
                loss, nt_act = forward_target_only_ce(thinker, batch)
                scaled = (loss * nt_act) / tot_tok
                scaled.backward()
                loss_acc += float(loss.detach().item()) * nt_act
            gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            macro_loss = loss_acc / tot_tok
            assert math.isfinite(macro_loss) and math.isfinite(gn), f"Non-finite in smoke: loss={macro_loss} gn={gn}"
            optimizer.step()
            torch.cuda.synchronize()
            peak_gib = torch.cuda.max_memory_reserved() / (1024**3)
            log_line(f"[SMOKE step {s+1}/{args.smoke_steps}] loss={macro_loss:.4f} gnorm={gn:.4f} lr={lr_cur:.2e} dt={time.perf_counter()-ts:.2f}s peak_resv={peak_gib:.2f} GiB", log_path)
            assert peak_gib <= 6.2, f"Peak VRAM exceeded 6.2 GiB: {peak_gib:.2f}"
        log_line("SMOKE TEST PASSED", log_path)
        return

    # Full training: Step 0 baseline validation if fresh
    if global_step == 0 and base_dev is None:
        v0 = run_validation(
            model, thinker, processor,
            val_loss_items, val_decode_items,
            wav_cache_loss, wav_cache_decode, step=0, log_path=log_path,
        )
        base_dev = v0
        v0["val_score"] = v0["val_cs_mix_bare_mer"]
        v0["eligible"] = True
        eval_history.append(v0)
        append_metric({"type": "val", **v0})
        best_score = v0["val_score"]
        best_step = 0
        best_dir = ckpt_root / "best_lora"
        if best_dir.exists():
            shutil.rmtree(best_dir)
        model.save_pretrained(str(best_dir))
        (ckpt_root / "best_val_info.json").write_text(json.dumps(v0, indent=2, ensure_ascii=False), encoding="utf-8")

    stop_training = False
    stop_reason = "completed"
    torch.cuda.reset_peak_memory_stats()

    with ThreadPoolExecutor(max_workers=2) as pool:
        for ep in range(start_epoch, args.epochs):
            ep_batches = batches_by_epoch[ep]
            b_start = start_batch_idx if ep == start_epoch else 0
            if b_start >= len(ep_batches):
                continue

            # Prefetch first batch of epoch
            nxt_futures = [pool.submit(load_audio_16k, x["audio_path"]) for x in ep_batches[b_start]]

            for b_idx in range(b_start, len(ep_batches)):
                ts = time.perf_counter()
                mb = ep_batches[b_idx]
                wavs = [f.result() for f in nxt_futures]

                # Kick off prefetch of next batch
                if b_idx + 1 < len(ep_batches):
                    nxt_futures = [pool.submit(load_audio_16k, x["audio_path"]) for x in ep_batches[b_idx + 1]]
                elif ep + 1 < args.epochs and batches_by_epoch[ep + 1]:
                    nxt_futures = [pool.submit(load_audio_16k, x["audio_path"]) for x in batches_by_epoch[ep + 1][0]]

                ctxs = [build_dynamic_context(x, ep, args.seed, glossary) for x in mb]
                tids_lens = [len(processor.tokenizer.encode(f"language {x['target_lang']}<asr_text>{x['text']}<|im_end|>", add_special_tokens=False)) for x in mb]
                tot_tok = max(1, sum(tids_lens))

                lr_cur = get_lr(global_step, total_steps, args.lr, warmup_steps)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_cur

                optimizer.zero_grad(set_to_none=True)
                loss_acc = 0.0
                tok_acc = 0
                oom_skips = 0
                for x, wv, cx in zip(mb, wavs, ctxs):
                    try:
                        batch, _ = prepare_single_inputs(processor, wv, cx, x["target_lang"], x["text"])
                        loss, nt_act = forward_target_only_ce(thinker, batch)
                        scaled = (loss * nt_act) / tot_tok
                        scaled.backward()
                        loss_acc += float(loss.detach().item()) * nt_act
                        tok_acc += nt_act
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        oom_skips += 1
                        log_line(f"WARN OOM skipped {x['uid']} (dur={x['duration']}s) oom_skips={oom_skips}", log_path)
                        if oom_skips > 3:
                            raise

                gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
                macro_loss = loss_acc / max(1, tok_acc)

                if (not math.isfinite(macro_loss)) or (not math.isfinite(gn)):
                    consec_nan += 1
                    optimizer.zero_grad(set_to_none=True)
                    log_line(f"WARN non-finite step={global_step+1} loss={macro_loss} gn={gn} consec_nan={consec_nan}", log_path)
                    if consec_nan >= 3:
                        stop_reason = "nan_abort"
                        stop_training = True
                        break
                    continue

                consec_nan = 0
                optimizer.step()
                global_step += 1
                dt = time.perf_counter() - ts

                if global_step % 10 == 0 or global_step == 1 or global_step == total_steps:
                    peak_gib = torch.cuda.max_memory_reserved() / (1024**3)
                    n_bare = sum(1 for c in ctxs if c == "")
                    log_line(
                        f"[TRN ep={ep+1}/{args.epochs} step={global_step:04d}/{total_steps}] "
                        f"loss={macro_loss:.4f} gnorm={gn:.3f} lr={lr_cur:.2e} tok={tok_acc} bare={n_bare}/{len(mb)} "
                        f"dt={dt:.2f}s peak={peak_gib:.2f}GiB",
                        log_path,
                    )
                    append_metric({
                        "type": "train", "epoch": ep + 1, "step": global_step,
                        "loss": round(macro_loss, 5), "grad_norm": round(gn, 4),
                        "lr": lr_cur, "tokens": tok_acc, "dt_s": round(dt, 3),
                        "peak_resv_gib": round(peak_gib, 3), "oom_skips": oom_skips,
                    })

                is_epoch_end = (b_idx == len(ep_batches) - 1)
                if (global_step % args.eval_every == 0) or is_epoch_end or (global_step == total_steps):
                    v = run_validation(
                        model, thinker, processor,
                        val_loss_items, val_decode_items,
                        wav_cache_loss, wav_cache_decode, step=global_step, log_path=log_path,
                    )
                    ez_pen = 0.5 * max(0.0, v["val_emilia_zh_cer"] - base_dev["val_emilia_zh_cer"])
                    ee_pen = 0.5 * max(0.0, v["val_emilia_en_wer"] - base_dev["val_emilia_en_wer"])
                    val_score = round(v["val_cs_mix_bare_mer"] + ez_pen + ee_pen, 4)
                    eligible = (
                        v["val_emilia_zh_cer"] <= base_dev["val_emilia_zh_cer"] + 1.5
                        and v["val_emilia_en_wer"] <= base_dev["val_emilia_en_wer"] + 1.5
                    )
                    v["val_score"] = val_score
                    v["eligible"] = eligible
                    eval_history.append(v)
                    append_metric({"type": "val", **v})

                    if eligible and val_score < best_score:
                        best_score = val_score
                        best_step = global_step
                        no_improve_evals = 0
                        best_dir = ckpt_root / "best_lora"
                        if best_dir.exists():
                            shutil.rmtree(best_dir)
                        model.save_pretrained(str(best_dir))
                        (ckpt_root / "best_val_info.json").write_text(json.dumps(v, indent=2, ensure_ascii=False), encoding="utf-8")
                        log_line(f"*** NEW BEST step={best_step} val_score={best_score:.3f} (mix_MER={v['val_cs_mix_bare_mer']}%, EZ={v['val_emilia_zh_cer']}%, EE={v['val_emilia_en_wer']}%) ***", log_path)
                    else:
                        if global_step >= 200:
                            no_improve_evals += 1

                    next_ep = ep + 1 if is_epoch_end else ep
                    next_bi = 0 if is_epoch_end else b_idx + 1
                    state = {
                        "global_step": global_step,
                        "next_epoch": next_ep,
                        "next_batch_idx": next_bi,
                        "base_dev": base_dev,
                        "best_score": best_score,
                        "best_step": best_step,
                        "no_improve_evals": no_improve_evals,
                        "eval_history": eval_history,
                    }
                    save_checkpoint(model, optimizer, state, ckpt_root / f"step_{global_step:04d}", keep_full_opt=2)

                    if global_step == 200 and v["val_cs_mix_bare_mer"] > base_dev["val_cs_mix_bare_mer"] + 3.0:
                        stop_reason = "divergence_abort_step200"
                        stop_training = True
                        break
                    if global_step >= 300 and no_improve_evals >= 3:
                        stop_reason = "early_stopping"
                        stop_training = True
                        break

            if stop_training:
                break

    summary = {
        "status": stop_reason,
        "global_step": global_step,
        "total_steps": total_steps,
        "best_step": best_step,
        "best_score": best_score,
        "base_dev": base_dev,
        "eval_history": eval_history,
    }
    (ckpt_root / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    log_line(f"=== TRAIN FINISHED reason={stop_reason} step={global_step} best_step={best_step} best_score={best_score:.3f} ===", log_path)

    del optimizer, model, wrapper
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
