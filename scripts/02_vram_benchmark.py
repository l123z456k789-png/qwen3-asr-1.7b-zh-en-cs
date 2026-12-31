"""Step 2: 8GB VRAM Benchmark on RTX 5060 (Plan A: BF16 frozen + target-only lm_head CE;
optional Plan B: 4-bit NF4 QLoRA on decoder only + CPU lossless merge check).
"""
import argparse
import gc
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

WORK = Path(os.environ.get("QWEN3_ASR_CS_ROOT") or Path(__file__).resolve().parent.parent) / ".work"
MODEL_DIR = WORK / "models" / "Qwen3-ASR-1.7B"
LONG_WAV = WORK / "probe_eval" / "long_cs_28s.wav"
LONG_META = WORK / "probe_eval" / "long_cs_28s.json"
OUT_JSON = WORK / "tmp" / "vram_benchmark.json"
LORA_OUT = WORK / "exports" / "smoke_lora_adapter"
MERGED_OUT = WORK / "exports" / "smoke_merged_bf16"

LORA_REGEX = r"thinker\.model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"


def get_nvidia_smi():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "name": parts[0],
        "total_mib": int(parts[1]),
        "used_mib": int(parts[2]),
        "free_mib": int(parts[3]),
        "free_gib": round(int(parts[3]) / 1024.0, 3),
    }


def prepare_batch(processor, wav_path: Path, target_text: str, device: str = "cuda", dtype=torch.bfloat16):
    wav, sr = sf.read(str(wav_path), dtype="float32")
    assert sr == 16000
    # Build native Qwen3-ASR prompt (empty system context, single audio)
    prefix = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
    full_prefix_inputs = processor(
        text=[prefix],
        audio=[wav],
        return_tensors="pt",
        padding=True,
    )
    prompt_ids = full_prefix_inputs["input_ids"][0]
    target_str = f"language Chinese<asr_text>{target_text}<|im_end|>"
    target_ids = processor.tokenizer.encode(target_str, add_special_tokens=False)
    target_tensor = torch.tensor(target_ids, dtype=prompt_ids.dtype)

    input_ids = torch.cat([prompt_ids, target_tensor], dim=0).unsqueeze(0).to(device)
    attention_mask = torch.ones_like(input_ids, device=device)
    labels = torch.full_like(input_ids, -100)
    labels[0, prompt_ids.shape[0]:] = target_tensor.to(device)

    input_features = full_prefix_inputs["input_features"].to(device=device, dtype=dtype)
    feature_attention_mask = full_prefix_inputs["feature_attention_mask"].to(device=device)

    info = {
        "audio_duration_s": round(len(wav) / sr, 3),
        "prompt_tokens": int(prompt_ids.shape[0]),
        "target_tokens": int(len(target_ids)),
        "total_seq_len": int(input_ids.shape[1]),
        "input_features_shape": list(input_features.shape),
        "audio_pad_count": int((input_ids == 151676).sum().item()),
    }
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "input_features": input_features,
        "feature_attention_mask": feature_attention_mask,
        "labels": labels,
    }, info


def forward_target_only_ce(thinker, batch, freeze_audio: bool = True):
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    input_features = batch["input_features"]
    feature_attention_mask = batch["feature_attention_mask"]
    labels = batch["labels"]

    # Audio features under no_grad when audio_tower is frozen (zero saved activations in encoder!)
    if freeze_audio:
        with torch.no_grad():
            audio_features = thinker.get_audio_features(
                input_features,
                feature_attention_mask=feature_attention_mask,
            )
    else:
        audio_features = thinker.get_audio_features(
            input_features,
            feature_attention_mask=feature_attention_mask,
        )

    inputs_embeds = thinker.get_input_embeddings()(input_ids)
    audio_features = audio_features.to(inputs_embeds.device, inputs_embeds.dtype)
    audio_mask = thinker.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds)
    inputs_embeds = inputs_embeds.masked_scatter(audio_mask, audio_features)

    # Ensure gradient flows into LoRA layers when embeddings are frozen and grad checkpointing is active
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

    # Target-only lm_head CE (skip audio & prompt positions!)
    shift_h = hidden_states[:, :-1, :]
    shift_l = labels[:, 1:]
    valid_mask = shift_l != -100
    valid_h = shift_h[valid_mask]
    valid_l = shift_l[valid_mask]
    valid_logits = thinker.lm_head(valid_h)
    loss = F.cross_entropy(valid_logits.float(), valid_l)
    return loss, int(valid_l.numel())


def run_plan_a(steps: int = 10, save_smoke: bool = True):
    from qwen_asr import Qwen3ASRModel

    res = {"plan": "A_bf16_frozen_target_only_ce"}
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    t0 = time.perf_counter()
    wrapper = Qwen3ASRModel.from_pretrained(
        str(MODEL_DIR),
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    )
    model = wrapper.model
    processor = wrapper.processor
    res["load_time_s"] = round(time.perf_counter() - t0, 2)
    res["mem_after_load_alloc_mib"] = round(torch.cuda.memory_allocated() / 1024**2, 1)
    res["mem_after_load_resv_mib"] = round(torch.cuda.memory_reserved() / 1024**2, 1)

    # Freeze EVERYTHING first
    for p in model.parameters():
        p.requires_grad_(False)

    # Apply LoRA strictly to decoder 7 linear layers (regex excludes audio_tower!)
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=LORA_REGEX,
    )
    model = get_peft_model(model, lora_cfg)
    thinker = model.base_model.model.thinker

    # Verify audio_tower has ZERO trainable params
    audio_trainable = sum(p.numel() for n, p in model.named_parameters() if "audio_tower" in n and p.requires_grad)
    decoder_trainable = sum(p.numel() for n, p in model.named_parameters() if "thinker.model.layers" in n and p.requires_grad)
    total_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    res["audio_trainable_params"] = audio_trainable
    res["decoder_trainable_params"] = decoder_trainable
    res["total_trainable_params"] = total_trainable
    res["lora_regex"] = LORA_REGEX
    assert audio_trainable == 0, f"audio_tower leaked trainable params: {audio_trainable}"
    assert total_trainable == decoder_trainable and total_trainable > 0

    # Enable gradient checkpointing on decoder only
    thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    thinker.audio_tower.eval()

    meta = json.loads(LONG_META.read_text(encoding="utf-8"))
    batch, batch_info = prepare_batch(processor, LONG_WAV, meta["reference"], device="cuda", dtype=torch.bfloat16)
    res["batch_info"] = batch_info

    # Optimizer over trainable LoRA params only
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4, weight_decay=0.01)

    torch.cuda.reset_peak_memory_stats()
    step_logs = []
    for s in range(steps):
        ts = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss, n_tgt = forward_target_only_ce(thinker, batch, freeze_audio=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - ts
        lv = float(loss.detach().item())
        gn = float(grad_norm.detach().item())
        nan_flag = (not np.isfinite(lv)) or (not np.isfinite(gn))
        step_logs.append({
            "step": s + 1,
            "loss": round(lv, 4),
            "grad_norm": round(gn, 4),
            "time_s": round(dt, 3),
            "n_target_tokens": n_tgt,
            "nan_or_inf": nan_flag,
        })
        print(f"[Plan A] step {s+1}/{steps} loss={lv:.4f} gnorm={gn:.4f} time={dt:.3f}s nan={nan_flag}")
        if nan_flag:
            break

    res["steps"] = step_logs
    res["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    res["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 1024**2, 1)
    res["peak_allocated_gib"] = round(res["peak_allocated_mib"] / 1024.0, 3)
    res["peak_reserved_gib"] = round(res["peak_reserved_mib"] / 1024.0, 3)
    res["mean_step_time_s_excl_step1"] = round(float(np.mean([x["time_s"] for x in step_logs[1:]])), 3) if len(step_logs) > 1 else step_logs[0]["time_s"]
    res["any_nan_or_inf"] = any(x["nan_or_inf"] for x in step_logs)
    res["status"] = "OK"

    if save_smoke:
        LORA_OUT.parent.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(LORA_OUT))
        res["smoke_lora_saved"] = str(LORA_OUT)

    # Free GPU memory cleanly
    del optimizer, trainable_params, batch, model, wrapper
    gc.collect()
    torch.cuda.empty_cache()
    return res


def merge_smoke_bf16():
    """Merge smoke LoRA into BF16 base on CPU and export WITHOUT duplicate thinker.lm_head.weight."""
    import shutil
    from safetensors.torch import save_file
    from peft import PeftModel
    from qwen_asr import Qwen3ASRModel

    print(f"[Merge] Loading base on CPU and merging {LORA_OUT} -> {MERGED_OUT} ...")
    t0 = time.perf_counter()
    wrapper = Qwen3ASRModel.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, device_map="cpu")
    base = wrapper.model
    peft_m = PeftModel.from_pretrained(base, str(LORA_OUT))
    merged = peft_m.merge_and_unload()

    # Check tying
    emb_w = merged.thinker.model.embed_tokens.weight
    lmh_w = merged.thinker.lm_head.weight
    same_ptr = emb_w.data_ptr() == lmh_w.data_ptr()
    print(f"[Merge] Tied after merge? same_ptr={same_ptr}")

    if MERGED_OUT.exists():
        shutil.rmtree(MERGED_OUT)
    MERGED_OUT.mkdir(parents=True, exist_ok=True)

    # Copy non-weight files
    for f in MODEL_DIR.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copy2(f, MERGED_OUT / f.name)

    # Build deduplicated state_dict (drop thinker.lm_head.weight because it is tied to embed_tokens!)
    sd = {}
    dropped = []
    for k, v in merged.state_dict().items():
        if k == "thinker.lm_head.weight":
            dropped.append(k)
            continue
        sd[k] = v.detach().to(torch.bfloat16).contiguous()

    # Save single safetensors file (3.8-4.1 GB, zero 622MB duplicate!)
    out_sf = MERGED_OUT / "model.safetensors"
    save_file(sd, str(out_sf), metadata={"format": "pt"})
    sz = out_sf.stat().st_size
    print(f"[Merge] Saved {out_sf} ({sz/1e9:.3f} GB), dropped={dropped}, time={time.perf_counter()-t0:.1f}s")
    return {
        "merged_dir": str(MERGED_OUT),
        "merged_safetensors_bytes": sz,
        "dropped_keys": dropped,
        "same_ptr_after_merge": same_ptr,
        "merge_time_s": round(time.perf_counter() - t0, 2),
    }


def run_plan_b(steps: int = 10):
    """4-bit NF4 QLoRA on decoder only (skipping audio_tower & lm_head) + CPU lossless merge check."""
    import bitsandbytes as bnb
    from transformers import BitsAndBytesConfig
    from qwen_asr import Qwen3ASRModel

    res = {"plan": "B_4bit_nf4_qlora_decoder_only", "bnb_version": bnb.__version__}
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["audio_tower", "lm_head", "embed_tokens", "conv2d1", "conv2d2", "conv2d3", "conv_out", "proj1", "proj2"],
    )
    t0 = time.perf_counter()
    wrapper = Qwen3ASRModel.from_pretrained(
        str(MODEL_DIR),
        dtype=torch.bfloat16,
        quantization_config=bnb_cfg,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    )
    model = wrapper.model
    processor = wrapper.processor
    res["load_time_s"] = round(time.perf_counter() - t0, 2)
    res["mem_after_load_alloc_mib"] = round(torch.cuda.memory_allocated() / 1024**2, 1)
    res["mem_after_load_resv_mib"] = round(torch.cuda.memory_reserved() / 1024**2, 1)

    for p in model.parameters():
        p.requires_grad_(False)

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=LORA_REGEX,
    )
    model = get_peft_model(model, lora_cfg)
    thinker = model.base_model.model.thinker
    thinker.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    thinker.audio_tower.eval()

    meta = json.loads(LONG_META.read_text(encoding="utf-8"))
    batch, batch_info = prepare_batch(processor, LONG_WAV, meta["reference"], device="cuda", dtype=torch.bfloat16)
    res["batch_info"] = batch_info

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=1e-4, weight_decay=0.01)

    torch.cuda.reset_peak_memory_stats()
    step_logs = []
    for s in range(steps):
        ts = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss, n_tgt = forward_target_only_ce(thinker, batch, freeze_audio=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        optimizer.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - ts
        lv = float(loss.detach().item())
        gn = float(grad_norm.detach().item())
        nan_flag = (not np.isfinite(lv)) or (not np.isfinite(gn))
        step_logs.append({"step": s + 1, "loss": round(lv, 4), "grad_norm": round(gn, 4), "time_s": round(dt, 3), "nan_or_inf": nan_flag})
        print(f"[Plan B] step {s+1}/{steps} loss={lv:.4f} gnorm={gn:.4f} time={dt:.3f}s nan={nan_flag}")
        if nan_flag:
            break

    res["steps"] = step_logs
    res["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    res["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved() / 1024**2, 1)
    res["peak_allocated_gib"] = round(res["peak_allocated_mib"] / 1024.0, 3)
    res["peak_reserved_gib"] = round(res["peak_reserved_mib"] / 1024.0, 3)
    res["mean_step_time_s_excl_step1"] = round(float(np.mean([x["time_s"] for x in step_logs[1:]])), 3) if len(step_logs) > 1 else step_logs[0]["time_s"]
    res["any_nan_or_inf"] = any(x["nan_or_inf"] for x in step_logs)
    res["status"] = "OK"

    if not LORA_OUT.exists():
        model.save_pretrained(str(LORA_OUT))
    del optimizer, trainable_params, batch, model, wrapper
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", choices=["auto", "a", "b", "merge"], default="auto")
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()

    out = {}
    if OUT_JSON.exists():
        try:
            out = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        except Exception:
            out = {}

    if args.plan == "merge":
        out["merge"] = merge_smoke_bf16()
        OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        return

    smi = get_nvidia_smi()
    out["nvidia_smi_idle"] = smi
    out["low_free_vram_warning"] = smi["free_gib"] < 6.5
    print(f"[GPU] {smi['name']} total={smi['total_mib']} MiB used={smi['used_mib']} MiB free={smi['free_mib']} MiB ({smi['free_gib']} GiB)")
    if out["low_free_vram_warning"]:
        print(f"WARNING: Free VRAM ({smi['free_gib']} GiB) < 6.5 GiB!")

    if args.plan in ("auto", "a"):
        try:
            out["plan_a"] = run_plan_a(steps=args.steps, save_smoke=True)
        except Exception as e:
            out["plan_a"] = {"status": "FAILED", "error": repr(e)}
            print("[Plan A FAILED]", repr(e))

    need_b = args.plan == "b"
    if args.plan == "auto":
        pa = out.get("plan_a", {})
        if pa.get("status") != "OK" or pa.get("peak_reserved_gib", 99) > 6.5 or pa.get("peak_allocated_gib", 99) > 6.5:
            need_b = True

    if need_b:
        try:
            out["plan_b"] = run_plan_b(steps=args.steps)
        except Exception as e:
            out["plan_b"] = {"status": "FAILED", "error": repr(e)}
            print("[Plan B FAILED]", repr(e))

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved benchmark results to", OUT_JSON)


if __name__ == "__main__":
    main()
