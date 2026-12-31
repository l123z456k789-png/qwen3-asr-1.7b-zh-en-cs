"""Step 1: Inspect Qwen/Qwen3-ASR-1.7B checkpoint structure, weight tying, and special tokens."""
import hashlib
import json
import os
import struct
from pathlib import Path

WORK = Path(os.environ.get("QWEN3_ASR_CS_ROOT") or Path(__file__).resolve().parent.parent) / ".work"
MODEL_DIR = WORK / "models" / "Qwen3-ASR-1.7B"
OUT_JSON = WORK / "tmp" / "model_inspection.json"


def read_safetensors_header(path: Path):
    with open(path, "rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return 8 + header_len, header


def sha256_slice(path: Path, start: int, end: int) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        f.seek(start)
        remaining = end - start
        while remaining > 0:
            chunk = f.read(min(remaining, 8 * 1024 * 1024))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()


def main():
    report = {"model_dir": str(MODEL_DIR)}

    # 1. Inspect config.json
    cfg = json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))
    report["architectures"] = cfg.get("architectures")
    report["model_type"] = cfg.get("model_type")
    report["transformers_version"] = cfg.get("transformers_version")
    tc = cfg.get("thinker_config", {})
    report["top_tie_word_embeddings"] = cfg.get("tie_word_embeddings", "<ABSENT>")
    report["text_tie_word_embeddings"] = tc.get("text_config", {}).get("tie_word_embeddings", "<ABSENT>")
    report["audio_tie_word_embeddings"] = tc.get("audio_config", {}).get("tie_word_embeddings", "<ABSENT>")
    report["config_audio_ids"] = {
        "audio_start_token_id": tc.get("audio_start_token_id"),
        "audio_end_token_id": tc.get("audio_end_token_id"),
        "audio_token_id": tc.get("audio_token_id"),
    }

    # 2. Inspect safetensors headers directly (zero full RAM load)
    shard_info = {}
    special_tensors = {}
    for sf in sorted(MODEL_DIR.glob("model-*.safetensors")):
        base_off, hdr = read_safetensors_header(sf)
        hdr.pop("__metadata__", None)
        shard_info[sf.name] = {"file_bytes": sf.stat().st_size, "num_tensors": len(hdr)}
        for k, meta in hdr.items():
            if "embed_tokens" in k or "lm_head" in k:
                o0, o1 = meta["data_offsets"]
                abs0, abs1 = base_off + o0, base_off + o1
                sha = sha256_slice(sf, abs0, abs1)
                special_tensors[k] = {
                    "shard": sf.name,
                    "dtype": meta["dtype"],
                    "shape": meta["shape"],
                    "data_offsets": [o0, o1],
                    "byte_size": o1 - o0,
                    "sha256": sha,
                }
    report["shards"] = shard_info
    report["special_tensors"] = special_tensors

    # Check tying on disk
    emb = special_tensors.get("thinker.model.embed_tokens.weight")
    lmh = special_tensors.get("thinker.lm_head.weight")
    if emb and lmh:
        report["disk_lm_head_duplicated"] = True
        report["disk_same_offsets"] = (emb["shard"] == lmh["shard"] and emb["data_offsets"] == lmh["data_offsets"])
        report["disk_byte_identical"] = (emb["sha256"] == lmh["sha256"])
        report["disk_duplicate_bytes"] = lmh["byte_size"] if not report["disk_same_offsets"] else 0
    else:
        report["disk_lm_head_duplicated"] = False

    # 3. Module hierarchy from index
    idx = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    prefixes = {}
    for k in wm:
        parts = k.split(".")
        if len(parts) >= 4 and parts[2] == "layers":
            p = ".".join(parts[:3]) + ".*"
        else:
            p = ".".join(parts[:3]) if len(parts) >= 3 else k
        prefixes[p] = prefixes.get(p, 0) + 1
    report["tensor_count"] = len(wm)
    report["module_groups"] = dict(sorted(prefixes.items()))

    # 4. Special tokens from tokenizer_config.json
    tcfg = json.loads((MODEL_DIR / "tokenizer_config.json").read_text(encoding="utf-8"))
    added = tcfg.get("added_tokens_decoder", {})
    key_names = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>",
        "<asr_text>", "<non_speech>", "<think>", "</think>",
    ]
    tok_map = {}
    for tid, meta in added.items():
        if meta.get("content") in key_names:
            tok_map[meta["content"]] = {"id": int(tid), "special": meta.get("special")}
    report["special_tokens"] = tok_map
    report["total_added_tokens"] = len(added)
    report["tokenizer_class"] = tcfg.get("tokenizer_class")
    report["eos_token"] = tcfg.get("eos_token")
    report["pad_token"] = tcfg.get("pad_token")

    # 5. Chat template
    ct = json.loads((MODEL_DIR / "chat_template.json").read_text(encoding="utf-8"))
    report["chat_template"] = ct.get("chat_template")

    # 6. Check runtime data_ptr via torch + transformers/qwen_asr if available
    try:
        import torch
        from qwen_asr import Qwen3ASRModel
        wrapper = Qwen3ASRModel.from_pretrained(str(MODEL_DIR), dtype=torch.bfloat16, device_map="cpu")
        m = wrapper.model
        emb_w = m.thinker.model.embed_tokens.weight
        lmh_w = m.thinker.lm_head.weight
        report["runtime_check"] = {
            "model_class": type(m).__name__,
            "top_children": [n for n, _ in m.named_children()],
            "thinker_children": [n for n, _ in m.thinker.named_children()],
            "audio_tower_children": [n for n, _ in m.thinker.audio_tower.named_children()],
            "decoder_children": [n for n, _ in m.thinker.model.named_children()],
            "decoder_layer0_modules": [n for n, _ in m.thinker.model.layers[0].named_modules() if n],
            "embed_data_ptr": int(emb_w.data_ptr()),
            "lm_head_data_ptr": int(lmh_w.data_ptr()),
            "same_data_ptr": emb_w.data_ptr() == lmh_w.data_ptr(),
            "same_untyped_storage": emb_w.untyped_storage().data_ptr() == lmh_w.untyped_storage().data_ptr(),
            "byte_equal": bool(torch.equal(emb_w, lmh_w)),
            "vocab_size_actual": list(emb_w.shape),
            "param_count_total": sum(p.numel() for p in m.parameters()),
            "param_count_audio_tower": sum(p.numel() for p in m.thinker.audio_tower.parameters()),
            "param_count_decoder": sum(p.numel() for p in m.thinker.model.parameters()),
            "param_count_lm_head": sum(p.numel() for p in m.thinker.lm_head.parameters()),
            "tie_word_embeddings_cfg": getattr(m.config, "tie_word_embeddings", None),
            "thinker_tie_cfg": getattr(m.thinker.config, "tie_word_embeddings", None),
            "text_tie_cfg": getattr(m.thinker.config.text_config, "tie_word_embeddings", None),
        }
        # Test chat template rendering
        proc = wrapper.processor
        msgs = [
            {"role": "system", "content": "热词: PyTorch, LoRA"},
            {"role": "user", "content": [{"type": "audio", "audio": "dummy.wav"}]},
        ]
        rendered = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        report["runtime_check"]["rendered_prompt_with_context"] = rendered
        msgs_empty = [
            {"role": "system", "content": ""},
            {"role": "user", "content": [{"type": "audio", "audio": "dummy.wav"}]},
        ]
        report["runtime_check"]["rendered_prompt_empty"] = proc.apply_chat_template(
            msgs_empty, add_generation_prompt=True, tokenize=False
        )
        # Check tokenizer encoding of "language Chinese<asr_text>"
        tok = proc.tokenizer
        for s in ["language Chinese<asr_text>", "language English<asr_text>", "language <asr_text>", "<asr_text>"]:
            report["runtime_check"][f"tok_{s}"] = tok.encode(s, add_special_tokens=False)
    except Exception as e:
        report["runtime_check_error"] = repr(e)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
