"""Stage B3: Lossless CPU merge of LoRA adapter into BF16 base WITHOUT duplicate thinker.lm_head.weight."""
import argparse
import json
import pathlib
import shutil
import struct
import time

import torch
from peft import PeftModel
from safetensors.torch import save_file

from asr_eval_utils import DEFAULT_MODEL_DIR, WORK


def read_safetensors_keys(path: pathlib.Path) -> list[str]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    return [k for k in header.keys() if k != "__metadata__"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-dir", default=str(DEFAULT_MODEL_DIR))
    parser.add_argument("--lora-dir", default=str(WORK / "checkpoints" / "run1" / "best_lora"))
    parser.add_argument("--out-dir", default=str(WORK / "exports" / "ft_run1_merged_bf16"))
    args = parser.parse_args()

    base_dir = pathlib.Path(args.base_dir)
    lora_dir = pathlib.Path(args.lora_dir)
    out_dir = pathlib.Path(args.out_dir)

    from qwen_asr import Qwen3ASRModel

    t0 = time.perf_counter()
    print(f"[B3] Loading base BF16 on CPU from {base_dir} and merging {lora_dir} ...", flush=True)
    wrapper = Qwen3ASRModel.from_pretrained(str(base_dir), dtype=torch.bfloat16, device_map="cpu")
    base = wrapper.model
    peft_m = PeftModel.from_pretrained(base, str(lora_dir))
    merged = peft_m.merge_and_unload()

    emb_w = merged.thinker.model.embed_tokens.weight
    lmh_w = merged.thinker.lm_head.weight
    same_ptr = emb_w.data_ptr() == lmh_w.data_ptr()
    assert same_ptr, "embed_tokens and lm_head are NOT tied after merge!"
    print(f"[B3] Verified tie_word_embeddings after merge: same_ptr={same_ptr}", flush=True)

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    copied = []
    for f in base_dir.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copy2(f, out_dir / f.name)
            copied.append(f.name)

    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert "thinker_config" in cfg, "Missing thinker_config in config.json!"

    sd = {}
    dropped = []
    for k, v in merged.state_dict().items():
        if k == "thinker.lm_head.weight":
            dropped.append(k)
            continue
        sd[k] = v.detach().to(torch.bfloat16).contiguous()

    out_sf = out_dir / "model.safetensors"
    save_file(sd, str(out_sf), metadata={"format": "pt"})
    sz = out_sf.stat().st_size

    keys = read_safetensors_keys(out_sf)
    assert "thinker.lm_head.weight" not in keys, "Duplicate thinker.lm_head.weight leaked into output!"
    assert "thinker.model.embed_tokens.weight" in keys, "Missing embed_tokens!"

    manifest = {
        "base_dir": str(base_dir),
        "lora_dir": str(lora_dir),
        "out_dir": str(out_dir),
        "safetensors_bytes": sz,
        "safetensors_gb": round(sz / 1e9, 3),
        "num_tensors": len(keys),
        "dropped_keys": dropped,
        "same_ptr_after_merge": same_ptr,
        "has_thinker_config": True,
        "copied_files": sorted(copied),
        "merge_time_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "merge_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[B3] DONE saved {out_sf} ({manifest['safetensors_gb']} GB, {len(keys)} tensors, dropped={dropped}, {manifest['merge_time_s']}s)", flush=True)


if __name__ == "__main__":
    main()
