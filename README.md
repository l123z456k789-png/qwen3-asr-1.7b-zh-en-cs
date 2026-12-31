# qwen3-asr-1.7b-zh-en-cs

**Single-mode Simplified Chinese + English Code-Switching faithful speech recognition (`Qwen3-ASR-1.7B` LoRA fine-tune)** — works out of the box with zero configuration in `bare` auto-detection mode, stops misclassifying Mandarin-English utterances as English, suppresses hotword hallucination to `0.0%`, and ships quantized GGUF + `mmproj` weights for local offline inference.

> **Quick Links**  
> [🤗 Hugging Face Weights](https://huggingface.co/baibai007/qwen3-asr-1.7b-zh-en-cs) · [魔搭 ModelScope (CN Fast Mirror)](https://modelscope.cn/models/baibai007/qwen3-asr-1.7b-zh-en-cs) · [Android Offline APK (Release v1.0.0)](https://github.com/l123z456k789-png/qwen3-asr-1.7b-zh-en-cs/releases/tag/v1.0.0) · [中文文档 (README_CN.md)](./README_CN.md) · [Phase 2 Report](./docs/phase2_autonomous_run_report.md)
>
> **Licenses (Separated)**: Code & docs under **Apache-2.0** ([LICENSE](./LICENSE)) · Derived model weights under **CC BY-NC-SA 4.0** — **non-commercial & academic research only** ([LICENSE-WEIGHTS](./LICENSE-WEIGHTS))
>
> **Ecosystem Compatibility**: Drop-in compatible with [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (`b13815` / PR #33135 `llama-mtmd-cli` & `llama-server`), `CrispASR`, and `Handy`.

---

## Highlights

- **Single-mode Simplified Chinese + English Faithful Dictation**: Preserves natural Mandarin-English code-switching without forced translation, speaker-swallowing, or dropping real fillers (`嗯` / `呃` / `uh` / `um`).
- **Zero-config `bare` Auto-Detection Fixed**: On `cs_test <MIX>` (`408` utterances), `English` misclassification drops from **`32.843%` → `5.637%`** (`-27.206%`), Chinese-swallowing drops from **`8.505%` → `2.835%`**, repeat loops drop from **`2` → `0`**, and MER drops from **`9.358%` → `3.777%`** (`-5.581%`).
- **Hotword Positive Gain with Zero Hallucination**: Dynamic `system context` augmentation (`65% empty / 20% mixed / 15% negative-only` per epoch, glossary strictly from `train_run1`) cuts `cs_test <MIX> hotwords` MER from **`10.138%` → `3.610%`** (`-6.528%`), boosts true hotword recall from **`93.536%` → `95.817%`**, and keeps distractor hallucination at **`0.000%`**.
- **Zero Catastrophic Forgetting on Monolingual Speech**:
  - `cs_test <CN>` bare CER: `3.520%` → **`2.909%`** (foreign script garbage: `6` → **`0`**)
  - `cs_test <EN>` bare WER/MER: `8.142%` → **`7.958%`**
  - `emilia_zh_test` bare CER: `8.292%` → **`8.288%`**
  - `emilia_en_test` bare WER: `5.402%` → **`4.379%`** (Arabic digit recall surged **`64.921%` → `91.099%`**, `+26.178%`)
- **Single-GPU 8GB Native BF16 LoRA Recipe**: Frozen `audio_tower` + decoder-only LoRA (`r=16, alpha=32, dropout=0.05`, `17,432,576` trainable params) + target-only `lm_head` FP32 CE + gradient checkpointing (`use_reentrant=False`) + SDPA + exact token-normalized `grad_accum=32`. Peak reserved VRAM: **`5.11 GiB`** on an RTX 5060 Laptop (8GB) with zero NaN / OOM.
- **Windows WDDM Shared-VRAM Spill Fix**: During variable-length batched evaluation on Windows, PyTorch's caching allocator can spill `reserved` memory to `20–24 GiB` shared RAM (slowing throughput to `11.4x RT`). Patching `asr_eval_utils.py` with `bs=12/6/2`, `torch.cuda.empty_cache()` every 8 batches, explicit `del`, and `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128` keeps VRAM at `4.97–5.72 GiB` and restores **`50x RT`**.
- **Quantized Edge Artifacts (Zero Drop on 6-Sample Regression)**: Both `Q8_0` (`1,749.45 MB`) and `Q4_K_M` (`1,056.11 MB`) achieve **zero drop on the 6-sample regression suite** vs BF16 (`180.63%` base → **`2.62%`** FT BF16 / `Q8_0` / `Q4_K_M`).

---

## Frozen Benchmark Results (4 Independent Eval Sets)

All metrics below are reproduced verbatim from [docs/phase2_autonomous_run_report.md](./docs/phase2_autonomous_run_report.md). All 4 frozen test sets (`cs_test_gold_nofil`, `ascend_test`, `emilia_zh_test`, `emilia_en_test`) are SHA-256 locked with **0** overlap in speakers, `group_id`, UIDs, or audio paths against training/dev data.

| Eval Suite & Mode | Metric | Base (`Qwen3-ASR-1.7B`) | Fine-Tuned (`Run 1`) | Delta |
|---|---|---:|---:|---:|
| **`cs_test <MIX>` `bare`** (`408`) | MER / CER | `9.358%` / `12.867%` | **`3.777%` / `4.025%`** | **`-5.581%` / `-8.842%`** |
| **`cs_test <MIX>` `bare`** | EN Word Recall | `88.590%` | **`91.517%`** | **`+2.927%`** |
| **`cs_test <MIX>` `bare`** | Misclassified `EN` / Swallowed `ZH` | `32.843%` / `8.505%` | **`5.637%` / `2.835%`** | **`-27.206%` / `-5.670%`** |
| **`cs_test <MIX>` `bare`** | Repeat Loops | `2` | **`0`** | **`-2`** |
| **`cs_test <MIX>` `force_zh`** (`408`) | MER / EN Recall | `4.103%` / `88.590%` | **`3.570%` / `91.517%`** | **`-0.533%` / `+2.927%`** |
| **`cs_test <MIX>` `hotwords`** (`408`) | MER / EN Recall | `10.138%` / `89.665%` | **`3.610%` / `92.593%`** | **`-6.528%` / `+2.928%`** |
| **`cs_test <MIX>` `hotwords`** | Misclassified `EN` / Swallowed `ZH` | `38.971%` / `10.309%` | **`5.392%` / `2.835%`** | **`-33.579%` / `-7.474%`** |
| **`cs_test <MIX>` `hotwords`** | Distractor Hallucination / True Recall | `0.000%` / `93.536%` | **`0.000%` / `95.817%`** | `+0.000%` / `+2.281%` |
| **`cs_test <MIX>` `mask_v2`** (`408`) | MER / Foreign Script Utts | `9.430%` / `0` | **`3.761%` / `0`** | **`-5.669%` / `0`** |
| **`cs_test <CN>` `bare`** (`2,487`) | CER / Foreign Script Utts | `3.520%` / `6` | **`2.909%` / `0`** | **`-0.611%` / `-6`** |
| **`cs_test <CN>` `force_zh`** (`2,487`) | CER | `2.669%` | **`2.662%`** | `-0.007%` |
| **`cs_test <EN>` `bare`** (`1,000`) | WER / MER | `8.142%` | **`7.958%`** | `-0.184%` |
| **`ascend_test mixed` `bare`** (`373`, OOD) | MER / CER | `11.107%` / `10.709%` | **`9.326%` / `8.555%`** | **`-1.781%` / `-2.154%`** |
| **`ascend_test mixed` `bare`** | EN Word Recall | `82.267%` | **`85.522%`** | **`+3.255%`** |
| **`ascend_test mixed` `bare`** | Misclassified `EN` / Swallowed `ZH` | `19.303%` / `4.335%` | **`7.239%` / `2.312%`** | **`-12.064%` / `-2.023%`** |
| **`ascend_test mixed` `force_zh`** (`373`) | MER | `9.962%` | **`9.126%`** | `-0.836%` |
| **`ascend_test zh` `bare`** (`685`, OOD) | CER | `7.830%` | **`7.100%`** | `-0.730%` |
| **`ascend_test en` `bare`** (`257`, OOD) | WER / MER | `20.981%` | **`19.695%`** | `-1.286%` |
| **`emilia_zh_test` `bare`** (`562`, Forget Gate) | CER / Digit Recall (`n=48`) | `8.292%` / `8.491%` | **`8.288%` / `4.717%`** | `-0.004%` / `-3.774%` |
| **`emilia_en_test` `bare`** (`568`, Forget Gate) | WER / Digit Recall (`n=130`) | `5.402%` / `64.921%` | **`4.379%` / `91.099%`** | **`-1.023%` / `+26.178%`** |

### Real Qualitative Improvements (Verbatim)

1. **`ascend_test` `00645` / `00697` / `01276` (OOD) — Fixing English words misheard as Chinese homophones**
   - `badminton`: `板面腾呢` → **`badminton`** (`err 4 → 0`)
   - `LeBron James`: `老布朗·詹姆斯` → **`LeBron James`** (`err 6 → 0`)
   - `mobile payment的`: `母巴陪们的` → **`Mobile payment 的`** (`err 4 → 0`)
2. **`ascend_test` `00678` (OOD, `3.50s`) — Fixing swallowed Chinese**
   - REF: `the first time你就可以enjoy in这个sport`
   - Base (`English`, err=7): `The first time, you can enjoy this sport.`
   - FT (`Chinese`, err=1): **`The first time 你就可以 enjoy 这个 sport。`**
3. **`cs_test` `ZH-CN_U0066_S0_364` (`19.69s`) — Eliminating 243-error English repeat loop**
   - Base (`English`, err=243): `And who who is the top? Yeah, he is the top. ...` *(loop to truncation)*
   - FT (`Chinese`, err=2): **`嗯 Who who is the top？Yeah，他就是全校最厉害的那个人。然后男生的竞竞技欲望就非常强烈，非常 strong。然后我们就会相互 compete，and 就是经常做 exercise to make the body stronger。`**
4. **`cs_test` `ZH-CN_U2002_S0_275` (`9.78s`) — Fixing full-sentence forced English translation to 0 error**
   - Base (`English`, err=20): `Hmm. I think so. I very agree with your opinion. What do you think about the other aspect?`
   - FT (`Chinese`, err=0): **`嗯 I think so，我非常认可你的 opinions。那你觉得另一个 aspect 是什么呢？`**
5. **`ascend_test` `00287` (OOD) — Fixing Cantonese/Traditional misclassification to Simplified Mandarin**
   - Base (`Cantonese`, err=4): `叉燒飯，呀，Its。`
   - FT (`Chinese`, err=0): **`叉烧饭，yeah，it's。`**

---

## Model Files (Hosted on HF & ModelScope)

| File | Size | Recommendation |
|---|---:|---|
| `qwen3-asr-1.7b-zh-en-cs-Q8_0.gguf` | `1,749.45 MB` | **Recommended primary edge build** (zero drop on the 6-sample regression suite vs BF16) |
| `qwen3-asr-1.7b-zh-en-cs-Q4_K_M.gguf` | `1,056.11 MB` | **Lightweight edge build** (5.12 BPW, zero drop on the 6-sample regression suite vs BF16) |
| `mmproj-qwen3-asr-1.7b-zh-en-cs-f16.gguf` | `612.04 MB` | **Required companion** audio encoder + projector for GGUF inference |
| `model.safetensors` (+ HF configs) | `4.076 GB` | Deduplicated lossless BF16 master checkpoint (`622 MB` redundant `lm_head` removed) |

Download weights from [Hugging Face](https://huggingface.co/baibai007/qwen3-asr-1.7b-zh-en-cs) or [ModelScope](https://modelscope.cn/models/baibai007/qwen3-asr-1.7b-zh-en-cs) (recommended in mainland China), and download the standalone offline Android APK from [GitHub Release v1.0.0](https://github.com/l123z456k789-png/qwen3-asr-1.7b-zh-en-cs/releases/tag/v1.0.0).

---

## Offline Android App (APK)

Download the pre-built `arm64-v8a` APK directly from [GitHub Release v1.0.0](https://github.com/l123z456k789-png/qwen3-asr-1.7b-zh-en-cs/releases/tag/v1.0.0) (source code in [`android_asr/`](./android_asr)).

- **Decoupled & strictly offline**: APK is only ~`8.1 MB` (zero bundled `.gguf` weights), **zero `INTERNET` permission** (only `RECORD_AUDIO`), `arm64-v8a` (Android 8.0+ / API 26+, `targetSdk 35`), and **16 KB page-size aligned**.
- **Install & push weights**:
  1. Install the APK: `adb install -r qwen3-asr-arm64.apk`
  2. Download `qwen3-asr-1.7b-zh-en-cs-Q4_K_M.gguf` (or `Q8_0.gguf`) plus `mmproj-qwen3-asr-1.7b-zh-en-cs-f16.gguf` from [Hugging Face](https://huggingface.co/baibai007/qwen3-asr-1.7b-zh-en-cs) or [ModelScope](https://modelscope.cn/models/baibai007/qwen3-asr-1.7b-zh-en-cs).
  3. Push weights to `/sdcard/Android/data/com.local.qwen3asr/files/model/` via [scripts/push_asr_model_adb.bat](./scripts/push_asr_model_adb.bat) (Windows: `scripts\push_asr_model_adb.bat q4 [local_gguf_dir]`, modes `q4` / `q8` / `all`) or manually with `adb push`.

**On-device benchmark (Xiaomi 15 / Snapdragon 8 Elite, `Q4_K_M + mmproj-f16`, 6 threads)**:

| Metric | Result |
|---|---:|
| Cold launch | `367 ms` |
| Cold model load | `9.39s` |
| Transcription (`9.78s` audio) | `6.85s` (`RTF 0.701x`, decode `~23.6 tok/s`) |
| Peak hot PSS memory | `2.39 GB` |
| PSS after model release | `100.9 MB` (`-95.9%`) |

---

## Quick Start

### 1. Local Inference with `llama.cpp` (`b13815` / PR #33135+)

**CLI (`llama-mtmd-cli`)**:

```bash
# Primary recommended Q8_0 (pair with mmproj-f16)
llama-mtmd-cli \
  -m gguf/qwen3-asr-1.7b-zh-en-cs-Q8_0.gguf \
  --mmproj gguf/mmproj-qwen3-asr-1.7b-zh-en-cs-f16.gguf \
  --audio sample.wav \
  -ngl 0 --temp 0 -sys "" \
  -p "Transcribe the audio."

# Optional hotwords (zero hallucination verified on distractor terms)
llama-mtmd-cli \
  -m gguf/qwen3-asr-1.7b-zh-en-cs-Q8_0.gguf \
  --mmproj gguf/mmproj-qwen3-asr-1.7b-zh-en-cs-f16.gguf \
  --audio sample.wav \
  -ngl 0 --temp 0 \
  -sys "热词: Kubernetes, PyTorch, chemistry, history" \
  -p "Transcribe the audio."
```

**OpenAI-compatible API Server (`llama-server /v1/audio/transcriptions`)**:

```bash
llama-server \
  -m gguf/qwen3-asr-1.7b-zh-en-cs-Q4_K_M.gguf \
  --mmproj gguf/mmproj-qwen3-asr-1.7b-zh-en-cs-f16.gguf \
  -ngl 0 --host 127.0.0.1 --port 8080
```

```bash
curl -sS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@sample.wav \
  -F prompt="热词: Kubernetes, PyTorch, chemistry, history"
```

Verified on CPU (`-ngl 0`, `Q4_K_M + mmproj-f16`): server starts in **`5.61s`**, strips `<asr_text>` cleanly, returns `0.50s–1.40s` warm latency with **zero prompt echo and zero distractor hallucination**.

### 2. Local Microphone A/B Audition Workbench

Compare Base `Qwen3-ASR-1.7B` (BF16 PyTorch) vs Fine-tuned `Q8_0` GGUF (`llama-server` CPU) side-by-side in a zero-dependency local web UI (`http://127.0.0.1:7865`):

```powershell
. .\scripts\env.ps1
.\venv-probe\Scripts\python.exe .\scripts\voice_ab_test.py
```

*Note: `venv-probe` and `scripts/env.ps1` reflect the author's local workbench setup and are **optional** (`llama.cpp` works out of the box without Python; to run `scripts/voice_ab_test.py`, install `requirements.txt` in any Python virtual environment).*

### 3. Prefix-Aware Byte-Fallback Logit Mask v2

During Qwen2 Byte-Level BPE decoding, naive CJK-lead-byte masks block valid cross-lingual boundary tokens containing `ASCII space (0x20)` + leading CJK UTF-8 bytes — specifically `'ĠæĪ'` (`id=49434`, `" "` + first 2 bytes of `"我"`) and `'Ġè¿'` (`id=32181`, `" "` + first 2 bytes of `"这"`) — triggering repeat loops (base MER spiked `15.13%` → `24.89%` on the 50-clip probe).

`build_whitelist_mask` and `WhitelistLogitsProcessor` in [scripts/asr_eval_utils.py](./scripts/asr_eval_utils.py) fix this by allowing `ASCII + CJK prefix + trailing CJK UTF-8 bytes` (+90 boundary tokens: `120,342 / 151,936 = 79.21%` allowed, **`31,594` foreign-script tokens hard-blocked**). On `ft_run1` `cs_test <MIX>`, `mask_v2` achieves `3.761%` MER (vs `3.777%` bare) with **`0` foreign-script utterances**.

### 4. Reproducing Data Prep & Fine-Tuning

```powershell
# 1. Lock all caches inside <PROJECT_ROOT>/.work (zero C-drive writes)
. .\scripts\env.ps1
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 2. Data pipeline (download directly from official upstream sources)
#    phase1_fetch_meta.py -> phase1_download_cs_short.py -> phase1_stream_emilia.py
#    -> phase1b_cpu_prepare.py -> stage_a1_fil_backfill.py -> stage_a2_emilia_denoise.py
#    -> stage_a4_leakage_assert.py -> stage_b1_build_datasets.py

# 3. Train decoder-only LoRA (peak reserved ~5.11 GiB on 8GB VRAM)
python scripts/stage_b2_train_lora.py --epochs 2 --grad-accum 32 --lr 8e-5 --eval-every 100

# 4. Merge to deduplicated BF16 safetensors (4.076 GB, drops redundant lm_head)
python scripts/stage_b3_merge_bf16.py
```

See the full technical logs in [docs/phase0_probe_report.md](./docs/phase0_probe_report.md), [docs/phase1_data_inspection_report.md](./docs/phase1_data_inspection_report.md), and [docs/phase2_autonomous_run_report.md](./docs/phase2_autonomous_run_report.md).

---

## Known Limitations

- **Chinese-context numbers skew toward Chinese numerals**: Because `BAAI/CS-Dialogue` contains `0` Arabic digits and `Emilia-ZH` self-distilled `qwen_text` also favors Chinese numerals (e.g., `2019年27%` → `二零一九年百分之二十七`), `emilia_zh_test` digit-span recall dipped `8.491%` → `4.717%` while semantics stay accurate. *(English Arabic digit recall improved `64.921%` → `91.099%`.)*
- **Very short `1–2s` code-switching clips**: Occasional English misinterpretation remains on ultra-short utterances (e.g., `还有ipad` → `Are you iPad？`; `cs_test <MIX>` still has `5.637%` `EN` misclassification and `2.835%` Chinese-swallowing).
- **Rare out-of-vocabulary acronyms & proper nouns**: Unseen acronyms outside the merge whitelist can occasionally split with spaces (e.g., `OFO` → `O F O`), and rare mixed-context Chinese place names can romanize (`菩提 mountain` → `Puti Mountain`). Passing domain hotwords at inference time mitigates this.
- **Non-commercial weights license**: Due to training on [BAAI/CS-Dialogue](https://modelscope.cn/datasets/BAAI/CS-Dialogue), the derived model weights are licensed under **CC BY-NC-SA 4.0** (**non-commercial & academic research only**). See [LICENSE-WEIGHTS](./LICENSE-WEIGHTS) and [NOTICE](./NOTICE).
