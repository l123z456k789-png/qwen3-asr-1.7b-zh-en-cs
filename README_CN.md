# qwen3-asr-1.7b-zh-en-cs

**单模式 · 大陆简体中文 + 英文混说（Code-Switching）原样忠实听写微调模型（基于 `Qwen3-ASR-1.7B`）**——零配置 `bare` 自动检测即用，不再把中英混说误判成纯英文吞中文；热词注入正增益且零幻觉；纯语种零遗忘；提供无损去重 BF16 母盘及量化 `GGUF + mmproj` 端侧权重，开箱离线运行。

> **三端直达导航**  
> [🤗 Hugging Face 模型仓](https://huggingface.co/baibai007/qwen3-asr-1.7b-zh-en-cs) · [魔搭 ModelScope（国内高速推荐）](https://modelscope.cn/models/baibai007/qwen3-asr-1.7b-zh-en-cs) · [Android 离线 APK（Release v1.0.0）](https://github.com/l123z456k789-png/qwen3-asr-1.7b-zh-en-cs/releases/tag/v1.0.0) · [English README](./README.md) · [Phase 2 完整验收报告](./docs/phase2_autonomous_run_report.md)
>
> **双协议分离声明**：全部源码与文档采用 **Apache-2.0**（[LICENSE](./LICENSE)）；派生微调模型权重因使用 `BAAI/CS-Dialogue` 训练，采用 **CC BY-NC-SA 4.0**（**仅限非商用与学术研究**，详见 [LICENSE-WEIGHTS](./LICENSE-WEIGHTS)）。
>
> **生态兼容**：开箱兼容 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)（`b13815` / PR #33135 `llama-mtmd-cli` 与 `llama-server`）、`CrispASR`、`Handy`。

---

## 核心卖点与工程亮点

- **单模式大陆简体中英混说忠实听写**：自然保留中英混说与真实语气词（`嗯` / `呃` / `uh` / `um`），不强行翻译、不吞中文、不把英文空耳成中文同音字。
- **零配置 `bare` 自动检测彻底修复**：在冻结 `cs_test <MIX>`（`408` 条）上，误判 `English` 从 **`32.843%` 骤降至 `5.637%`**（`-27.206%`），吞中文从 **`8.505%` 降至 `2.835%`**，复读死循环 **`2 → 0`**，MER 从 **`9.358%` 降至 `3.777%`**（`-5.581%`）。
- **热词正增益且零干扰幻觉**：每 epoch 动态增强 `system context`（`65% 空 / 20% 正负混合 / 15% 纯负干扰`，热词库严格仅从 `train_run1` 提取），`cs_test <MIX> hotwords` MER 从 **`10.138%` 降至 `3.610%`**（`-6.528%`），真热词召回 **`93.536% → 95.817%`**，干扰词幻觉率 **`0.000%`**。
- **纯语种全线零遗忘**：
  - `cs_test <CN>` bare CER：`3.520%` → **`2.909%`**（外语乱码句数：`6 → 0`）
  - `cs_test <EN>` bare WER/MER：`8.142%` → **`7.958%`**
  - `emilia_zh_test` bare CER：`8.292%` → **`8.288%`**
  - `emilia_en_test` bare WER：`5.402%` → **`4.379%`**（阿拉伯数字召回率 **`64.921% → 91.099%`**，`+26.178%`）
- **单卡 8GB 原生 BF16 微调闭环**：冻结 `audio_tower`（断言 `0` 可训参数）+ 正则限定解码器 7 类线性层 LoRA（`r=16, alpha=32, dropout=0.05`，`17,432,576` 参数）+ 仅目标位 `lm_head` FP32 交叉熵 + 梯度检查点（`use_reentrant=False`）+ SDPA + 精确 Token 归一 `grad_accum=32`。RTX 5060 Laptop（8GB）训练峰值显存仅 **`5.11 GiB`**，零 NaN、零 OOM。
- **Windows WDDM 防共享显存溢出经验**：Windows 上评测变长音频时 PyTorch 缓存分配器易将 `reserved` 涨至 `20–24 GiB` 并溢出到共享内存（降速至 `11.4x RT`）。在 `asr_eval_utils.py` 中启用 `bs=12/6/2` + 每 8 批 `torch.cuda.empty_cache()` + 显式 `del` + `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128` 后，显存稳控于 `4.97–5.72 GiB`，速度恢复 **`50x RT`**。
- **量化（在 6 条代表回归样本上零掉点）**：`Q8_0`（`1,749.45 MB`）与 `Q4_K_M`（`1,056.11 MB`）在 6 条 `cs_test` 代表回归样本上相对 BF16 零掉点：`base_bf16 = 180.63%` → **`ft_bf16 = 2.62%`** → **`ft_Q8_0 = 2.62%`** → **`ft_Q4_K_M = 2.62%`**。

---

## 4 份冻结考卷核心对比表

全部数据 100% 源自 [docs/phase2_autonomous_run_report.md](./docs/phase2_autonomous_run_report.md)。4 份冻结考卷（`cs_test_gold_nofil`、`ascend_test`、`emilia_zh_test`、`emilia_en_test`）均锁定 SHA-256，与训练/验证集在说话人、`group_id`、`uid`、音频路径上交集严格为 **`0`**。

| 考卷与模式 | 指标 | 原厂基线 (`Base`) | 微调后 (`Run 1`) | 绝对变化 (`Delta`) |
|---|---|---:|---:|---:|
| **`cs_test <MIX>` `bare`** (`408`) | MER / CER | `9.358%` / `12.867%` | **`3.777%` / `4.025%`** | **`-5.581%` / `-8.842%`** |
| **`cs_test <MIX>` `bare`** | 英文词召回 | `88.590%` | **`91.517%`** | **`+2.927%`** |
| **`cs_test <MIX>` `bare`** | 误判 `English` / 吞中文 | `32.843%` / `8.505%` | **`5.637%` / `2.835%`** | **`-27.206%` / `-5.670%`** |
| **`cs_test <MIX>` `bare`** | 复读死循环句数 | `2` | **`0`** | **`-2`** |
| **`cs_test <MIX>` `force_zh`** (`408`) | MER / 英文词召回 | `4.103%` / `88.590%` | **`3.570%` / `91.517%`** | **`-0.533%` / `+2.927%`** |
| **`cs_test <MIX>` `hotwords`** (`408`) | MER / 英文词召回 | `10.138%` / `89.665%` | **`3.610%` / `92.593%`** | **`-6.528%` / `+2.928%`** |
| **`cs_test <MIX>` `hotwords`** | 误判 `English` / 吞中文 | `38.971%` / `10.309%` | **`5.392%` / `2.835%`** | **`-33.579%` / `-7.474%`** |
| **`cs_test <MIX>` `hotwords`** | 干扰词幻觉率 / 真热词召回 | `0.000%` / `93.536%` | **`0.000%` / `95.817%`** | `+0.000%` / `+2.281%` |
| **`cs_test <MIX>` `mask_v2`** (`408`) | MER / 外语乱码句数 | `9.430%` / `0` | **`3.761%` / `0`** | **`-5.669%` / `0`** |
| **`cs_test <CN>` `bare`** (`2,487`) | CER / 外语乱码句数 | `3.520%` / `6` | **`2.909%` / `0`** | **`-0.611%` / `-6`** |
| **`cs_test <CN>` `force_zh`** (`2,487`) | CER | `2.669%` | **`2.662%`** | `-0.007%` |
| **`cs_test <EN>` `bare`** (`1,000`) | WER / MER | `8.142%` | **`7.958%`** | `-0.184%` |
| **`ascend_test mixed` `bare`** (`373`, 校外) | MER / CER | `11.107%` / `10.709%` | **`9.326%` / `8.555%`** | **`-1.781%` / `-2.154%`** |
| **`ascend_test mixed` `bare`** | 英文词召回 | `82.267%` | **`85.522%`** | **`+3.255%`** |
| **`ascend_test mixed` `bare`** | 误判 `English` / 吞中文 | `19.303%` / `4.335%` | **`7.239%` / `2.312%`** | **`-12.064%` / `-2.023%`** |
| **`ascend_test mixed` `force_zh`** (`373`) | MER | `9.962%` | **`9.126%`** | `-0.836%` |
| **`ascend_test zh` `bare`** (`685`, 校外) | CER | `7.830%` | **`7.100%`** | `-0.730%` |
| **`ascend_test en` `bare`** (`257`, 校外) | WER / MER | `20.981%` | **`19.695%`** | `-1.286%` |
| **`emilia_zh_test` `bare`** (`562`, 遗忘门) | CER / 数字串召回 (`n=48`) | `8.292%` / `8.491%` | **`8.288%` / `4.717%`** | `-0.004%` / `-3.774%` |
| **`emilia_en_test` `bare`** (`568`, 遗忘门) | WER / 数字串召回 (`n=130`) | `5.402%` / `64.921%` | **`4.379%` / `91.099%`** | **`-1.023%` / `+26.178%`** |

### 典型真实改善案例（原样展示）

1. **`ascend_test` `00645` / `00697` / `01276`（校外独立）—— 根治英文词被空耳成中文同音字**
   - `badminton`：`板面腾呢` → **`badminton`**（`err 4 → 0`）
   - `LeBron James`：`老布朗·詹姆斯` → **`LeBron James`**（`err 6 → 0`）
   - `mobile payment的`：`母巴陪们的` → **`Mobile payment 的`**（`err 4 → 0`）
2. **`ascend_test` `00678`（校外独立，`3.50s`）—— 吞中文彻底修复**
   - 参考：`the first time你就可以enjoy in这个sport`
   - 原厂 (`English`, err=7)：`The first time, you can enjoy this sport.`
   - 微调 (`Chinese`, err=1)：**`The first time 你就可以 enjoy 这个 sport。`**
3. **`cs_test` `ZH-CN_U0066_S0_364`（`19.69s`）—— 根治 243 错词英文复读死循环**
   - 原厂 (`English`, err=243)：`And who who is the top? Yeah, he is the top. ...` *（复读至截断）*
   - 微调 (`Chinese`, err=2)：**`嗯 Who who is the top？Yeah，他就是全校最厉害的那个人。然后男生的竞竞技欲望就非常强烈，非常 strong。然后我们就会相互 compete，and 就是经常做 exercise to make the body stronger。`**
4. **`cs_test` `ZH-CN_U2002_S0_275`（`9.78s`）—— 整句英译修复至 0 错**
   - 原厂 (`English`, err=20)：`Hmm. I think so. I very agree with your opinion. What do you think about the other aspect?`
   - 微调 (`Chinese`, err=0)：**`嗯 I think so，我非常认可你的 opinions。那你觉得另一个 aspect 是什么呢？`**
5. **`ascend_test` `00287`（校外独立）—— 误判粤语/繁体修复为大陆简体普通话**
   - 原厂 (`Cantonese`, err=4)：`叉燒飯，呀，Its。`
   - 微调 (`Chinese`, err=0)：**`叉烧饭，yeah，it's。`**

---

## 模型文件选型（托管于 HF 与魔搭）

| 文件名 | 体积 | 推荐场景 |
|---|---:|---|
| `qwen3-asr-1.7b-zh-en-cs-Q8_0.gguf` | `1,749.45 MB` | **主力端侧推荐版**（在 6 条代表回归样本上相对 BF16 零掉点） |
| `qwen3-asr-1.7b-zh-en-cs-Q4_K_M.gguf` | `1,056.11 MB` | **轻量端侧版**（5.12 BPW，在 6 条代表回归样本上相对 BF16 零掉点） |
| `mmproj-qwen3-asr-1.7b-zh-en-cs-f16.gguf` | `612.04 MB` | **必配**音频编码器 + Projector（配合 GGUF 使用） |
| `model.safetensors`（含全套 HF 配置） | `4.076 GB` | 去重无损 BF16 母盘（已去除 `622 MB` 冗余 `lm_head`） |

国内用户推荐优先从 [魔搭 ModelScope](https://modelscope.cn/models/baibai007/qwen3-asr-1.7b-zh-en-cs) 下载权重；海外用户请访问 [Hugging Face](https://huggingface.co/baibai007/qwen3-asr-1.7b-zh-en-cs)；Android 离线安装包请前往 [GitHub Release v1.0.0](https://github.com/l123z456k789-png/qwen3-asr-1.7b-zh-en-cs/releases/tag/v1.0.0) 下载。

---

## Android 离线 App（APK）

直接从 [GitHub Release v1.0.0](https://github.com/l123z456k789-png/qwen3-asr-1.7b-zh-en-cs/releases/tag/v1.0.0) 下载通用 `arm64-v8a` 安装包（源码见 [`android_asr/`](./android_asr)）。

- **包模分离、严格离线**：APK 仅约 `8.1 MB`（零内置 `.gguf` 权重）、**零 `INTERNET` 权限**（仅 `RECORD_AUDIO`）、适配 `arm64-v8a`（Android 8.0+ / API 26+，`targetSdk 35`），且已通过 **16 KB 页对齐**。
- **安装与推模步骤**：
  1. 安装 APK：`adb install -r qwen3-asr-arm64.apk`
  2. 从 [魔搭 ModelScope](https://modelscope.cn/models/baibai007/qwen3-asr-1.7b-zh-en-cs) 或 [Hugging Face](https://huggingface.co/baibai007/qwen3-asr-1.7b-zh-en-cs) 下载 `qwen3-asr-1.7b-zh-en-cs-Q4_K_M.gguf`（或 `Q8_0.gguf`）与 `mmproj-qwen3-asr-1.7b-zh-en-cs-f16.gguf`。
  3. 使用 [scripts/push_asr_model_adb.bat](./scripts/push_asr_model_adb.bat) 将权重推送至 `/sdcard/Android/data/com.local.qwen3asr/files/model/`（Windows：`scripts\push_asr_model_adb.bat q4 [本地权重目录]`，支持 `q4` / `q8` / `all` 模式），或直接使用 `adb push`。

**真机实测数据（小米 15 / 骁龙 8 至尊版，`Q4_K_M + mmproj-f16`，6 线程）**：

| 指标 | 实测结果 |
|---|---:|
| 冷启动耗时 | `367 ms` |
| 冷加载模型 | `9.39s` |
| 转写耗时（`9.78s` 音频） | `6.85s`（`RTF 0.701x`，解码 `~23.6 tok/s`） |
| 热态峰值 PSS | `2.39 GB` |
| 释放模型后 PSS | `100.9 MB`（降幅 `95.9%`） |

---

## 快速上手

### 1. 使用 `llama.cpp` 本地推理（`b13815` / PR #33135+）

**命令行 `llama-mtmd-cli`**：

```bash
# 主力 Q8_0（搭配 mmproj-f16）
llama-mtmd-cli \
  -m gguf/qwen3-asr-1.7b-zh-en-cs-Q8_0.gguf \
  --mmproj gguf/mmproj-qwen3-asr-1.7b-zh-en-cs-f16.gguf \
  --audio sample.wav \
  -ngl 0 --temp 0 -sys "" \
  -p "Transcribe the audio."

# 可选注入热词（已实测干扰词零幻觉）
llama-mtmd-cli \
  -m gguf/qwen3-asr-1.7b-zh-en-cs-Q8_0.gguf \
  --mmproj gguf/mmproj-qwen3-asr-1.7b-zh-en-cs-f16.gguf \
  --audio sample.wav \
  -ngl 0 --temp 0 \
  -sys "热词: Kubernetes, PyTorch, chemistry, history" \
  -p "Transcribe the audio."
```

**兼容 OpenAI 的服务 `llama-server /v1/audio/transcriptions`**：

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

实机测试（CPU `-ngl 0`，`Q4_K_M + mmproj-f16`）：启动 **`5.61s`**，`<asr_text>` 自动干净剥离，热态响应 **`0.50s–1.40s`**，**零 prompt 回显、零干扰热词幻觉**。

### 2. 本地麦克风 A/B 试音台

零外部 CDN 依赖的本地网页对比工具（`http://127.0.0.1:7865`），左侧运行原厂 `Qwen3-ASR-1.7B`（BF16 PyTorch），右侧运行微调 `Q8_0` GGUF（`llama-server` CPU）：

```powershell
. .\scripts\env.ps1
.\venv-probe\Scripts\python.exe .\scripts\voice_ab_test.py
```

*说明：`venv-probe` 与 `scripts/env.ps1` 为作者本地工作台配置、**非必需**（`llama.cpp` 主线开箱即用；若要运行试音台，在任意 Python 虚拟环境安装 `requirements.txt` 即可）。*

### 3. Prefix-aware Byte-fallback **Logit Mask v2**

Qwen2 Byte-Level BPE 在中英切换边界会产生 **ASCII 空格（`0x20`）+ CJK 前两字节** 的混合 Token（如 `'ĠæĪ'` `id=49434`、`'Ġè¿'` `id=32181`）。若仅放行 `0xE4..0xE9` 开头的残缺 UTF-8 片段，会误拦这些合法边界并诱发复读死循环（原厂 50 条探针 MER 由 `15.13%` 飙至 `24.89%`）。

[scripts/asr_eval_utils.py](./scripts/asr_eval_utils.py) 中的 `build_whitelist_mask` + `WhitelistLogitsProcessor` 放行 `ASCII + CJK 前缀 + 尾部 CJK 字节片段`（仅增加 90 个合法边界 Token，合计放行 `120,342 / 151,936 = 79.21%`，硬拦截 **`31,594`** 个韩/日/俄/泰/阿等外语 Token）。在 `ft_run1` 全量 `cs_test <MIX>` 上 MER 为 `3.761%`（bare 为 `3.777%`），外语乱码句数为 **`0`**。

### 4. 数据复现与微调流程入口

```powershell
# 1. 加载环境变量锁（全部缓存与临时文件锁定于 <PROJECT_ROOT>/.work，C 盘零写入）
. .\scripts\env.ps1
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 2. 数据准备链路（请自行从官方上游源下载数据集，本仓不二次分发原始数据）
#    phase1_fetch_meta.py -> phase1_download_cs_short.py -> phase1_stream_emilia.py
#    -> phase1b_cpu_prepare.py -> stage_a1_fil_backfill.py -> stage_a2_emilia_denoise.py
#    -> stage_a4_leakage_assert.py -> stage_b1_build_datasets.py

# 3. 启动解码器 LoRA 微调（8GB 显存峰值约 5.11 GiB）
python scripts/stage_b2_train_lora.py --epochs 2 --grad-accum 32 --lr 8e-5 --eval-every 100

# 4. CPU 无损合并并导出单文件去重 BF16 safetensors（4.076 GB）
python scripts/stage_b3_merge_bf16.py
```

完整实验过程与数据账本请参阅：[phase0_probe_report.md](./docs/phase0_probe_report.md)、[phase1_data_inspection_report.md](./docs/phase1_data_inspection_report.md)、[phase2_autonomous_run_report.md](./docs/phase2_autonomous_run_report.md)。

---

## 已知边界（Known Limitations）

- **中文语境数字偏汉字风格**：由于 `BAAI/CS-Dialogue` 全库不含阿拉伯数字，且 `Emilia-ZH` 自蒸馏 `qwen_text` 也倾向汉字数字（如 `2019年27%` → `二零一九年百分之二十七`），语义准确但 `emilia_zh_test` 的数字串召回率从 `8.491%` 降至 `4.717%`。*（英文侧阿拉伯数字召回率已从 `64.921%` 升至 `91.099%`。）*
- **极短 1–2s 混说偶发误判**：例如 1.2s `"还有ipad"` → `"Are you iPad？"`；`cs_test <MIX>` 仍残留 `5.637%` 误判 `English` 与 `2.835%` 吞中文。
- **罕见未登录缩写与专名波动**：未收录于合并白名单的缩写偶发空格拆分（如 `OFO` → `O F O`），极少数混排地名偶发拼音化（`菩提 mountain` → `Puti Mountain`）。建议推理端配合领域热词使用缓解。
- **权重非商用协议提醒**：因微调使用 [BAAI/CS-Dialogue](https://modelscope.cn/datasets/BAAI/CS-Dialogue)，派生模型权重采用 **CC BY-NC-SA 4.0**，**仅限非商用与学术研究**，详见 [LICENSE-WEIGHTS](./LICENSE-WEIGHTS) 与 [NOTICE](./NOTICE)。
