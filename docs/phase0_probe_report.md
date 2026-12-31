# `Qwen3-ASR-1.7B` 中英混说与精修一体机 — Phase 0 探路验收报告

> **执行日期**：2026-12-30  
> **隔离工作区**：`<PROJECT_ROOT>`  
> **阶段边界核验**：未下载 25.4 GB `BAAI/CS-Dialogue` 全量语料、未启动任何正式训练、未修改任何本机既有其他项目目录。

---

## 一、核心裁决摘要（TL;DR）

| 核验项 | 实测结论 | Phase 1–2 拍板建议 |
|---|---|---|
| **GGUF 转换期望底座** | 上游 `ggml-org/llama.cpp`（`b13815`）`convert_hf_to_gguf.py` **强依赖 `thinker.*` / `thinker_config` 结构** | **锁死 `Qwen/Qwen3-ASR-1.7B`**（非 `-hf` 版），搭配 `qwen-asr==0.0.6` + `transformers==4.57.6` |
| **权重重复存储核实** | 磁盘 `model-00001-of-00002.safetensors` 重复存储了 `thinker.lm_head.weight`（**多占 622,329,856 bytes / ~593.5 MiB**），SHA-256 逐字节相同；PyTorch 运行时 `data_ptr` 指向同一内存 | 导出合并 BF16 时显式丢弃冗余 `thinker.lm_head.weight`（实测 `4.076 GB` 无损导出 GGUF） |
| **8GB 显存压测（28.23s 真实音频）** | **方案 A（原生 BF16 冻底座 + 仅目标位 logits CE + 梯度检查点 + SDPA）** 10 步峰值仅 **`4,331.3 MiB` allocated / `4,820.0 MiB` reserved（`4.707 GiB`）**，均速 `0.712s/步`，零 NaN | **直接锁死方案 A**，无需切 4-bit QLoRA（方案 B 未触发） |
| **GGUF + `mmproj` 闭环** | 一次成功导出 `Q8_0`（`1,749.45 MB`）、`Q4_K_M`（`1,056.11 MB`）、`mmproj-f16`（`612.04 MB`）；`llama-mtmd-cli` 与 `llama-server /v1/audio/transcriptions` 均逐字正确转写且 **PR #33135 无 context 回显** | 端侧交付链路 100% 畅通 |
| **原厂四档基线 & Logit Mask** | 发现并修复了 Qwen2 BPE 中英切换边界 **`'ĠæĪ'`（空格 + CJK 前两字节）误拦坑**；修复后 `4_logit_mask` MER = `15.13%`（与裸跑完全持平），拦截 `31,594` 外语 Token | 正式推理端必用修复版 Prefix-aware Byte-fallback 白名单 |
| **Phase 1 数据源** | `CS-Dialogue` 走 **ModelScope 比 HF 快 ~6.3×**；`Emilia-YODAS` 在 HF 是 **401 `GatedRepo`**，但在 **ModelScope 免 Token 直链可用** | **Phase 1 全量优先走 ModelScope** |
| **开机显存告警** | ⚠️ 本机开机空载 `nvidia-smi` 已占用 **`2,421–2,486 MiB`**，空闲仅 **`5.351–5.53 GiB`（< 6.5 GiB）** | 正式训练前建议关闭桌面 GPU 占用程序以留出更大余量 |

---

## 二、底座选型、模块真相与特殊 Token ID

### 2.1 `llama.cpp` 上游源码先验（`b13815`, 2026-12-30）
核查 `.work/tools/llama.cpp/conversion/qwen3vl.py` 与 `.work/tools/llama.cpp/conversion/base.py`：
- `Qwen3ASRMmprojModel` 继承 `Qwen3OmniMmprojModel`，其 `get_audio_config()` **硬编码读取 `self.global_config["thinker_config"].get("audio_config")`**，且 `filter_tensors()` 仅剥离 `thinker.audio_tower.` → `audio_tower.`；
- `Qwen3ASRTextModel` 继承 `Qwen3VLTextModel`，仅剥离 `thinker.` 前缀；
- `base.py` 仅在 `"thinker_config" in config` 时重映射 `config["text_config"] = config["thinker_config"]["text_config"]`；
- 虽装饰器 `@ModelBase.example("Qwen/Qwen3-ASR-0.6B-hf")` 极具误导性（源码中 `del hf_repos # unused`），但 `Qwen/Qwen3-ASR-1.7B-hf` 的扁平 `config.json` **不存在 `thinker_config`**；
- **结论**：必须选用 **`Qwen/Qwen3-ASR-1.7B`**（`transformers_version: 4.57.6`，通过 ModelScope 镜像直拉，文件共 `4.703 GB`）。
- 同时在 `.work/tools/llama.cpp/common/chat.cpp` 确认 PR #33135 已合入：`is_qwen3_asr_template` 检测到 `<asr_text>` 后，自动将 `context` 放入 `asr_preset.system`、`asr_preset.user = ""`，并预填 `language <name><asr_text>`。

### 2.2 `tie_word_embeddings` 磁盘与运行时核验（[01_inspect_model.py](../scripts/01_inspect_model.py)）
- 配置值：顶层 `tie_word_embeddings` 缺省；`thinker_config.text_config.tie_word_embeddings = true`；`audio_config.tie_word_embeddings = true`。
- **磁盘 safetensors 头与 SHA-256 实测**（`model-00001-of-00002.safetensors`）：

| 张量名 | 形状 / Dtype | 字节偏移 `[start, end)` | 大小 | SHA-256 |
|---|---|---|---|---|
| `thinker.lm_head.weight` | `[151936, 2048]` BF16 | `[634955008, 1257284864)` | `622,329,856 B` | `d7d2c2a8e14c215fe1516431e9fca596a2ef521b15e9dde09fc8ec8b8d1e17f9` |
| `thinker.model.embed_tokens.weight` | `[151936, 2048]` BF16 | `[1257284864, 1879614720)` | `622,329,856 B` | `d7d2c2a8e14c215fe1516431e9fca596a2ef521b15e9dde09fc8ec8b8d1e17f9` |

  **证实**：原厂磁盘 checkpoint 重复存放了 `622.3 MB` 副本，但内容逐字节 100% 相同。
- **PyTorch 运行时核实**：`embed_data_ptr == lm_head_data_ptr == 1680514932280`（`same_data_ptr=true`, `same_untyped_storage=true`, `byte_equal=true`）。
- **参数量统计**：总唯一参数 `2,038,052,480`（`audio_tower`: `317,477,504`；`decoder`: `1,720,574,976`；共享 `lm_head`: `311,164,928`）。

### 2.3 模块层级与 LoRA 注入避坑
- 顶层子模块：`thinker` → `audio_tower`（含 `conv2d1/2/3`, `conv_out`, `layers`×24, `ln_post`, `proj1`, `act`, `proj2`）、`model`（`embed_tokens`, `layers`×28, `norm`, `rotary_emb`）、`lm_head`。
- **⚠️ 关键避坑**：`audio_tower.layers.*` 同样含有 `q_proj/k_proj/v_proj`，因此 **严禁** 只传 `target_modules=["q_proj", ...]`，必须使用严格正则：
  ```python
  LORA_REGEX = r"thinker\.model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))"
  ```
  实测断言 `audio_trainable_params == 0`，`decoder_trainable_params == 17,432,576`。

### 2.4 不可动摇的特殊 Token ID 与原生 `chat_template`
| Token | ID | `special` 标志 | 作用 |
|---|---:|---|---|
| `<|endoftext|>` | `151643` | `true` | `pad_token` / 备用 EOS |
| `<|im_start|>` | `151644` | `true` | 角色起始符 |
| `<|im_end|>` | `151645` | `true` | `eos_token` / 轮次结束符 |
| `<|audio_start|>` | `151669` | `true` | `audio_start_token_id` |
| `<|audio_end|>` | `151670` | `true` | `audio_end_token_id` |
| `<|audio_pad|>` | `151676` | `true` | `audio_token_id` |
| `<asr_text>` | `151704` | `false` | 语种前缀与正文分隔符 |
| `<think>` / `</think>` | `151667` / `151668` | `false` | 保留 |
| `<non_speech>` | `151675` | `false` | 保留 |

原生渲染模板与控制前缀分词：
```text
<|im_start|>system
{context}<|im_end|>
<|im_start|>user
<|audio_start|><|audio_pad|><|audio_end|><|im_end|>
<|im_start|>assistant
```
- `language Chinese<asr_text>` → `[11528, 8453, 151704]`
- `language English<asr_text>` → `[11528, 6364, 151704]`
- `language <asr_text>` → `[11528, 220, 151704]`

---

## 三、RTX 5060 8GB 显存压测（Step 2）

> [!WARNING]
> **开机空载显存不足 6.5 GiB 告警**：  
> - 初次检查 `nvidia-smi`：`2,486 MiB / 8,151 MiB` 已用（空闲 `~5.53 GiB`）；  
> - 压测前实测：`2,421 MiB / 8,151 MiB` 已用（空闲 **`5,479 MiB = 5.351 GiB < 6.5 GiB`**）。  
> - 即使在此紧张条件下，方案 A 仍完整跑通且留有 `~0.64 GiB` 余量；正式长时训练前建议关闭桌面 GPU 应用释放显存。

测试脚本：[02_vram_benchmark.py](../scripts/02_vram_benchmark.py)  
测试样本：由 `CAiRE/ASCEND` 真实中英混说语音拼接而成的 **`28.23s`** WAV（`input_features=[1, 128, 2823]`，`audio_pad_count=367`，`prompt_tokens=382`，`target_tokens=78`，`total_seq_len=460`）。

| 指标 | 方案 A（原生 BF16 冻底座 + 仅目标位 `lm_head` CE + 梯度检查点 + SDPA） | 方案 B（4-bit NF4 QLoRA） |
|---|---|---|
| 是否执行 | **✅ 主测通过** | ⏭️ 未触发（方案 A 峰值远低于 6.5 GiB） |
| 模型加载后 Allocated / Reserved | `3,893.2 MiB` / `4,484.0 MiB` | — |
| **10 步峰值 Allocated** | **`4,331.3 MiB` (`4.230 GiB`)** | — |
| **10 步峰值 Reserved** | **`4,820.0 MiB` (`4.707 GiB`)** | — |
| 均步耗时（不含第 1 步） | **`0.712s / 步`**（step 1: `1.328s`；step 2–3: `0.421s`；step 5–10: `0.78–0.90s`） | — |
| Loss 收敛（10 步 AdamW） | `0.9157 → 0.6417 → 0.4068 → ... → 0.0143` | — |
| Grad Norm / NaN 检查 | `5.9344 → 0.2187`，`any_nan_or_inf = false` | — |
| `audio_tower` 可训练参数 | **`0`**（严格冻结，且 `get_audio_features` 包在 `torch.no_grad()` 内） | — |

**Phase 2 最终裁决**：
- **锁死方案 A**：原生 BF16 冻结底座 + 仅目标位（`labels != -100`）过 `lm_head` 计算交叉熵 + `decoder` 梯度检查点（`use_reentrant=False`）+ SDPA + `per_device_batch_size=1` + `LoRA (r=16, alpha=32)` 严格正则限定于 `thinker.model.layers.\d+`。
- **安全音频长度上限**：实测 `28.23s` 仅占 `4.707 GiB` reserved，**安全单条上限可直接锁死 `30s`**（原生 WhisperFeatureExtractor `chunk_length=30`）。无需引入 `bitsandbytes` QLoRA，彻底规避 Windows 4-bit 兼容与量化误差风险。

---

## 四、GGUF + `mmproj` 闭环验收（Step 3）

### 4.1 合并与导出（已去重 `thinker.lm_head.weight`）
1. CPU 合并冒烟 LoRA 至 BF16 基座（耗时 `8.7s`，`same_ptr_after_merge=True`），显式丢弃冗余 `thinker.lm_head.weight`，输出单文件：
   - `.work\exports\smoke_merged_bf16\model.safetensors`：**`4,076 MB`（`4.076 GB`）**（较原厂省去 `622.3 MB`）。
2. 上游 `llama.cpp`（`b13815`）转换与量化命令：
   ```powershell
   $env:PYTHONPATH = "<PROJECT_ROOT>\.work\tools\llama.cpp\gguf-py"
   $py = "<PROJECT_ROOT>\venv-probe\Scripts\python.exe"
   $conv = "<PROJECT_ROOT>\.work\tools\llama.cpp\convert_hf_to_gguf.py"
   & $py $conv .work\exports\smoke_merged_bf16 --outtype bf16 --outfile .work\exports\gguf\qwen3-asr-1.7b-smoke-bf16.gguf
   & $py $conv .work\exports\smoke_merged_bf16 --mmproj --outtype f16 --outfile .work\exports\gguf\mmproj-qwen3-asr-1.7b-smoke-f16.gguf
   .work\tools\llama-bin\llama-quantize.exe .work\exports\gguf\qwen3-asr-1.7b-smoke-bf16.gguf .work\exports\gguf\qwen3-asr-1.7b-smoke-Q8_0.gguf Q8_0
   .work\tools\llama-bin\llama-quantize.exe .work\exports\gguf\qwen3-asr-1.7b-smoke-bf16.gguf .work\exports\gguf\qwen3-asr-1.7b-smoke-Q4_K_M.gguf Q4_K_M
   ```
   > 注：转换时出现 `Transformers does not recognize this architecture` 警告后自动回退读取 `config.json`，**无报错完成导出**。

3. 产物文件体积：

| 文件名 | 大小 | 说明 |
|---|---:|---|
| `qwen3-asr-1.7b-smoke-bf16.gguf` | `3,287.64 MB` | Decoder BF16 GGUF（310 张量） |
| `qwen3-asr-1.7b-smoke-Q8_0.gguf` | **`1,749.45 MB`** | 高精度推荐量化版 |
| `qwen3-asr-1.7b-smoke-Q4_K_M.gguf` | **`1,056.11 MB`** | 端侧轻量量化版（5.12 BPW） |
| `mmproj-qwen3-asr-1.7b-smoke-f16.gguf` | **`612.04 MB`** | 音频编码器 + Projector F16 |

### 4.2 本地推理与 PR #33135 防回显验收
测试音频：`ascend_000.wav`（参考文本：`所以我的我的parents我的妈妈是chemistry老师and我的爸爸是history老师`）
- **`llama-mtmd-cli.exe`（`Q4_K_M`, CPU `-ngl 0`, `-sys ""`）**：
  ```text
  language Chinese<asr_text>所以我的我的parents我的妈妈是chemistry老师and我的爸爸是history老师
  ```
- **`llama-mtmd-cli.exe`（`Q8_0`, CPU `-ngl 0`, `-sys "热词: parents, chemistry, history, PyTorch, LoRA"`）**：
  ```text
  language Chinese<asr_text>所以我的我的parents我的妈妈是chemistry老师and我的爸爸是history老师
  ```
- **`llama-server.exe` `/v1/audio/transcriptions`（`Q4_K_M + mmproj`, 启动耗时 `2.44s`）**：
  - `prompt="热词: parents, chemistry, history, PyTorch, LoRA"`：
    ```json
    {"type":"transcript.text.done","text":"所以我的我的parents我的妈妈是chemistry老师and我的爸爸是history老师","usage":{"type":"tokens","input_tokens":133,"output_tokens":19,"total_tokens":152,"input_tokens_details":{"cached_tokens":0}}}
    ```
  - `language="zh", prompt="热词: PyTorch, LoRA"`：
    ```json
    {"type":"transcript.text.done","text":"所以我的我的parents我的妈妈是chemistry老师and我的爸爸是history老师","usage":{"type":"tokens","input_tokens":130,"output_tokens":16,"total_tokens":146,"input_tokens_details":{"cached_tokens":0}}}
    ```
  **验收结论**：无乱码、无崩溃、**PR #33135 已实证生效**（`prompt` 未回显、`PyTorch/LoRA` 未污染转写、`language Chinese<asr_text>` 前缀由服务端自动剥离）。

*(注：本机亦确认 `CrispStrobe/CrispASR` `v0.8.61` 提供 Windows 预编译包 `crispasr-windows-x86_64-cuda.zip` / `vulkan.zip` / `cpu.zip`。)*

---

## 五、原厂四档基线对比与 8 条对照样片（Step 4.1）

测试脚本：[04_baseline_eval.py](../scripts/04_baseline_eval.py)（样本：`CAiRE/ASCEND` `test` 集中筛选的 **50 条真实中英混说语音**）。

### 5.1 汇总指标表
| 档位 | 配置 | MER (%) | CER (%) | 英文词召回 | 均耗时 (s) | 外语乱码句数 (韩/日/俄/泰/阿) |
|---|---|---:|---:|---:|---:|---:|
| **1. 裸跑** | `language=None`, 空 `context` | `15.13%` | `11.09%` | `89.25%` (`299/335`) | **`1.242`** | `0` |
| **2. 强制中文** | `language="Chinese"`, 空 `context` | **`13.14%`** | **`9.45%`** | `88.96%` (`298/335`) | `1.656` | `0` |
| **3. 热词对照** | `language=None`, `system` 注入句中 EN 词 | `15.73%` | `12.05%` | `89.25%` (`299/335`) | `1.878` | `0` |
| **4a. Logit Mask v1（初版踩坑）** | 仅允许 `0xE4..0xE9` 开头不完整 UTF-8 | `24.89%` | `15.41%` | `88.66%` (`297/335`) | `1.704` | `0` |
| **4b. Logit Mask v2（修复后）** | **允许 ASCII+CJK 前缀 + 尾部 CJK 字节片段** | **`15.13%`** | **`11.09%`** | **`89.25%` (`299/335`)** | `1.894` | **`0`** |

> [!IMPORTANT]
> **重大工程发现：Qwen2 Byte-Level BPE 跨语种切分陷阱（Logit Mask v1 → v2）**  
> 初版白名单放行了 `120,252/151,936 (79.15%)`，但在 `"year. I 我就我去"` 与 `"sell 这个 technology"` 处误拦了 **空格 `0x20` + CJK 前两字节** 的混合片段 Token：
> - `id=49434` (`'ĠæĪ'`, `0x20 0xE6 0x88` = `" "` + `"我"` 前两字节)
> - `id=32181` (`'Ġè¿'`, `0x20 0xE8 0xBF` = `" "` + `"这"` 前两字节)
>
> 导致第 8 条样本崩溃为 `"I, I, I, I, ..."` 复读死循环（MER 飙至 `24.89%`）。修复前缀解析逻辑后仅增加 **90 个** 合法边界片段 Token（放行 `120,342/151,936 = 79.21%`，仍硬封锁 **`31,594`** 个韩/日/俄/泰/阿等外语 Token），所有指标与裸跑 **100.00% 完全对齐**。

*(额外观察：在 `ASCEND` 上 `2_force_zh` **并未**出现大规模英文被强译中文的问题，反而因为修正了原厂将中英混说误判为纯 `English` 后强译前半句中文的问题，使 MER 从 `15.13%` 降至 `13.14%`。)*

### 5.2 8 条真实中英混说对照样片（原样展示）

1. **样本 `#8`（`7.82s`, `bare_lang=English`）—— Logit Mask v1 `'ĠæĪ'` 崩溃与 v2 修复实证**
   - **REF**：`对再说apply for the fourth year i will我觉得我去exchange是在第四年的时候但是我apply是在third years的时候apply`
   - **裸跑**：`对，他说 apply for the fourth year. I 我就我去 exchange是在第四年的时候，但是我 apply 时候在 third year 时候 apply。`
   - **强制中文**：`对，他说 apply for the fourth year。 I 我就我去 exchange 是在第四年的时候，但是我 apply 时候在 third year 时候 apply。`
   - **热词**：`对，他说 apply for the fourth year. I 我就我去 exchange是在第四年的时候，但是我 apply 时候在 third year 时候 apply。`
   - **Mask v1**：`对，他说 apply for the fourth year. I, I, I, I, I, I, I, I, I, I, I, I, I, I, I, I, ...` *(死循环)*
   - **Mask v2**：`对，他说 apply for the fourth year. I 我就我去 exchange是在第四年的时候，但是我 apply 时候在 third year 时候 apply。`

2. **样本 `#24`（`3.50s`, `bare_lang=English`）—— 裸跑反向“把中文强译成英文”，强制中文反而修复！**
   - **REF**：`the first time你就可以enjoy in这个sport`
   - **裸跑**：`The first time, you can enjoy this sport.` *(丢失全部中文)*
   - **强制中文**：`哎，first time你就可以enjoy这个sport。` *(保留混说)*
   - **热词**：`The first time you can enjoy this sport.`
   - **Mask v2**：`The first time, you can enjoy this sport.`

3. **样本 `#25`（`6.44s`, `bare_lang=English`）—— 句首中文保留差异**
   - **REF**：`就是he's faster stronger and more scared for than the other players`
   - **裸跑**：`Is he is faster, stronger, and more skillful than other players.`
   - **强制中文**：`就是他，是 faster、 stronger and more careful than other players.` *(保留句首中文，但 `skillful` 误作 `careful`)*
   - **热词**：`He is faster, stronger, and more skillful than other players.`
   - **Mask v2**：`Is he is faster, stronger, and more skillful than other players.`

4. **样本 `#0`（`7.92s`, `bare_lang=English`）—— 四档稳定高精度样本**
   - **REF**：`所以我的我的parents我的妈妈是chemistry老师and我的爸爸是history老师`
   - **四档均输出**：`所以我的我的 parents，我的妈妈是 chemistry 老师，嗯，我的爸爸是 history 老师。` *(v1 Mask 仅空格略紧，v2 完全一致)*

5. **样本 `#11`（`7.29s`, `bare_lang=English`）—— 专词 `TOEFL` 幻听，热词也未能救回**
   - **REF**：`就是美国学校的exchange的话托福toefl toefl score need to be like over one hundred and five`
   - **裸跑 / 热词 / Mask v2**：`就是美国学校的 exchange 的话，twelve, twelve, twelve score need to be like above four hundred and five.`
   - **强制中文**：`就是美国学校的exchange的话，twelve twelve twelve score need to be like above four hundred and five。`

6. **样本 `#48`（`5.20s`, `bare_lang=Chinese`）—— 英文 `big big` 被空耳成中文同音字 `背背`**
   - **REF**：`我们也学big big data [UNK] 然后我们主要是拿它来做一些`
   - **四档均输出**：`我们也学背背data上学期，然后我们主要是拿来做一些。`

7. **样本 `#27`（`6.46s`, `bare_lang=Chinese`）—— 大小写细节差异**
   - **REF**：`他当时也在那个Houston Rockets跟team up with McGrady`
   - **裸跑 / 强制中文 / Mask v2**：`他当时也在那个 Houston Rockets 跟 Team Up with McGrady。`
   - **热词**：`他当时也在那个 Houston Rockets，跟 team up with McGrady。` *(受热词提示保留小写 `team up`)*

8. **样本 `#32`（`10.89s`, `bare_lang=Chinese`）—— 语气词与标点风格差异**
   - **REF**：`那种关于呃着装啊还有关于那些关于interview skills的东西所以you need to have um to dress formal`
   - **裸跑 / 强制中文 / Mask v2**：`那种关于，呃，着装啊，还有关于那些 interview skills 的东西，所以 you need to have，呃， to dress formal。`
   - **热词**：`那种关于，呃，着装啊，还有关于那些 interview skills 的东西，所以 you need to have, uh, to dress formal.` *(注入英文热词后语气词偏向英文 `uh`)*

---

## 六、Phase 1 数据源轻量连通性探测（Step 4.2）

> 严格限制单源探针 < 1 MB，未全量下载。

| 数据源 | `hf-mirror.com`（→ `huggingface.co`） | ModelScope (`modelscope.cn`) | 结构与关键字段实测 |
|---|---|---|---|
| **`BAAI/CS-Dialogue`** | ✅ 开放无鉴权；1 MB 范围测速 **`112.7 KB/s`** (`9.31s`) | ✅ **直连 200 OK**（ID `158077`）；1 MB 范围测速 **`715.0 KB/s`** (`1.47s`，**快 6.3×**) | 含 `data/index/short_wav/{train,dev,test}/{text,wav.scp}`、`long_wav/*.txt`（`.TextGrid`+`.wav`）、`Information_Index.txt`（含 `TAG`: `<CN>/<MIX>` 列）。`text` 中确实含 **`<FIL/>`** 与 **`<SPK/>`** 内联标签（如 `但是<FIL/>中文`、`马上 <SPK/> 应该`） |
| **`Amphion/Emilia-Dataset` (`Emilia-YODAS`)** | ❌ **HTTP `401 Unauthorized` (`GatedRepo`)** — 须网页登录同意协议并配置 `HF_TOKEN` | ✅ **免 Token 直连 `302 → cdn-lfs-cn-1.modelscope.cn`**（ID `47290`），`ZH` 共 9 个分片、`EN` 共 1,362 个分片 | 通过 64 KB range 实读 tar 头验证包含带标点 JSON + MP3：<br>• ZH：`{"text": "得到有这么一个好的构建,它就是经历了一个...", "duration": 10.76, "dnsmos": 3.3862}`（**注意**：含混用半角 `,` / 全角 `。` 及少量繁体字 `順堯`）<br>• EN：`{"text": " Strong center back...", "duration": 12.12, "dnsmos": 3.0343}` |
| **`CAiRE/ASCEND`** | ✅ 开放无鉴权（`test` parquet `105.7 MB` 已用作评估集） | ❌ `dataset not found` | 含 `id, audio, transcription, duration, language, topic` |

**Phase 1 建议**：`CS-Dialogue` 与 `Emilia-YODAS` **统一走 ModelScope 直连**，免 Token、速度大幅领先，并在清洗管线中重点处理 `<FIL/>` / `<SPK/>` 标签、Emilia 中英标点全半角混用及繁体字归一化。

---

## 七、C 盘零写入核验与 D 盘空间占用

### 7.1 C 盘用户缓存目录前后对比
通过 [env.ps1](../scripts/env.ps1) 显式锁定 `HF_HOME`、`HF_HUB_CACHE`、`HF_DATASETS_CACHE`、`HF_XET_CACHE`、`MODELSCOPE_HOME`、`MODELSCOPE_CACHE`、`MODELSCOPE_CREDENTIALS_PATH`、`UV_CACHE_DIR`、`UV_PYTHON_INSTALL_DIR`、`PIP_CACHE_DIR`、`XDG_CACHE_HOME`、`TORCH_HOME`、`TRITON_CACHE_DIR`、`NUMBA_CACHE_DIR`、`MPLCONFIGDIR`、`TMP`、`TEMP`、`TMPDIR` 全部指向 `<PROJECT_ROOT>\.work\`。

| 目录 | 执行前（20:23） | 执行后（21:29） | 核验结论 |
|---|---|---|---|
| `<USER_HOME>\.cache` | `items=11`, `latest=20:23:04` | `items=11`, `latest=21:29:19`（仅 `starship` 提示符日志更新；`modelscope=12/17`、`huggingface=10/21`、`torch=10/21` 未变） | ✅ AI/模型/包零写入 |
| `<USER_HOME>\AppData\Local\uv` | `items=1`, `latest=12/17` | `items=1`, `latest=12/17` | ✅ 零写入 |
| `<USER_HOME>\AppData\Local\pip` | `items=1`, `latest=12/08` | `items=1`, `latest=12/30 20:39:23`（`cache` 空目录 mtime 变更，内部 0 文件） | ✅ 无缓存文件写入 |
| `<USER_HOME>\.modelscope` / `.huggingface` / `Local\huggingface` | 不存在 | 不存在 | ✅ 零写入 |

### 7.2 D 盘 `<PROJECT_ROOT>` 占用明细
| 子目录 | 占用 (MB) | 占用 (GB) | 说明 |
|---|---:|---:|---|
| `.work\exports` | `10,663.48 MB` | `10.41 GB` | 合并 BF16 (`4.08 GB`) + GGUF (`bf16/Q8_0/Q4_K_M/mmproj`) + 临时 LoRA |
| `venv-probe` | `5,086.54 MB` | `4.97 GB` | Python 3.12 + PyTorch `2.11.0+cu128` + `qwen-asr==0.0.6` |
| `.work\cache` | `5,049.77 MB` | `4.93 GB` | `uv` 下载缓存 |
| `.work\models` | `4,485.24 MB` | `4.38 GB` | 原厂 `Qwen/Qwen3-ASR-1.7B` |
| `.work\tools` | `325.45 MB` | `0.32 GB` | `llama.cpp` 浅克隆 + `b13815` Vulkan/CPU 预编译二进制 |
| `.work\tmp` | `102.29 MB` | `0.10 GB` | `ascend_test.parquet` + 探针 JSON |
| `.work\probe_eval` | `11.40 MB` | `0.01 GB` | 50 条 WAV + `long_cs_28s.wav` |
| `scripts` | `0.05 MB` | `0.00 GB` | 全部 Phase 0 脚本 |
| **总计** | **`25,724.21 MB`** | **`25.12 GB`** | D 盘当前剩余可用空间充足（初始 `403.07 GB`） |

---

## 八、脚本清单与停止声明
- [env.ps1](../scripts/env.ps1)：零 C 盘写入环境变量锁
- [01_inspect_model.py](../scripts/01_inspect_model.py)：safetensors 头/SHA-256 与运行时 `data_ptr` 核验
- [02_vram_benchmark.py](../scripts/02_vram_benchmark.py)：8GB 显存压测（方案 A）+ CPU 无损合并去重导出
- [04_extract_ascend_probe.py](../scripts/04_extract_ascend_probe.py)：`CAiRE/ASCEND` 50 条混说样本及 `28.23s` 拼接音频抽取
- [04_baseline_eval.py](../scripts/04_baseline_eval.py)：原厂四档基线测评与修复版 Prefix-aware Byte-fallback Logit Mask

**Phase 0 已全部验收完毕，现严格停止，未启动 Phase 1 数据全量拉取。** 如需清理 `.work\cache\uv`（可释放 `4.93 GB`）或进入 Phase 1，请指示。
