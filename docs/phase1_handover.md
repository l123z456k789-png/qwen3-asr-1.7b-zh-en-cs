# Phase 1 → Phase 1B 交接档（明日无缝续跑）

> **更新日期**：2026-12-30  
> **隔离工作区**：`<PROJECT_ROOT>`（全程严守 `scripts/env.ps1`，**C 盘零写入**）  
> **产品定案**：**单模式大陆简体 + 英文混说（Code-Switching）原样忠实听写**（已取消 `verbatim`/`clean` 双模式）。  
> **今日状态**：纯 CPU 预处理、释放 `8.94 GB` 压缩包与**最终期末考卷冻结**已全部完成；未调用 GPU、未生成最终训练 JSONL、未开训。

---

## 一、已固化的 4 条清洗定案
脚本：[phase1b_cpu_prepare.py](../scripts/phase1b_cpu_prepare.py)
1. **单模式忠实听写**：保留说话人真实语助词与自然中英混说，不删真话。
2. **`CS-Dialogue` 严格分流**：整行剔除 `<SPK/>`、`<NON/>`、`<NPS/>`、`**` 及 `>30s` / `<0.5s`；`train` / `dev` 拆分为无 `<FIL/>`（立即可用）与仅含 `<FIL/>`（待明日 GPU 原厂对齐回填 `呃/嗯哼`）；**`test` 严格剔除 `<FIL/>` 仅保留纯人工金标（防评测偏袒原厂）**。
3. **缩写合并与 `Emilia-ZH` 清洗**：按白名单合并真实空格缩写（`A I→AI`、`G P T→GPT`、`P P T→PPT`、`R N B→R&B` 等，**实测误合并 `II/III` = `0`**）；`Emilia-ZH` 整行剔除非 GB2312 繁体及粤语高频字（**共剔除 `355` 条**，不做繁转简），中文语境半角标点统一全角化。
4. **`CAiRE/ASCEND` 边界**：不导入 `train/val`；仅冻结现有 `test`（`1,315` 条）作为独立校外混说考卷。

---

## 二、已落盘待处理清单（`.work\prepared\`）

汇总 JSON：`.work/prepared/summary.json`

| 清单文件 | 条数 | 总时长 (h) | 细项说明 |
|---|---:|---:|---|
| `cs_train_clean_ready.jsonl` | **`16,148`** | **`26.457`** | `<CN> 10,019` (`14.335h`) / `<MIX> 2,031` (`5.663h`) / `<EN> 4,098` (`6.460h`) — 立即可用 |
| `cs_train_fil_pending.jsonl` | **`6,453`** | **`23.159`** | `<CN> 2,563` (`8.620h`) / **`<MIX> 1,911` (`8.422h`)** / `<EN> 1,979` (`6.117h`) — **明日 GPU 回填** |
| `cs_dev_clean_ready.jsonl` | `3,622` | `5.817` | `<CN> 2,343` (`3.282h`) / `<MIX> 422` (`1.271h`) / `<EN> 857` (`1.264h`) |
| `cs_dev_fil_pending.jsonl` | `1,648` | `6.338` | `<CN> 628` (`2.369h`) / `<MIX> 448` (`2.099h`) / `<EN> 572` (`1.870h`) — 可选 GPU 回填 |
| `emilia_zh_train.jsonl` | **`5,523`** | **`14.044`** | `248` 个独立 `group_id` — **明日 GPU 一致性筛除 ASR 错字（如“锡纸训练”）** |
| `emilia_zh_dev.jsonl` | `660` | `1.507` | `17` 个独立 `group_id` |
| `emilia_en_train.jsonl` | **`5,431`** | **`14.973`** | `128` 个独立 `group_id` — 立即可用 |
| `emilia_en_dev.jsonl` | `517` | `1.502` | `21` 个独立 `group_id` |

*(另：`CS-Dialogue` 本轮合计合并真实缩写 `train=403`、`dev=89`、`test=66` 处；`Emilia` 均已按 `group_id` 严格零重叠切分。)*

---

## 三、已冻结最终期末考卷（`.work\eval_frozen\`）

> **红线**：以下 4 份文件及 `.work/eval_frozen/SHA256SUMS.txt` 已锁定，**严禁用于训练、回填或调参挑选**。

| 考卷文件 | 条数 | 时长 (h) | 子集构成 | SHA-256（前 16 位） |
|---|---:|---:|---|---|
| `cs_test_gold_nofil.jsonl` | **`3,895`** | **`6.139`** | 纯人工无 `<FIL/>`：`<CN> 2,487` (`3.620h`) / **`<MIX> 408` (`1.155h`)** / `<EN> 1,000` (`1.364h`) | `a9577a0b19c755df...` |
| `ascend_test.jsonl` | **`1,315`** | **`0.917`** | 校外独立考卷：`zh 685` / **`mixed 373` (`0.432h`)** / `en 257`（说话人 `[3, 17]`） | `ad5f8a29c48bec32...` |
| `emilia_zh_test.jsonl` | **`562`** | **`1.520`** | 遗忘门考卷（`26` 个独立 `group_id`，已剔繁体/粤语） | `9b46f1f656f8e7dd...` |
| `emilia_en_test.jsonl` | **`568`** | **`1.526`** | 遗忘门考卷（`27` 个独立 `group_id`） | `c7516348556c4f62...` |

---

## 四、明日 Phase 1B 确切衔接步骤（GPU 任务）
1. **GPU `<FIL/>` 原地对齐回填**：
   - 必跑：`cs_train_fil_pending.jsonl`（**`6,453` 条 / `23.159h`**，优先至少跑 `<MIX> 1,911` 条 / `8.422h`）；
   - 可选：`cs_dev_fil_pending.jsonl`（`1,648` 条 / `6.338h`）。
   - 用本地原厂 `Qwen3-ASR-1.7B` 对音频推理，仅在 `<FIL/>` 槽位原地回填实际听到的停顿词（`呃`/`嗯`/`嗯哼`），正文严格保留人工金标；失败/不对齐行丢弃并记录日志。
2. **GPU `Emilia-ZH` 一致性筛查**：
   - 对 `emilia_zh_train.jsonl`（**`5,523` 条 / `14.044h`**）跑原厂 `Qwen3-ASR-1.7B`，按 CER/文本一致性剔除显著机器听写错字样本（如“历史漫才 / 物质金属 / 锡纸训练”）。
3. **合成最终训练/验证 JSONL**：合并 `clean_ready` + 回填通过行 + 筛净 `Emilia-ZH` + `Emilia-EN`（严格校验与 `.work\eval_frozen\` 零 UID/说话人/视频组重叠）。
4. **跑原厂全套期末基线**：在已冻结 4 份考卷（`cs_test_gold_nofil`、`ascend_test`、`emilia_zh_test`、`emilia_en_test`）上跑出原厂基线数字并写入基准档，为 Phase 2 训练对比设立不可篡改的起跑线。

---

## 五、空间与合规快照
- 已删除 `.work\raw\cs_dialogue\archives\`，释放 **`8.94 GB`**；
- 当前 `.work\` 总占用：**`21.62 GB`**（`22,142.69 MB`）；D 盘剩余：**`380.23 GB`**；
- C 盘核验：`.cache` 仍停在 `21:50:26`（`starship`），`uv`/`pip`/`.modelscope`/`.huggingface` **零 AI 缓存写入**。
