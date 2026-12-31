# `Qwen3-ASR-1.7B` 大陆简体中英混说忠实听写 — Phase 2 自主设计与无人值守微调验收报告

> **执行日期**：2026-12-31（10:13 – 16:34，本地 RTX 5060 Laptop 8GB VRAM / CUDA 12.8）  
> **隔离工作区**：`<PROJECT_ROOT>`（全程严守 [env.ps1](../scripts/env.ps1)，**C 盘零 AI/模型/包缓存写入**）  
> **产品定案**：**单模式 · 大陆简体中文 + 英文混说（Code-Switching）原样忠实听写**  
> **闸门结论**：**闸门 A ✅ 通过 → 闸门 B ✅ 首轮直接大捷通过（无需二次重训）→ 阶段 C ✅ 本地 GGUF/mmproj 导出与实机回归全部通过**  
> **发布边界核验**：未执行 `git push`、未上传 Hugging Face / ModelScope、未修改 `.work\eval_frozen\` 任何冻结考卷与 `SHA256SUMS.txt`、未删除原始基座 `.work\models\Qwen3-ASR-1.7B`。

---

## 一、核心决策摘要（TL;DR）

| 决策维度 | 最终拍板方案 | 一手实证依据 |
|---|---|---|
| **`CS-Dialogue <FIL/>` 策略** | **严格闭集白名单局部槽位对齐回填**（不删行、不丢 `<FIL/>` 冒充静音、不改任何人工正文词） | `.work/prepared/stage_a1_fil_report.json`：`<MIX>` 救回 **`1,350 / 1,911`（`70.64%`, `5.955h`）**，`<CN>` **`2,102 / 2,563`（`82.01%`, `7.431h`）**，`<EN>` **`859 / 1,979`（`43.41%`, `2.751h`）**；**`98.8%`（`6,596/6,677`）** 为紧邻距离 1 锚点；抽检 25 条零正文污染。`<MIX>` 总训练池扩至 **`3,381` 条 / `11.618h`** |
| **`Emilia-YODAS` 去噪与文本源** | **双源差异化策略**：`Emilia-ZH` 用 **`qwen_text` 自蒸馏回放**（`CER <= 0.12` + `sanity_pass`，全保原生混说与数字）；`Emilia-EN` 用 **清洗后 `emilia_text` 金标回放**（`WER <= 0.05` + 非半截句，全保阿拉伯数字） | `.work/prepared/stage_a2_emilia_report.json` 20 对 diff 抽检：`Emilia-ZH` 原转写错字密集，`qwen_text` 显著更准（如 `将近→降低`、`涂层→图层`、`诱饵运动→幼儿运动`、`新品→春播`）且标点全角规整；`Emilia-EN` 中 `emilia_text` 忠实保留 `uh/um` 和阿拉伯数字（如 `$10 billion`），微调后 **`emilia_en` 数字召回率从 `64.92%` 飙升至 `91.10%`（`+26.18%`）** |
| **文本卫生** | 追加合并 `U C L A→UCLA`、`U C L→UCL`、`M I T→MIT`；消除插入中文语气词前后多余空格（`而且 呃 而且→而且呃而且`）；混排句英文后紧接中文的半角逗号转全角 `，` | 见 [stage_b1_build_datasets.py](../scripts/stage_b1_build_datasets.py) 与抽检样本 |
| **语种前缀（`language`）策略** | **按正文实际是否含汉字动态打标**：含 CJK → `Chinese`，不含 CJK → `English`（修正约 27 条误标 `<MIX>`/`<CN>` 的纯英文短句如 `"Yeah."`/`"OK."`） | 原厂 `cs_test <MIX>` 裸跑误判 `English` 高达 `32.84%`，仅强制中文即可将 MER 从 `9.358%` 降至 `4.103%`；微调后裸跑 `mis_EN` 骤降至 **`5.64%`**、吞中文率从 `8.51%` 降至 **`2.84%`** |
| **热词 `system context` 策略** | **每 epoch 动态增强 `65% 空 / 20% 正负混合 / 15% 纯负干扰`**（词库严格仅从 `train_run1` 提取，绝不碰考卷；3 种模板 `", "` / `"热词："` / `"\n"`） | 根治原厂“一加热词就被英文词带偏误判 `English`”（`38.97% → 5.39%`），`cs_test <MIX> hotwords` MER 从 **`10.138% → 3.610%`（`-6.528%`）**，真热词召回 `93.54% → 95.82%`，干扰词幻觉率 **`0.0%`** |
| **微调架构与动力学** | 冻结 `audio_tower`（断言 `0` 可训参数）+ 严格正则限定解码器 7 类线性层 **LoRA (`r=16, alpha=32, dropout=0.05`, `17,432,576` 参数)** + BF16 + 仅目标位 `lm_head` CE (FP32) + 梯度检查点 (`use_reentrant=False`) + SDPA + **精确 Token 归一 `grad_accum=32`** + `AdamW lr=8e-5`（5% warmup + cosine decay） | 训练峰值显存仅 **`5.11 GiB`**，零 NaN、零 OOM；每 100 步在独立 `dev` 集（`val_loss 1,100` + 真实解算 `val_decode_fast 320`）评估，`step=500` 触发早停，自动锁存 **`best_step=300`** |
| **Windows WDDM 显存防溢补丁** | 评测变长音频时，将 `asr_eval_utils.py` 调整为 `bs=12/6/2` + 每 8 批 `torch.cuda.empty_cache()` + 显式 `del` + `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128` | 初次重考时 PyTorch 缓存分配器在 Windows WDDM 下 `peak_resv` 涨至 `20–24 GiB` 并溢出到共享内存（降速至 `11.4x RT`）；打补丁后显存回落至 `4.97–5.72 GiB`（空闲 `2.18–2.93 GiB`），推理恢复 `50x RT` |

---

## 二、全链路数据账本与零泄漏硬断言

### 2.1 阶段 A1：`CS-Dialogue <FIL/>` 槽位回填明细（`.work/prepared/stage_a1_fil_report.json`）

| 标签 | 待回填总数 / 时长 | 通过数 / 时长 | 通过率（条数 / 时长） | 剔除原因分布 |
|---|---:|---:|---:|---|
| **`<MIX>`** | `1,911` (`8.422h`) | **`1,350` (`5.955h`)** | **`70.64%` / `70.71%`** | `non_filler_span: 350`, `empty_slot: 104`, `high_mer: 70`, `anchor_fail: 37` |
| **`<CN>`** | `2,563` (`8.620h`) | **`2,102` (`7.431h`)** | **`82.01%` / `86.20%`** | `non_filler_span: 174`, `high_mer: 169`, `empty_slot: 106`, `anchor_fail: 12` |
| **`<EN>`** | `1,979` (`6.117h`) | **`859` (`2.751h`)** | **`43.41%` / `44.98%`** | `empty_slot: 444`, `non_filler_span: 346`, `high_mer: 315`, `anchor_fail: 15` |
| **合计** | `6,453` (`23.159h`) | **`4,311` (`16.137h`)** | `66.81%` / `69.68%` | — |

- 高频回填语气词：`嗯: 2,158`、`呃: 2,123`、`uh: 558`、`啊: 470`、`um: 361`、`哦: 336`、`hmm: 192`、`ah: 172`、`哎: 145`、`oh: 61`、`嗯嗯: 48`、`呃呃: 38`。
- 锚点距离分布：`distance=1`: **`6,596` (`98.79%`)**，`distance=2`: `78`，`distance=3`: `3`。

### 2.2 阶段 A2：`Emilia-YODAS` 原厂一致性体检分桶（`.work/prepared/stage_a2_emilia_report.json`）

| 误差分桶 | `Emilia-ZH` (`CER`) 条数 / 时长 / pass | `ZH` 数字 / 原生混说 | `Emilia-EN` (`WER`) 条数 / 时长 / pass | `EN` 数字 |
|---|---:|---:|---:|---:|
| `== 0` | `1,539` (`3.252h`) / `1,539` | `7` / `99` | `2,742` (`6.664h`) / `2,742` | `313` |
| `(0, 0.05]` | `1,489` (`4.492h`) / `1,489` | `33` / `141` | `797` (`2.929h`) / `797` | `144` |
| `(0.05, 0.10]` | `1,244` (`3.384h`) / `1,243` | `89` / `109` | `905` (`2.674h`) / `904` | `206` |
| `(0.10, 0.15]` | `595` (`1.474h`) / `594` | `73` / `54` | `427` (`1.257h`) / `427` | `91` |
| `(0.15, 0.25]` | `423` (`0.965h`) / `417` | `98` / `65` | `343` (`0.905h`) / `343` | `115` |
| `> 0.25` | `233` (`0.476h`) / `198` | `67` / `22` | `217` (`0.543h`) / `217` | `111` |
| **合计 / 拦截脏标** | `5,523` (`14.044h`)；繁粤 `37`、外语 `6` | — | `5,431` (`14.973h`)；外语 `1` | — |

### 2.3 阶段 B1：最终训练 / 验证集配比账本（`.work/prepared/stage_b1_dataset_summary.json`）

| 数据桶（`train_run1.jsonl`） | 条数 | 时长 (h) | 时长占比 | 含数字条数 | `target_zh / en` |
|---|---:|---:|---:|---:|---:|
| `cs_mix_clean` (`CS <MIX>` 原清洁) | `2,031` | `5.663` | `17.74%` | `0` | `2,011 / 20` |
| `cs_mix_fil` (`CS <MIX>` 回填精华) | `1,350` | `5.955` | `18.65%` | `0` | `1,349 / 1` |
| `cs_cn_clean` (`CS <CN>` 原清洁) | `1,600` | `2.884` | `9.03%` | `0` | `1,599 / 1` |
| `cs_cn_fil` (`CS <CN>` 回填) | `1,200` | `4.268` | `13.37%` | `0` | `1,200 / 0` |
| `cs_en_clean` (`CS <EN>` 原清洁) | `1,250` | `2.261` | `7.08%` | `0` | `1 / 1,249` |
| `cs_en_fil` (`CS <EN>` 回填) | `859` | `2.751` | `8.62%` | `0` | `4 / 855` |
| `emilia_zh_replay` (`qwen_text`, `CER<=0.12`) | `1,600` | `4.365` | `13.67%` | `27` | `1,599 / 1` |
| `emilia_en_replay` (`emilia_text`, `WER<=0.05`) | `1,300` | `3.780` | `11.84%` | `448` | `0 / 1,300` |
| **训练集总计** | **`11,190`** | **`31.927`** | **`100.00%`** | **`475`** | **`7,763 / 3,427`** |

- **验证集**（严格仅源自 `dev`，零触碰冻结考卷）：
  - `val_loss_run1.jsonl`：**`1,100` 条 (`2.712h`)** — `cs_dev_mix 422` / `cs_dev_cn 200` / `cs_dev_en 150` / `emilia_zh_dev 164` / `emilia_en_dev 164`；
  - `val_decode_fast.jsonl`：**`320` 条 (`0.933h`)** — `cs_dev_mix 160` / `emilia_zh_dev 80` / `emilia_en_dev 80`。
- **热词词库**（仅从 `train_run1` 提取）：英文 `2,500` 词 + 中文 `500` 词（`.work/prepared/hotword_glossary.json`）。
- **零泄漏硬断言**（`.work/prepared/stage_a4_leakage_report.json` + `stage_b1` 内置断言）：全部池与 `.work\eval_frozen\` 之间的 `speaker`、`group_id`、`uid`、`audio_path` 交集严格为 **`0`**；`ascend` 入训条数为 **`0`**；残留 `<FIL/>/<SPK/>/<NON/>/<NPS/>/**` 为 **`0`**。

---

## 三、训练动力学与验证集曲线（Stage B2）

训练日志：`.work/logs/stage_b2_train.log` | 结构化曲线：`.work/logs/stage_b2_train_metrics.jsonl`  
总耗时：`2h 17m 46s`（`12:50 – 15:07:55`），`peak_resv = 5.11 GiB`，**`0` NaN、`0` OOM skip**，于 `step=500` 触发早停，自动锁定 **`best_step=300`**（`val_score=2.899`）。

| Step | Train Loss (邻近步) | Val CE (`29,931` tok) | `cs_dev <MIX>` Bare MER | `cs_dev <MIX>` 误判 `EN` | `cs_dev <MIX>` 吞中文 | `cs_dev <MIX>` EN 召回 | `emilia_zh_dev` CER | `emilia_en_dev` WER | `val_score` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`0` (原厂)** | — | `0.5945` | `7.265%` | `36.25%` | `5.732%` | `92.99%` | `10.032%` | `6.841%` | `7.265` |
| `100` | `0.2213` | **`0.2861`** | `3.108%` | `4.38%` | `2.548%` | `93.62%` | **`8.419%`** | `6.031%` | `3.108` |
| `200` | `0.1786` | `0.2954` | `2.994%` | `3.75%` | `2.548%` | `93.99%` | `8.903%` | `6.301%` | `2.994` |
| **`300` ★ 最优** | `0.1654` | `0.3046` | **`2.899%`** | **`1.88%`** | **`1.274%`** | **`94.62%`** | `9.581%` | `5.941%` | **`2.899`** |
| `350` (Ep1完) | `0.1393` | `0.2997` | `2.937%` | `2.50%` | `1.911%` | `94.24%` | `9.516%` | `6.031%` | `2.937` |
| `400` | `0.1555` | `0.3192` | `2.937%` | `1.88%` | `1.274%` | `93.99%` | `9.226%` | **`5.851%`** | `2.937` |
| `500` (早停) | `0.1149` | `0.3364` | `2.92%` | `2.50%` | `1.91%` | `94.24%` | `9.74%` | **`5.85%`** | `2.92` |

*(注：LoRA 合并产物 `.work/exports/ft_run1_merged_bf16/model.safetensors` 为单文件 `4,076,191,640 B` / `4.076 GB`，`707` 张量，已显式去重 `thinker.lm_head.weight`，`same_ptr_after_merge=true`，保留完整 `thinker_config`。)*

---

## 四、4 份冻结考卷：原厂基线 vs 微调 Run 1 全套同口径对比

原始汇总：`.work/eval_frozen/baseline_preds/summary_metrics.json` | `.work/eval_frozen/ft_run1_preds/summary_metrics.json` | `.work/eval_frozen/ft_run1_preds/paired_comparison.json`

| 考卷与模式 | 指标 | 原厂基线 (`Base`) | 微调后 (`Run 1`) | 绝对变化 (`Delta`) |
|---|---|---:|---:|---:|
| **`cs_test <MIX>` `bare`** (`408`) | MER / CER | `9.358%` / `12.867%` | **`3.777%` / `4.025%`** | **`-5.581%` / `-8.842%`** |
| **`cs_test <MIX>` `bare`** | 英文词召回 | `88.590%` | **`91.517%`** | **`+2.927%`** |
| **`cs_test <MIX>` `bare`** | 误判 `English` / 吞中文 | `32.843%` / `8.505%` | **`5.637%` / `2.835%`** | **`-27.206%` / `-5.670%`** |
| **`cs_test <MIX>` `bare`** | 复读死循环句数 | `2` | **`0`** | **`-2`** |
| **`cs_test <MIX>` `force_zh`** (`408`) | MER / 英文词召回 | `4.103%` / `88.590%` | **`3.570%` / `91.517%`** | **`-0.533%` / `+2.927%`** |
| **`cs_test <MIX>` `hotwords`** (`408`) | MER / 英文词召回 | `10.138%` / `89.665%` | **`3.610%` / `92.593%`** | **`-6.528%` / `+2.928%`** |
| **`cs_test <MIX>` `hotwords`** | 误判 `English` / 吞中文 | `38.971%` / `10.309%` | **`5.392%` / `2.835%`** | **`-33.579%` / `-7.474%`** |
| **`cs_test <MIX>` `hotwords`** | 干扰词幻觉率 / 真热词召回 | `0.000%` / `93.536%` | **`0.000%` / `95.817%`** | **`+0.000%` / `+2.281%`** |
| **`cs_test <MIX>` `mask_v2`** (`408`) | MER / 外语乱码句数 | `9.430%` / `0` | **`3.761%` / `0`** | **`-5.669%` / `0`** |
| **`cs_test <CN>` `bare`** (`2,487`) | CER / 外语乱码句数 | `3.520%` / `6` | **`2.909%` / `0`** | **`-0.611%` / `-6`** |
| **`cs_test <CN>` `force_zh`** (`2,487`) | CER | `2.669%` | **`2.662%`** | `-0.007%` |
| **`cs_test <EN>` `bare`** (`1,000`) | WER / MER | `8.142%` | **`7.958%`** | `-0.184%` |
| **`ascend_test mixed` `bare`** (`373`, 校外) | MER / CER | `11.107%` / `10.709%` | **`9.326%` / `8.555%`** | **`-1.781%` / `-2.154%`** |
| **`ascend_test mixed` `bare`** | 英文词召回 | `82.267%` | **`85.522%`** | **`+3.255%`** |
| **`ascend_test mixed` `bare`** | 误判 `English` / 吞中文 | `19.303%` / `4.335%` | **`7.239%` / `2.312%`** | **`-12.064%` / `-2.023%`** |
| **`ascend_test mixed` `force_zh`** (`373`) | MER | `9.962%` | **`9.126%`** | `-0.836%` |
| **`ascend_test zh` `bare`** (`685`) | CER | `7.830%` | **`7.100%`** | `-0.730%` |
| **`ascend_test en` `bare`** (`257`) | WER / MER | `20.981%` | **`19.695%`** | `-1.286%` |
| **`emilia_zh_test` `bare`** (`562`, 遗忘门) | CER / 数字串召回 (`n=48`) | `8.292%` / `8.491%` | **`8.288%` / `4.717%`** | `-0.004%` / `-3.774%` |
| **`emilia_zh_test` `force_zh`** (`562`) | CER | `8.216%` | `8.292%` | `+0.076%` |
| **`emilia_en_test` `bare`** (`568`, 遗忘门) | WER / 数字串召回 (`n=130`) | `5.402%` / `64.921%` | **`4.379%` / `91.099%`** | **`-1.023%` / `+26.178%`** |

**逐条配对胜负统计**：
- `cs_test_bare <MIX>` (`408`)：**`104` 改善 / `260` 持平 / `44` 退化**
- `ascend_test_bare mixed` (`373`)：**`57` 改善 / `296` 持平 / `20` 退化**
- `emilia_zh_test_bare` (`562`)：`31` 改善 / `486` 持平 / `45` 退化（头号退化实为 `2019→二零一九` 等汉字/阿拉伯数字风格差异，见下文）
- `emilia_en_test_bare` (`568`)：**`112` 改善 / `407` 持平 / `49` 退化**

---

## 五、典型真实正反样片（原样展示，绝不美化）

### 5.1 显著改善案例

1. **`cs_test` `ZH-CN_U0066_S0_364`（`19.69s`）—— 根治 243 错词英文复读死循环**
   - **REF**：`Yeah, who who is the top, yeah. 他就是全校最厉害的那个人，然后男生的竞竞技欲望就非常强烈，非常 strong，然后我们就会相互 compete and 就是经常做 exercise to make the body is stronger。`
   - **Base (`English`, err=243)**：`And who who is the top? Yeah, he is the top. Yeah, he is the top. ...` *(复读至截断)*
   - **FT (`Chinese`, err=2)**：`嗯 Who who is the top？Yeah，他就是全校最厉害的那个人。然后男生的竞竞技欲望就非常强烈，非常 strong。然后我们就会相互 compete，and 就是经常做 exercise to make the body stronger。`

2. **`cs_test` `ZH-CN_U0073_S0_63`（`21.52s`）—— 根治 171 错词 `we, we, we...` 死循环**
   - **REF**：`I mean you know as our comping 我们平时的工作，我相信不管是在 every company is in a low payment. I mean we can't compare with 业务部门。因为他们会给公司增加很多的 income。`
   - **Base (`English`, err=171)**：`I mean, you know, as an accounting, we, we, we, we, we, ...` *(复读至截断)*
   - **FT (`Chinese`, err=3)**：`I mean you know as an accounting，我们平时的工作，我相信不管是在 every company is in a low payments。I mean we can't compare with 业务部门，因为他们会给公司增加很多的 income。`

3. **`cs_test` `ZH-CN_U0089_S0_58`（`17.48s`）—— 根治长句中段强译成纯英文**
   - **REF**：`这只是一个 opinion。它不可能不是说非常的就是说，有道理或者是 reliable，但是很多人还是会去相信这个事情，所以我觉得他是一个双刃剑。In this way，那你怎么去想呢？What's your opinion？`
   - **Base (`English`, err=53)**：`这只是一个 opinion. It can't be not very, that is, reasonable or reliable. But many people still believe this thing. So I think it is a double-edged sword in this way. How do you think about it? What's your opinion?`
   - **FT (`Chinese`, err=1)**：`这只是一个 opinion，它不可能不是说非常的就是说有道理或者是 reliable，但是很多人还是会去相信这个事情。所以我觉得它是一个双刃剑 in this way。那你怎么去想呢？What's your opinion？`

4. **`cs_test` `ZH-CN_U2002_S0_275`（`9.78s`）—— 整句英译彻底修复至 0 错**
   - **REF**：`嗯，I think so 我非常认可你的 opinions，那你觉得另一个 aspect 是什么呢？`
   - **Base (`English`, err=20)**：`Hmm. I think so. I very agree with your opinion. What do you think about the other aspect?`
   - **FT (`Chinese`, err=0)**：`嗯 I think so，我非常认可你的 opinions。那你觉得另一个 aspect 是什么呢？`

5. **`ascend_test` `00678`（`3.50s`，校外独立）—— 吞中文彻底修复**
   - **REF**：`the first time你就可以enjoy in这个sport`
   - **Base (`English`, err=7)**：`The first time, you can enjoy this sport.`
   - **FT (`Chinese`, err=1)**：`The first time 你就可以 enjoy 这个 sport。`

6. **`ascend_test` `00645` / `00953` / `01276` / `00697` / `00277`（校外独立）—— 集中根治英文词被空耳成中文同音字**
   - `badminton`：`板面腾呢` → **`badminton`**（err `4→0`）
   - `sandwiches`：`三文鱼 cheese` → **`Sandwiches`**（err `5→1`）
   - `mobile payment的`：`母巴陪们的` → **`Mobile payment 的`**（err `4→0`）
   - `LeBron James`：`老布朗·詹姆斯` → **`LeBron James`**（err `6→0`）
   - `one semester`：`万圣master` → **`one semester`**（err `3→0`）

7. **`ascend_test` `00287` / `00406`（校外独立）—— 误判粤语/繁体修复为大陆简体普通话**
   - `00287`：`叉燒飯，呀，Its。` (`Cantonese`) → **`叉烧饭，yeah，it's。`** (`Chinese`, err `4→0`)
   - `00406`：`誒，我們的department其實hardware跟software其實就各半。` (`Cantonese`) → **`那我们的 department 其实 hardware 跟 software 其实就是各半。`** (`Chinese`)

8. **`emilia_zh_test` `ZH_ZH_9anWDqiDexy_W000002` / `emilia_en_test` `EN_EN_tXjm439FeYY_W000011`**
   - `ZH`：`也就是哪个地` → **`也就是negative`**（救回英文专业词！）
   - `EN`：恢复忠实 `um/uh` 与阿拉伯数字 **`subtract 30.24 minus 11.17`**（原厂吞掉 `um/uh` 并拼写为 `thirty point two four minus eleven point one seven`）。

### 5.2 真实退化案例（如实披露）

1. **`emilia_zh_test` `ZH_ZH_czZPnXMSOYy_W000024`（delta=+15，中文数字风格偏移）**
   - **Base**：`占2019年回购总额27%的50家、51家企业`
   - **FT**：`占二零一九年回购总额百分之二十七的五十家五十一家企业` *(因 `CS-Dialogue` 全库 0 阿拉伯数字所致，语义完全正确，仅 ITN 风格偏向汉字数字；`emilia_zh` `digit_span_recall` 也因此从 `8.49%` 降至 `4.72%`)*。
2. **`ascend_test` `01102` / `01104`（短句 1.2s 英文幻听）**
   - `还有ipad` (`Base: 还有 iPad。`) → `FT: Are you iPad？`
   - `还有ipod` (`Base: 还有iPod。`) → `FT: I will iPod.` *(短促“还有”被误映射为英文近似音)*
3. **`cs_test` `ZH-CN_U1074_S0_60`（delta=+3）**
   - `双层吉士` (`Base: 双层芝士`) → `FT: 双层鸡翅` *(同音字局部退化)*
4. **`cs_test` `ZH-CN_U1085_S0_119`（delta=+3，地名音译倾向）**
   - `菩提 mountain，包括我们的长寿 lake` (`Base: 普提 mountain...长蛇 lake`) → `FT: Puti Mountain...Changshu Lake` *(混合语境下把中文地名拉丁化拼音化)*
5. **`ascend_test` `01149`（delta=+3，缩写拆分波动）**
   - `OFO` (`Base: OFO`) → `FT: O F O` *(`OFO` 不在缩写合并白名单内)*
6. **`cs_test` `ZH-CN_U0017_S0_303` / `ascend_test` `00304`（轻微连写/空格分词差异）**
   - `world view` → `worldview`；`chitchat` → `chit chat`（语义无损）。

---

## 六、阶段 C：本地 GGUF + `mmproj` 导出与实机回归验收

### 6.1 导出产物清单与 SHA-256（`.work\exports\gguf_final\`）

导出工具：`ggml-org/llama.cpp b13815`（`convert_hf_to_gguf.py` + `llama-quantize.exe`），全程仅耗时 **`58s`**，零报错。

| 文件名 | 大小 | SHA-256 | 说明 |
|---|---:|---|---|
| `qwen3-asr-1.7b-zh-en-cs-bf16.gguf` | `3,287.64 MB` | `b83d0ea2e6c8ef785d473ab0b6c7602103031e905f20ae1a6ef62187315b6a2d` | Decoder BF16 母盘 GGUF（310 张量） |
| **`qwen3-asr-1.7b-zh-en-cs-Q8_0.gguf`** | **`1,749.45 MB`** | `8a004feb61d650342b172831f777d14baa267f07b5fd0b053835e8baa8d3e18f` | **高精度端侧推荐版** |
| **`qwen3-asr-1.7b-zh-en-cs-Q4_K_M.gguf`** | **`1,056.11 MB`** | `be87fb98d8e1f85d3ceb3fa4aaad8ea42d698d249a9a975718fd110329d8d448` | **轻量端侧版（5.12 BPW）** |
| **`mmproj-qwen3-asr-1.7b-zh-en-cs-f16.gguf`** | **`612.04 MB`** | `1402a413e2906a225ad5bf0330b1ade11f8f1d463b2c759a5f4a472e3223ec42` | 音频编码器 + Projector F16 |

### 6.2 `llama-mtmd-cli` 8 条真实样本回归（纯 CPU `-ngl 0`，`--temp 0`）

**6 条 `cs_test` 难度代表样本聚合 MER 对比**：`base_bf16 = 180.63% (345/191)` → **`ft_bf16 = 2.62% (5/191)`** → **`ft_Q8_0 = 2.62% (5/191)`** → **`ft_Q4_K_M = 2.62% (5/191)`**（**`Q8_0` 与 `Q4_K_M` 量化零掉点！**）。

| 样本 ID | 参考背景 | `Q8_0` (bare, lang / MER) | `Q4_K_M` (bare, lang / MER) | `Q8_0` + 5 干扰热词 |
|---|---|---|---|---|
| `ZH-CN_U0066_S0_364` | 原厂 243 错复读 | `Chinese` / **`3.4%`** (与 BF16 逐字一致) | `Chinese` / **`3.4%`** (与 BF16 逐字一致) | — |
| `ZH-CN_U0089_S0_58` | 原厂 53 错英译 | `Chinese` / **`1.5%`** (与 BF16 逐字一致) | `Chinese` / **`1.5%`** (与 BF16 逐字一致) | `echo=False` |
| `ZH-CN_U1020_S0_341` | 原厂 25 错英译 | `Chinese` / **`7.1%`** | `Chinese` / **`7.1%`** | `echo=False` |
| `ZH-CN_U2002_S0_275` | 原厂 20 错英译 | `Chinese` / **`0.0%`** | `Chinese` / **`0.0%`** | — |
| `ZH-CN_U0066_S0_238` | `Like 李诞，庞博？` | `Chinese` / **`0.0%`** | `Chinese` / **`0.0%`** | — |
| `ZH-CN_U0017_S0_2` | `Hello hello，很高兴认识你啊。` | `Chinese` / **`0.0%`** (与 BF16 逐字一致) | `Chinese` / **`0.0%`** | — |
| `ascend_000` | `parents / chemistry / history` | `Chinese` / **`0.0%`** | `Chinese` / **`0.0%`** | `echo=False` |
| `ascend_024` | 原厂全吞中文 | `Chinese` / **`8.3%`** (`The first time 你就可以 enjoy 这个 sport。`) | `Chinese` / **`8.3%`** | `echo=False` |

*(注：Logit Mask v2 白名单在 `ft_run1` 全量 `cs_test <MIX>` 上放行 `120,342/151,936 = 79.21%`、拦截 `31,594` 外语 Token，MER = `3.761%` vs bare `3.777%`，`foreign_script_utts = 0`，100% 兼容。)*

### 6.3 `llama-server` `/v1/audio/transcriptions` 端到端实测（`Q4_K_M + mmproj-f16`, CPU `-ngl 0`, PR #33135）

启动耗时 **`5.61s`**，5 项请求全数 HTTP `200 OK`，`<asr_text>` 被服务端干净剥离，**零 prompt 回显、零干扰热词幻觉**（`.work/exports/gguf_final/llama_server_results.json`）：

| 测试项 | 请求参数 | 耗时 | 返回 `text` | 回显 / 幻觉 |
|---|---|---:|---|---|
| `A1_bare_ascend024` | 无 `language`、无 `prompt` | `5.0s` (冷) | `The first time 你就可以 enjoy 这个 sport。` | 无 |
| `A2_bare_U2002_275` | 无 `language`、无 `prompt` | `1.4s` | `嗯 I think so，我非常认可你的 opinions。那你觉得另一个 aspect 是什么呢？` | 无 |
| `B1_hw_ascend000` | `prompt="热词: Kubernetes, PyTorch, chemistry, history"` | `0.82s` | `所以我的我的 parents，我的妈妈是 chemistry 老师，and 我的爸爸是 history 老师。` | 无 |
| `B2_hw_U1020_341` | `prompt="热词: Kubernetes, PyTorch, chemistry, history"` | `0.76s` | `papers right。哦那他真的是非常的幸运，他也没有 don't have pressure，没有科研的压力了。` | 无 |
| `C1_zh_hw_ascend024` | `language="zh"`, `prompt="热词: TensorRT, PostgreSQL, PyTorch"` | **`0.50s`** | `The first time 你就可以 enjoy 这个 sport。` | 无 |

---

## 七、剩余短板与下一步优化建议

1. **中文语境阿拉伯数字 ITN 倾向偏汉字**（如 `2019年27%→二零一九年百分之二十七`）：因 `CS-Dialogue` 全库 0 阿拉伯数字，且 `Emilia-ZH` 中 `qwen_text` 也倾向汉字数字。若未来希望中文输出默认阿拉伯数字，可在下一版增补 1,000–2,000 条高质量大陆简体数字/日期/金额混合语料（或对 `Emilia-ZH` 数字句做人工/强模型 ITN 校对回填）。
2. **少量极短中英句首误判**（如 1.2s `"还有ipad"` → `"Are you iPad?"`、`cs_test <MIX>` 仍有 `5.64%` 误判 `English` / `2.84%` 吞中文）：后续可针对性补充 `1–3s` 极短混说切片，或将 `ASCEND train`（`~2.5h` 真实年轻口音混说）纳入下一轮对比实验。
3. **罕见未登录缩写与专名音译波动**（如 `OFO → O F O`、`菩提山 → Puti Mountain`）：可通过扩充真实缩写白名单（`OFO`、`UG`、`CPU` 等），并在推理端搭配用户领域热词表使用进一步收口。
4. **磁盘可选清理**：`.work\cache\`（`4.93 GiB` `uv` 缓存）和 `.work\exports\gguf_final\qwen3-asr-1.7b-zh-en-cs-bf16.gguf`（`3.21 GiB` 中间量化源）确认不再重做量化后可按需清理，释放约 **`8.1 GiB`**。

---

## 八、磁盘占用、冻结考卷完整性与 C 盘零写入合规核验

原始审计文件：`.work/exports/gguf_final/stage_c3_compliance_audit.json`

- **冻结考卷 SHA-256 核验**：`.work\eval_frozen\` 全部 4 份考卷（`ascend_test.jsonl`, `cs_test_gold_nofil.jsonl`, `emilia_en_test.jsonl`, `emilia_zh_test.jsonl`）与 `SHA256SUMS.txt` **100% 逐字节一致**。
- **原始基座核验**：`.work\models\Qwen3-ASR-1.7B` 完整无改动（双 safetensors 分片完好）。
- **C 盘缓存零写入核验（最终复核 @ 16:33）**：
  - `<USER_HOME>\.cache`：`count=11`，最新仅 `starship`（`2026-12-31 15:25:34` shell 提示符日志）；
  - `<USER_HOME>\AppData\Local\uv`：`count=1`，停在 `2026-12-17 12:22:24`；
  - `<USER_HOME>\AppData\Local\pip`：`count=1`，停在 `2026-12-30 20:39:23`；
  - `<USER_HOME>\.modelscope` / `.huggingface`：**不存在**。
- **D 盘空间明细**（`D:\` 剩余 **`369.21 GiB`**）：
  - `.work\` 合计 **`32.78 GiB`**（`raw`: `11.86 GiB`、`exports`: `10.35 GiB`、`cache`: `4.93 GiB`、`models`: `4.38 GiB`、`checkpoints`: `0.72 GiB`、`tools`: `0.36 GiB`、`tmp`: `0.10 GiB`、`prepared`: `0.06 GiB`、`eval_frozen`: `0.01 GiB`、`probe_eval`: `0.01 GiB`）；
  - `venv-probe\`：**`4.98 GiB`**。
