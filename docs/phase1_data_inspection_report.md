# `Qwen3-ASR-1.7B` 中英混说忠实听写 — Phase 1 数据侦察与验货报告

> **执行日期**：2026-12-30  
> **隔离工作区**：`<PROJECT_ROOT>`  
> **产品方案同步**：已取消“双模式（`verbatim` vs `clean`）”方案；本阶段诊断与清洗建议全面聚焦于 **单模式：大陆简体 + 英文混说（Code-Switching）原样忠实听写**（根治吞中文、乱翻译、英文空耳成中文同音字、标点混乱，零配置直插 `Handy` / `llama.cpp` / `CrispASR`）。  
> **阶段边界核验**：未生成任何最终训练 JSONL，未启动任何正式训练，未下载 15.74 GB 冗余 `CS-Dialogue/long_wav`，未触碰任何 D 盘既有项目目录。

---

## 一、体量、时长与防泄漏核验总表

### 1.1 `BAAI/CS-Dialogue`（精准拉取 `short_wav` 19/19 分片，跳过 `long_wav` 15.74 GB）

经核查索引，`data/index/short_wav/{train,dev,test}/{text,wav.scp}` 共 **38,682 条**（对应 `long_wav/{train,dev,test}.txt` 全部 `140+30+30 = 200` 场对话 / `200` 位说话人），与 `Information_Index.txt`（38,682 行）**严格 1:1 对应**，缺失音频 **`0`**、损坏 WAV **`0`**。

| 切分 | 条数 | 说话人数 | 总时长 (h) | 均值 / P50 / P90 / Max (s) | `<=30s` 占比 (`>30s` 条数) | `<CN>` 时长 / 条数 | `<MIX>` 时长 / 条数 | `<EN>` 时长 / 条数 |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| **`train`** | `26,239` | `140` | **`68.642`** | `9.42 / 6.08 / 22.38 / 59.93` | `96.829%` (`832`) | `29.997h` (`13,976`) | **`20.902h` (`4,953`)** | `17.743h` (`7,310`) |
| **`dev`** | `6,186` | `30` | **`18.281`** | `10.64 / 6.56 / 25.43 / 60.00` | `94.245%` (`356`) | `8.263h` (`3,336`) | **`5.464h` (`1,140`)** | `4.554h` (`1,710`) |
| **`test`** | `6,257` | `30` | **`16.638`** | `9.57 / 5.50 / 23.51 / 59.65` | `95.189%` (`301`) | `7.628h` (`3,390`) | **`4.616h` (`1,034`)** | `4.394h` (`1,833`) |
| **合计** | **`38,682`** | **`200`** | **`103.561`** | — | `96.151%` (`1,489`) | `45.888h` (`20,702`) | **`30.982h` (`7,127`)** | `26.691h` (`10,853`) |

**清洁子集可用时数对比（决定 `<FIL/>` 策略的关键数字）**：

| 切分 | 全部原始 | `<=30s` 且剔除 `<SPK/>/<NON/>/<NPS/>/**` | 再额外剔除 `<FIL/>` | `<MIX>` 原始 | `<MIX>` 去坏标/超30s | `<MIX>` 再去 `<FIL/>` |
|---|---:|---:|---:|---:|---:|---:|
| **`train`** | `26,239` (`68.64h`) | **`22,601` (`49.62h`)** | `16,148` (`26.46h`) | `4,953` (`20.90h`) | **`3,942` (`14.08h`)** | `2,031` (`5.66h`) |
| **`dev`** | `6,186` (`18.28h`) | `5,270` (`12.15h`) | `3,622` (`5.82h`) | `1,140` (`5.46h`) | `870` (`3.37h`) | `422` (`1.27h`) |
| **`test`** | `6,257` (`16.64h`) | `5,243` (`10.65h`) | `3,895` (`6.14h`) | `1,034` (`4.62h`) | `765` (`2.68h`) | `408` (`1.15h`) |

> **关键警示**：若简单整行丢弃 `<FIL/>`，`train` `<MIX>` 会从 **`14.08h` 暴跌至 `5.66h`（损失 60% / `8.42h` 最宝贵的中英混说长句）**！

**`CS-Dialogue` 防泄漏核验**：
- **说话人 ID 重叠**：`train ∩ dev = 0`、`train ∩ test = 0`、`dev ∩ test = 0`（✅ 严格零重叠）。
- **Session ID / UID 说话人重叠**：均为 **`0`**（✅ 严格零重叠）。
- **规范化文本重叠**（去标签与标点后）：`train ∩ dev` 共 `180` 条（`len>=10` 仅 `17` 条）、`train ∩ test` 共 `195` 条（`len>=10` 仅 `25` 条）、`dev ∩ test` 共 `104` 条（`len>=10` 仅 `8` 条），全部为高频通用寒暄短语（如 `howaboutyou`、`forexample`、`goodmorning`、`yeahithinkso`、`hellocanyouhearme`、`imtwentyfouryearsold`），无长句泄漏。

---

### 1.2 `Amphion/Emilia-Dataset`（`Emilia-YODAS` 魔搭免 Token 按需流式抽取）

> 严格不落盘完整 tar 包，仅边流读边按 `dnsmos >= 3.2`、`2s–28s`、非空带标点筛选落盘。

| 语种 | 消耗分片（流读流量） | 落盘占用 | 保留条数 | 总时长 (h) | 独立源视频组 (`group_id`) | 时长范围 (s) | `>30s` 条数 | `dnsmos` 均值 | 核心数据脏点实测 |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| **`ZH`** | 仅 `ZH-B000000.tar` (`870.6 MB`) | `492.93 MB` | **`7,100`** | **`18.001`** | **`307`** | `3.00–27.98` | **`0`** | `3.336` | 非 GB2312 繁体字 **`4.97%` (`353` 条，含粤语!)**；半/全角标点混用 **`80.65%` (`5,726` 条)**；中文助词 `27.1%` |
| **`EN`** | 仅 `EN-B000000.tar` (`404.4 MB`) | `253.11 MB` | **`6,516`** | **`18.000`** | **`176`** | `3.00–27.98` | **`0`** | `3.343` | 严格废词 (`uh/um/er/hmm`) **`11.65%` (`759` 条)**；宽泛废词 (+`like/you know/i mean/ah`) **`21.38%` (`1,393` 条)** |

*(EN 废词词频：`uh: 803`、`like: 729`、`um: 526`、`you know: 395`、`i mean: 78`、`ah: 25`、`hmm: 3`、`er: 1`。注：`group_id` 为完整 YouTube 视频 ID，如 `ZH_ZH_uBCE3dB5PUU`，可严格按组切分 `Train ~15h / Dev ~1.5h / Test ~1.5h`。)*

---

### 1.3 `CAiRE/ASCEND`（HTTP Range 轻量元信息核验，仅耗 `~1.35 MB`）

| 切分 | 条数 | 总时长 (h) | 说话人 ID | `>30s` 条数 | 语种分布 (`zh / mixed / en`) |
|---|---:|---:|---|---:|---|
| **`train`** | `9,869` | **`8.775`** | `[1,2,4,5,6,8,9,10,11,13,14,15,16,18,19,21,24,26]`（18 人） | **`0`** | `4,799 / 2,739 / 2,331` |
| **`validation`** | `1,130` | **`0.923`** | `[7, 12, 20]`（3 人） | **`0`** | `655 / 213 / 262` |
| **`test`** | `1,315` | **`0.918`** | `[3, 17]`（2 人） | **`0`** | `685 / 373 / 257` |

- **说话人重叠核验**：`train ∩ val = []`、`train ∩ test = []`、`val ∩ test = []`（✅ **23 位说话人严格零重叠**）。`train/val` 可作为 Phase 1B 可选的真实混说补充源，`test` 严禁入训。

---

## 二、单模式忠实听写：标签与格式化清洗诊断

### 2.1 `CS-Dialogue` 分切分标签占比精确统计

| 切分 | 总行数 | `<FIL/>` 行数 (占比) | `<SPK/>` 行数 (占比) | `<NON/>` 行数 (占比) | `<NPS/>` 行数 (占比) | `**` 遮挡/模糊 (占比) | 仅含 `<FIL/>`（无其他坏标） | 含 `<SPK/>`/`<NON/>`/`<NPS/>` | 空格拆分大写缩写 (占比) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`train`** | `26,239` | `8,062` (**`30.73%`**) | `2,212` (`8.43%`) | `262` (`1.00%`) | `13` (`0.05%`) | **`671` (`2.56%`)** | `7,173` | `2,450` | `1,099` (`4.19%`) |
| **`dev`** | `6,186` | `2,192` (**`35.43%`**) | `491` (`7.94%`) | `54` (`0.87%`) | `6` (`0.10%`) | **`112` (`1.81%`)** | `1,925` | `548` | `284` (`4.59%`) |
| **`test`** | `6,257` | `1,822` (**`29.12%`**) | `568` (`9.08%`) | `89` (`1.42%`) | `3` (`0.05%`) | **`172` (`2.75%`)** | `1,552` | `649` | `208` (`3.32%`) |
| **合计** | **`38,682`** | **`12,076` (`31.22%`, 22,316 次)** | **`3,271` (`8.46%`)** | **`405` (`1.05%`)** | **`22` (`0.06%`)** | **`955` (`2.47%`)** | `10,650` | `3,647` | **`1,591` (`4.11%`)** |

> **额外关键发现 (`**` 标记)**：除 `short_wav/text` 与 `Information_Index.txt` 之间有 `37` 处人名脱敏差异（如 `我叫 **` vs `我叫曲忠兵`）外，全库共有 **`955` 行（`2.47%`）** 含有 `**`（听不清或 PII 遮挡，如 `good ** education`、`你你你 **`），**训练前必须整行剔除**！

### 2.2 `<FIL/>` 语义实证：统计 + 10 条真实 `<MIX>` 音频 × 原厂 `Qwen3-ASR-1.7B` 对照

**（1）全库统计学证据**：
- `<FIL/>` 与语气词 **强互斥**：
  - `嗯` 出现率：非 `<FIL/>` 行 **`21.63%`**（`5,756/26,606`） vs 含 `<FIL/>` 行 **`8.47%`**（`1,023/12,076`）；
  - `呃` 出现率：非 `<FIL/>` 行 **`1.39%`** vs 含 `<FIL/>` 行 **`0.36%`**；
  - `um` 出现率：非 `<FIL/>` 行 **`1.01%`** vs 含 `<FIL/>` 行 **`0.22%`**；
  - `uh` 出现率：非 `<FIL/>` 行 **`1.53%`** vs 含 `<FIL/>` 行 **`1.03%`**；
- **22,316** 次 `<FIL/>` 中，仅 **`107` 次（`0.48%`）** 紧邻（±2 字符）`嗯/呃/啊/哦/哎/额`；**`5,375` 次** 直接出现在句首。

**（2）10 条真实 `short_wav` `<MIX>` 音频实测对照**（共 11 个 `<FIL/>` 槽位）：

| # | UID / 时长 | `CS-Dialogue` 人工 REF 原文 | 原厂 `Qwen3-ASR-1.7B` (`language="Chinese"`) 实测输出 | `<FIL/>` 槽位对应真实声音 |
|---|---|---|---|---|
| 1 | `U0015_S0_484` (`10.95s`) | `啊，啊你这个不是我听你说不是那个<FIL/>选修 class 吗？怎么也会有 exam, 我天呀这么复杂！` | `啊，啊你，这个不是我听你说不是那个` **`呃`** `选修class吗？怎么也会有exam？我天呀，这么复杂。` | **`呃`**（纯语气词） |
| 2 | `U0015_S0_699` (`11.09s`) | `我可能会比较倾向于 relax 的，但是我我也同时也会想去 challenge 一些这些<FIL/> high intensity 的 company。` | `我可能会比较倾向于relaxed，但是我我也同时也会想去challenge一些这些` **`呃`** `high intensity的company。` | **`呃`**（纯语气词） |
| 3 | `U0022_S0_255` (`11.85s`) | `Yeah, 其实其实与此同时吧，我觉得大家的一个防范的意识还是越来越提高的，<FIL/>。` | `也，其实，其实与此同时吧，我觉得大家的一个防范的意识还是越来越提高的，` **`呃`** `。` | **`呃`**（顺带暴露原厂把 `Yeah` 空耳成 `也`！） |
| 4 | `U0022_S0_380` (`8.78s`) | `然后早上吧，因为要 commuting， 要<FIL/> need some time for breakfast。` | `然后早上嘛，因为要commuting，要，` **`呃`** `，need some time for breakfast。` | **`呃`**（纯语气词） |
| 5 | `U0027_S0_98` (`7.92s`) | `<FIL/>我想问您您觉得 A I 这个东西真的对我们日常的生活有很大帮助吗？` | **`呃`** `，我想问您，您觉得AI这个东西真的对我们日常的生活有很大帮助吗？` | **`呃`**（且 `A I` 原厂正确输出为 `AI`！） |
| 6 | `U0029_S0_2` (`10.94s`) | `Hello hello，很高兴在这里<FIL/>，见到你。然后今天很高兴来，就是我们可以有机会坐在这里聊天。` | `Hello，Hello，很高兴在这里` **`呃`** `见到你，然后今天很高兴来，就是我们可以有机会坐在这里聊天。` | **`呃`**（纯语气词） |
| 7 | `U0029_S0_1073` (`7.21s`) | `<FIL/>，他们的 company 可能就是在家里 only <SPK/> 在家 <SPK/> 。` | **`呃`** `，他们的company可能就是在家里，only在家。` | **`呃`**（`<SPK/>` 为说话人重叠噪音标记） |
| 8 | `U0037_S0_24` (`6.88s`) | `我比较喜欢听音乐剧和<FIL/> R N B 风格的音乐。` | `我比较喜欢听音乐剧和，` **`呃`** `，R&B风格的音乐。` | **`呃`**（且 `R N B` 原厂正确输出 `R&B`！） |
| 9 | `U0037_S0_111` (`8.12s`) | `乌兰巴托， <FIL/> 乌兰巴托是 <FIL/> 这个 Mongolia 的这个 capital city。` | `乌兰巴托，` **`嗯哼`** `，乌兰巴托是，` **`呃`** `，这个蒙古利亚的这个capital city。` | **`嗯哼` + `呃`**（顺带暴露 `Mongolia` 被错译音译为 `蒙古利亚`！） |
| 10 | `U0037_S0_221` (`6.25s`) | `<FIL/>，你目前有做过任何的 intern 吗？这个这个口译的。` | **`呃`** `，你目前有做过任何的intern吗？这个这个口译的。` | **`呃`**（纯语气词） |

> **铁证结论（11/11 = 100%）**：`CS-Dialogue` 中 `<FIL/>` **并非夹杂实词**，而是标注员将真实说出的 **`呃`（10/11）/ `嗯哼`（1/11）** 等停顿语气词 **原地替换** 成了 `<FIL/>`！
>
> **单模式忠实听写清洗建议（二选一，强烈推荐方案 2）**：
> - **方案 1（零风险但丢量）**：直接过滤全部 `<FIL/>` 行 → `train` 仅剩 `26.46h`（其中 `<MIX>` 仅 `5.66h`，丢失 **60%** 珍贵混说长句）。
> - **方案 2（强烈推荐）**：**绝对不要直接删掉 `<FIL/>` 字符串后拿去训练**（否则会教模型“听到清晰的 `呃`/`嗯哼` 时强行吞掉”，与非 `<FIL/>` 行 `嗯` `21.63%` 及 `Emilia` `uh/um` `11.65%` 发生监督信号自相矛盾！）。正确做法是：
>   1. 整行丢弃 `<SPK/>`、`<NON/>`、`<NPS/>`、`**` 以及 `>30s` 样本；
>   2. 对仅含 `<FIL/>` 的 `7,173` 条 `train` 样本（含 `1,911` 条 / **`8.42h` `<MIX>` 精华**），用本地原厂 `Qwen3-ASR-1.7B` 对音频做一次推理对齐，**把 `<FIL/>` 槽位原地回填为真实听到的语气词（`呃`/`嗯`/`嗯哼` 等）**，其余正文严格保留人工金标！回填后即可同时保留 **`14.08h` `<MIX>` 完整精华** 与 **100% 忠实不吞词** 的一致标注！

### 2.3 英文空格拆分缩写、数字与大小写/标点模式
- **空格拆分大写字母 (`1,591` 行 / `4.11%`)**：
  - 高频真实缩写：`A I` (283)、`T V` (86)、`G P T` (60)、`N B A` (27)、`B T S` (26)、`P P T` (25)、`M B T I` (22)、`U K` (21)、`A P P` (20)、`K F C` (20)、`Q Q` (18)、`O K` (17)、`I T` (16)、`V P N` (12)、`H R` (11)、`V R` (10)、`K T V` (9)、`G P A` (8)、`U S` (8)、`I P` (7)、`V I P` (7)（另见 `P H D`、`R N B`）。
  - **⚠️ 避坑**：`I I` (**737**)、`I I I` (**115**)、`I I I I` (**23**)、`I I I I I` (**7**) 是 **口吃重复代词 `I`**，清洗合并缩写时 **必须排除连续 `I`**，仅合并白名单/真实缩写（否则会写出 `II` / `III` 垃圾词）！
- **数字模式**：全库 **阿拉伯数字 `\d` = `0` 条（`0.00%`）**！所有数字均转写为中文汉字（`unit_num_cn` 如 `三年/十块` **`5,379` 行**、`percent_cn` `20` 行、`year_cn` `14` 行）或英文拼写（如 `twenty-four` **`245` 行**）。注意训练后模型可能倾向于输出“三年/twenty-four”而非“3年/24”，若目标含 ITN 可在后续评估阶段单独衡量。
- **大小写与标点**：`CS-Dialogue` 中英混说文本混用全角标点（`71.88%`）与半角标点（`32.61%`），无句末标点仅 `70` 行（`0.18%`），整体标点质量 **远好于** `Emilia-YODAS ZH`。

### 2.4 `Emilia-YODAS` 脏点补充诊断（对单模式大陆简体听写的影响）
- **`ZH`**：
  1. **粤语混入 + 繁体字（`4.97%` / `353` 条）**：不只繁简问题，抽样中直接出现 `事關每樣嘢都係天主安排好...攞阿爺條老命` 等 **纯粤语口语**！Phase 1B **不能只做 OpenCC 繁转简**，建议直接过滤非 GB2312 繁体/粤语高频字（`係/嘢/咁/攞/而家/佢/啲/嘅/唔`）行，避免污染大陆简体普通话！
  2. **标点混用严重（`80.65%`）**：几乎所有逗号是半角 `,`，句号是全角 `。`，训练前必须统一做中文语境标点规范化。
  3. **存在自动转写错字**：如下方样片 `历史漫才`、`物质金属`、`碳素`、`维化`、`太少食物`，建议后续筛选时适当提高 `dnsmos` 或用原厂 `Qwen3-ASR-1.7B` 做一次 CER 一致性过滤。
- **`EN`**：自然保留 `uh/um/you know/like`（严格 `11.65%`），但部分样本缺句末标点（如样片 #4/#5）或含脏话/乱音词（如样片 #3 `nini, nana, didada`），适合作为英文回放池轻量清洗后入库。

---

## 三、30 条真实原样文本样本（严禁截断、严禁改写）

### 3.1 `CS-Dialogue` `<MIX>` 含 `<FIL/>` 样本（12 条）

1. `[train | ZH-CN_U0015_S0_75]`  
   `嗯，那跟我们的 major 也蛮像的，像我是 majority in english 嘛。然后就我们除了会学普通的听，说，然后 reading 还有 writing 之外，还会学 literature，就是 american 呢，还有那个<FIL/> england 都会学。还有一些就是普通的就是 translation 嘛，还有还有一个我比较喜欢的方向叫 linguistics 语言学，这个可能我不知道是不是每个 language major 都会学的，就是这种语言的语言学。比如说这个词是这个句子，sentenence 是怎么 construct 起来的，它的 structure 是什么之类的，我觉得还蛮有意思的。`
2. `[train | ZH-CN_U0015_S0_243]`  
   `然后主要是讲 lonely 的内容，但是我觉得我在 see 这本 book 的过程中，没有看到很多 lonely 的 feeling，而是说各种各样的 lives，这些小人物 perform 出来的样子，所以我也不知道为什么这个<FIL/> editor 会这样说，这本书是关于 lonely 的，所以又奇怪也挺好看的。`
3. `[train | ZH-CN_U0015_S0_286]`  
   `嗯，我也觉得这些 A I 产品好像就是剥夺了一些那些艺术家，或者是那些正在创作或者努力创创作，没有被看见的那些人的<FIL/>成果，或者是说，嗯，他，嗯感觉不是特别好， <NON/> 就是太自动了。`
4. `[train | ZH-CN_U0015_S0_310]`  
   `比如在<FIL/>我知道嗯现在 A I 的话就是会出现很多的<FIL/>媒介市场，你平常有用什么社交媒体吗？之类的。`
5. `[train | ZH-CN_U0015_S0_349]`  
   `Oh yeah，然后我看到他还是发了一个啊什么什么 good，什么什么 good，然后我就回复他一句，哎，你是谁呀？你就 good good，后面我才知道他是一个 robot，就是我朋友都一直在<FIL/>，一直在 funny love me，对，被 offended 了，真的是，真的很 <SPK/> 。`
6. `[train | ZH-CN_U0015_S0_359]`  
   `然后嗯，就是我们刚不是聊那个 A I technology 嘛，其实现在<FIL/>算是一个非常 high technology 的时代吧。我觉得，啊，你觉得这些技术的话，有改变你的study，或者是你的 work 吗？一些方式啊什么的。`
7. `[train | ZH-CN_U0015_S0_365]`  
   `嗯嗯，对，我高我是我也是 high school 的时候，一直是用那个 paper，一直在到<FIL/> university 的前两年，我还是一直在用 paper 去<FIL/> record，还有 write rising down。但是到那个 the third year university 的时候，我就开始用 computer 来上课，然后 record 一些 information，还有一些 knowledge 了。然后会发现这样子，首先你可以 find them easily，然后<FIL/> go over 时候也更 convenient 一些。`
8. `[train | ZH-CN_U0015_S0_484]`  
   `啊，啊你这个不是我听你说不是那个<FIL/>选修 class 吗？怎么也会有 exam, 我天呀这么复杂！`
9. `[train | ZH-CN_U0015_S0_488]`  
   `嗯那还蛮 good 的，我记得我们上第一节<FIL/> English major 的那个 prononunciation 那那堂课的时候，还有那个 listening 的课，第一节老师就是让我们<FIL/> listening and then write on paper, 然后第一节我记得 <SPK/> 没有几个人可以 correctly write down all the sentences，我们听到的，然后只是 <SPK/> 对，然后就当时就有一种 feeling 就是啊我们是是 English major 的学生吗，怎么会什么都 listen 不出来？`
10. `[train | ZH-CN_U0015_S0_494]`  
    `嗯，而且我发现一个 phenomenon, 就是虽然说我们是 English major, 然后会有那种 speaking class speaking class，但是我们很少有像今天<FIL/>我啊<FIL/>我们这样就是 speak to each other，就是 free freely，很少有这种 opportunity 去 communicate with each other by Eng，<FIL/>用英文就是。`
11. `[train | ZH-CN_U0015_S0_510]`  
    `嗯，然后我想到了一个 question，就是<FIL/>这个 exam 的 score 会不会跟那个，yeah，跟这个 places 有关呀？就是比如说你在北京 exam 和你在东北 exam 的那个 result 可能是 different <SPK/> 。`
12. `[train | ZH-CN_U0015_S0_689]`  
    `嗯，但其实<FIL/>对于 other 就是 internet industry 来说，感觉都是一个 word，就是卷 <SPK/> ，很 terrible。`

### 3.2 `CS-Dialogue` `<MIX>` 无 `<FIL/>` 流畅样本（6 条）

13. `[train | ZH-CN_U0001_S0_109]`  
    `你是在德国读 bachelor 吗？还是 master？`
14. `[train | ZH-CN_U0001_S0_111]`  
    `明白。 我听说德语非常的难学，说是 the most difficult language。`
15. `[train | ZH-CN_U0001_S0_115]`  
    `我觉得会德语是一件很酷的事情，我最近也想开始学 German 。`
16. `[train | ZH-CN_U0001_S0_119]`  
    `明白，就是给自己创造一个 environment，去更好地适应那个语言，是吗？`
17. `[train | ZH-CN_U0001_S0_123]`  
    `学习这个 vocabulary 是很重要的一部分吗？还是更要把这个单词这个 word 放到一个 sentence 里面？`
18. `[train | ZH-CN_U0001_S0_125]`  
    `明白，这是一个比较好去学习的一个 tips，我会记住的。`

### 3.3 `CS-Dialogue` `<CN>` 样本（2 条）

19. `[train | ZH-CN_U0001_S0_12]`  
    `我们那边有大海，然后天气也很好，空气也很好，就是夏天的时候特别热，北京夏天热吗？`
20. `[train | ZH-CN_U0001_S0_14]`  
    `是厦门其实就离我家非常的近，就只有十几分钟二十多分钟的动车就可以到，开车也只要半个小时， 听说北京的气候很干，是这样吗？`

### 3.4 `Emilia-YODAS` ZH 样本（5 条，暴露繁体/粤语/标点/ASR 脏点）

21. `[ZH_ZH_vaIAy7UWFuu_W000011 | 5.69s | dnsmos=3.229 | 非GB2312: 劇,國,團,娛,戰,樂,組,織,華,轉]`  
    `中華民國四十四年底又轉戰佛山,組織娛樂劇團。`
22. `[ZH_ZH_ZlrKfdojge0_W000002 | 11.65s | dnsmos=3.213 | 非GB2312: 係,嘢,攞,條,樣,爺,經,計,講,關]`  
    `事關每樣嘢都係天主安排好,就講阿爺黎計,而家已經八十有七,如果天主要攞阿爺條老命,`
23. `[ZH_ZH_ZlrKfdojge0_W000001 | 9.30s | dnsmos=3.294 | 非GB2312: 係,勢,咁,實,應,敵,為,納,與,話,該,講,錢,陣,顧]`  
    `上下納粹人錢果陣,就跟政府講,應該要照顧弱勢社群咁話,其實即係與天主為敵。`
24. `[ZH_ZH_uBCE3dB5PUU_W000120 | 10.76s | dnsmos=3.386 | 半角逗号混用 + ASR错字]`  
    `得到有这么一个好的构建,它就是经历了一个历史漫才的这个经验的积累。而这个经验是,这个食物的经验是来自于这个`
25. `[ZH_ZH_uBCE3dB5PUU_W000084 | 12.41s | dnsmos=3.357 | 半角逗号混用 + ASR错字]`  
    `呃,这个食物是一个重要的物质金属,不断丰富的物,食物体系,碳素,完善了这个民族的维化。在远古的这个人类社会中,寻找食物,太少食物,`

### 3.5 `Emilia-YODAS` EN 样本（5 条，自然标点与 `uh/um` 废词观察）

26. `[EN_EN_tL3CpgcWBsE_W000016 | 16.84s | dnsmos=3.297]`  
    `Correct. So a friend of mine, he, um, he's just applied for a job. We, we sent the resume off, uh, to a company now in Auckland. And, you know, again, he's a, he's applying for a job as a C.I.R. and, you know, he, he, he had done his resume. I'm a techno, tech, tech, um,`
27. `[EN_EN_tMK_mCzWfSI_W000015 | 19.54s | dnsmos=3.276]`  
    `Yes, and that money, um, they sold money for me too. They sold money from me. Not only they sold money, they were still in my name. Like someone was using my name to get houses, to get all kinds of stuff. I'm finding out by so much that was on me that I didn't even do. I wasn't even here. Okay. I'm like, how the hell?`
28. `[EN_EN_tMK_mCzWfSI_W000002 | 19.70s | dnsmos=3.393]`  
    `What was all going on with the school? Because I hear a lot of niggas say, nini, nana, didada, blah, blah, blah, about my school. Okay. So what it is is that a lot of people speak really ill of my school because, um, there is a video posted on my email account. How do you know about my email account?`
29. `[EN_EN_tKETJ-iK8Qo_W000001 | 9.74s | dnsmos=3.239]`  
    `It occurs in the most neutron-rich, proton-deficient nucleates, and also from excited states of other nucleates as in photoneutron emission and β-delayed neutron emission`
30. `[EN_EN_tKETJ-iK8Qo_W000008 | 9.07s | dnsmos=3.241]`  
    `Neutron emission usually happens from nuclei that are in an excited state, such as the excited 17O asterisk produced from the beta decay of 17N`

---

## 四、D 盘空间占用与 C 盘零写入核验

### 4.1 D 盘 `<PROJECT_ROOT>` 占用明细
| 子目录 | 占用 (MB) | 占用 (GB) | 说明 |
|---|---:|---:|---|
| `.work\raw\cs_dialogue\extracted` | `11,384.42 MB` | `11.12 GB` | 38,682 条 16kHz WAV（全量 `short_wav`） |
| `.work\raw\cs_dialogue\archives` | `9,151.02 MB` | `8.94 GB` | 19 个原始 `tar.gz` 分片（确认后可删释放空间） |
| `.work\cache` | `5,049.77 MB` | `4.93 GB` | `uv` 下载缓存（可删释放空间） |
| `.work\models` | `4,485.24 MB` | `4.38 GB` | 原厂 `Qwen/Qwen3-ASR-1.7B` |
| `.work\raw\emilia_yodas\ZH` | `492.93 MB` | `0.48 GB` | 18.00h 音频 + manifest |
| `.work\raw\emilia_yodas\EN` | `253.11 MB` | `0.25 GB` | 18.00h 音频 + manifest |
| `.work\tools` | `325.45 MB` | `0.32 GB` | `llama.cpp` 源码 + `b13815` 二进制 |
| `.work\tmp` | `102.44 MB` | `0.10 GB` | `ascend_test.parquet` + 审计 JSON |
| `.work\probe_eval` | `11.40 MB` | `0.01 GB` | Phase 0 50 条测评集 |
| `.work` 合计 | **`31,269.72 MB`** | **`30.54 GB`** | *(D 盘当前仍剩余 **`371.31 GB`**)* |
| `venv-probe` | `5,091.74 MB` | `4.97 GB` | Python 3.12 + PyTorch `2.11.0+cu128` |

### 4.2 C 盘零写入前后对比
| 目录 | Phase 1 前（21:43） | Phase 1 后（22:21） | 结论 |
|---|---|---|---|
| `<USER_HOME>\.cache` | `items=11`, `latest=starship @ 21:40:16` | `items=11`, `latest=starship @ 21:50:26` | ✅ 仅 shell 提示符更新，AI/模型零写入 |
| `<USER_HOME>\AppData\Local\uv` | `items=1`, `latest=cache @ 12/17` | `items=1`, `latest=cache @ 12/17` | ✅ 零写入 |
| `<USER_HOME>\AppData\Local\pip` | `items=1`, `latest=cache @ 20:39:23` | `items=1`, `latest=cache @ 20:39:23` | ✅ 零写入 |
| `<USER_HOME>\.modelscope` / `.huggingface` | 不存在 | 不存在 | ✅ 零写入 |

---

## 五、Phase 1B 前待拍板事项（已严格停止，未生成训练 JSONL）
1. **`CS-Dialogue` `<FIL/>` 策略**：是否采用 **方案 2（仅删 `<SPK/>/<NON/>/<NPS/>/**` 与 `>30s`；对 1,911 条 / `8.42h` `<MIX>` `<FIL/>` 行用原厂模型对齐回填 `呃/嗯哼` 等真实停顿词，保住 `14.08h` 混说精华）**？
2. **可选清理**：是否删除 `.work\raw\cs_dialogue\archives\`（可释放 `8.94 GB`）？
3. **英文缩写与 `Emilia-ZH` 清洗**：是否合并 `A I`/`G P T`/`P P T`/`M B T I`/`A P P` 等真实缩写（严格排除 `I I`/`I I I`），并过滤 `Emilia-ZH` 非 GB2312 繁体/粤语行 + 统一标点全角化？
4. **是否把 `ASCEND train/val`（`~3.0h` 真实混说）也拉取作为补充训练集**（严禁碰 `ASCEND test`）？

**请审阅本报告并拍板清洗规则后，我再进入 Phase 1B 生成训练 JSONL。**
