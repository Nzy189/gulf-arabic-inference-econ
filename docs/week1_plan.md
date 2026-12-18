# 第 1 周完整计划：阿拉伯语 token 税与压测彩排

更新：2026-11-25
来源：Obsidian 笔记《第 1 周执行手册：阿拉伯语 Token 税与压测彩排》（2026-11-24），加上 11-24 至 11-25 选模型时的核对结果。
标注：**【改】** = 和手册不同；**【待确认】** = 还没定或没验证。

> 状态：Day 2–3 的 7 个模型已有本机结果（其中 Qwen3.8-27B、Fanar-2-27B 是 2026-12-17 加进来补数的）；许可未确认、校准未做，**暂时不能写进简历或公开文章**。其余验收项还没有结果。

## 0. 一分钟看懂

同一句话，阿拉伯语往往比英文切出更多 token，所以更贵、更慢。本周只做两件事：

1. **数**：测准阿语比英文多几倍 token。
2. **练**：在自己的 5080 上把压测脚本练熟，第 2 周租云 GPU 开机就能测，不浪费钱。

总共 8–10 小时，云费用 0。

| 天 | 大白话 | 时长 | 做完的标志 |
|---|---|---|---|
| Day 1 | 备料：建目录、申请权限、定模型名单 | 1 h | 目录建好，申请已提交 |
| Day 2–3 | 数 token：算出阿语是英文的几倍 | 3–4 h | `summary.csv` 能一键重跑出来 |
| Day 4–5 | 彩排：5080 上跑通压测脚本 | 3–4 h | 阿英对照跑通一轮 |
| Day 6–7 | 收尾：画图、复盘、写上云操作单 | 约 3 h（原估 1 h） | `week2_cloud_runbook.md` 写好 |

Day 2–3 的倍数决定 Day 4–5 B 组的输出长度，所以顺序不能换。

**现在从哪开始：** Day 2–3 的主体已跑完（结果见 4.4、4.5）。要重跑就看 [4.4 照着跑](#44-照着跑)。

**所有脚本的先后顺序：**

| 顺序 | 跑什么 | 产出 | 现在能跑吗 |
|---|---|---|---|
| 1 | `scripts/01_tokenizer_audit.py` | `results/tokenizer/summary.csv` 等 | 能，已跑完 |
| 2 | `analysis/plot_token_tax.py` | `analysis/arabic_token_tax.png` | 能，2026-12-09 已画（取代旧的 `plot_tokenizer.py`） |
| 3 | 合并命令（4.4 第 4 步） | `data/raw/flores_msa.tsv` | 能，已跑完 |
| 4 | `data/prepare_parallel.py` | `data/processed/parallel.tsv` | 能，已跑完 |
| 5 | Docker 启动 vLLM（代替 `02_serve_vllm.sh`） | 一个开着的服务 | 没试过 |
| 6 | `scripts/run_bench.py`（`03_run_bench.sh` 只是调用它） | `results/dryrun_5080/bench-….json` | 只用假服务器试过，正式矩阵要先升级 |

## 1. 模型名单 【改】

| 模型 | 参数量 | 权重大小 | 权限 | 角色 |
|---|---|---|---|---|
| `Qwen/Qwen3.5-9B` | 9.65B | 19.3 GB | 公开 | 新版通用 |
| `Qwen/Qwen3-8B` | 8.19B | 16.4 GB | 公开 | 上一代通用，作对照。第 2 周不压测：已被 Qwen3.5-9B 取代（2026-12-17） |
| `mistralai/Ministral-3-8B-Instruct-2512-BF16` | 8.92B | 17.8 GB | 公开 | 新版通用 |
| `inception42/Jais-3-7B` | 9.00B | 18.0 GB | 公开 | 阿语模型 |
| `humain-ai/ALLaM-7B-Instruct-preview` | 7.00B | 14.0 GB | 公开 | 阿语模型，上下文只有 4096 |
| `Qwen/Qwen3.8-27B` | 27.8B | 55.6 GB | 公开 | **2026-12-17 加入**。Qwen 最新的常规结构模型（2026-08）。分词器和 Qwen3.5 的词表、合并规则完全一样，只多了 7 个音频用的特殊标记 |
| `QCRI/Fanar-2-27B-Instruct` | 27.0B | 54.0 GB | 公开 | **2026-12-17 加入**。卡塔尔的阿语模型（2026-03），基于 Gemma 3，分词器原样沿用 Gemma 3 |
| ~~`meta-llama/Llama-3.1-8B-Instruct`~~ | 8.03B | 16.1 GB | 人工审批 | **已排除**（2026-12-09）：官方支持的语言里没有阿语，项目不会选它部署 |

固定的 revision 在 `configs/models.json`。

**第 2 周云上压测的 6 个模型**（2026-12-17 定，清单和 FP8 版本号在 `configs/models_week2.json`）：Jais-3-7B、ALLaM-7B、Ministral-3-8B、Qwen3.5-9B、Qwen3.8-27B、Fanar-2-27B。都按 8 位权重（FP8）跑：有官方 FP8 版的用官方版，没有的（ALLaM、Qwen3.5、Fanar-2）由 vLLM 启动时现场转换。两个 27B 模型转成 FP8 后约 27–31 GB，放不进 5080 的 16 GB 显存，**只能在云上测**。

- **名字不等于大小：** Jais-3-7B 实际 9.0B，算成本按实际参数量。
- **校准用分词器【待确认】：** 手册的参照值（Qwen2.5-7B 1.70、Mistral-7B 3.86–3.94）对应的是被换掉的旧模型。建议额外保留 `Qwen/Qwen2.5-7B-Instruct` 和 `mistralai/Mistral-7B-Instruct-v0.3` 的**分词器**（不下权重），专门用来检查脚本对不对，不算进正式的 5 个。

## 2. 照做会出错的 4 处

1. **`ars_Arab` 不是海湾方言。** 它是沙特纳季德方言，FLORES-200 没有海湾阿语。devtest 里它和标准阿语有 688/1012（68.0%）句完全相同，画出来会是两根一样高的柱子。改法：主图只做英文对标准阿语，加埃及方言 `arz_Arab` 作对照；海湾方言用 MADAR。
2. **输出不能只固定 256 token。** 那等于阿语少说了内容。要分 A、B 两组，见 Day 4–5；**成本结论只用 B 组**。
3. **不重复的 prompt 太少。** FLORES 拼成 512 token 只有约 55 条，前缀缓存会让结果虚高。改法：基线关掉前缀缓存并写进元数据，补长文档，每个并发点至少几百个请求。关闭参数以目标版本 `vllm serve --help` 为准。
4. **RunPod 上 `shutdown` 不能当保险。** Pod 是容器，用 `runpodctl`；stop 之后存储仍计费，彻底停费要 delete。第一次上云先用 2 分钟版本验证真的会停。

```bash
# 开机第一件事：4 小时后自动停机（结果先写到网络卷）
nohup bash -c "sleep 4h; runpodctl pod stop $RUNPOD_POD_ID" >/tmp/autostop.log 2>&1 &
# 确认结果已取回后，手动彻底删除
# runpodctl pod delete "$RUNPOD_POD_ID"
```

## 3. Day 1：备料（1 小时）

- [x] 建目录：`analysis`、`configs`、`data`、`scripts`、`results/tokenizer`、`results/dryrun_5080`
- [x] `docs` 目录（本文件所在）
- [x] 固定 6 个候选模型的 revision（Llama 后来排除，已从清单删掉），写进 `configs/models.json`（已和 HF 接口核对）
- [x] `configs/models.json` 的格式和已恢复的 `scripts/01_tokenizer_audit.py` 一致（列表 `[{"id": …}]`）；手册 §4 的脚本要另一种格式 `{"名称": {"repo": …, "revision": …}}`，换用它时要改
- [x] 恢复 `.gitignore`（2026-11-25），并加上 `/data/flores200_dataset/`；PDF、语料、`.env` 都不会被提交
- [x] Python 环境：`.venv`（Python 3.14.4，已有 transformers 5.24.1、matplotlib 3.11.2）
- [x] ~~提交 Llama 申请~~ 不申请：Llama 已排除（2026-12-09，见第 1 节）
- [ ] 确认 GitHub 仓库是 Private，项目 1 收口后再公开 【待确认】
- [ ] 合规自检：只用个人账号、公开数据、公开镜像；不混入公司账号、客户语料、业务参数
- [ ] 公开前确认 FLORES 和 MADAR 的许可条款

【改】不再需要同意 Jais 条款，Jais-3 是公开的。FLORES 用原始包也不用登录：<https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz>（25.6 MB）。

## 4. Day 2–3：数 token（3–4 小时）

### 4.1 这一步到底在干嘛

拿 1012 句“同一个意思的阿语和英文”，让每个模型的分词器各切一遍，数出多少个 token，然后算一个除法：

> **倍数 = 阿语 token 总数 ÷ 英文 token 总数**

例：阿语一共切出 36028 个，英文 27530 个，36028 ÷ 27530 = 1.309。意思是：说同样的话，阿语要多花约 31% 的 token。

不用显卡，不用下完整模型，只要两样东西：**语料**（已有）和**分词器**（每个模型几 MB 到三十几 MB 的小文件，脚本会自动下）。

### 4.2 跑代码的顺序（一张图）

数 token 只要一条命令，合并和清洗是给 Day 4 压测准备的，两条线互不依赖：

```text
数 token（Day 2–3）
  FLORES 三个文件（英文、标准阿语、埃及方言）
        ↓  scripts\01_tokenizer_audit.py   ← 还要读 configs\models.json
  results\tokenizer\summary.csv      每个模型的倍数和 95% 区间（主要看这个）
  results\tokenizer\run_meta.json    这次用的版本、语料校验码、跳过或失败的模型
  results\tokenizer\msa\audit.csv    标准阿语，每句一行
  results\tokenizer\egy\audit.csv    埃及方言，每句一行
        ↓  analysis\plot_token_tax.py      ← 只读 summary.csv
  analysis\arabic_token_tax.png      倍数对比图（7 个模型 × 两种阿语，带 95% 区间）

给压测备料（Day 4 用）
  FLORES 两个文件 → 合并命令 → data\raw\flores_msa.tsv
        ↓  data\prepare_parallel.py
  data\processed\parallel.tsv
```

| 报错 | 意思 | 怎么办 |
|---|---|---|
| `Missing corpus file` | 没找到 FLORES | 检查 `data\flores200_dataset\devtest` |
| `must have the same number of sentences` | 三个文件句数对不上 | 重新解压 FLORES |
| `FAIL 模型名: …` | 这个模型没跑成，其他模型不受影响 | 看后面的原因；修好后重跑一次，别用缺模型的结果 |
| `tiktoken is required` | ALLaM 缺包，提示有误导，**不要装 tiktoken** | 跑第 1 步 |
| `couldn't connect to huggingface.co` | 下分词器时没网 | 检查网络后重跑 |
| `FileNotFoundError … parallel.tsv` | 压测缺备料 | 跑第 4、5 步 |
| `Expected two tab-separated fields on line 161/162` | 合并时没处理句子里的引号 | 用第 4 步的命令重新合并，别用 `paste` 之类直接拼 |
| `incorrect regex pattern`（Ministral） | 只是警告 | 不用管：加不加它建议的参数，1012 对句子切出来完全一样 |
| `PyTorch was not found`、symlinks 警告 | 只是提醒 | 不用管，数 token 用不到 |

### 4.3 先看懂 4 个词

| 词 | 大白话 |
|---|---|
| 分词器 | 把句子切成小块的“刀”，每个模型的刀不一样 |
| `revision` | 版本号。锁死它，以后重跑结果才一样 |
| TSV / CSV | 用 Tab / 逗号分列的文本表格，Excel 能打开 |
| 95% 区间 | 换一批类似的句子，倍数大概会在哪个范围 |

`01_tokenizer_audit.py` 里真正要懂的只有 5 处：

1. `AutoTokenizer.from_pretrained(id, revision)`：按名单拿到那把刀。本地没有就自动联网下到 `F:\HFSandbox\HuggingFace`。
2. `encode(…, add_special_tokens=False)`：切句子。关掉开头结尾的特殊标记，否则短句的倍数会被拉偏。
3. `len(…)`：数块数。
4. `totals[lang] / totals[ENGLISH]`：**用总数除总数，不是每句比值求平均。**
5. `ratio_interval(…)`：从 1012 句里有放回地随机抽 1012 句，算一次倍数；重复 1000 次，去掉最低和最高各 2.5%，剩下的范围就是 95% 区间。随机种子固定，重跑结果一样。

### 4.4 照着跑

都在 PyCharm 底部的“终端”里，目录是项目根目录 `F:\Claude Code Project\gulf-arabic-inference-econ`。数 token 的脚本不用参数，也可以点绿色三角；第 5 步必须带参数，只能敲命令。

**第 1 步：装依赖（装过会自动跳过）**

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**第 2 步：数 token（首次会联网下分词器，约 95 MB；下过之后几秒跑完）**

```powershell
.venv\Scripts\python.exe scripts\01_tokenizer_audit.py
```

会看到 14 行 `OK`（7 个模型 × 2 种阿语）、最后 `Wrote …summary.csv`。没有 `FAIL` 就是成功。

**对答案**（倍数后面是 95% 区间）：

| 模型 | 英文 token | 标准阿语 | 倍数 | 埃及方言 | 倍数 |
|---|---|---|---|---|---|
| ALLaM-7B | 29443 | 28370 | 0.964 [0.954, 0.973] | 28409 | 0.965 [0.956, 0.976] |
| Jais-3-7B | 26573 | 27855 | 1.048 [1.037, 1.059] | 27652 | 1.041 [1.030, 1.052] |
| Ministral-3-8B | 27827 | 34554 | 1.242 [1.229, 1.255] | 35587 | 1.279 [1.267, 1.294] |
| Qwen3.5-9B | 27530 | 36028 | 1.309 [1.296, 1.322] | 36887 | 1.340 [1.328, 1.355] |
| Qwen3-8B | 27621 | 44978 | 1.628 [1.611, 1.648] | 45032 | 1.630 [1.614, 1.650] |
| Qwen3.8-27B（12-17 加） | 27530 | 36028 | 1.309 [1.296, 1.322] | 36887 | 1.340 [1.328, 1.355] |
| Fanar-2-27B（12-17 加） | 27114 | 39881 | 1.471 [1.454, 1.487] | 38852 | 1.433 [1.418, 1.450] |

2026-12-17 加了两个模型后重跑：原来 5 个模型的汇总行和 10,120 行逐句结果和之前一个字不差，只多出新模型的行。Qwen3.8-27B 和 Qwen3.5-9B 数字完全一样是对的：两者词表和合并规则相同，FLORES 每句切出的编号都一样。

**第 3 步：画图**

```powershell
.venv\Scripts\python.exe analysis\plot_token_tax.py
```

读 `results\tokenizer\summary.csv`，输出 `analysis\arabic_token_tax.png`，同时把画进图的 10 个数打印出来。

**第 4 步：给 Day 4 备料，合并成一张表**

```powershell
.venv\Scripts\python.exe -c "import csv;from pathlib import Path as P;d=P('data/flores200_dataset/devtest');o=P('data/raw');o.mkdir(exist_ok=True);r=lambda l:(d/f'{l}.devtest').read_text(encoding='utf-8').splitlines();f=(o/'flores_msa.tsv').open('w',encoding='utf-8',newline='');csv.writer(f,delimiter='\t').writerows(zip(r('arb_Arab'),r('eng_Latn')));f.close();print('ok')"
```

看到 `ok` 就对。

**第 5 步：清洗**

```powershell
.venv\Scripts\python.exe data\prepare_parallel.py data\raw\flores_msa.tsv --license TBC
```

没有任何输出就是成功。`TBC` 是“许可待确认”：本地 README 没写许可，公开结果前要查清再换成真的。检查：

```powershell
Get-Content data\processed\parallel.meta.json
```

看到 `"pairs": 1012` 就对。

### 4.5 结果怎么看，还缺什么

**2026-11-25 已用新脚本正式跑完**，结果在 `results/tokenizer/`（git 忽略，只在本机）。许可待确认，**先不要公开或写进简历**。

- **倍数低不等于阿语 token 最少。** ALLaM 倍数最低，部分因为它切英文最碎（29443，7 个里最多）；标准阿语 token 最少的其实是 Jais（27855）。两个数要一起报。
- **95% 区间只管“换一批类似的句子”**，不管换领域。FLORES 是百科和新闻，不代表业务文本。
- 验证过：逐句结果和旧脚本的 10120 行完全一致；区间用另写的 numpy 算法（2 万次抽样）复核，差不超过 0.003；ALLaM 的标准阿语用原生 SentencePiece 另数，总数只差 2 个 token。
- `summary.csv` 最后两列：`tokens_per_1k_en_words` 可做阿英对比；`tokens_per_1m_own_words` 只能在阿语内部比。
- 旧文件 `run_models.json`、`msa\audit.json`、`egy\audit.json` 新脚本不再更新，可以删。

| 手册要求 | 现在 |
|---|---|
| 标准阿语、埃及方言的倍数 | 完成 |
| 95% 区间、`summary.csv`、一键重跑 | 完成 |
| 每千英文词、每百万阿语词的 token 数 | 完成 |
| 校准分词器对参照值 | 没做 |
| 海湾方言 | 没开始，要先申请 MADAR |

- [x] 下 FLORES-200 原始包，解压到 `data/flores200_dataset/`（英文、标准阿语、埃及方言各 1012 句，已核对）
- [x] 装依赖，5 个分词器都能用（sentencepiece 0.2.3、protobuf 7.36.2，已写进 `requirements.txt`）
- [x] 升级 `01_tokenizer_audit.py`，跑出 `summary.csv`
- [x] 给 Day 4 备料：`parallel.tsv` 是标准阿语，1012 对
- [ ] 修 `data/prepare_parallel.py` 第 25 行的引号问题（加 `quoting=csv.QUOTE_NONE`）。**注意：** 第 4 步的命令已经绕开这个问题；改了它，第 4 步的写法要一起改，否则引号会多出来
- [ ] 拿校准分词器跑一遍，对 4.7 的参照值【待确认是否保留】
- [ ] 用 MADAR 估海湾方言；长文档选做

### 4.6 数据和算法

| 用途 | 数据 | 说明 |
|---|---|---|
| 主对比 | FLORES-200 devtest：`eng_Latn`、`arb_Arab` | 英文、标准阿语，1012 句 |
| 方言对照 | `arz_Arab` | 埃及方言，和标准语差异明显 |
| 海湾方言 | [MADAR](https://camel.abudhabi.nyu.edu/madar-parallel-corpus)：Doha、Muscat、Riyadh | 不提供英文；许可限内部研究和评估，公开结果前先确认 |
| 长文档（选做） | 50 篇公开阿英平行长文，500–2000 词 | 看短句和长文倍数是否一致 |

MADAR 没有英文，分两步估：（海湾 ÷ 标准语，用 MADAR）×（标准语 ÷ 英文，用 FLORES）。两份语料领域不同，结果要标明是**估计**。

| 算法 | 公式 | 用在哪 |
|---|---|---|
| 跨语言（主） | 阿语总 token ÷ 英文总 token | 阿英对比 |
| 跨语言 | 每千个英文等价词的 token 数 | 阿英对比、换算成本 |
| 阿语内部 | 每百万阿语词的 token 数 | 只在阿语里比模型和卡 |

标准阿语的词数是英文的 0.897，按“每词”做阿英对比会把 token 税放大约 11%，所以主对比不按词算。

### 4.7 参照值（差太多先查脚本）

| 来源 | 阿语 ÷ 英文 |
|---|---|
| [2602.18468](https://arxiv.org/abs/2602.18468) | GPT-4.1 1.62；Mistral-7B 3.94 |
| [2608.09046](https://arxiv.org/html/2608.09046v1) | GPT-4o 1.44；Qwen2.5-7B 1.70；Mistral-7B-v0.1 3.86 |

语料和版本不同，不要求一致。Qwen3.5 试出 1.309 比 Qwen2.5 的 1.70 低，**原因还没查**，不能直接说是新版改进；要用同一份语料跑一遍 Qwen2.5 才能比。

## 5. Day 4–5：5080 彩排（3–4 小时）

### 5.1 这一步到底在干嘛

在自己电脑上开一个模型服务，让脚本同时发很多请求，量它多快。**目标是练流程，不出结论。** 数字只放 `results/dryrun_5080/`，不进正式表。

先看懂这些词：

| 词 | 大白话 |
|---|---|
| vLLM | 开模型服务的软件 |
| 压测 | 同时发很多请求，看它撑不撑得住 |
| 并发 | 同时有几个请求在跑 |
| TTFT | 发出请求到看见第一个字，等多久 |
| TPOT | 之后每个 token 隔多久 |
| P50 / P90 / P99 | 一半 / 九成 / 九成九的请求不超过这个时间 |
| 吞吐 | 每秒处理多少 token |
| Goodput | 只算“够快”的那部分请求 |
| 前缀缓存 | 开头相同的请求会偷懒复用，测出来虚高，所以要关 |

### 5.2 跑代码的顺序

```text
① 打开 Docker Desktop
② 窗口 A：启动 vLLM 服务（一直开着不关）
③ 窗口 B：确认服务活着
④ 窗口 B：冒烟测试，只发 5 个请求
⑤ 窗口 B：正式矩阵（并发 1/8/16/32 × 阿英 × A/B 组）← 脚本还不支持，要先升级
⑥ 窗口 A：Ctrl+C 停掉
```

**前提：** 4.4 第 4、5 步做完，`parallel.tsv` 是标准阿语。

以下 ②③④ **都还没在真显卡上跑过【待确认】**。④ 的脚本只用本机假服务器试过。

**① 打开 Docker Desktop。** 本机已装（29.9.2），现在没开。`wsl -l` 里没有 Ubuntu，只有 `docker-desktop`；手册写 WSL2 Ubuntu 24.04，用 Docker 跑 vLLM 时一般不必另装，以 ② 能否认到显卡为准。

**② 窗口 A：启动服务。** 首次会下镜像（大小待确认）和模型（11.1 GB）。把 `vX.Y.Z` 换成 0.30.0 或更新的版本，镜像要支持 Blackwell（CUDA 12.8+）：

```powershell
docker run --rm --gpus all --ipc=host -p 127.0.0.1:8000:8000 -v "F:\HFSandbox\HuggingFace:/root/.cache/huggingface" vllm/vllm-openai:vX.Y.Z --model IFM/Jais-3-7B-FP8 --revision 93f9b223e097ffa344e9dfb83b794dd212c3a55b --trust-remote-code --max-model-len 4096 --no-enable-prefix-caching
```

- `--max-model-len 4096`：Jais-3 默认 512K，16 GB 显存撑不住。
- `--no-enable-prefix-caching`：关前缀缓存。参数名以目标版本 `vllm serve --help` 为准。
- `--trust-remote-code` 会执行模型仓库自带的代码，所以一定要锁 `--revision`。
- 这条命令代替 `scripts/02_serve_vllm.sh`。那个脚本要求本机直接装 vLLM，Windows 上装不了。
- 模型：手册写 `Qwen2.5-7B-Instruct` 的 FP8 或 AWQ；【改，待确认】这里用 `IFM/Jais-3-7B-FP8`。一个跑通即可。

**③ 窗口 B：确认服务活着。**

```powershell
curl.exe http://127.0.0.1:8000/v1/models
```

看到 `IFM/Jais-3-7B-FP8` 就对。

**④ 窗口 B：冒烟测试。**

```powershell
.venv\Scripts\python.exe scripts\run_bench.py IFM/Jais-3-7B-FP8 --revision 93f9b223e097ffa344e9dfb83b794dd212c3a55b --input-tokens 32 --output-tokens 16 --requests 5 --concurrency 1
```

成功会打印一个 `results\dryrun_5080\bench-….json` 路径。**必须写 `--input-tokens 32`**：默认 128 会报 `Found only 0 eligible aligned pairs`，因为 FLORES 句子太短（用 Qwen3.5 分词器数，阿英都够 128 的 0 对，够 64 的 7 对，够 32 的 282 对）。

`scripts/03_run_bench.sh` 只是替你调用 `run_bench.py`，Windows 上直接用上面的命令。

### 5.3 ⑤ 正式矩阵：要测什么

并发 1、8、16、32 × 英文、阿语 × A、B 两组 = 16 轮。

| 组 | 英文输出 | 阿语输出 | 用途 |
|---|---|---|---|
| A | 256 token | 256 token（加 `--ignore-eos`） | 测速度 |
| B | 256 token | 256 × Day 2 的倍数 | 算成本，表示说同样多的内容 |

例：倍数 1.309 时，B 组阿语输出 256 × 1.309 ≈ 335 token。要用**被测那个模型自己的倍数**，不能拿 Qwen 的给 Jais 用。

| 要记录 | 怎么拿 |
|---|---|
| TTFT、TPOT 的 P50/P90/P99 | guidellm 或 `vllm bench serve` |
| 输出吞吐 | 同上 |
| 输入吞吐 | vLLM `/metrics` 的 prompt token 计数器求差，或单跑一组只输出 1 token 的测试 |
| Goodput | `vllm bench serve --goodput ttft:1500 tpot:50`（毫秒） |

旧脚本 `run_bench.py` 离这个还差：

| 要求 | 旧脚本 |
|---|---|
| 同样内容的长输入 | 把阿英都截成相同 token 数，内容并不相同 |
| B 组（阿英输出长度不同） | 没有，`--output-tokens` 阿英共用一个 |
| TTFT、TPOT、P99 | 没有，只有整个请求的 P95 |
| 输入吞吐、Goodput | 没有 |
| 环境元数据 | 没有 |

所以 **Day 4 前要先升级脚本**，现在只能做到 ④。

注意：

- **负载：** 用“同内容”拼接，不用固定字节；同样内容的阿语字节数是英文的 1.6 倍。
- **思考模式：** Jais-3 官方要求 `reasoning_effort="high"` 且至少留 32,768 个输出 token，和 4096 冲突。所以彩排只测速度和流程，不比官方分数。Qwen3.5 也默认先思考，正式测试要统一设置。
- `constant` 不是泊松流量。模拟线上用 poisson，找容量拐点用 concurrent 或 sweep。
- `vllm bench serve` 的 `--request-rate` 默认是 inf，一次全发。

**达标线要按内容折算。** TPOT 上限 50 ms 对阿语不公平：同样意思阿语 token 更多，读起来更慢。阿语上限 = 50 ÷ 倍数，“相同 TPOT”和“相同内容速度”两种都报：

| token 倍数 | 1.5 | 2.0 | 3.0 |
|---|---|---|---|
| 阿语 TPOT 上限 | 33 ms | 25 ms | 17 ms |

每份结果 JSON 要写：GPU 型号、驱动、CUDA、vLLM 版本、镜像 digest、模型 revision、启动参数（含前缀缓存开关）、日期。

顺手探路：`dcgmi profile --list --entity-id gpu:0`，看 GeForce 支不支持；装不了就记为待验证。

- [x] ①–④ 冒烟测试跑通（2026-11-26，`results/dryrun_5080/bench-20261126T082417Z.json`；启动改用 `scripts/02_serve_vllm.ps1`，踩坑记录见 `status.md`）
- [x] 升级 `run_bench.py`（上表 5 项；假服务器自测 + 真服务冒烟都通过）
- [x] ⑤ 16 轮跑完，结果带元数据（2026-12-04，`results/dryrun_5080/bench-20261204T083033Z.json`，commit `1e51923` 后跑；总结见 `docs/day5_summary.md`）

## 6. Day 6–7：收尾（约 3 小时，拆成两天）

Day 6 定范围、画图、整理踩坑表，细节见 `docs/day6_plan.md`；Day 7 查报价、写上云操作单。

顺序：先画图，再复盘，最后写上云操作单。

1. **画图。** 依赖 Day 2–3 的 `summary.csv`（已有）。输出 `analysis/arabic_token_tax.png`。旧的 `plot_tokenizer.py` 只能画一种语料、没有 95% 区间，已由 `plot_token_tax.py` 取代（2026-12-09）。
2. **复盘。** 翻一遍 Day 4–5 的报错和解决办法，写进操作单，免得在云上按小时付费时再踩。
3. **写操作单。** 第 2 周开机后照着一步步做的清单。

- [x] 图：7 个模型 × 标准阿语、埃及方言的 token 倍数（英文 = 1.0），带 95% 区间（2026-12-09，`analysis/arabic_token_tax.png`；2026-12-17 重画成 7 个模型）
- [ ] ~~海湾方言单独一张~~ 移出第 1 周（2026-12-09）：要等 MADAR 语料
- [x] `docs/week2_cloud_runbook.md`：供应商、规格、实时报价、权重预下载、自动停机、删除检查项（2026-12-17，16 步，分开机前／跑测试／收尾三段，每步有命令和过关标准）

## 7. 验收：全部打勾才进第 2 周

| 产出 | 标准 |
|---|---|
| `results/tokenizer/summary.csv` | 7 个模型 × 3 种语料，带区间，一键复现。现状：已完成（12-17 从 5 个扩到 7 个） |
| `analysis/arabic_token_tax.png` | 看得清通用模型和阿语模型（Jais、ALLaM、Fanar-2）的差距 |
| `scripts/02_serve_vllm.sh`、`scripts/03_run_bench.sh` | 5080 上跑通 A、B 两组，吐出带元数据的 JSON。现状：已完成；12-17 补了云上要用的启动参数和"没有 Docker 时手填镜像／启动参数"的路径 |
| `docs/week2_cloud_runbook.md` | 有报价、停机和删除步骤。现状：已完成（12-17，16 步） |

- [x] 5 个模型的 token 倍数表完成（2026-11-25；Llama 已排除）；2026-12-17 补到 7 个
- [x] 对比图完成（2026-12-09）
- [x] 阿英对照压测无报错，输入输出吞吐分开，有 P99（2026-12-04，16 种组合，见 `docs/day5_summary.md`）
- [x] 前缀缓存状态已写进元数据（启动参数里有没有关闭开关 + 运行期间缓存命中数，冒烟测试命中 0）
- [ ] 自动停机用 2 分钟版本验证过（本机做不了，放到第 2 周开机第一步）
- [x] 元数据自动记录（`run_bench.py` 自动写入显卡、驱动、CUDA、vLLM 版本、镜像 digest、启动参数、仓库 commit）

## 8. 发布前记住

- 这周的倍数是**复现和打底**，NeurIPS 2023 已经用 FLORES-200 测过阿语。新的部分是模型更新和海湾数据；差异化从第 2 周的 GPU 小时和 goodput 开始。
- 只能说 **tokenizer 效率**，不能说谁“更省”，那还要同规模、同质量。
- 不能说测了海湾方言的真实业务：FLORES 不含海湾方言，也不是业务负载。
- 吞吐假设是**变成** 1/X（折损 1 − 1/X），还待验证。
- “阿语成本惩罚大于 token 倍数”也是第 2 周要验证的假设，结果可能是线性。

## 9. 参考

- vLLM：[bench serve](https://docs.vllm.ai/en/latest/cli/bench/serve.html)、[前缀缓存](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html)
- [guidellm](https://github.com/vllm-project/guidellm)
- [NeurIPS 2023](https://arxiv.org/abs/2305.15425)：先看附录，别重复它的结论
- [Measuring the Tokenization Premium](https://arxiv.org/html/2608.09046v1)
- [Tahakom](https://arxiv.org/abs/2510.13481)：阿语 LLM 训练经验，看 tokenizer 一节
- [artok](https://github.com/Moshe-ship/artok)：方言切片思路
- 审计脚本原文：手册 §4（`F:\Mdfile\Fold\wiki\算力工厂\第 1 周执行手册：阿拉伯语 Token 税与压测彩排.md`）
