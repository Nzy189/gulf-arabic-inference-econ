# 海湾阿语推理成本

[English](README.md) | **简体中文**

**同样的内容，用大模型处理阿语和处理英文，真实成本差多少？**

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![vLLM](https://img.shields.io/badge/vLLM-0.34.0-30A2FF)](https://github.com/vllm-project/vllm)
[![Docker](https://img.shields.io/badge/Docker-pinned%20digest-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/vllm/vllm-openai)
[![CUDA](https://img.shields.io/badge/CUDA-13.4-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![GPU](https://img.shields.io/badge/GPU-RTX%205080%2016%20GB-76B900?logo=nvidia&logoColor=white)](#硬件和软件)
[![Model](https://img.shields.io/badge/Model-Jais--3--7B--FP8-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/IFM/Jais-3-7B-FP8)
[![Dataset](https://img.shields.io/badge/Dataset-FLORES--200-F97316)](https://github.com/facebookresearch/flores)
[![Languages](https://img.shields.io/badge/Languages-Arabic%20%7C%20English-8A2BE2)](#方法)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Week%201%20rehearsal-lightgrey)](#路线图)

很多分词器会把阿语切成比英文更多的 token（模型读写文字的最小单位）。大模型按 token 计费、按 GPU 部署，所以每多一个 token 都是成本。这个项目从两个层面测量这笔“**阿语税**”，并把两者连起来：

1. **分词器层面：** 同样的文字，阿语要多用多少 token，共测 7 个模型（7B 到 27B）。
2. **推理服务层面：** 在真实的并发负载下，这些 token 对延迟、吞吐和 GPU 容量有什么影响。

> **状态：初步结果。** 下面所有推理服务的数字，都来自一张消费级显卡（RTX 5080，Windows + Docker）上的一次彩排。它们验证的是方法和工具，不代表生产环境的容量。第 2 周会在租用的数据中心 GPU 上重跑整套测试。

---

## 要点

| # | 发现 | 依据 |
|---|---|---|
| 1 | **阿语税的大小取决于模型，不取决于语言本身。** 同样的现代标准阿语文本，阿语与英文的 token 倍数从 **0.96** 到 **1.63** 不等。同样的阿语内容，Qwen3-8B 比 Jais **多用 61% 的 token**。主打阿语的模型，分词器不一定省 token：Fanar-2 沿用 Gemma 3 的分词器，倍数是 **1.47**。 | 1,012 组 FLORES-200 对照句，95% 自助法（bootstrap）区间，3 种独立的交叉核对 |
| 2 | **对 Jais 来说，一个阿语 token 和一个英文 token 一样快**（并发 1 时都是 11.4 ms/token，每一档负载下都相同）。税只体现在 token 数量上：同样的内容要**多花 4.5% 的时间**，而重复测量的误差只有 **0.2%**。 | 16 种组合的 A/B 测试，1,056 个请求，服务端和客户端的 token 数逐项对上 |
| 3 | **并发吞吐的上限由 KV 缓存的显存决定，不由算力决定。** KV 缓存为 1.4 GiB 时，GPU 在并发 16 就饱和了（约 880 tok/s）。加到 3.1 GiB 后，并发 32 的吞吐提高 **51%**，首字延迟的中位数从 **4.1 秒降到 0.4 秒**。 | KV 缓存对照实验：1.4 / 2.5 / 3.1 / 3.8 GiB |
| 4 | **在 Windows 上，“把显存用满”是个陷阱。** KV 缓存设到 3.8 GiB 时，有一部分悄悄溢出到共享系统内存：没有任何报错，但并发 16 的吞吐从 1,069 降到 790 tok/s（**−26%**），每个 token 的延迟增加了三分之一。最佳值是*不*溢出的最大值。 | 运行期间专用显存与共享显存的计数 |

![7 个模型的阿语与英文 token 倍数柱状图，从 0.96（ALLaM-7B）到 1.63（Qwen3-8B）](analysis/arabic_token_tax.zh-CN.png)

![KV 缓存从 1.4 到 3.8 GiB 时，并发 16 和 32 的吞吐和首字延迟中位数折线图](analysis/kv_cache_size.zh-CN.png)

---

## 方法

```mermaid
flowchart LR
    A[FLORES-200<br/>1,012 组对齐的<br/>英文 / 标准阿语<br/>/ 埃及方言] --> B[分词器测量<br/>7 个模型<br/>bootstrap<br/>95% 区间]
    B --> C[每个模型的<br/>阿语/英文倍数<br/>Jais = 1.0482]
    A --> D[同内容提示词<br/>token 数：<br/>英文约 526<br/>阿语约 546]
    C --> E[推理服务压测<br/>vLLM，流式输出<br/>A/B 两组<br/>x 4 档并发<br/>x 2 种语言]
    D --> E
    E --> F[TTFT、TPOT、<br/>吞吐、goodput、<br/>抢占次数、<br/>单位内容的成本]
```

### 设计决定和理由

设计背后的思考、中途改变的决定和各项核对，见 [`docs/engineering_notes.md`](docs/engineering_notes.md)（英文）。

| 决定 | 为什么重要 |
|---|---|
| **提示词内容相同。** 英文和阿语提示词用的是*同一批* FLORES 句子，所以阿语提示词只会因为分词器的税而变长。 | 比的是语言，不是两段不同的文字。 |
| **两组实验。** A 组：两种语言都生成 256 个 token（*阿语 token 更慢吗？*）。B 组：阿语生成 256 x 模型自己的倍数 = 268 个 token（*同样的内容要花多少？*）。 | 把单个 token 的速度和单位内容的成本分开。混在一起就看不出税从哪里来。 |
| **每个模型用自己的倍数。** Jais 是 1.0482，输出 268 个 token；Qwen3-8B（1.628）则是 417 个。 | 税因模型而异（发现 1），借用别的模型的倍数是错的。 |
| **关闭前缀缓存，并且核实。** 启动参数加服务端计数器：每种组合的缓存命中都是 0。 | 否则重复的提示词会跳过预填充，让首字延迟显得更好看。 |
| **提示词预先分词，并核对数量。** 提示词以 token ID 发送；每种组合里，服务端的 `prompt_tokens` 和 `generation_tokens` 计数必须等于客户端自己的计数。 | 证明每个请求都按预定长度运行（16 种组合全部完全一致）。 |
| **输出长度固定**（`ignore_eos`）。 | 排除回答长短的影响，时间差异就只来自分词器。 |
| **自带误差标尺。** A 组英文和 B 组英文是同一个实验跑了两遍。 | 实测误差：TPOT 在 0.1 ms 以内，吞吐在 0.5% 以内。比这更小的差异不算发现。 |
| **按内容折算的 SLO（服务达标线）。** 阿语还会按 50 / 1.0482 = 47.7 ms 的 TPOT 上限再评一次。 | 一个阿语 token 承载的内容更少，公平的延迟标准应该更严。 |
| **每个结果文件都记录完整来源。** GPU、驱动、CUDA、vLLM 版本、Docker 镜像指纹、模型版本号、启动参数、git 提交号，以及代码是否有未提交改动的标记。 | 任何数字都能追溯到确切的代码和环境。正式测试是在没有未提交改动的代码上跑的。 |
| **每次运行前先写下预测。** | 猜错的地方最有用（见下文）。 |

### 分词器测量的质量核对

- **bootstrap 95% 区间：** 对 1,012 组句子有放回地重抽样 1,000 次，始终成对抽取。
- **三种独立的交叉核对：**
  - 脚本重写前后，10,120 行逐句结果完全一致；
  - 另写一套 numpy 实现，算出的区间相差不超过 0.003；
  - 用 ALLaM 的原生工具重新计数，总数只差 2 个 token。

---

## 结果

### 1. 分词器：阿语与英文的 token 倍数（FLORES-200 devtest，1,012 组）

| 模型 | 英文 token | 标准阿语 token | 标准阿语倍数 [95% 区间] | 埃及方言倍数 | 标准阿语 token 与 Jais 相比 |
|---|---:|---:|---|---:|---:|
| ALLaM-7B | 29,443 | 28,370 | 0.964 [0.954, 0.973] | 0.965 | +2% |
| **Jais-3-7B** | 26,573 | **27,855** | 1.048 [1.037, 1.059] | 1.041 | 基准（最少） |
| Ministral-3-8B | 27,827 | 34,554 | 1.242 [1.229, 1.255] | 1.279 | +24% |
| Qwen3.5-9B | 27,530 | 36,028 | 1.309 [1.296, 1.322] | 1.340 | +29% |
| Qwen3-8B | 27,621 | 44,978 | 1.628 [1.611, 1.648] | 1.630 | +61% |
| Qwen3.8-27B | 27,530 | 36,028 | 1.309 [1.296, 1.322] | 1.340 | +29% |
| Fanar-2-27B | 27,114 | 39,881 | 1.471 [1.454, 1.487] | 1.433 | +43% |

Llama-3.1-8B 原本在候选名单里，后来排除，因为阿语不在它官方支持的语言之列。Qwen3.8-27B 和 Fanar-2-27B 是 2026-12-17 加入的；重跑后，原来 5 个模型的数字全部没变。Qwen3.8-27B 和 Qwen3.5-9B 的数字完全相同，因为两者的词表和合并规则一样（Qwen3.8 只多了 7 个音频特殊 token）。Fanar-2-27B 是基于 Gemma 3 的阿语模型，原样沿用了 Gemma 3 的分词器。

两个不同的问题，赢家也不同：

- **阿语/英文倍数最低：** ALLaM。但部分原因是它的分词器把*英文*切得很碎，分母变大了。
- **阿语 token 的绝对数量最少：** Jais。

算成本时，真正付钱的是绝对数量。

### 2. 推理服务：一张 16 GB 显卡在哪里饱和（Jais-3-7B-FP8，A 组英文，KV 缓存 1.4 GiB）

![并发 1、8、16、32 时的吞吐和首字延迟折线图](analysis/concurrency_limit.zh-CN.png)

| 并发 | TTFT p50 / p99 | TPOT p50 / p99 | 输出吞吐 | 抢占次数 | Goodput* |
|---:|---|---|---:|---:|---:|
| 1 | 51 / 62 ms | 11.4 / 11.4 ms | 87 tok/s | 0 | 100% |
| 8 | 145 / 230 ms | 12.5 / 12.9 ms | 612 tok/s | 0 | 100% |
| 16 | 267 / 2,481 ms | 14.0 / 24.9 ms | 885 tok/s | 16 | 94% |
| 32 | 4,129 / 7,714 ms | 14.0 / 25.6 ms | 883 tok/s | 19 | 27% |

\*Goodput = 同时满足 TTFT ≤ 1,500 ms **和** TPOT ≤ 50 ms 的请求占比（彩排用的 SLO）。TTFT 是首字延迟，TPOT 是之后每个 token 的间隔。

**怎么读：**

- **并发 1 到 8：** 吞吐增长 **7 倍**，每个 token 只慢 10%。连续批处理让同一批请求共用一次权重读取。
- **并发 16 到 32：** 吞吐**不再增长**。多出来的请求只是在排队，TTFT 中位数变成 15 倍。
- **阿语各行：** 16 种组合全部和英文相同，差异都在误差范围内。

### 3. 阿语税折算成时间（B 组对 A 组，阿语，端到端延迟中位数）

![同样内容换成阿语多花的时间（4.3% 到 4.8%）与重复误差（0.1% 到 0.2%）的柱状图](analysis/arabic_time_tax.zh-CN.png)

| 并发 | 阿语，256 token | 阿语，268 token（内容与英文相同） | 多花 |
|---:|---:|---:|---:|
| 1 | 2,949 ms | 3,082 ms | +4.5% |
| 8 | 3,352 ms | 3,499 ms | +4.4% |
| 16 | 3,862 ms | 4,030 ms | +4.3% |
| 32 | 7,766 ms | 8,136 ms | +4.8% |

**用理论值核对：** 并发 1 时，多出的 12 个 token 应该花 12 x 11.4 ms = 137 ms，实测 133 ms。

**对成本的意义：** 同样一小时 GPU，Jais 能服务的阿语内容比英文**少约 4.6%**。税很小，但能清楚地测出来。

### 4. KV 缓存大小与容量（并发 32，A 组英文，非正式实验）

| KV 缓存 | 可存 token | 同时运行 | 抢占次数 | 输出吞吐 | TTFT p50 / p99 | TPOT p50 | Goodput | 共享显存 |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| 1.4 GiB | 10,176 | 17 | 19 | 883 tok/s | 4,129 / 7,714 ms | 14.0 ms | 27% | 249 MiB（基线） |
| 2.5 GiB | 18,176 | 31 | 17 | 1,253 tok/s | 523 / 4,150 ms | 17.2 ms | 86% | 249 MiB |
| **3.1 GiB** | **22,528** | **32** | **10** | **1,334 tok/s** | **421 / 873 ms** | 17.6 ms | **100%** | 249 MiB |
| 3.8 GiB | 27,648 | 32 | 0 | 1,146 tok/s | 541 / 1,286 ms | 26.0 ms | 100% | **760 MiB（溢出）** |

**并发 1 完全没有变化**（11.5 对 11.4 ms/token）。单个请求用不到 KV 缓存的 10%。

**可以这样理解：**

- **单个请求的速度由显存带宽决定。** 每生成一个 token 要读约 9 GB 权重；按 960 GB/s 算，每个 token 最少约 9.4 ms，实测 11.4 ms。
- **并发吞吐由留给 KV 缓存的显存决定。**

---

## 我猜错了什么，学到了什么

每次运行前我都先写下预测，跑完再对照：

| 预测 | 实际 | 教训 |
|---|---|---|
| KV 缓存约能装下 13 个完整请求（10,176 / 约 780 token），所以 13 个同时跑，其余等待。 | **16–17 个同时跑。** | 看起来只要*提示词*装得下，vLLM 就会放行请求；生成到一半缓存满了，再**抢占**（踢出去，之后恢复）。确切的放行规则还要到源码里确认。无论如何，过载时抢占*和*排队会同时出现，不会只有排队。 |
| 并发 16 的 p99 TTFT ≈ 3.6 秒，原因是排队。 | 2.0–2.8 秒，原因是抢占和重算。 | 数字对了，理由错了，说明理解仍然是错的。 |
| A/B 两组阿语的差异（约 5%）“可能淹没在误差里”。 | +4.5%，误差只有 0.2%。 | 先量误差。它把“可能”变成了一个发现。 |
| 两种 SLO 定义几乎没有差别。 | 每种组合都完全相同。 | 猜对了，但只是因为这里的瓶颈是 TTFT，不是 TPOT。 |
| KV 缓存越大越好。 | 3.8 GiB 比 3.1 GiB 更慢。 | 在 Windows/WDDM 下，分配过多会悄悄溢出。要盯着共享显存的计数，不能只看有没有“显存不足”的报错。 |

另外还学到一点：“GPU 利用率 98%”只说明 GPU 一直有活干，不说明算力已经用满，因为并发 16 和 32 的利用率相同，吞吐也相同。

---

## 局限

- **一张显卡，一次运行：** Windows + WSL2 Docker 下的消费级 RTX 5080。正式测试里 1.4 GiB 的 KV 缓存是有意保守设置的。
- **负载是人工合成的：**
  - 提示词由新闻句子拼接而成，模型接着往下写，不是真实对话；
  - `ignore_eos` 强制固定长度，推理（思考）模式关闭；
  - 负载是固定并发的闭环模式，不是随机到达的用户。
- **还没有评估质量。** token 少不等于阿语更好。
- **Jais 的税特别小（1.05）。** 通用模型（1.24–1.63）在推理服务层面的税还没测过。
- **海湾阿语本身还没测。** FLORES-200 只有现代标准阿语和埃及阿语；计划加入海湾方言语料（MADAR）。埃及方言的结果不能推广到海湾方言。
- **对外正式发布前：**
  - 还没有与已发表的分词器数字做校准；
  - 模型和数据集的许可仍需审查。

## 路线图

- [x] 第 1 周：分词器测量（7 个模型，其中 2 个于 2026-12-17 加入），以及在 RTX 5080 上彩排推理服务压测（仅 Jais）
- [x] 带置信区间的 token 倍数图，以及上云操作单（报价、自动停机、收尾清单）：[`docs/week2_cloud_runbook.md`](docs/week2_cloud_runbook.md)，共 16 步
- [ ] 第 2 周：在数据中心 GPU（H100 SXM）上对 6 个模型重跑 A/B 测试，全部使用 8 位（FP8）权重：Jais-3-7B、ALLaM-7B、Ministral-3-8B、Qwen3.5-9B、Qwen3.8-27B、Fanar-2-27B（同内容的阿语输出为 247 到 377 个 token，按各模型自己的倍数计算）
- [ ] 用 `configs/hardware_prices.json` 计算单位内容的成本（每百万英文等价 token 多少美元）
- [ ] 评估阿语质量，以便在成本和质量之间权衡
- [ ] 海湾方言语料（MADAR），并与已发表的数字校准

---

## 复现

**分词器测量**（从 `data/flores200_dataset/devtest` 读取 FLORES-200 devtest）：

```sh
python -m pip install -r requirements.txt
python scripts/01_tokenizer_audit.py
python data/prepare_parallel.py path/to/aligned.tsv --license LICENSE_ID
```

**推理服务压测，Windows + Docker**（上面的结果用的就是这套环境）：

```powershell
powershell -File scripts\02_serve_vllm.ps1 -KvCacheGiB 1.4
python scripts\run_bench.py IFM/Jais-3-7B-FP8 --tokenizer <local model dir> --revision 93f9b223e097ffa344e9dfb83b794dd212c3a55b --ar-ratio 1.0482 --container jais-fp8
```

**推理服务压测，Linux GPU 主机：**

```sh
bash scripts/02_serve_vllm.sh <model> --no-enable-prefix-caching
bash scripts/03_run_bench.sh <model> --tokenizer <dir> --revision <rev> --ar-ratio <ratio>
```

一条压测命令会跑完整套组合：2 组 x 4 档并发 x 2 种语言，每种组合 64 个正式请求，另加 2 个预热请求。结果写成一个 JSON 文件，包含全部分位数、服务端计数器、排队和 KV 缓存的采样值，以及环境信息。

### 硬件和软件

| 组件 | 版本 |
|---|---|
| GPU | NVIDIA GeForce RTX 5080，16 GB（驱动 617.42，CUDA 驱动 API 13.4） |
| 推理服务 | vLLM 0.34.0，`vllm/vllm-openai` 镜像按指纹锁定 |
| 模型 | `IFM/Jais-3-7B-FP8`，版本号 `93f9b22`，最大上下文 4,096，最多同时处理 32 个序列 |
| 主机 | Windows 11，Docker Desktop（WSL2），Python 3.14 |

## 仓库结构

```text
configs/        模型版本号、硬件价格假设、SLA 门槛
data/           准备对照语料（原始数据和处理后的数据不进 git）
scripts/        01 分词器测量 · 02 启动 vLLM（PowerShell / bash）· run_bench.py 压测
analysis/       画图脚本和上面的图
results/        本机输出（不进 git，只保留空文件夹占位）
docs/           工程笔记（英文）和上云操作单（中文）
tools/chat/     简单的本机对话页面，用来手动试问已启动的模型
```

## 数据规范

- 语料正文、模型权重、凭证和大型日志一律不提交。
- 每份处理后的语料都记录来源、许可、阿语变体、校验和与句对数量。
- 文本统一为 NFC 编码形式；去掉空句对和重复句对；保持句子配对。
- 模型和分词器的版本都锁定到不可变的提交哈希。

## 许可

代码和文档：[MIT](LICENSE) © 2026 Montana。

模型和数据集各有自己的许可：FLORES-200、Jais、ALLaM、Qwen、Ministral 和 Fanar 分别受其发布方的条款约束。
