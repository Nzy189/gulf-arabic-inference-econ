# Day 7 学习总结：选卡、核实 RunPod、补代码、写上云操作单（2026-12-17）

> 这份文档不需要看过前面的任何材料也能读懂。术语第一次出现时就地解释。
> 计划和命令见 `docs/day7_plan.md`，操作记录见 `status.md`，第 2 周照着做的清单见 `docs/week2_cloud_runbook.md`。
> 第 8 节的自测题还没做，等做完再把答题记录补进去。
> 2–7 步在 2026-12-17 做完；第 1、3、4、5、6、8 节（结论、踩坑、边界、自测题）是 2026-12-18 收尾时补的。

## 0. 30 秒背景

- **项目：** 同样的内容，用阿拉伯语让大模型读写，比用英文贵多少？很多模型把阿语切成更多 token（模型读写文字的最小单位），token 多就更慢、更贵，这叫"阿语税"。
- **第 1 周到哪了：** Day 2–3 数出 7 个模型的倍数（阿语 token ÷ 同内容英文 token；其中 2 个是今天补数的），从 ALLaM 0.96、Jais 1.05 到 Qwen3-8B 1.63（`results/tokenizer/summary.csv`）；Day 4–5 在本机 RTX 5080 上把压测练熟（`docs/day5_summary.md`）；Day 6 画图、整理踩坑表（`docs/day6_summary.md`）。
- **Day 7：** 第 1 周最后一天，不开云机器。为第 2 周在 RunPod（按使用时长出租 GPU 的云平台）上正式压测做准备：选卡、查清 RunPod 的不确定点、补压测脚本、写上云操作单。

## 1. 一句话记住

**按秒计费的机器上，最贵的错误不是测错，是测完才发现结果不可复现。** 所以 Day 7 把所有能在不花钱的时候定死的东西都定死了：镜像版本、启动参数、模型版本号、结果文件要记哪些字段、每一步看到什么算对。

## 2. 做了什么

### 2.1 开始前已定的决定（出处：`docs/day7_plan.md` 2.1、2.2）

| 决定 | 为什么 | 代价 |
|---|---|---|
| 卡优先 H100 SXM，没货用 H200 | H100 最常见，结论好比较 | H200 结果偏乐观，要注明 |
| 并发加测 64、128，服务端上限调到 128 | 大显存卡只测到 32 可能看不到拐点 | 多跑两档，更花时间和钱 |
| 代码用 `git bundle` 传上去 | 云上不留 GitHub 凭证，脚本还能记提交号 | 数据文件要另传 |
| ~~预算约 11 美元，充 25 美元【估算】~~ 已作废，按 6 个模型重算见 2.3 节 | 2 小时 × 约 5.29 美元 | 拉镜像、下载时间未实测 |
| ~~Qwen3-8B 用 FP8 版~~ 已作废：Qwen3-8B 第 2 周不压测（见下面 6 个模型那行） | 和 Jais FP8 精度一致，速度差才全是阿语税 | — |
| 不用网络卷，直接在 GPU Pod 上下载模型到 `/workspace`（2026-12-17 本人定） | 一次性压测，少建一个卷、少开一台机器，不用管卷和机器必须在同一机房 | 下载期间 GPU 空转，按秒计费；停机后模型没了，再开机要重下 |
| **第 2 周压测 6 个模型**（2026-12-17 本人定）：Jais-3-7B、ALLaM-7B、Ministral-3-8B、Qwen3.5-9B、Qwen3.8-27B、Fanar-2-27B；去掉 Qwen3-8B | 之前写的"两个模型（Jais、Qwen3-8B）"从没由本人确认过（见 status.md 2026-12-17）。查了 Hugging Face 各家截至 2026-12-17 的发布：Qwen3-8B 已被 Qwen3.5-9B 取代；加 Qwen 最新的常规结构模型 Qwen3.8-27B 和卡塔尔阿语模型 Fanar-2；ALLaM 虽然旧（2025-02 预览版），但留着，这样有两个用阿语专用分词器的模型（Jais、ALLaM） | 时长和预算比两个模型多两倍多（见 2.3 节重算） |
| 没有官方 FP8 版的（Qwen3.5-9B、Fanar-2、ALLaM），启动时用 vLLM 现场转成 FP8（`--quantization fp8`）（2026-12-17 本人同意） | 6 个模型都用 8 位权重，速度差别里不混进精度差别 | 现场转换和官方 FP8 方法不同（官方多是按 128×128 小块定缩放，现场转换按整个张量），结论里要注明 |

### 2.2 踩坑表 → 操作单步骤对照（第 3 节"准备"，2026-12-17）

Day 6 踩坑表（`docs/day6_summary.md` 第 5 节）里，云上会遇到或要核实的几条，各自落在操作单（`docs/day7_plan.md` 第 7 节的 16 步）哪一步：

| 坑（Day 6 编号） | 云上情况 | 操作单哪一步处理 | 写什么 |
|---|---|---|---|
| 2 服务端同时处理上限 | 会遇到（形式变了） | 4 建模板 | `--max-num-seqs 128`（2.1 决定） |
| 3 KV 缓存大小 | 要重新定 | 10 起服务 | 不手动指定，用默认显存比例 0.92；日志里记 KV 能存多少 token |
| 10 大文件要对 sha256 | 会遇到 | 5 下载模型 | 下完逐个对 sha256，`tokenizer.json` 不能对 git 指纹 |
| 11 模型文件不全 | 会遇到 | 5 下载模型；4、10 启动参数 | 按 revision 整仓下载；Jais 加 `--trust-remote-code`；Qwen FP8 不用（仓库没有自带代码，2.3 节已核实） |
| 4 启动检查要空闲显存 | 待上云核实 | 9 `nvidia-smi` | 开机后显存应接近 0 |
| 7 显存不够时的表现 | 待上云核实 | 10 起服务 | 看日志和 `nvidia-smi`，Linux 上应直接报错 |
| 9 FlashInfer 无害报错 | 待上云核实 | 10 起服务 | 出现可忽略 |
| （week1 计划 §2 第 4 条）自动停机 | 会遇到 | 8 开机第一件事 | 先 2 分钟验证，再设 4 小时；Stop 不等于删除 |

### 2.3 选卡和报价

**报价（2026-12-17 查，出处：RunPod 官网价格页 https://www.runpod.io/pricing ，页面标"Updated December 11, 2026"；已写进 `configs/hardware_prices.json`）**

| 卡 | 显存 | 按需价（美元/小时） | 计费 |
|---|---|---|---|
| H100 SXM | 80 GB | 4.39 | 按秒，无需预付 |
| H200 | 141 GB | 5.29 | 同上 |
| RTX Pro 6000 | 96 GB | 2.69 | 同上 |
| H100 PCIe（参考） | 80 GB | 2.89 | 同上 |

- 价格都是 Secure Cloud（RunPod 自营机房）的 Pod 价，不含磁盘。H200、RTX Pro 6000 和 2026-12-16 控制台截图一致。
- 计费粒度页面原话是 "billed per second"（按秒），不是计划 2.5 节例子里写的"按毫秒"。
- 磁盘另算：网络卷（Network Storage，独立于机器、关机也保留的硬盘）标准版 0.09 美元/GB/月。
- **没查库存。** 控制台要登录才显示哪张卡有货；库存每小时都在变，今天查了第 2 周也要重查，所以放到开机当天看。

**选卡：H100 SXM**（按 2.1 决定 1）。理由：最常见的部署卡，结论好比较；比 H200 便宜 0.90 美元/小时。没选 H100 PCIe（虽然便宜 1.50）：PCIe 版是插在普通主板插槽上的版本，显存读写速度更慢，测出来的数偏悲观，也不是大规模部署的主流形态。开机当天 H100 SXM 没货就用 H200，结论里注明。

**预算重算（12-17，按 6 个模型）：** 全部是估算，下载速度和 27B 模型的速度都没实测。

| 项 | 时长 | 依据 |
|---|---|---|
| 4 个 7–9B 模型的正式矩阵 | 约 140 分钟 | 每个约 35 分钟（原计划 2.1 决定 4 的估计） |
| 2 个 27B 模型的正式矩阵 | 约 150 分钟 | 每生成一个 token 要读的权重约是小模型的 3 倍，按每个约 75 分钟算 |
| 6 次启动服务 | 约 45 分钟 | 5080 上约 6 分钟；27B 加载更久 |
| 下载 6 个模型，共 139.7 GB | 约 15–45 分钟 | 按每秒 50–150 MB 算 |
| 自动停机测试、传文件、来回操作 | 约 30 分钟 | — |
| **合计** | **约 6–7 小时** | × 4.39 美元/小时 ≈ **26–31 美元** |

磁盘：卷盘约 200 GB（0.10 美元/GB/月，按秒算，6–7 小时不到 0.2 美元）。原定充 25 美元不够，**本人定充 40 美元**（2026-12-17），留一次重跑的余量。充值由本人在 RunPod 页面上操作。

**Qwen3-8B 的 FP8 版能用（2026-12-17 查 Hugging Face 接口）**——同日作废：Qwen3-8B 第 2 周不压测，6 个模型的核对见 2.6 节。下面留作记录。

- 仓库 `Qwen/Qwen3-8B-FP8` 存在、不用申请权限，版本号（revision）`220b46e3b2180893580a4454f21f22d3ebb187d3`。
- `tokenizer.json` 的 sha256 和原版 `Qwen/Qwen3-8B`（版本 `b968826d…`，就是 Day 2–3 数 token 用的那一版）完全一样，都是 `aeb13307…`；`tokenizer_config.json`、`vocab.json`、`merges.txt` 的 git 指纹也一样。所以倍数 **1.6284**（标准阿语）照用，不用重数。
- 量化方式：FP8（e4m3 格式），每 128×128 的一块权重共用一个缩放系数，运算时的中间结果动态量化。和 Jais FP8 一样是 8 位权重。
- 权重共 2 个文件约 9.4 GB（原版 5 个文件约 16.4 GB）。
- 仓库里没有自带的 `.py` 代码文件，vLLM 原生支持 Qwen3 结构，**不需要 `--trust-remote-code`**（Day 6 第 11 条坑里的这个待核实项已解决）。

### 2.4 RunPod 6 件事的结论

2026-12-17 查 RunPod 官方文档（docs.runpod.io）。下面"文档写明"是原文的意思，"推断"是我根据文档推出来、没实测的。

| # | 问题 | 结论 | 状态 | 出处 |
|---|---|---|---|---|
| 1 | 模板镜像栏能不能写 `vllm/vllm-openai:v0.34.0@sha256:…` | 文档只举了 `ubuntu:latest` 这种"名字:标签"的例子，没提指纹写法。Docker 本身支持"名字:标签@sha256:指纹"，但 RunPod 收不收没写 | 【待上云核实】退路：只写 `:v0.34.0`，开机后用 `/version` 接口和日志核对版本 | [Manage Pod templates](https://docs.runpod.io/pods/templates/manage-templates) |
| 2 | 只带 CPU 的便宜 Pod 能不能挂网络卷 | **能。** 存储对比表里网络卷一行写"GPU and CPU"；但只限 Secure Cloud（RunPod 自营机房） | 已核实（文档） | [Storage overview](https://docs.runpod.io/storage/overview)、[Network volumes](https://docs.runpod.io/storage/network-volumes) |
| 3 | 拉镜像那段时间算不算钱 | 文档没直接写。只写了 Pod 按秒计费；另一页写明拉镜像时 Pod 的状态已经是"运行中"（实际状态是"初始化中"）。推断：算钱 | 【待上云核实】按"算钱"做预算；开机后看 Billing 页面的扣费时间 | [Pods pricing](https://docs.runpod.io/pods/pricing)、[runpodctl pod](https://docs.runpod.io/runpodctl/reference/runpodctl-pod) |
| 4a | 能不能进 Pod 开终端 | **能。** 有两种：网页终端；"基本 SSH"（经 RunPod 代理转一道，文档说所有 Pod 都有，但不能用 scp 传文件）。"完整 SSH"能传文件，但要公网 IP 加上镜像里跑着 SSH 服务；vLLM 官方镜像应该没装 SSH 服务（推断） | 已核实（文档）；完整 SSH 待上云核实 | [Connection options](https://docs.runpod.io/pods/connect-to-a-pod)、[Use SSH](https://docs.runpod.io/pods/configuration/use-ssh) |
| 4b | 自己的镜像里有没有 `runpodctl` | 文档写明"每个部署的 Pod 都预装 `runpodctl` 和一个只对这台 Pod 有效的 API 密钥"。我们用的是 vLLM 官方镜像，不是 RunPod 镜像，所以要开机后确认 | 【待上云核实】开机后跑 `which runpodctl`。退路：用 Python 直接调 REST 接口停机 | [runpodctl overview](https://docs.runpod.io/runpodctl/overview) |
| 4c | Pod 里有没有可用的 API 凭证 | **有。** RunPod 自动设置环境变量 `RUNPOD_API_KEY`（只对这台 Pod 有效）和 `RUNPOD_POD_ID`。文档的停机示例就是在 Pod 里跑 `runpodctl pod stop $RUNPOD_POD_ID`，还有"2 小时后停"的写法 `sleep 2h; runpodctl pod stop $RUNPOD_POD_ID &` | 已核实（文档）；能不能真停掉自己，待开机先 2 分钟测一次 | [Environment variables](https://docs.runpod.io/pods/templates/environment-variables)、[Manage Pods](https://docs.runpod.io/pods/manage-pods) |
| 5a | 网络卷单价 | 标准版 0.09 美元/GB/月，按小时计费，Pod 停着也收；大小只能加不能减 | 已核实（文档） | [Network volumes](https://docs.runpod.io/storage/network-volumes)、[Pods pricing](https://docs.runpod.io/pods/pricing) |
| 5b | 哪些机房有 H100 / H200 | 查库存的接口要 API 密钥（不带密钥返回 401），控制台也要登录 | 【待上云核实】开机当天在部署页选卡时看；网络卷建在库存最多的机房 | [List data centers](https://docs.runpod.io/api-reference-v2/catalog/list-data-centers) |
| 6 | 文件怎么传进传出 | `runpodctl send 文件` 会给出一次性口令，另一台机器跑 `runpodctl receive 口令` 就能收到；文档说它适合"小到中等"的文件。我们要传的 git bundle、压测数据、结果 JSON 都很小，够用。scp、rsync 要完整 SSH | 已核实（文档）。本机要装 Windows 版 `runpodctl.exe`（从 GitHub 发布页下载，第 2 周再装） | [Transfer files](https://docs.runpod.io/pods/storage/transfer-files) |

**另外查到的、会影响操作单的几条（都有文档出处）**

1. **Pod 里不能跑 Docker。** 原话大意："你拿到的是容器，不是虚拟机；Pod 里跑不了 `docker run`"（[Migrate from Lambda](https://docs.runpod.io/migrate/lambda)）。所以 `run_bench.py` 在云上读不到 `docker inspect`，第 4 步加 `--image`、`--launch-args` 是必须的。
2. **HTTP 代理有 100 秒超时。** 从外网访问 Pod 的 HTTP 端口要经过 `https://POD_ID-8000.proxy.runpod.net`，单个响应超过 100 秒会断（同上页）。压测必须**在 Pod 里面**直接打 `localhost:8000`，不走代理，否则延迟数字也会混进代理的时间。
3. **官方定时停机 `stopAt`。** 可以给 Pod 设一个绝对时间，到点后约 90 秒内自动停（[Pod lifecycle](https://docs.runpod.io/pods/pod-lifecycle)）。在 Pod 里也能用 `RUNPOD_API_KEY` 发请求改这个时间（要密钥有 `pods:write` 权限，Pod 自带的密钥有没有【待上云核实】）。它比 `sleep; runpodctl pod stop` 可靠：容器重启后 `sleep` 就没了，`stopAt` 是平台记着的。
4. **停机会清空容器盘。** 只有 `/workspace`（卷盘或网络卷）里的东西会保留（同上页）。结果文件要写到 `/workspace`，并在停机前传回本机。
5. **余额到 0 的后果。** 没挂网络卷的 Pod 会被**直接删除**，数据找不回来；部署新 Pod 时账户里至少要有够跑 1 小时的钱（[Billing](https://docs.runpod.io/accounts-billing/billing)）。充 25 美元、H100 每小时 4.39，这两条都不会碰到。
6. **容器退出默认会自动重启**（[Pod lifecycle](https://docs.runpod.io/pods/pod-lifecycle)）。vLLM 镜像默认的启动命令就是起服务；起服务失败的话容器会一直重启。和第 4b 条的退路一样，启动命令改成 `sleep infinity`（让容器一直闲着不退出），进终端后手动起服务，更好排错。文档的排错表也是这么建议的（[Manage Pods](https://docs.runpod.io/pods/manage-pods)）。

**已定：不用网络卷和 CPU Pod（2026-12-17 本人定）。** 模型直接在 H100 Pod 上下载到 `/workspace`。（当时按两个模型约 20 GB 估；改成 6 个模型后共 139.7 GB，下载约 15–45 分钟【待实测】，H100 空转约 1–3.3 美元，仍比多开一台机器、管同机房省事。）换来的是少建一个卷、少开一台机器，也不用管"卷和 Pod 必须在同一机房"。网络卷真正有用的场景是第 2 周要分几天、反复开关机。

**没采用：全局卷（Global volume）。** 文档推荐它放模型权重：前 100 GB 免费、不绑机房。但它只能挂 GPU Pod，不支持原子改名等文件操作（Hugging Face 下载会用到），而且余额到 0 欠费 15 天会被永久删除（[Global volumes](https://docs.runpod.io/storage/globalvolume/overview)）。一次性压测用不上。

### 2.5 代码改动（2026-12-17）

**要解决的问题：** 压测结果 JSON 里有一段 `environment`，记的是"这次测试是在什么环境下跑的"——显卡、驱动、vLLM 版本、镜像（打包好的软件环境）、启动参数。其中镜像和启动参数原来是靠 `docker inspect`（问 Docker"这个容器是用什么镜像、什么参数起的"）读出来的。但 RunPod 的 Pod 里跑不了 Docker（第 5 节第 3 条已核实），这几项会全部记成空，最关键的 `prefix_caching_disabled_flag`（前缀缓存是否已关；开着的话相同开头的请求会复用上一次的计算，速度虚高、结果不可比）也就没了。云上发现时再补，只能重跑，重跑要花钱。

| 文件 | 改了什么 |
|---|---|
| `scripts/run_bench.py` | 加两个可选参数 `--image`、`--launch-args`，手填镜像和服务实际用的启动参数；`environment()` 改成：先试 `docker inspect`，读不到就用这两个参数的值，并照样算出 `prefix_caching_disabled_flag`。新增字段 `env_recorded_from` 标明这几项的来源（`docker inspect` = 机器读的，`--image/--launch-args flags` = 人手填的、可能和实际不符，`null` = 没填）。三个参数都没给时启动就打一行 WARNING |
| `scripts/02_serve_vllm.sh` | 原来只有一行 `vllm serve`，前缀缓存是**开着**的。补上 `--max-model-len 4096`、`--max-num-seqs 128`（同时处理的请求上限，云上最高并发档就是 128）、`--no-enable-prefix-caching`；`--trust-remote-code`（允许运行模型自带的代码）改成只在环境变量 `TRUST_REMOTE_CODE=1` 时加，6 个模型里只有 Jais 需要；加环境变量 `QUANTIZATION=fp8` 给没有官方 FP8 版、要 vLLM 现场转的三个模型（ALLaM、Qwen3.5、Fanar-2）。启动时把本次实际参数打一行到屏幕上，照抄给 `--launch-args` |

**不再手动指定 KV 缓存大小。** 第 1 周在 5080 上用 `--kv-cache-memory 1.4GiB` 是因为桌面程序占显存、16 GB 卡太小。云上整张 H100 归自己用，走 vLLM 默认的显存比例（0.92），更接近真实部署；"KV 缓存能存多少 token"从启动日志里抄进结果。

**本机验证（没动真卡）。** Docker Desktop 当时没开，GPU 还被桌面程序占着 3.7 GB。但这一步真正要验的就是"没有 Docker 时还能不能记全"，所以写了个假的 vLLM 服务（只回 `/v1/models`、`/version`、`/metrics` 和流式 `/v1/completions`，不做任何推理，放在临时目录、没进仓库），让 `run_bench.py` 跑完整个流程、真写出报告。三种情况都验过：

| 情况 | `image` | `launch_args` | `prefix_caching_disabled_flag` | `env_recorded_from` |
|---|---|---|---|---|
| 给 `--image` + `--launch-args`（Pod 里的用法） | 有值 | 有值 | `true` | `--image/--launch-args flags` |
| 给了 `--container` 但 Docker 没开 | 自动回退到手填值 | 同左 | `true` | 同左 |
| 三个都不给 | `null` | `null` | `null`（不假装是 `false`） | `null`，并打 WARNING |

`02_serve_vllm.sh` 用 `bash -n`（只检查语法不执行）过，再用一个假的 `vllm` 命令验证参数拼接：Jais 带 `--trust-remote-code`、Qwen3.5 带 `--quantization fp8`、默认情况三个都不带，都对。本机真实结果目录 `results/dryrun_5080/` 没有被这次验证写入（最新文件仍是 12-04 的）。

**留给第 2 周的一条：** 起真服务、用真 Docker 读镜像摘要这条路（`env_recorded_from` = `docker inspect`）这次没验证过，因为 Pod 里本来就不走这条路；本机那条路第 1 周跑过两次，结果文件在 `results/dryrun_5080/`。

**踩到的坑：`--launch-args "--no-enable-prefix-caching"` 会报错。** Python 的参数解析库看到以 `-` 开头的值，默认当成另一个选项名。值里有空格时它才放行——所以 `"--no-enable-prefix-caching --max-num-seqs 128"`（两个词）能过，单独一个 `"--no-enable-prefix-caching"` 直接报 `expected one argument`。解决办法是用等号粘上：`--launch-args="--no-enable-prefix-caching"`。已经写进这个参数的帮助文本，操作单里也统一用等号写法。

### 2.6 第 2 周 6 个模型：清单、分词器核对、B 组输出长度（2026-12-17）

本人定压测 6 个模型（原来写的"Jais、Qwen3-8B 两个"从没经本人确认，见 status.md）。新加的 Qwen3.8-27B、Fanar-2-27B 也从第 1 周起并进了所有清单和表：`configs/models.json`（数 token 用，现 7 个）、`results/tokenizer/summary.csv`、图、`docs/week1_plan.md`、Day 2–3 / Day 6 总结、README。重跑后原来 5 个模型的汇总行和逐句结果一个字不差。

压测用的版本在 `configs/models_week2.json`（6 个仓库的 revision、权重大小、参数量都和 Hugging Face 接口核对过）：

| 模型 | 压测用的仓库 | FP8 | 权重 | 标准阿语倍数 | B 组阿语输出（256 × 倍数） |
|---|---|---|---|---|---|
| ALLaM-7B | `humain-ai/ALLaM-7B-Instruct-preview` | 现场转换 | 14.0 GB | 0.9636 | 247 |
| Jais-3-7B | `IFM/Jais-3-7B-FP8` | 官方 | 11.1 GB | 1.0482 | 268 |
| Ministral-3-8B | `mistralai/Ministral-3-8B-Instruct-2512` | 官方（原版就是） | 10.4 GB | 1.2417 | 318 |
| Qwen3.5-9B | `Qwen/Qwen3.5-9B` | 现场转换 | 19.3 GB | 1.3087 | 335 |
| Qwen3.8-27B | `Qwen/Qwen3.8-27B-FP8` | 官方 | 30.9 GB | 1.3087 | 335 |
| Fanar-2-27B | `QCRI/Fanar-2-27B-Instruct` | 现场转换 | 54.0 GB | 1.4709 | 377 |

权重是下载大小（现场转换的模型下载的是原版 BF16）；6 个共 139.7 GB。

**分词器核对：压测用的仓库和数 token 用的仓库，切出来的 token 一样吗？**

- Jais FP8 版、Ministral FP8 版：用压测仓库的分词器单独重数了一遍，3 种语言的 token 数和原版完全一样（Ministral FP8 版 `tokenizer.json` 指纹和 BF16 版不同，但切出来一样）
- Qwen3.8-27B 原版和 FP8 版：`tokenizer.json` 的 sha256 完全相同（`0997f410…`）
- Qwen3.8 和 Qwen3.5：词表、合并规则完全一样，Qwen3.8 只多 7 个音频用的特殊标记；FLORES 每句切出的编号都相同，所以倍数一样
- 其余 3 个压测用的就是数 token 的同一个仓库

单独重数的结果原来放在 `results/tokenizer_week2/`，核对完已删除，数字以 `results/tokenizer/summary.csv` 为准。

**两个 27B 模型本机测不了：** FP8 后约 27–31 GB，放不进 5080 的 16 GB 显存，压测数据只能来自云上。4 个小模型以后需要可以在本机补测（`docs/day5_summary.md` 第 10 节）。

### 2.7 上云操作单（2026-12-17）

写成了 `docs/week2_cloud_runbook.md`，16 步，分三段：A 开机前在本机做（1–5）、B 开 H100 跑测试（6–14）、C 收尾（15–16）。每步都有"命令 / 过关 / 出错"。和 Day 7 计划第 7 节那张表的差别：原第 3 步"建网络卷"作废（本人定不用），原第 5 步"便宜 Pod 下载模型"移到 B 段，空出的位置给了"本机装 `runpodctl`"和"确认 Pod 环境"，总数仍是 16。

**写的时候当场验证过的几件事**（不是照抄文档）：

| 验了什么 | 结果 |
|---|---|
| 下载后校验指纹的那段代码 | 从操作单里原样抠出来跑，对本机已下载的 Jais：8 个文件全对上（含 11 GB 权重），算指纹 6.8 秒 → 140 GB 约 1–2 分钟 |
| Hugging Face 接口的指纹字段 | 大文件 `lfs.oid` 就是 sha256；小文件只有 git 指纹，要按 git 的算法（`sha1("blob <长度>\0" + 内容)`）另算。**这就是 Day 6 第 10 条坑的真正原因**：`tokenizer.json` 有时是大文件有时是小文件，两种算法不能混 |
| 排除 `consolidated.safetensors` 的逻辑 | 生效；它 10.42 GB，和 3 个分片（合计 10.42 GB）内容重复，不排除等于多下一倍 |
| 缺关键文件会不会报警 | 会，缺 `.safetensors` / `tokenizer*` / `config.json` 时打 `<<< 缺关键文件！` |
| 第 13 步那条 `COMMON="..."` 多行命令 | 在 bash 里展开成 10 个正确的参数；整条压测命令对着假服务跑通，B 组阿语输出正好 268 token（= 256 × 1.0482），和 2.6 节表里的数字对上 |
| `git bundle create --all` | 约 14 MB，里面有 `refs/heads/week1` |
| 容器盘要多大 | vLLM 镜像解压后约 36.3 GB（11-26 实测），所以模板里填 60 GB，不是拍脑袋 |

**写的过程中发现、已经改掉的两个问题：**

1. 校验代码原来用 `read_bytes()` 把整个文件读进内存——Fanar 的权重分片有好几 GB，在 Pod 上可能把内存吃光，而那是按秒计费的时间。改成分块读。
2. `parallel.tsv`（压测的输入语料）在 `.gitignore` 里，**`git bundle` 根本不会带上它**。原来操作单写的是"已经在仓库里，不用单独传"，核对 `.gitignore` 后改成必须单独传，第 10 步拆成"传代码 + 传数据"两趟。顺带按仓库惯例给 `.gitignore` 加了 `/results/week2_h100/*` 和 `/logs/`，免得结果拷回来之后一堆文件等着进库。

## 3. 最重要的发现

**1. "Pod 里跑不了 Docker"这一条，直接逼出了代码改动。** RunPod 给的是容器，不是虚拟机，容器里不能再跑容器。而压测脚本原来是靠问 Docker（`docker inspect`）来记"这次用的什么镜像、什么启动参数"的。要是不先查清这件事，云上测完才发现结果文件里这几项全是空——最关键的"前缀缓存关没关"也没了——那就只能重测，重测要花钱。**查文档的价值就体现在这里：一条文档换掉一次重测。**

**2. 查文档有第三种结果：查不到。** 列出的 6 件事，最后只有 2 件半是"文档写明"，5 条落到【待上云核实】。重要的不是把它们说成查到了，而是每条都配一个退路（比如 `runpodctl` 不在镜像里 → 用控制台的定时停机 → 再不行就定手机闹钟）。**"查不到"写清楚，比"大概支持"安全得多。**

**3. 验证的顺序要按"出错代价"排，不是按流程顺序。** 自动停机的验证被排成开机后第一件事，因为那时候 Pod 上什么都还没有，停一次只赔一两分钟的开机时间；等下载完 140 GB 权重再试，万一机制不灵，代价是几十分钟的 H100 机时。同理，冒烟测试只发 2 个请求，确认流程通了再跑半小时的正式矩阵。

**4. 不能在真机上验的事，也有办法先验。** Docker 没开、显卡被桌面占着，照样把"没有 Docker 时还能不能记全环境信息"验了——写个假的 vLLM 服务（只回几个接口、不做推理），让压测脚本跑完整个流程、真写出报告。**验证的是逻辑分支，不是推理性能，那就不需要真显卡。** 操作单里的校验代码也是这么验的：从文档里原样抠出来，对本机已有的 Jais 跑一遍。

## 4. 踩过的坑

| 坑 | 原因 | 处理 |
|---|---|---|
| **"第 2 周测两个模型"是跑偏（drift），本人从没定过** | 12-04 重写 README 时第 176 行写了"Jais vs Qwen3-8B"，Day 6 总结 4.1 节和 Day 7 计划照抄下来，越传越像定论 | 本人叫停、查到源头，改成 6 个模型；所有相关文档已更正，源头记进 `status.md` |
| 校验代码会把整个权重文件读进内存 | 顺手写了 `read_bytes()`，没想过文件有好几 GB | 改成分块读（每次 1 MB）。**在 Pod 上内存被吃光 = 按秒计费的时间打水漂** |
| 以为 `parallel.tsv`（压测语料）在 git bundle 里 | 没核对 `.gitignore`，而 `/data/processed/` 在里面 | 操作单第 10 步拆成"传代码 + 传数据"两趟 |
| `--launch-args "--no-enable-prefix-caching"` 报错 | Python 的参数解析库把以 `-` 开头的值当成另一个选项；值里有空格才放行 | 统一用等号粘上 `--launch-args="..."`，写进帮助文本 |
| 读 Hugging Face 的 config 时 JSON 解析失败 | `curl` 没加 `-L`，没跟随跳转，收到的是跳转页不是 JSON | 加 `-L` |
| 计划里把计费粒度写成"按毫秒" | 2.5 节的例子是凭印象写的 | 页面原话是 "billed per second"（按秒），已改 |

## 5. 这次不能说明什么

- Day 7 **没开过云机器**。RunPod 的说法都来自官方文档，带【待上云核实】的 5 条连文档都没写死。
- **预算 26–31 美元是估算**，建立在两个没实测的数上：140 GB 的下载速度、两个 27B 模型跑一轮要多久。真花多少要开机后才知道（所以充了 40）。
- **报价是 2026-12-17 查的，会变**；库存根本没查（要登录才看得到，而且每小时都在变）。
- 代码验证用的是**自己写的假服务**，不是真 vLLM。它能证明"参数记录这条路通了"，不能证明"真服务起得来、速度多少"。
- 第 1 周全程**没有一个模型跑过压测**。已有的只有 token 数和倍数（数 token 不需要显卡），速度和成本数据要等第 2 周。

## 6. 不能说的话

| 别说 | 要说 | 为什么 |
|---|---|---|
| "RunPod 支持 xxx" | "RunPod 文档写明 xxx（链接）"或"【待上云核实】" | 没实际开机 |
| "压测脚本在云上验证过了" | "在自己写的假服务上验证了环境记录这条路；真服务没跑过" | 假服务不做推理 |
| "6 个模型都测过了" | "7 个模型数过 token；6 个模型的压测在第 2 周做" | 数 token ≠ 压测 |
| "H100 每小时 4.39 美元" | "2026-12-17 查到的按需价 4.39 美元/小时，不含磁盘" | 价格会变，且分按需/竞价 |
| "自动停机已经设好了" | "操作单把它排成开机第一件事，机制本身还没验证过" | 本机验不了 |
| "现场转的 FP8 和官方 FP8 一样" | "都是 8 位权重，但缩放的做法不同（整张量 vs 每 128×128 一块），精度不能直接比" | 量化方式不同 |

## 7. 待确认和下一步

- ~~Qwen/Qwen3-8B-FP8 是否存在、分词器是否和原版一样~~ 已核实：存在、分词器一样（2.3 节）
- 【待上云核实】开机当天 H100 SXM 有没有货、在哪些机房
- 【待上云核实】RunPod 6 件事里的 5 条（2.4 节）：镜像指纹写法、拉镜像是否计费、`runpodctl` 在 vLLM 镜像里有没有、Pod 自带密钥能不能停自己和改 `stopAt`、完整 SSH
- ~~这次用不用网络卷~~ 本人定不用（2.1）
- ~~充值金额~~ 本人定 40 美元（2.3 节），开机前由本人在页面上充值
- 【待上云核实】下载 140 GB 权重的真实速度，以及两个 27B 模型跑完一轮要多久——预算 26–31 美元全建立在这两个估算上
- 【待上云核实】起真服务、用真 Docker 读镜像摘要那条路（`env_recorded_from` = `docker inspect`）第 4 步没验证，Pod 里也不走这条路
- 开机前要做但还没做：本机装 `runpodctl.exe`（操作单第 3 步）
- **下一步：** 第 2 周照 `docs/week2_cloud_runbook.md` 开机

## 8. 自测和纠正

题目已出，**还没做**。做完把答题情况和纠正记在这一节（和 Day 2–3 总结第 11 节一样的记法）。

| # | 题 | 考的是 |
|---|---|---|
| 1 | 不看文档，说出第 2 周要测哪 6 个模型，以及哪个要 `--trust-remote-code`、哪三个要现场转 FP8 | 2.6 节 |
| 2 | 为什么压测必须在 Pod 里面打 `localhost`，不能从本机连过去测？ | 2.4 节发现 2 |
| 3 | 结果文件里 `prefix_caching_disabled_flag` 要是 `false`，这批数据还能不能用？为什么？ | 2.5 节 |
| 4 | 自动停机的验证为什么排在开机后第一件事，而不是下载完模型以后？ | 第 3 节发现 3 |
| 5 | 给你 H100 SXM 4.39、H200 5.29、RTX Pro 6000 2.69，为什么选了最贵里的中间那个？ | 2.3 节 |
| 6 | 对下载的模型文件校验指纹，为什么大文件和小文件要用两种不同的算法？ | 2.7 节 |
| 7 | 有人问"你们验证过压测脚本在云上能跑吗"，怎么答才准确？ | 第 6 节 |
| 8 | 预算 26–31 美元，哪两个数是猜的？猜错了会怎样？ | 第 5 节 |
