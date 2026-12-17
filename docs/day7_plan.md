# Day 7 计划：第 1 周收尾（下）——选卡、核实 RunPod、补代码、写上云操作单（2026-12-17）

> 这份文档不需要看过前面的任何材料也能读懂。术语第一次出现时就地解释，第 1.3 节有词表可以回查。

## 0. 一句话

Day 7 是第 1 周的最后一天，**仍然不开云机器，不花钱**。目标是把第 2 周要做的事准备好：第 2 周在 RunPod（一家按使用时长出租 GPU 的云平台）上租一张数据中心显卡，把第 1 周在家用卡上练过的压测正式跑一遍。按小时付费的时候不能现场摸索，所以 Day 7 要把卡选好、把 RunPod 不确定的地方查清、把压测脚本在云上会缺的功能补上，再写一份照着做就行的**上云操作单**。

| 项 | 内容 |
|---|---|
| 总时长 | 约 2.5 小时（估算：10 + 20 + 30 + 45 + 30 + 15 = 150 分钟） |
| 产出 | `docs/week2_cloud_runbook.md`（上云操作单）、`configs/hardware_prices.json`（报价）、`scripts/02_serve_vllm.sh` 和 `scripts/run_bench.py` 的改动、`docs/day7_summary.md`（学习总结骨架） |
| 怎么算做完 | 第 11 节完成清单全部打勾 |

## 1. 背景

### 1.1 整个项目在研究什么

研究的问题是：同样的内容，用阿拉伯语让大模型读和写，比用英文贵多少？模型读写前要先把文字切成 token（最小单位，按 token 计费、按 token 计时），很多模型切阿语会切出更多 token，这叫"阿语税"。

第 1 周已经做完的：

- **Day 2–3 数 token：** 5 个模型的倍数（阿语 token ÷ 同内容英文 token）。阿语模型 Jais 1.05、ALLaM 0.96；通用模型 1.24–1.63，最高是 Qwen3-8B 1.63。出处：`results/tokenizer/summary.csv`、图 `analysis/arabic_token_tax.png`。
- **Day 4–5 压测彩排：** 在本机 RTX 5080（16 GB 显存的家用卡）上用 vLLM 跑 Jais，测了 16 种组合。这张卡同时处理超过 16 个请求后速度不再涨。出处：`docs/day5_summary.md`。
- **Day 6：** 定了范围、画了图、整理了踩坑表；定下第 2 周用 RunPod，备选 Lambda。出处：`docs/day6_summary.md`。

第 2 周要做的：在数据中心卡上，把 Jais（倍数 1.05）和 Qwen3-8B（倍数 1.63）各压测一遍，量出阿语税在真实部署卡上到底多大。5080 的数字只能说明方法可行，代表不了企业实际用的卡。

### 1.2 本次用到的东西

| 东西 | 是什么 |
|---|---|
| RunPod 网页控制台 | 选卡、看报价、建模板和网络卷的地方。Day 7 只看不下单 |
| `configs/hardware_prices.json` | 显卡报价表，现在是空的：`{"currency": "USD", "instances": []}` |
| `scripts/02_serve_vllm.ps1` | Windows 本机起 vLLM 服务的脚本：用 Docker 起一个名叫 `jais-fp8` 的容器，参数都在里面，带注释 |
| `scripts/02_serve_vllm.sh` | Linux 版起服务脚本，现在只有一行 `vllm serve`，缺参数 |
| `scripts/run_bench.py` | 压测脚本：发请求、计时、写结果 JSON，并记录运行环境 |
| `data/processed/parallel.tsv` | 压测用的阿英对照句子，1012 对。**被 `.gitignore` 排除，不在仓库里** |
| `docs/day6_summary.md` 第 5 节 | 踩坑表：11 个坑在云上会不会再遇到 |
| `docs/day4-5_summary.md` 第 9 节 | Day 4 的踩坑记录，服务起不来时按它查显存 |
| `docs/week1_plan.md` | 第 1 周总计划，第 2 节第 4 条讲 RunPod 停机和删除，第 7 节是验收表 |

### 1.3 词表

| 词 | 大白话 |
|---|---|
| RunPod | 出租 GPU 的云平台，按使用时长计费（页面写"按毫秒计费"）。租到的机器叫 **Pod** |
| Pod | RunPod 上的一台机器。它本身是一个**容器**（一个打包好的运行环境），所以里面不能再用 Docker |
| 镜像 | 打包好的软件环境。我们用 vLLM 官方镜像，版本 v0.34.0 |
| digest / `@sha256:…` | 镜像的唯一指纹。版本号可能被人换掉内容，指纹不会，写上它就锁死了版本 |
| 模板（Template） | RunPod 上保存的一套开机设置：用哪个镜像、启动参数、磁盘多大 |
| 网络卷（Network Volume） | 关机也不丢的云端硬盘，按容量每月收费，只能挂到**同一个机房**的 Pod 上 |
| 容器磁盘 | Pod 自带的临时磁盘，删掉 Pod 就没了；镜像也装在这里 |
| Stop / Terminate | Stop 是关机，显卡不收费了，但磁盘还收费；Terminate 是删除，才彻底停止收费 |
| `runpodctl` | RunPod 的命令行工具，可以在 Pod 里让它自己停机 |
| `git bundle` | 把整个 git 仓库（含提交记录）打成一个文件，传到别处后能还原成仓库 |
| vLLM | 开源的大模型推理服务软件 |
| 压测 | 同时发很多请求，测速度和能承受多少负载 |
| 并发 | 同时"在路上"的请求个数 |
| 拐点 | 并发再加、总速度也不再涨的那个点 |
| KV 缓存 | 显存里给每个请求存"已经读过的内容"的地方；越大，能同时处理的请求越多 |
| FP8 | 每个数用 8 位存的省显存格式。Jais 用的就是 FP8 版本，需要显卡硬件支持 |
| 前缀缓存 | vLLM 的一个加速功能：开头相同的请求复用之前的计算。压测要关掉，否则数字虚高 |
| A 组 / B 组 | A 组：英文、阿语都写 256 个 token，比每个 token 的速度。B 组：阿语按倍数写"和英文同样多的内容"，比成本 |
| 冒烟测试 | 只发几个请求，确认服务能用、结果能写出来，不看数字好坏 |

## 2. 要做的事，逐项展开

### 2.1 已经定下的决定（2026-12-17 本人确认）

| # | 决定 | 为什么 |
|---|---|---|
| 1 | **卡：优先 H100 SXM，没货用 H200** | H100 是最常见的部署卡，结论好讲、好比较。H200 显存读写更快，测出来偏乐观，用它要在结论里写明。RTX PRO 6000 便宜（2.69 美元/小时，2026-12-16 截图）但不是主流部署卡 |
| 2 | **并发：1、8、16、32 照旧，再加 64、128；服务端同时处理上限 `--max-num-seqs` 从 32 调到 128** | 80 GB 以上的卡显存大，只测到 32 很可能看不到拐点。前 4 档和 5080 一样，两边能直接对比 |
| 3 | **代码用 `git bundle` 传上去** | 不用在云机器上登录 GitHub，账号凭证不留在云上；脚本还能照常记下代码提交号。压测数据单独传 |
| 4 | **预算约 11 美元，充值 25 美元**【估算】 | 每个模型：启动约 6 分钟 + 冒烟 + 6 档正式测试，约 30–40 分钟；两个模型 60–80 分钟；加上下载、自动停机测试和来回操作，按 2 小时算。H100 的价格还没查，先用已知的 H200 价格 5.29 美元/小时（2026-12-16 截图）估：2 × 5.29 ≈ 10.6 美元；第 4 节查到实价后重算。充值由本人在页面上操作 |

### 2.2 Qwen3-8B 用 FP8 版本（2026-12-17 本人定）

Jais 用的是 FP8 版本（`IFM/Jais-3-7B-FP8`）。Qwen3-8B 如果用原版 BF16（每个数 2 字节），两边速度差异里会混进"精度不同"这个因素，不全是阿语税。所以 Qwen 也用官方 FP8 版 `Qwen/Qwen3-8B-FP8`。

前提要在第 4 节核实：这个仓库存在，并且它的 `tokenizer.json` 和原版 `Qwen/Qwen3-8B` 完全一样（对 sha256）。一样，倍数 1.63 才能照用；不一样，就要用它的分词器重新数一遍 token（`scripts/01_tokenizer_audit.py`）。

### 2.3 RunPod 要核实的 6 件事

每件都要找到 RunPod 官方文档的出处，把链接写进操作单。查不到的标【待上云核实】，第 2 周开机时第一时间确认。

| # | 问题 | 为什么重要 | 查不到时的退路 |
|---|---|---|---|
| 1 | 模板的镜像栏能不能写 `vllm/vllm-openai:v0.34.0@sha256:…` | 不锁指纹，云上和本机跑的可能不是同一个 vLLM | 只写 `:v0.34.0`，开机后用 `/version` 接口和日志核对版本 |
| 2 | 只带 CPU 的便宜 Pod 能不能挂网络卷 | 想用便宜机器先下模型，不让 H200 空转 | 用最便宜的 GPU Pod 下载 |
| 3 | 拉镜像那段时间算不算钱 | 镜像解压后约 36.3 GB，拉的时间可能比下模型还长 | 按"算钱"做预算 |
| 4 | 能不能进 Pod 开终端；自己的镜像里有没有 `runpodctl`；Pod 里有没有可用的 API 凭证 | 压测脚本要在 Pod 里跑；自动停机靠 `runpodctl`，而它要有 API 凭证（相当于账号的钥匙）才能停掉自己的 Pod | 把启动命令改成 `sleep infinity`（机器开着，但先不起服务），进终端后手动起服务；自动停机改用控制台设置（如果有） |
| 5 | 网络卷单价；哪些机房有 H100 / H200 | 网络卷和 Pod 必须在同一机房 | 选库存最多的机房 |
| 6 | 文件怎么传进传出（`runpodctl send/receive`、SSH 等） | 代码、数据要传上去，结果要拷回来 | 结果先存网络卷，再开便宜 Pod 拷 |

### 2.4 要补的代码

| 文件 | 改什么 | 为什么 |
|---|---|---|
| `scripts/run_bench.py` | 加两个可选参数 `--image`、`--launch-args`：没给 `--container` 时，用它们记录镜像和启动参数，并照样写出 `prefix_caching_disabled_flag` 字段（`true` 表示前缀缓存已关） | 现在这几项靠 `docker inspect` 读（第 349–357 行）。Pod 里没有 Docker，会全部记成空，结果文件就少了关键的可复现信息 |
| `scripts/02_serve_vllm.sh` | 补上 `.ps1` 里的参数：`--max-model-len 4096`、`--max-num-seqs 128`、`--no-enable-prefix-caching`；`--trust-remote-code` 只在 Jais 时加 | 照现在的写法起服务，前缀缓存是开着的 |

**KV 缓存在云上不再手动指定**，用 vLLM 默认的显存比例（默认 0.92），把日志里的"KV 缓存能存多少 token"记进结果。5080 上手动给 1.4 GiB 是因为桌面占显存、卡太小；云上整张卡归自己用，用默认值更接近真实部署。

### 2.5 报价表的格式

`configs/hardware_prices.json` 的 `instances` 每张卡一行：

| 字段 | 例子 | 说明 |
|---|---|---|
| `provider` | `"runpod"` | 平台 |
| `gpu` | `"H200 SXM"` | 页面上的卡名 |
| `vram_gb` | `141` | 显存 |
| `usd_per_hour` | `5.29` | 按需价格，不含磁盘 |
| `billing` | `"per millisecond"` | 计费粒度，抄页面原话 |
| `quoted_at` | `"2026-12-17"` | 查价日期，价格会变 |
| `source` | `"RunPod console, Deploy a Pod"` | 出处 |

至少记 H100 SXM、H200 SXM、RTX PRO 6000 三行。

## 3. 第一步：准备（10 分钟）

**为什么：** 操作单要把已知的坑都写进去，先把材料摆齐。

**做法：**

1. 读 `docs/day6_summary.md` 第 5 节：11 个坑里"会遇到"的 2、3、10、11 条，以及"待上云核实"的 4、7、9 条（第 11 条里 Qwen 要不要 `--trust-remote-code` 也待核实）。
2. 读 `docs/week1_plan.md` 第 2 节第 4 条：自动停机的写法。
3. 用 summary-brief（项目里写阶段总结的固定流程）建 `docs/day7_summary.md` 骨架，后面每步的结论直接填进去。

**过关：** 能说出这几条各自要在操作单哪一步处理；总结骨架已建好。

## 4. 第二步：选卡、记报价（20 分钟）

**为什么：** 卡定了，预算、机房、网络卷才能定。

**做法：**

1. 打开 RunPod 控制台 → Pods → Deploy a Pod，**只看不点 Deploy**。在 GPU 列表里找 H100 SXM、H200 SXM、RTX PRO 6000，记下价格、显存、计费粒度。H100 不在第一屏的话，用搜索框搜 "H100"。
2. 在 Hugging Face 上查 `Qwen/Qwen3-8B-FP8` 是否存在；存在的话，记下它的 revision（版本号），并对比它的 `tokenizer.json` 和 `Qwen/Qwen3-8B` 的是否完全一样（对 sha256）。
3. 按 2.5 节的格式填进 `configs/hardware_prices.json`，按 2.1 决定 1 选卡。

**过关：** 报价表至少 3 行、每行有日期和出处；选定的卡和理由写进 `docs/day7_summary.md`；Qwen FP8 的结论写下来（能用 / 不能用及原因）。

**出错：** H100 当天显示没货 → 记"无货"和时间，按决定 1 改用 H200。

## 5. 第三步：核实 RunPod 的 6 件事（30 分钟）

**为什么：** 这 6 件事任何一件弄错，第 2 周都可能边付费边返工。

**做法：** 按 2.3 节逐条查 RunPod 官方文档（docs.runpod.io），每条记下：结论、文档链接、查到的原话要点。

**过关：** 6 条都有"已核实 + 链接"或"【待上云核实】+ 退路"。

## 6. 第四步：补代码，本机验证（45 分钟）

**为什么：** 云上跑压测时发现结果文件少了信息，就只能重跑。在本机先验证，不花钱。

**做法：** 按 2.4 节改两个文件。然后：

```powershell
bash -n scripts/02_serve_vllm.sh
.venv\Scripts\python.exe scripts\run_bench.py --help
```

- 第一条：只检查 `.sh` 的语法，不执行
- 第二条：确认两个新参数出现在帮助里

再用本机 5080 做一次真实验证（要起服务，约 6 分钟；起之前关掉占显卡的程序）：

```powershell
powershell -File scripts\02_serve_vllm.ps1
.venv\Scripts\python.exe scripts\run_bench.py IFM/Jais-3-7B-FP8 --tokenizer "F:\HFSandbox\Models\Jais-3-7B-FP8" --revision 93f9b223e097ffa344e9dfb83b794dd212c3a55b --ar-ratio 1.0482 --groups A --concurrency 1 --requests 2 --warmup 0 --image "vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1" --launch-args "--no-enable-prefix-caching --max-num-seqs 32"
docker rm -f jais-fp8
```

- 第一条：起服务（容器名 `jais-fp8`）
- 第二条：故意**不给** `--container`，只给新参数，模拟 Pod 里没有 Docker 的情况；只跑 A 组、并发 1、每种语言 2 个请求。`--ar-ratio 1.0482` 是 Jais 倍数的四位小数（1.05 是它四舍五入后的值）；`--launch-args` 填本机服务实际用的参数，所以是 32（5080 显存小），不是云上要用的 128
- 第三条：停服务、释放显存

**过关：** 新生成的 `results/dryrun_5080/bench-….json` 里，`image`、`launch_args` 有值，`prefix_caching_disabled_flag` 是 `true`；这一步只改了这两个脚本。

**出错：** 服务起不来 → 按 `docs/day4-5_summary.md` 第 9 节查显存；本机验证实在跑不通 → 至少保证 `--help` 和语法检查通过，真实验证挪到第 2 周开机后第一件事（会多花几分钟钱）。

## 7. 第五步：写上云操作单（30 分钟）

**为什么：** 第 2 周照着做，每一步都知道做什么、看到什么算对、错了怎么办。

**做法：** 写 `docs/week2_cloud_runbook.md`，结构如下，每一步都写"命令 / 过关 / 出错"：

| 段 | 步骤 | 花不花钱 |
|---|---|---|
| A 开机前 | 1 开 MFA（多重登录验证）2 本人充值 3 建网络卷（选有目标卡的机房，约 60 GB：Jais 11.1 GB + Qwen 约 9–16 GB + 余量）4 建自定义模板（锁指纹的镜像、启动参数、容器磁盘留够 36.3 GB 以上）5 开便宜 Pod 下载两个模型（按 revision 整仓下载，对 sha256），然后删掉 6 在本机 `git bundle` 打包代码，连同 `parallel.tsv` 一起传上去 | 只有网络卷和便宜 Pod 的钱 |
| B 开目标卡 | 7 开 Pod（同机房、挂网络卷）8 **第一件事**：2 分钟自动停机验证，再设正式的 4 小时自动停机 9 `nvidia-smi` 看显存 10 起 Jais 服务，日志里记 KV token 数，冒烟测试 11 正式矩阵：先跑 1–32 档（每档 64 个请求，和 5080 一样），再跑 64、128 档（每档 256 个请求：并发 128 时只发 64 个连一轮都填不满）12 换 Qwen3-8B 重复 10–11 13 结果拷回本地并打开核对 | 按小时计费 |
| C 收尾 | 14 **Terminate** Pod，不是 Stop 15 Pods 页面为空、Billing 没有在跑的项目 16 决定网络卷删不删 | — |

**过关：** 16 步每步有命令和过关标准；Day 6 踩坑表里"会遇到"的 4 条都对应到了具体步骤；第 5 节核实不了的都标了【待上云核实】。

## 8. 检查结果

各步的过关标准见第 3–7 节，这里只列跨步骤的检查：

| # | 看什么 | 过关标准 | 不过的话 |
|---|---|---|---|
| 1 | 报价表格式 | `python -m json.tool configs\hardware_prices.json` 不报错 | 修 JSON 格式 |
| 2 | **代码在无 Docker 的情况下仍能记全环境信息**（最重要） | 第 6 节过关 | 回第 6 节 |
| 3 | 预算 | 按选定的卡和实价重算，写进操作单开头，标【估算】 | 重算 |

## 9. 写回文档、收尾（15 分钟）

| 文件 | 是什么 | 改什么 |
|---|---|---|
| `docs/week1_plan.md` | 第 1 周总计划 | 它第 6 节里"写操作单"那项、第 7 节验收表打勾（"自动停机用 2 分钟验证过"留到第 2 周） |
| `README.md` | 项目首页说明 | 路线图 "Token-ratio chart … and a cloud runbook" 打勾 |
| `docs/day7_summary.md` | Day 7 学习总结 | 补齐第 3 节建的骨架：选卡理由、6 件事结论、代码改动 |
| `status.md` | 进度流水账 | 记一条 Day 7 完成 |

然后提交，把 `week1` 合并回 `main` 并推送：

```powershell
git add -A
git commit -m "Day 7: GPU quotes, RunPod checks, cloud runbook, bench metadata without Docker"
git switch main
git merge --no-ff week1
git push origin main week1
```

依次是：加入所有改动、提交、切到 `main`、把 `week1` 合并进来（`--no-ff` 保留一个合并记录）、两个分支都推到 GitHub。过关：`git status` 干净，`main` 和 `origin/main` 一致。

## 10. 别这么说

| 别说 | 要说 | 为什么 |
|---|---|---|
| "RunPod 支持 xxx" | "RunPod 文档写明 xxx（链接）"或"【待上云核实】" | Day 7 只查文档，没实际开机 |

## 11. 完成清单

- [ ] 第 3 节：读完材料，总结骨架已建
- [ ] 第 4 节：报价表至少 3 行；卡已选定；Qwen FP8 仓库和分词器已核实（2.2 节）
- [ ] 第 5 节：6 件事都有结论或退路
- [ ] 第 6 节：两个文件改完，语法和 `--help` 通过，本机无 Docker 参数验证通过
- [ ] 第 7 节：`docs/week2_cloud_runbook.md` 16 步写完
- [ ] 第 8 节：3 项检查都过
- [ ] 第 9 节：文档打勾、总结补齐、`status.md` 记录；`week1` 合并回 `main` 并推送
