# 进度

## 2026-11-26 Day 4

### 已完成
- **模型文件已核对。** `Z:\sata11-19910220070\Model\jais 7b fp8` 里的 `model.safetensors`、`config.json`、`chat_template.jinja`、`tokenizer.json` 4 个文件，sha256 全部和 `IFM/Jais-3-7B-FP8` 的 `93f9b223e097ffa344e9dfb83b794dd212c3a55b` 版一致。
- **分词器和原版完全相同**（`tokenizer.json` sha256 `838d767b…`，和 `inception42/Jais-3-7B` 一样），所以 B 组可以用 1.0482 这个倍数。阿语输出 = round(256 × 1.0482) = 268 个 token。
- **`scripts/run_bench.py` 已升级**，week1_plan 5.3 列的 5 项都补上了：
  - 同内容输入：连续的 FLORES 句子拼成一个块，英文凑够 512 token（可调），阿语用同样的句子
  - A/B 两组：B 组阿语输出 = 256 × `--ar-ratio`
  - 流式请求：TTFT、TPOT、端到端延迟，各给 P50/P90/P99
  - 输入吞吐、输出吞吐分开算；goodput 分两版（同一个 TPOT 上限，以及按内容折算的 50 ÷ 倍数）；同时对比 `/metrics` 计数器的前后差值
  - 环境信息：显卡、驱动、CUDA、vLLM 版本，以及镜像、启动参数、前缀缓存是否关闭、前缀缓存命中数、仓库 commit
  - 一条命令跑完整个矩阵（`--groups A B --concurrency 1 8 16 32`）
- **用假服务器自测通过。** 服务端计数器和客户端统计逐项对上；B 组阿语输出确实是 268；前缀缓存命中为 0。

### 发现的问题
- **下载的文件夹缺 3 个文件**：`configuration_k2_horizon.py`、`modeling_k2_horizon.py`、`generation_config.json`。config.json 的 `auto_map` 指向前两个，vLLM 官方启动命令带 `--trust-remote-code`，缺了很可能起不来。
- **Z: 是 rclone 挂的网盘**（FUSE-rclone），Docker 不一定能挂载，读 11 GB 也慢。建议复制到本地 F 盘再挂进容器。
- vLLM 官方 Jais-3-7B 启动参数还要加 `--chat-template-content-format string --reasoning-parser k2_horizon`；官方说明里 `reasoning_effort: "low"` 关闭思考。压测走 `/v1/completions` 并发送 token ID，不经过对话模板，所以思考模式不影响压测。
- 同内容拼块后，阿语/英文的输入 token 比是 1.037，比逐句统计的 1.048 略低（拼接时句子边界少了）。这不影响 B 组，B 组用的是 1.0482。

### 模型文件已补齐（同日）
- 本地副本：`F:\HFSandbox\Models\Jais-3-7B-FP8`，网盘副本：`Z:\sata11-19910220070\Model\jais 7b fp8`，两边都是同样 8 个文件
- 8 个文件逐个对过官方 93f9b22 版：大文件对 sha256，小文件对 git 指纹，两边全部一致
- 坑：`tokenizer.json` 在 Hub 上按大文件存，git 指纹是"指针文件"的，要对 sha256（`838d767b…`）
- 通读了 `modeling_k2_horizon.py`、`configuration_k2_horizon.py`：只引用了 torch/transformers，没有联网、执行命令、读写文件或动态执行代码，可以开 `--trust-remote-code`
- `generation_config.json` 的结束符有两个（1 和 250019）；压测用 ignore_eos，不受影响

### 服务起来了，冒烟测试通过（同日）
- 镜像：`vllm/vllm-openai:v0.34.0@sha256:20fdb089…`（K2-Horizon 从 v0.30.0 起原生支持；解压后在 E 盘占 36.3 GB）
- 启动：`powershell -File scripts\02_serve_vllm.ps1`（容器名 jais-fp8；`docker logs -f jais-fp8` 看日志，`docker rm -f jais-fp8` 停）
- 结果：`results/dryrun_5080/bench-20261126T082417Z.json`。A 组并发 1，每种语言 5 个请求：TTFT 约 37–61 ms，TPOT 11.4 ms，约 87 tok/s；服务端和客户端计数完全对上；前缀缓存命中 0；环境元数据齐全

**踩坑记录（写操作单用）**
1. PowerShell 5.1 读无 BOM 的 UTF-8 脚本，中文注释变乱码 → 解析报错。`.ps1` 要存成带 BOM 的 UTF-8
2. 显存不够，失败 4 次才起来。实测显存账（GiB）：权重+基础开销 10.52，运算峰值 1.99，CUDA 图 0.16；启动时空闲 14.5/15.89
   - 默认 `max_num_seqs=256` 运算峰值太大 → 改成 32（压测最高并发就是 32）
   - `--gpu-memory-utilization` 0.78、0.85 都失败 → 改用 `--kv-cache-memory` 直接给 1.4 GiB
   - 只给 kv-cache-memory 时，启动检查仍按默认 0.92 要求空闲显存 → 同时传 `--gpu-memory-utilization 0.85`
3. 最终 KV 缓存 10,176 token（公式估 10,190，对得上）；每请求约 800 token，能同时完整装下约 12 个请求。并发 16、32 会排队，这正是要量的拐点
4. 桌面占显存 1.7–3.3 GB 会波动；起服务前关掉占显卡的程序更稳

### 下一步
1. ~~补齐 3 个文件，复制到本地盘~~ 已完成
2. ~~起服务、冒烟测试~~ 已完成
3. Day 5 正式矩阵（预计 20–30 分钟，待实测）：
   ```powershell
   .venv\Scripts\python.exe scripts\run_bench.py IFM/Jais-3-7B-FP8 --tokenizer "F:\HFSandbox\Models\Jais-3-7B-FP8" --revision 93f9b223e097ffa344e9dfb83b794dd212c3a55b --ar-ratio 1.0482 --container jais-fp8
   ```
4. 检查结果：找排队拐点，看阿语两种 goodput 口径
5. 注意：`repo_dirty=True`，因为脚本还没 commit；正式跑之前先 commit，结果才能对上代码版本

### 当前状态（2026-11-26 收工）
- 服务已停（容器已删除，显存已释放）。下次用 `powershell -File scripts\02_serve_vllm.ps1` 重新起，大约 4 分钟
- **还没 commit。** 仓库里除了初始骨架，其余都是未跟踪文件，共 64 个。commit 前要先定：`.idea/`（IDE 配置）、`.ua/`（知识图谱缓存，含 `.trash-*`）、`.claude/settings.json` 要不要进库。建议前两个加进 .gitignore
- 正式矩阵没跑

### 暂停 Day 5，先把 Day 4 弄懂（同日）
- 本人反馈"Day 4 都没搞明白"，Day 5 暂停。先按 `docs/day4-5_summary.md` 第 8 节练习和第 11 节自测过理解关
- 已做：`.gitignore` 加了 `.idea/`、`.ua/`、`.claude/settings.local.json`
- 改了一半：`run_bench.py` 加了排队/抢占/KV 占用抽样（`GaugeSampler`、`preemptions` 计数器）。**能编译，没测过**，指标名也没对真服务核对。跑 Day 5 前要先用假服务器和真服务各测一次
- 还没 commit
- 2026-11-27：讲透了注意力（Q/K/V、头、GQA、加回）。12 步流程写进 `docs/day4-5_summary.md` 新增的 4.1 节，行号已对照 `modeling_k2_horizon.py` 核对
- 2026-11-30：复习通过（KV 公式、Q/K/V 各在哪步用、显存翻倍题）。新讲并补进总结：1.1 全景图、4.2 查找表和 token 编号、5.1 144 KiB 的意义和 MiB/MB、5.2 权重和 lm_head 取舍、第 6 节前缀缓存、第 13 节推荐视频。还剩第 11 节自测 1、4、6、7 题，以及第 8 节练习
- 2026-12-03：第 11 节自测 1、4、6 题做完并纠正（易错：10,176 是 token 个数不是字节；13 是并发请求数不是用户数；Day 4 只跑了 A 组并发 1）；第 7 题讲解了解决过程。另讲了数据格式（FP32/BF16/FP8/INT4/FP4）、内容难度不影响每 token 计算量。第 8 节练习跳过。**Day 4 理解关结束，准备进 Day 5**
- 2026-12-03：`docs/day4-5_summary.md` 里卡过的问题都标了【卡过】，新增第 14 节（索引 + 数据格式、实验和 A/B 组、内容难度、用户数和并发数、停止条件、自测 1/4/6/7 参考答案）；顺手把"能同时接多少人"改成"多少个请求"
- 注意：之前测 run_bench 用的假服务器脚本在临时目录，已经没了

### Day 5 计划已细化（2026-12-03）
- 写了 `docs/day5_plan.md`：跑前预测 → 准备（commit、起服务、用真服务核对指标名）→ 正式矩阵 → 7 项检查 → 写回文档，第 6 节是完成标准
- 决定：不重建假服务器，直接用真服务核对新加的抽样代码
- 待本人定：`.claude/*.json` 进不进库、commit 粒度、push 时机（计划 2.1 节有建议）
- 下一步：本人确认计划 → 做一个"开始一件新事"的 skill（用这份计划的结构当框架）
- 2026-12-04：按本人要求重写成"不看前文也能读懂"：加背景和词表；16 种组合逐行列出；A/B 组、四档并发为什么这么选都写明；每条命令解释参数和过关标准；新增检查项"A/B 组英文是同一件事测两遍，用来量误差"

- 2026-12-04：Day 5 第 3 节"跑前预测"做完：并发 8/16/32 的预测表 + 第一次答案和纠正都记进 `docs/day5_plan.md` 3.1、3.2 节（易错：读提问是一次读完不是逐个 token；排队 = 已发到服务器但进不去；TTFT 比 TPOT 涨得猛）。下一步：计划第 4 节，先定 commit 的 3 件事
- 2026-12-04：**已 commit**（计划 4.1 节完成）。新建分支 `week1`，提交 `1e51923`，36 个文件；提交前扫过没有密钥和个人信息。还没 push，按计划 Day 5 跑完一起推，到时再合并回 main。下一步：计划 4.2 起服务
- 2026-12-04：起服务前显存不够（别的程序占 3.9 GiB，上限约 1.9 GiB：服务要 14.07，卡共 15.92）。处理：atow worker 已不在运行（占 1.3 GB）；远程桌面改用 CPU 渲染（注册表 `HKLM\SOFTWARE\Policies\Microsoft\Windows NT\Terminal Services` 的 `bEnumerateHWBeforeSW=0`，改回用 `reg delete` 删掉这个值）。**要注销重连才生效**，重连后先量显存再起服务
- 2026-12-04：重连后其他程序只占 406 MiB。**服务已起**（12:02–12:08，约 6 分钟，比 Day 4 多出 FlashInfer 调优这一步）：模型 10.47 GiB，KV 缓存 10,176 token，和 Day 4 一致；`/v1/models` 正常。计划 4.3 第一步通过：7 个必需的状态名称都在，KV 占用用的是新名字 `kv_cache_usage_perc`（旧名 `gpu_cache_usage_perc` 没有，脚本两个都会试，不用改代码）。日志里 `[Flashinfer]: Error querying CC state: Not Supported` 无害（家用卡不支持机密计算查询）。下一步：4.3 第二步，并发 16 小测
- 2026-12-04：**4.3 第二步通过**（本人自己跑的，`results/dryrun_5080/bench-20261204T080847Z.json`，A 组并发 16，每种语言 16 个请求）：`repo_dirty=False`、commit `1e51923`、前缀缓存命中 0、服务端和脚本 token 数完全对上、抽样 12–13 次全部有值。
  - 发现：vLLM 先把 16 个全收进去（跑≤16），KV 用满（98.7%/100%）后**抢占 4 个**（排队≤4 就是这 4 个被踢回去的）。所以拐点表现为抢占，不是一开始排队；第 3 节预测的"并发 16 TTFT P99 约 3.6 秒"不成立，实测 P99 约 430–470 ms
  - TTFT 呈阶梯：45 / 143×3 / 243×4 / 342×4 / 428×4 ms。推断：每步最多处理 2048 个提问 token（日志里编译和调优都按 2048），约 4 段提问一步，每步约 100 ms（推断，待核对 vLLM 参数）
  - TPOT P50 14.0 ms（和假设的 14 ms 一致），P99 约 22 ms（被抢占的请求重算拖慢）；输出吞吐约 660 tok/s，是并发 1 的约 7.6 倍；goodput 16/16
  - 下一步：正式矩阵（第 5 节）
- 2026-12-04：做了全局 skill `plan-brief`（开始新阶段时先给骨架、再写冷读也能懂的计划），装了 `writing-for-agents`
- 2026-12-04：**正式矩阵跑完**（12:12–12:30，`results/dryrun_5080/bench-20261204T083033Z.json`），第 6 节 8 项检查全过。拐点在并发 16：抢占 16–18 次，输出吞吐封顶约 880 tok/s，并发 32 吞吐不涨、TTFT P50 涨到约 4.1 秒、达标率 26.6%（=17/64）。预测错的主要一条：同时在跑的是 16–17 个不是 13 个（vLLM 按提问能否装下放行，装满后靠抢占腾位置）。A/B 组阿语差 4.4–4.8%，重复测误差约 0.2%，所以是真差别。还没写回文档（第 7 节）
- 2026-12-04：**KV 加大对照实验（不算正式测量）**：KV 1.4 → 2.5 GiB（10,176 → 18,176 token），其他程序占 564 MiB，服务占专用显存约 14.5 GB，共享显存 249 MiB 不变、没溢出。结果在 `results/experiments/`（已加进 `.gitignore`）。冒烟（并发 1）无变化，TPOT 11.5 ms；并发 16 抢占 16→0、吞吐 884→1068 tok/s（+21%）、TTFT P99 2.5 s→0.42 s、TPOT P99 25→14.6 ms；并发 32 吞吐 883→1252（+42%）、TTFT P50 4.1 s→0.52 s、达标率 27%→86%，但 TPOT P50 14→17.2 ms（一批 30 个更慢）、仍抢占 17 次
- 2026-12-04：**继续榨 KV**：3.8 GiB（27,648 token）**溢出到共享内存**（专用显存顶在约 15.3 GB 不再涨，共享 249→760 MiB），并发 16 TPOT 13.9→18.6 ms、吞吐 1068→790，反而变慢。3.1 GiB（22,528 token）不溢出（专用 15.1 GB、共享 249 MiB），并发 32 吞吐 1334 tok/s（比 2.5 GiB 高约 6%）、达标率 100%、TTFT P99 872 ms、抢占 10 次；并发 16 和 2.5 GiB 差不多。**结论：这台机器 KV 最佳约 3.1 GiB**，教训：Windows 显存装不下不报错、悄悄挪到内存里变慢，要盯共享显存。正式结果仍以 1.4 GiB 那次为准
- 2026-12-04：**Day 5 收尾**：写回文档（按本人要求分开）：新建 `docs/day5_summary.md`（Day 5 学习总结，16 种组合全表、拐点、预测对照、阿语税）；`docs/day4-5_summary.md` 改为 Day 4 文档，3.3 节留结论加链接，新增 3.4 节 KV 对照实验，补练习 2 答案、坑表、不能说的话；`docs/week1_plan.md` 5.3 ⑤ 和第 7 节压测项打勾；`docs/day5_plan.md` 完成清单全勾。**服务已停**（`docker rm -f jais-fp8`，显存回到 432 MiB）。下一步：commit，push `week1` 并合并回 main；然后 Day 6–7（画图、写上云操作单）

### 本地对话页（同日加）
- 起服务：`powershell -File scripts\02_serve_vllm.ps1 -Chat`（多加 `--reasoning-parser k2_horizon --chat-template-content-format string`）
- 起页面：`.venv\Scripts\python.exe tools\chat\serve.py`，浏览器打开 http://127.0.0.1:8090
- 为什么要 serve.py：vLLM 0.34 默认不发跨域（CORS）头，浏览器不让 8090 端口的页面直接访问 8000。serve.py 同时提供页面、转发 /v1
- 实测：首字约 200 ms，约 89 token/秒
  - 阿语问答正确流畅："عاصمة دولة الإمارات العربية المتحدة هي مدينة أبوظبي"
  - 思考模式下先用英文推理，再用阿语回答
  - **中文回答会乱码**，夹着阿语、俄语片段：Jais 只训练了阿语和英文，这是模型能力，不是页面问题
- 正式压测前要用不带 `-Chat` 的命令重启服务，启动参数要和冒烟测试保持一致
3. 冒烟测试：
   ```powershell
   .venv\Scripts\python.exe scripts\run_bench.py IFM/Jais-3-7B-FP8 --tokenizer "<本地模型目录>" --revision 93f9b223e097ffa344e9dfb83b794dd212c3a55b --ar-ratio 1.0482 --groups A --concurrency 1 --requests 5 --warmup 1 --container <容器名>
   ```
4. 冒烟测试通过后跑正式矩阵（Day 5）
- 2026-12-04：README 重写成英文作品展示版（TL;DR 4 条发现、方法和设计理由、结果表、预测错在哪、局限、路线图、10 个徽章、流程图），数字标明是 5080 彩排初步结果；新增 MIT 许可证（版权人 Montana，只管自己写的代码和文档）
- 2026-12-04：Day 5 自测 6 题（本人答）：1、5 基本对，2、4 对一半，3 关键误解（抢占不是"抢空位"；13 对 17 与释放显存无关），6 要重练。答案和纠正记进 `docs/day5_summary.md` 第 13 节；过一两天换问法重考第 3、6 题
- 2026-12-04：第 3 题换问法重考：(a) 对，(b) 说反（被抢占的是 TPOT 变大），(c) 错（按最长预留就不会抢占）。补文档：`docs/day5_summary.md` 新增 9.1"抢占到底怎么发生的"（拼桌比方、小例子、Day 5 推算、代价、两种策略）和 13.1 重考记录；`docs/day4-5_summary.md` 新增 14.8"KV 缓存再梳理"（是什么、哪来的、为什么能缓存、输入 token 成本、1,000 token 检验题）并加进 14.1 索引。第 6 题换问法还没答
- 2026-12-04：第 6 题换问法重考（迪拜公司 200 名员工，一张 5080 够不够）：答"不够，最多 16 个并发"，错两处（员工数当并发数；16 只是 KV 1.4 GiB 时的上限）。换算示例（使用量为假设）、会变差的情况、参考答法记进 `docs/day5_summary.md` 13.2 节；下次再换问法考第 6 题
- 2026-12-05：Day 5 综合复习（4 道选择 + 3 道论述）：选择 3.5/4（Q4 误选"vLLM 报显存不足"，Windows 上其实不报错）；论述 1 把带宽和 KV 的作用对调了，论述 2 基本对，论述 3 只算到 10,176 token、(b) 没答。记进 `docs/day5_summary.md` 13.3 节
- 2026-12-05：答疑"模型只会写下一个 token，工具调用怎么来的"和"思维链、ReAct、Plan 模式什么关系"，记进 `docs/day4-5_summary.md` 14.9、14.10 节并加进 14.1 索引；用 Jais 官方模板实际渲染了一段带工具的对话（320 → 362 token）。顺手更正：思考模式"约 5.7 倍"只是 Day 4 练习 5 的预期值，没有实测数据，两份总结里都改标【待实测】

## 2026-12-09 Day 6

- 梳理了第 1 周 Day 1–5 的完成情况；本人确认 7 个范围决定：去掉 Llama（官方不支持阿语）、埃及方言留作对照、海湾图移出第 1 周、自动停机验证放到第 2 周开机第一步、校准本周不做、收尾拆成 Day 6/Day 7、显卡 Day 7 查价后定（H100 或 L40S）
- 写了 `docs/day6_plan.md`（Day 6 计划：定范围 → 画图 → 30 秒讲图 → 踩坑表 → 写回）和 `docs/day6_summary.md`（学习总结骨架，【待填】处做完后填）
- 下一步：按计划第 3 节改文档。还没 commit
- 2026-12-09：Day 6 第 1 步（定范围）完成：`week1_plan.md`、`configs/models.json`、`README.md` 按 7 个决定改完，Llama 已从模型清单删掉；两条 `git grep` 检查通过。总结 2.2 节已填。下一步：第 2 步画图。还没 commit
- 2026-12-09：Day 6 第 2 步（画图）完成：新脚本 `analysis/plot_token_tax.py`，图 `analysis/arabic_token_tax.png`，10 个数和 summary.csv 一致；旧脚本 `plot_tokenizer.py` 已删（git rm），`week1_plan.md`、`day2-3_summary.md` 里的引用都改了，验收表"对比图"打勾。下一步：第 3 步 30 秒讲图。还没 commit
- 2026-12-09：Day 6 第 3 步（30 秒讲图）做了第一次：语料前提和阿语模型/Qwen3-8B 对比讲对了；漏了通用模型范围、"不能说明"和"下一步"，"两种阿语几乎相同"说过头。原话、纠正、参考答法记进 `docs/day6_summary.md` 4.1–4.3。下一步：重讲一次或进第 4 步踩坑表
- 2026-12-09：30 秒讲图重讲一次（第 2 次）：两类模型数字和范围、"不能说明"都讲到了；剩下 Jais 口误成 10.5、方言没差异的漏了 Jais、"下一步"仍没讲。记进 `docs/day6_summary.md` 4.3
- 2026-12-09：Day 6 第 4 步（踩坑表）完成：11 条里会遇到 4 条（2 并发上限、3 KV 大小要重定、10 大文件对 sha256、11 整仓下载），7 条是 Windows/桌面特有；待上云核实 4 条。另记了 2 个云上新风险（镜像 36.3 GB 占盘、启动约 6 分钟也计费）。表在 `docs/day6_summary.md` 第 5 节。下一步：第 5 步提交
- 2026-12-09：Day 6 完成清单全勾，已提交并推送 `week1`。合并回 main 放到 Day 7
- 2026-12-09：Q/K/V 换问法复习 1–4 题：2、3、4 对；1 题漏了"新 token 自己也参与打分"（应为 501 个分数，自己的 K 是刚算的）。记进 `docs/day4-5_summary.md` 14.11；第 5 题待答
- 2026-12-09：Q/K/V 第 5 题：主线对（Q 不同 → 打分、比例不同），结尾"每层累积才拉开"跑偏，差别同一层就有。5 题对 3 题半，已记进 `docs/day4-5_summary.md` 14.11。改动未 commit
- 2026-12-09：按本人要求，Q/K/V 复习记录从 `day6_summary.md` 挪到首次讲 Q/K/V 的 `docs/day4-5_summary.md`（新增 14.11，14.1 索引加 2 行）；Day 6 总结只留一句指引
- 2026-12-16：本人定第 2 周用 **RunPod**（备选 Lambda）。不用平台自带的 vLLM 模板（版本不明），自建模板，镜像填本机锁定的 `vllm/vllm-openai:v0.34.0@sha256:20fdb089…`；镜像栏能否填 @sha256 写法【待核实】。记进 `docs/day6_summary.md` 2.2。下一步：Day 7 选显卡、查报价、写操作单
- 2026-12-17：写了 `docs/day7_plan.md`（Day 7：选卡记报价 → 核实 RunPod 6 件事 → 补 run_bench/serve.sh 并本机验证 → 写上云操作单 → 收口并合并 main），按冷读意见改过一轮。待本人定：Qwen3-8B 是否用 FP8 版（计划 2.2）。还没 commit
- 2026-12-17：本人定 Qwen3-8B 用 FP8 版（`Qwen/Qwen3-8B-FP8`），和 Jais FP8 精度一致；前提是 Day 7 第 4 节核实仓库存在、分词器和原版一样。计划 2.2 已更新
- 2026-12-17：Day 7 第 1 步（准备）完成：建了 `docs/day7_summary.md` 骨架，2.2 节把 Day 6 踩坑表里要处理的 8 条对到操作单的具体步骤。下一步：第 2 步选卡、记报价、核实 Qwen3-8B-FP8
- 2026-12-17：Day 7 第 2 步（选卡、报价）完成：报价从 RunPod 官网价格页记（控制台要登录，库存放到开机当天看）：H100 SXM 4.39、H200 5.29、RTX Pro 6000 2.69、H100 PCIe 2.89 美元/小时，按秒计费，写进 `configs/hardware_prices.json`。**选 H100 SXM**，预算重算约 8.8 美元。`Qwen/Qwen3-8B-FP8` 核实可用：revision `220b46e3…`，`tokenizer.json` sha256 和原版一样，倍数 1.6284 照用；不需要 `--trust-remote-code`。结论写进 `docs/day7_summary.md` 2.3。下一步：第 3 步核实 RunPod 6 件事。还没 commit
- 2026-12-17：Day 7 第 3 步（核实 RunPod 6 件事）完成，结论和链接在 `docs/day7_summary.md` 2.4。文档写明：CPU Pod 能挂网络卷（限 Secure Cloud）；Pod 自带 `RUNPOD_API_KEY`、`RUNPOD_POD_ID`，文档说每个 Pod 预装 `runpodctl`；网络卷 0.09 美元/GB/月；传文件用 `runpodctl send/receive`。待上云核实：镜像指纹写法、拉镜像是否计费、vLLM 镜像里有没有 `runpodctl`、机房库存。新发现：Pod 里不能跑 Docker（第 4 步改代码必须做）；HTTP 代理 100 秒超时（压测要在 Pod 里打 localhost）；官方定时停机 `stopAt`；停机清空容器盘。建议这次不用网络卷，直接在 H100 上下载模型，待本人定。下一步：第 4 步补代码。还没 commit
- 2026-12-17：本人定**不用网络卷**，直接在 GPU Pod 上下载模型。本人指出"怎么又成两个模型了"，查了来源：Day 2–3 数 token 测的是 5 个模型（只用 CPU）；第 2 周 GPU 压测"只测 Jais 和 Qwen3-8B 两个"是 12-04 重写 README（第 176 行）时写进去的，之后 Day 6 总结 4.1、Day 7 计划 1.1 和预算（2.1 决定 4）照搬下来，**本人从没确认过**，12-09 的 7 个范围决定里也没有这条；而且 Day 2–3 总结第 145 行建议的是"Jais、ALLaM，加 Qwen3.5 对照"，两处说法不一致。待本人定第 2 周压测几个模型，定了再改预算、README、Day 7 计划
- 2026-12-17：本人定第 2 周**压测 5 个模型**，并提出"现在 2026 年底，模型可能都过时了"。查了 Hugging Face 官方组织的发布记录（接口按创建时间排序）：
  - Jais-3-7B 2026-09 发布，是最新的；Ministral-3-8B（2025-10 建库，"2512" 版）仍是 Mistral 最新的小模型，原版就是 FP8；ALLaM-7B-preview（2025-02）没有更新的公开版本
  - Qwen 小尺寸的最新版是 Qwen3.5-9B（2026-02）；Qwen3-8B（2025-04）已被它取代。更新的 Qwen3.8 只有 27B 和更大的版本（2026-08，官方 FP8，vLLM 0.34 支持，分词器和 Qwen3.5 不同）；Qwen4-35B-A3B（2026-12-03，混合专家结构）连 vLLM 0.35.0 的模型清单里都还没有
  - 其他海湾阿语模型：QCRI 的 Fanar-2-27B-Instruct（卡塔尔，2026-03，基于 Gemma 3，分词器和 Gemma 3 完全一样，没有官方 FP8）
  - 没有官方 FP8 版的：Qwen3.5-9B、ALLaM、Fanar-2
  - Ministral FP8 版和 Day 2–3 数的 BF16 版：`tekken.json` 一样，`tokenizer.json` 指纹不同，要重数确认
  - 待本人定：5 个具体是哪 5 个；没有官方 FP8 的模型怎么处理
- 2026-12-17：本人定第 2 周**压测 6 个模型**：Jais-3-7B、ALLaM-7B、Ministral-3-8B、Qwen3.5-9B、Qwen3.8-27B、Fanar-2-27B（Qwen3-8B 不压测）；没有官方 FP8 的（ALLaM、Qwen3.5、Fanar-2）由 vLLM 现场转 FP8。压测清单在 `configs/models_week2.json`（6 个 revision、大小、参数量已和 HF 接口核对）
- 2026-12-17：按本人要求**新模型从第 1 周起并入**，缺数据留空、以后需要再本机补测：
  - `configs/models.json` 5 → 7 个（加 Qwen3.8-27B、Fanar-2-27B 原版），重跑 `01_tokenizer_audit.py`：14 行 OK，原 5 个模型的汇总和 10,120 行逐句结果一字不差。新倍数：Qwen3.8-27B 1.3087（和 Qwen3.5 完全一样：词表、合并规则相同，只多 7 个音频特殊标记）、Fanar-2-27B 1.4709（Gemma 3 分词器；埃及方言 1.4329 反而更低）
  - 图重画成 7 个模型（Fanar-2 归阿语模型组）；改了 `week1_plan.md`、`day2-3_summary.md`、`day5_summary.md`（第 10 节加"5080 本机未测"表）、`day6_summary.md`、README、Day 7 计划和总结（新增 2.6 节）。没改：考试/复习原话、status 流水、`learning/`、已执行完的 Day 5/Day 6 计划
  - 两个 27B 模型 FP8 后约 27–31 GB，**5080 本机测不了**，只能云上测
  - 回退前的单独重数结果 `results/tokenizer_week2/` 核对后已删
  - 预算按 6 个模型重算：约 6–7 小时、26–31 美元（估算），建议充 40 美元【待本人定】
  - 下一步：Day 7 第 4 步补代码（`run_bench.py` 的 `--image`/`--launch-args`、`02_serve_vllm.sh`）。还没 commit
- 2026-12-17：本人定**充值 40 美元**（6 个模型预算约 26–31 美元，留一次重跑余量），开机前本人在 RunPod 页面操作。已写进 Day 7 计划 2.1 决定 4、总结 2.3 和第 7 节
- 2026-12-17：Day 7 **第 4 步（补代码）完成**，只改了两个脚本：
  - `scripts/run_bench.py`：加 `--image`、`--launch-args`；`environment()` 先试 `docker inspect`，读不到就用这两个参数的值，照样算 `prefix_caching_disabled_flag`；新增 `env_recorded_from` 标来源；三个都没给就打 WARNING
  - `scripts/02_serve_vllm.sh`：补 `--max-model-len 4096`、`--max-num-seqs 128`、`--no-enable-prefix-caching`；`--trust-remote-code` 改成只在 `TRUST_REMOTE_CODE=1` 时加（只有 Jais 要）；加 `QUANTIZATION=fp8` 给现场转 FP8 的三个模型；启动时打印本次实际参数，照抄给 `--launch-args`
  - 验证：Docker Desktop 当时没开、GPU 被桌面占 3.7 GB，改用自写的假 vLLM 服务（临时目录，没进仓库）跑完整流程。三种组合都对：手填两参数 → 字段有值且 `prefix_caching_disabled_flag` 为 `true`；给了 `--container` 但 Docker 没开 → 自动回退到手填值；都不给 → 记 `null` 并 WARNING。`bash -n` 过，假 `vllm` 命令验证参数拼接正确。`results/dryrun_5080/` 未被写入
  - 坑：`--launch-args "--no-enable-prefix-caching"`（单个以 `-` 开头的词）会被 argparse 当成选项，报 `expected one argument`；要写成 `--launch-args="..."`。已写进帮助文本
  - 真卡 + 真 Docker 那条路（`env_recorded_from` = `docker inspect`）这次没验，Pod 里本来也不走
  - 下一步：第 5 步写 `docs/week2_cloud_runbook.md`。仍未 commit
- 2026-12-17：Day 7 **第 5 步（写上云操作单）完成**，新文件 `docs/week2_cloud_runbook.md`（16 步：A 开机前 1–5、B 开 H100 跑测试 6–14、C 收尾 15–16，每步有命令/过关/出错）
  - 和计划第 7 节表的差别：原第 3 步"建网络卷"作废、原第 5 步"便宜 Pod 下载"移到 B 段，空出位置给"本机装 runpodctl"和"确认 Pod 环境"，总数仍 16
  - 写的时候实测过（不是照抄文档）：校验指纹那段代码从文档里抠出来跑通（Jais 8 个文件全对上，11 GB 算 6.8 秒）；HF 接口大文件给 `lfs.oid`=sha256、小文件只有 git 指纹要另算（Day 6 第 10 条坑的真正原因）；排除 `consolidated.safetensors` 生效（10.42 GB，和 3 个分片内容重复）；缺关键文件会报警；第 13 步 `COMMON="..."` 多行命令展开成 10 个正确参数，整条压测命令对着假服务跑通，B 组阿语输出 268 token = 256 × 1.0482；`git bundle --all` 约 14 MB 含 week1 分支
  - 写的过程中改掉两个问题：① 校验代码原来 `read_bytes()` 整个读进内存，Fanar 分片好几 GB 可能吃光 Pod 内存，改成分块读；② `parallel.tsv` 在 `.gitignore` 里，`git bundle` 不带它，原来写的"不用单独传"是错的，第 10 步改成传代码+传数据两趟
  - 顺带给 `.gitignore` 加 `/results/week2_h100/*`、`!/results/week2_h100/.gitkeep`、`/logs/`（按仓库原有惯例），并建了 `results/week2_h100/.gitkeep`
  - 容器盘定 60 GB（vLLM 镜像解压约 36.3 GB，11-26 实测）；卷盘 200 GB；自动停机 8 小时
  - 下一步：第 6 步收尾（week1_plan 和 README 打勾、commit、`week1` 合并回 main）。仍未 commit
- 2026-12-18：Day 7 **第 6 步（收尾）完成，Day 7 全部做完**
  - 补齐 `docs/day7_summary.md` 剩下的空段：第 1 节一句话、第 3 节最重要的发现（4 条）、第 4 节踩过的坑（6 条，含 drift 那次）、第 5 节不能说明什么、第 6 节不能说的话（6 行对照）、第 8 节自测 8 题（题目已出，**还没做**）
  - 打勾：`docs/week1_plan.md` 第 6 节操作单那项、第 7 节验收表两行加了现状；README 路线图 "Token-ratio chart … and a cloud runbook" 打勾。第 7 节"自动停机用 2 分钟验证过"仍留空，按计划放到第 2 周开机第一步
  - 第 8 节 3 项跨步骤检查都过：① `hardware_prices.json` JSON 格式 OK（4 行报价），顺带核对 `models_week2.json` 权重合计 139.7 GB；② 无 Docker 记环境信息第 4 步已验；③ 预算按 4.39 × 6～7 小时 = 26.34–30.73 重算，操作单开头标【估算】
  - 改了操作单一处不准确：开头写的"已充 40 美元"改成"本人定充 40 美元，开机前充（第 2 步）"——充值还没做
  - 已提交：3 个 commit（7 个模型并入各表 / 无 Docker 记环境信息 + 第 2 周报价和模型清单 / Day 7 操作单和总结），`week1` 快进合并回 `main`，两个分支都推到 origin（f110f93）。**第 1 周到此结束**
  - 第 2 周开机前还欠：本人充 40 美元、本机装 `runpodctl.exe`；开机后第一件事是 2 分钟自动停机验证
