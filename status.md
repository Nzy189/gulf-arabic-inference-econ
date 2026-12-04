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
- 2026-12-04：做了全局 skill `plan-brief`（开始新阶段时先给骨架、再写冷读也能懂的计划），装了 `writing-for-agents`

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
