# 第 2 周上云操作单：在 RunPod H100 上压测 6 个模型（2026-12-17 写，2026-12-22 改）

## 0. 30 秒背景

这个项目在量"阿语税"：同样一句话，用阿拉伯语问模型，要比用英语多花多少 token（token = 模型眼里的最小文字单位，按它计费、按它算速度）。第 1 周在本机的 RTX 5080 上把流程跑通了，但 5080 只有 16 GB 显存，装不下大模型。第 2 周租一张 H100（80 GB 显存的数据中心显卡）把 6 个模型正式测一遍。

这份操作单是**开机当天照着做的清单**，一共 16 步，分三段：

| 段 | 步骤 | 花不花钱 |
|---|---|---|
| A 开机前（本机做） | 1–5 | 只有充值 |
| B 开 H100 跑测试 | 6–14 | 按秒计费，约 6–7 小时 |
| C 收尾 | 15–16 | — |

每步都写了**命令 / 过关（看到什么算对）/ 出错（不对怎么办）**。带【待上云核实】的，是写操作单时只查了文档、没实际验证的，照着退路走。

**2026-12-22 改了 6 处**：第 3 步换成官方安装命令；第 5 步的启动命令连固定入口一起换；第 7 步注明 Pod 预装 `runpodctl`；第 9–13 步的 `python` 改成 `python3`；第 10 步先装 `git`，并切到 `main` 分支。同一天用同一个镜像在本机 RTX 5080 上，按第 10、12、13、14 步的命令拿 Jais 小规模走通了一遍，所以第 12、13 步的启动参数改成自动读取，不用手抄。

## 1. 开始前先记住这几个数

| 项 | 值 | 出处 |
|---|---|---|
| 卡 | H100 SXM 80 GB，4.39 美元/小时，按秒计费 | `configs/hardware_prices.json`，2026-12-17 查；12-22 重查没变 |
| 预算 | 约 6–7 小时 = 26–31 美元【估算，4.39 × 6～7】；开机前充 40 美元（第 2 步） | 按每个模型的压测时长加下载时间估算 |
| 镜像（打包好的软件环境） | `vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1` | 锁指纹防同名标签被换 |
| 卷盘（关机保留的硬盘，挂在 `/workspace`） | 200 GB（6 个模型权重 139.7 GB + 余量） | `configs/models_week2.json` |
| 自动停机 | 8 小时 | 按 6–7 小时估算留余量 |
| 结果目录 | Pod 上 `/workspace/results/week2_h100/`，取回本机 `results/week2_h100/` | — |

**三条红线：**

1. **压测必须在 Pod 里面跑**，打 `localhost:8000`。从外网访问 Pod 端口要经过 RunPod 的 HTTP 代理，代理有 100 秒超时，而且会把代理自己的延迟混进测量结果。
2. **停机会清空容器盘**，只有 `/workspace` 保留。结果文件一律写 `/workspace`，并在停机前传回本机。
3. **收尾要 Terminate（彻底删除），不是 Stop（停机）**。Stop 的 Pod 还占着卷盘，继续按月收硬盘钱。

## 2. 要测的 6 个模型

一次测一个：起服务 → 压测 → 停服务 → 换下一个。`--ar-ratio` 是这个模型自己的阿语倍数，从 `results/tokenizer/summary.csv` 抄的，压测脚本用它算 B 组该生成多少 token。

| # | 服务名（`SERVED_NAME`，也是压测命令的第一个参数） | 下载的仓库 | revision（版本号，前 8 位） | 权重 | `--ar-ratio` | 特殊参数 |
|---|---|---|---|---|---|---|
| 1 | `IFM/Jais-3-7B-FP8` | 同左 | `93f9b223` | 11.1 GB | 1.0482 | `TRUST_REMOTE_CODE=1` |
| 2 | `humain-ai/ALLaM-7B-Instruct-preview` | 同左 | `a28dd1e6` | 14.0 GB | 0.9636 | `QUANTIZATION=fp8` |
| 3 | `mistralai/Ministral-3-8B-Instruct-2512` | 同左 | `d2ff65a3` | 10.4 GB | 1.2417 | 下载时排除 `consolidated.safetensors` |
| 4 | `Qwen/Qwen3.5-9B` | 同左 | `c2022362` | 19.3 GB | 1.3087 | `QUANTIZATION=fp8` |
| 5 | `Qwen/Qwen3.8-27B-FP8` | 同左 | `c3a462cc` | 30.9 GB | 1.3087 | — |
| 6 | `QCRI/Fanar-2-27B-Instruct` | 同左 | `07400504` | 54.0 GB | 1.4709 | `QUANTIZATION=fp8` |

表里的 revision 只写了前 8 位方便核对，**完整的 40 位在 `configs/models_week2.json`**。下载那步（第 11 步）直接读这个文件；压测命令里的 `--revision` 要填完整值，从文件里复制，不要手敲。

- `TRUST_REMOTE_CODE=1`：允许运行模型仓库里自带的 `.py` 代码。6 个里只有 Jais 需要（它的代码第 1 周已通读确认过，不联网、不执行命令、不读写文件）。
- `QUANTIZATION=fp8`：这 3 个模型没有官方 FP8 版，下载的是原版 BF16（16 位）权重，让 vLLM 启动时现场压成 FP8（8 位）。**现场转换和官方 FP8 的做法不一样**（现场是整个张量共用一个缩放系数，官方是每 128×128 一小块一个），结论里必须注明，不能和官方 FP8 的模型直接比精度。
- Ministral 仓库里的 `consolidated.safetensors` 是给另一套推理框架用的整合文件，和分片权重内容重复，下载它等于多下 10 GB。

## 3. A 段：开机前（本机做，1–5 步）

### 第 1 步　开多重登录验证（MFA）

**为什么：** 账号里有余额，密钥能开机器。密码一旦泄露，别人可以拿你的钱开卡挖矿。

**做法：** 在 RunPod 网站 → Settings → 账号安全，开启两步验证（手机验证器 App）。

**过关：** 退出重登一次，会要求输入 6 位验证码。

**出错：** 验证器丢了就进不去账号，先把恢复码抄在本地纸上或密码管理器里。**不要**放进这个 git 仓库，也不要贴进和 AI 的对话。同理，第 7 步之后 Pod 里会有 `RUNPOD_API_KEY`，任何时候都不要把它的值打印出来或复制出去。

### 第 2 步　充值 40 美元（在页面上操作）

**为什么：** 余额为 0 时，没挂网络卷的 Pod 会被**直接删除**，数据找不回；而且新开 Pod 时账户里至少要有够跑 1 小时的钱。

**做法：** Billing 页面充值 40 美元。预算是 26–31 美元，多出的约 10 美元留一次重跑的余量。

**过关：** Billing 页面显示余额 ≈ 40 美元。

**注意：** RunPod 的额度**充进去不能退、不能提现**，只能在 RunPod 上花完。剩下的钱以后补测还能用。

### 第 3 步　本机装 `runpodctl`

**为什么：** 第 15 步要用 `runpodctl receive` 把结果从 Pod 收到本机，两头都得有这个命令行工具。

**做法：** 在自己的 PowerShell 窗口里运行[官方 README](https://github.com/runpod/runpodctl#windows-powershell) 的安装命令。它会下载压缩包，解压到 `%LOCALAPPDATA%\runpodctl`，再把这个文件夹加进系统查找命令的路径：

```powershell
$dest = "$env:LOCALAPPDATA\runpodctl"
Invoke-WebRequest -UseBasicParsing -Uri https://github.com/runpod/runpodctl/releases/latest/download/runpodctl-windows-amd64.zip -OutFile "$env:TEMP\runpodctl.zip"
Expand-Archive -Force -Path "$env:TEMP\runpodctl.zip" -DestinationPath $dest
$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
$pathEntries = @($userPath -split ';' | Where-Object { $_ })
if ($pathEntries -notcontains $dest) {
  [Environment]::SetEnvironmentVariable('Path', (($pathEntries + $dest) -join ';'), 'User')
}
```

新开一个 PowerShell 窗口再检查：

```powershell
runpodctl version
```

**过关：** 打印出版本号。

**出错：** 不想装命令行工具，就用网页终端里的 `base64` 把结果文件编码后复制粘贴（结果 JSON 每个几百 KB，勉强可行），或者给 Pod 开完整 SSH 用 `scp`（要公网 IP，且镜像里得有 SSH 服务，vLLM 官方镜像大概率没有【待上云核实】）。

### 第 4 步　本机打包代码和数据

**为什么：** Pod 上要跑的是本仓库的 `scripts/run_bench.py` 和 `data/processed/parallel.tsv`（阿英对照句子，压测的输入）。Pod 是干净环境，什么都没有。

```powershell
git bundle create ..\gulf-arabic.bundle --all
```

**`parallel.tsv` 必须单独传。** 它在 `data/processed/` 下，而这个目录在 `.gitignore` 里（第 1 周就这么定的，生成的数据不进库），所以 **bundle 里没有它**。先确认大小，第 10 步跟 bundle 一起发过去：

```powershell
Get-Item data\processed\parallel.tsv | Select-Object Name, Length
```

**过关：** 生成 `..\gulf-arabic.bundle`（2026-12-17 在本机试过，约 14 MB，里面有所有分支；第 10 步用的是 `main`），`parallel.tsv` 存在且不为空。

**出错：** bundle 里没有最新改动 → 先确认改动都已提交到 `main`，`git bundle` 只打包已提交的内容；提交后要重新打包。`parallel.tsv` 不存在 → 在本机用 `data/prepare_parallel.py` 重新生成，别指望在 Pod 上补，Pod 里没有 FLORES 原始数据。

### 第 5 步　建自定义模板

**为什么：** 模板 = 开机配置的模子，写清楚用哪个镜像、开机跑什么、磁盘多大。不建模板就得每次手填，容易漏。

**做法：** RunPod 控制台 → Templates → New Template：

| 栏位 | 填什么 | 说明 |
|---|---|---|
| Container Image | `vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1` | 【待上云核实】RunPod 文档只举过"名字:标签"的例子，没说收不收 `@sha256:` 指纹。**不收就只填 `vllm/vllm-openai:v0.34.0`**，开机后用第 9 步核对版本 |
| Container Start Command | `{"cmd": ["infinity"], "entrypoint": ["sleep"]}` | 让容器开着但**先不起服务**。**不能只填 `sleep infinity`**：这一栏默认只换启动参数，换不掉镜像的固定入口 `vllm serve`（12-22 在本机镜像里证实），照文档推断会变成 `vllm serve sleep infinity`，开机就报错。这种 JSON 写法见 [RunPod 文档](https://docs.runpod.io/pods/templates/manage-templates)，实际效果【待上云核实】。vLLM 镜像默认开机就起服务，起失败会被反复自动重启，排错很痛苦；而且我们要自己控制启动参数 |
| Container Disk | 60 GB | vLLM 镜像解压后约 36.3 GB（本机 2026-11-26 实测），再加临时文件，留够余量。**停机就清空**，按小时另计磁盘钱，7 小时可忽略 |
| Volume Disk | 200 GB，挂载点 `/workspace` | 模型权重、代码、结果都放这里，停机保留 |
| 环境变量 | 不填 | 12-22 建模板时页面上加不进去，改到第 11 步开头用 `export HF_HOME=/workspace/hf` 设置。它只管下载工具的缓存放哪；模型本身由第 11 步的 `local_dir` 指定放到 `/workspace/models` |

**过关：** 模板列表里能看到它，镜像、启动命令、两个磁盘大小都对。（12-22 已建好，页面接受带 `@sha256:` 的镜像名；能不能按它拉到镜像，开机时才知道）

**出错：** 容器盘填小了开机后不能改 → 删掉模板重建（不花钱）。

## 4. B 段：开 H100 跑测试（6–14 步，开始计费）

### 第 6 步　查库存，开 Pod

**为什么：** 库存每小时都在变，没法提前查（查库存的接口要密钥，控制台要登录）。

**做法：** Deploy 页面选 **H100 SXM 80 GB**，选刚才的模板，选 **Secure Cloud**（RunPod 自营机房，比社区机器稳），下单。

**过关：** Pod 状态从 Initializing 变成 Running，网页终端能打开，并且不会反复重启。

**出错：** Pod 反复重启 → 看 Pod 日志，多半是第 5 步的启动命令没生效，改模板后重开。H100 SXM 没货 → 换 **H200**（5.29 美元/小时，贵 0.90），结论里注明换了卡；H200 也没货 → 换机房重试。**不要**换 H100 PCIe：它显存读写更慢，测出来偏悲观。

**花钱提醒：** 拉镜像那段时间大概率也计费（【待上云核实】文档没写死，按计费做预算），所以从这一步开始分秒都是钱。

### 第 7 步　**开机第一件事**：2 分钟自动停机验证

**为什么：** 自动停机是防止"忘了关机，第二天发现烧掉几百美元"的唯一保险。这个机制在本机没法验证，所以先用 2 分钟的短版本验证它真的能停掉自己，再用正式时长。顺序不能反。

在 Pod 的网页终端里：

```bash
echo "pod=$RUNPOD_POD_ID key=${RUNPOD_API_KEY:+set}"
which runpodctl
nohup bash -c 'sleep 120; runpodctl pod stop "$RUNPOD_POD_ID"' > /workspace/autostop-test.log 2>&1 &
```

第一行只确认两个环境变量存在（`${RUNPOD_API_KEY:+set}` 只打印 `set` 或空，**不会把密钥打到屏幕上**）。

**过关：** 约 2 分钟后 Pod 自己变成 Stopped（控制台 Pods 页面看）。然后点 Start 重新开机，`/workspace/autostop-test.log` 还在（证明卷盘确实保留），里面没有报错。

**这一步放在最前面还有个好处：** 停机会清空容器盘。现在 Pod 上还什么都没有，停一次的代价只是重新开机的一两分钟；等下载完 140 GB 权重再来试，万一机制不灵就麻烦了。

**出错：**
- `which runpodctl` 找不到（[文档](https://docs.runpod.io/runpodctl/overview)写明每台 Pod 都预装，并带一把只管这台 Pod 的密钥，正常应该有）→ 退路一：从 RunPod 的 GitHub 发布页下载 Linux 版二进制到 `/workspace/bin`；退路二：用控制台自带的定时停机（文档里的 `stopAt`，给 Pod 设一个绝对停机时间，到点约 90 秒内停）。
- 命令报权限不足 → Pod 自带的密钥可能没有 `pods:write` 权限【待上云核实】。退路：用控制台的定时停机。
- **两条退路都不通，就把手机闹钟设成 7 小时后**，并在每个模型跑完后看一眼余额。这种情况必须在结论里写明"靠人工看着"。

### 第 8 步　设正式的自动停机（8 小时）

```bash
nohup bash -c 'sleep 8h; runpodctl pod stop "$RUNPOD_POD_ID"' > /workspace/autostop.log 2>&1 &
jobs
```

**过关：** `jobs` 里能看到这个后台任务。记下现在的时间和预计停机时间，写进结果目录的笔记里。

**出错：** 容器一旦重启，`sleep` 就没了（它活在容器里，不是平台记着的）。所以**每次重启容器后都要重设**。如果第 7 步发现控制台有定时停机功能，优先用它——它是平台记着的，容器重启也还在。

### 第 9 步　确认 Pod 环境

**为什么：** 三件事要在花大钱之前确认：显存是不是整张卡都归我、vLLM 版本对不对、Pod 里是不是真的没有 Docker（没有的话压测脚本必须用手填参数那条路）。

```bash
nvidia-smi
python3 -c "import vllm; print(vllm.__version__)"
docker ps 2>&1 | head -2
df -h /workspace
```

**过关：**
- `nvidia-smi` 显示 1 张 H100 80 GB，已用显存接近 0（第 1 周在 5080 上被桌面程序占掉 3.7 GB，云上不该有这个问题）。
- vLLM 版本是 `0.34.0`。如果第 5 步镜像没能锁指纹，这一步就是唯一的版本核对，**必须看**。
- `docker ps` 报找不到命令或连不上——预期如此，文档写明 Pod 里跑不了 Docker。
- `/workspace` 可用空间 ≥ 150 GB。

**出错：** 显存已经被占 → 换一台 Pod（可能是上一个用户的进程没清干净）。vLLM 版本不对 → 停机，改模板镜像重开，**不要**将就着测（版本不同，结果没法和第 1 周比）。

### 第 10 步　把代码和数据传进来

要传两样：代码（bundle）和数据（`parallel.tsv`，不在 bundle 里，见第 4 步）。一次传一个，每次都会打印一条一次性口令。

本机（PowerShell），先传代码：

```powershell
runpodctl send ..\gulf-arabic.bundle
```

Pod 终端里先装 `git`（vLLM 镜像里没有，12-22 在本机证实），再收下并展开：

```bash
apt-get update && apt-get install -y git
cd /workspace
runpodctl receive <口令>
git clone gulf-arabic.bundle repo && cd repo && git checkout main
```

`git` 装在容器盘上，**停机重开后要重装**。压测脚本靠它记录代码版本号，没有它，结果文件里的 `repo_commit` 会是空的。

回本机传数据：

```powershell
runpodctl send data\processed\parallel.tsv
```

Pod 里收到它，放进仓库该在的位置：

```bash
mkdir -p /workspace/repo/data/processed && cd /workspace/repo/data/processed
runpodctl receive <口令>
cd /workspace/repo && ls -l data/processed/parallel.tsv configs/models_week2.json scripts/run_bench.py
git log --oneline -1
```

**过关：** 三个文件都在，`parallel.tsv` 大小和本机一致。`git log` 显示的提交号和本机 `git rev-parse --short HEAD` 一致。

**出错：** `git` 装不上（12-22 在本机同一个镜像里装过，9 秒装好；RunPod 上还没试）→ 看是不是连不上软件源，稍等重试。口令过期 → 重发，口令是一次性的。`runpodctl receive` 把文件收到了别的目录 → 直接 `mv` 过去，它只是按当前目录落盘。

### 第 11 步　下载 6 个模型，逐个对指纹

**为什么：** 大文件下载可能缺斤少两，而模型文件不全时 vLLM 的报错往往不指向真正原因。对完指纹再起服务，省的是钱。

下面这段一口气做完"下载 + 校验"，按 `configs/models_week2.json` 里的 revision 下，下完就跟 Hugging Face 官方记录的指纹对一遍：

```bash
export HF_HOME=/workspace/hf      # 下载缓存放到大硬盘；只在当前终端有效，重开终端要再设一次
cd /workspace/repo && python3 - <<'PY'
import hashlib, json, urllib.request
from pathlib import Path
from huggingface_hub import snapshot_download

def digest(path, algo, prefix=b""):
    """分块读文件算指纹，不把几 GB 的权重整个读进内存。"""
    h = hashlib.new(algo)
    h.update(prefix)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


models = json.loads(Path("configs/models_week2.json").read_text(encoding="utf-8"))
for m in models:
    name = m["id"].split("/")[-1]
    local = Path("/workspace/models") / name
    ignore = m.get("exclude")
    print(f"\n=== {m['id']} -> {local} ===", flush=True)
    snapshot_download(m["id"], revision=m["revision"], local_dir=str(local),
                      ignore_patterns=ignore, max_workers=8)

    url = f"https://huggingface.co/api/models/{m['id']}/tree/{m['revision']}?recursive=1"
    tree = json.load(urllib.request.urlopen(url, timeout=60))
    ok, bad, missing = 0, [], []
    for e in tree:
        if e["type"] != "file" or (ignore and e["path"] in ignore):
            continue
        p = local / e["path"]
        if not p.exists():
            missing.append(e["path"])
            continue
        if e.get("lfs"):                      # 大文件：官方记的就是 sha256
            want, got = e["lfs"]["oid"], digest(p, "sha256")
        else:                                 # 小文件：只有 git 指纹，按 git 的算法算
            want = e["oid"]
            got = digest(p, "sha1", b"blob %d\0" % p.stat().st_size)
        if want == got:
            ok += 1
        else:
            bad.append(e["path"])
    key = [f for f in missing if f.endswith(".safetensors") or f.startswith(("tokenizer", "config.json"))]
    print(f"{m['id']}: {ok} 个对上, 不符 {bad or '无'}, 缺 {missing or '无'}"
          f"{'  <<< 缺关键文件！' if key else ''}", flush=True)
PY
du -sh /workspace/models/*
```

**过关：** 6 个模型每个都是"不符 无"，缺的文件里没有 `.safetensors`、`tokenizer*`、`config.json`（缺 README、LICENSE、示意图不要紧）。总大小约 140 GB。

- 大文件（权重、大的 `tokenizer.json`）对的是 **sha256**；小文件 Hugging Face 只记 git 指纹，所以按 git 的算法单独算（`tokenizer.json` 不能一律对 git 指纹：它有时是大文件、有时是小文件，两种算法不能混）。
- 本机 2026-12-17 用这段代码核对过已下载的 Jais：8 个文件全对上（含 11 GB 的权重），算指纹用了 6.8 秒，所以 140 GB 大约 1–2 分钟，相对下载时间可以忽略。

**出错：** 某个文件对不上 → 删掉那个文件重跑这段（`snapshot_download` 会续下）。下载特别慢（远低于每秒 50 MB）→ 记下实际速度，预算要重算，并考虑先只下前 4 个小模型、边测边下后面的。

### 第 12 步　起第一个模型的服务（Jais），做冒烟测试

**为什么：** 先用 2 个请求确认"服务能起、请求有回应、结果文件写得出来"，不看数字好坏。正式矩阵一跑就是半小时，起手就错等于白烧。

```bash
cd /workspace/repo
mkdir -p /workspace/logs /workspace/results/week2_h100 /workspace/results/smoke
SERVED_NAME="IFM/Jais-3-7B-FP8" TRUST_REMOTE_CODE=1 \
  nohup bash scripts/02_serve_vllm.sh /workspace/models/Jais-3-7B-FP8 \
  > /workspace/logs/jais.log 2>&1 &
tail -f /workspace/logs/jais.log      # 看到 "Application startup complete" 按 Ctrl+C 退出看日志
```

起来后查这几样（`LA` 只在当前终端窗口里有效，**换窗口或换模型后要重新读一次**，换模型时把 `jais.log` 改成那个模型的日志）：

```bash
LA="$(grep -m1 'launch args:' /workspace/logs/jais.log | sed 's/^launch args: //')"   # 读出本次实际启动参数，后面的命令直接用
echo "$LA"                                                 # 看一眼：不能是空的
grep -iE "kv cache|GPU blocks" /workspace/logs/jais.log   # KV 缓存能存多少 token
curl -s localhost:8000/version
nvidia-smi --query-gpu=memory.used --format=csv
```

冒烟测试（**注意 `--launch-args` 要用等号粘上**，不然以 `-` 开头的值会被当成另一个选项）。它写到单独的 `smoke` 目录，免得和正式结果混在一起：

```bash
python3 scripts/run_bench.py IFM/Jais-3-7B-FP8 \
  --tokenizer /workspace/models/Jais-3-7B-FP8 \
  --revision 93f9b223e097ffa344e9dfb83b794dd212c3a55b \
  --ar-ratio 1.0482 --groups A --concurrency 1 --requests 2 --warmup 0 \
  --out /workspace/results/smoke \
  --image "vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1" \
  --launch-args="$LA"
```

**过关：**
- 日志里有 `Application startup complete`，`/version` 返回 `0.34.0`。
- 启动参数里有 **`--max-num-seqs 128`**（服务端同时处理的请求上限，`02_serve_vllm.sh` 的默认值）。这个数**必须 ≥ 压测的最高并发档**，否则并发 128 那一档会有请求卡在服务端排队，测出来的不是显卡的能力而是这个上限。本机彩排时就踩过这个坑（当时在 5080 上设成了 32）。
- 新生成的 `bench-*.json` 里：`environment.image` 和 `launch_args` 有值，`repo_commit` 有值，`prefix_caching_disabled_flag` 是 `true`，`env_recorded_from` 是 `--image/--launch-args flags`（Pod 里没有 Docker，走的就是这条路，本机验证过）。
- 把 KV 缓存能存多少 token 记进 `/workspace/results/week2_h100/notes.md`。**云上不再手动指定 KV 缓存大小**，用 vLLM 默认的显存比例 0.92；第 1 周在 5080 上手动给 1.4 GiB 是因为卡太小、桌面占显存。

**出错：**
- 显存不够：Linux 上 vLLM 会直接报错退出【待上云核实，第 1 周在 Windows 上是另一种表现】。看日志末尾和 `nvidia-smi`。
- 日志里有 FlashInfer 相关的报错但服务起来了：**可忽略**，是无害提示。
- 报错提到 `trust_remote_code`：说明 `TRUST_REMOTE_CODE=1` 没带上，6 个模型里只有 Jais 要。
- `prefix_caching_disabled_flag` 不是 `true`：说明启动参数里没有 `--no-enable-prefix-caching`，**前缀缓存开着测出来的速度是虚高的**，必须重起服务重测。

### 第 13 步　跑正式矩阵（Jais）

**为什么：** 两条命令分开跑，是因为并发 64 和 128 时每档只发 64 个请求连一轮都填不满，测不出真实的排队情况，所以高并发档加到 256 个请求。

```bash
COMMON="--tokenizer /workspace/models/Jais-3-7B-FP8 \
 --revision 93f9b223e097ffa344e9dfb83b794dd212c3a55b --ar-ratio 1.0482 \
 --out /workspace/results/week2_h100 \
 --image vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1"
python3 scripts/run_bench.py IFM/Jais-3-7B-FP8 $COMMON --concurrency 1 8 16 32 --requests 64  --launch-args="$LA"
python3 scripts/run_bench.py IFM/Jais-3-7B-FP8 $COMMON --concurrency 64 128  --requests 256 --launch-args="$LA"
```

不写 `--groups` 就是 A、B 两组都跑：A 组两种语言都生成 256 个 token（比速度），B 组阿语生成 `256 × 倍数` 个（比成本，代表说同样多的内容）。Jais 的 B 组阿语输出是 268 个 token。

**过关：**
- 两个 `bench-*.json` 都写出来了，每个格子的 `server_counters_delta.prefix_cache_hits` 是 0（有命中就说明前缀缓存没关干净，数字不可比）。
- 屏幕上每个档位都打印了 TTFT（首字延迟）和吞吐量，没有报错。
- 这个模型大约 35 分钟跑完；27B 的约 75 分钟。超出很多就记下来，后面的预算要重算。

**出错：** 中途报 `Unexpected token counts` → 服务端和脚本算的 token 数对不上，多半是服务名或分词器指错了，停下来查，不要接着跑。跑到一半断 → 已写出的格子不会丢在内存里，但这次的 JSON 没了，重跑这一条命令。

### 第 14 步　依次换其余 5 个模型，重复 12–13

每个模型都是：停掉上一个服务 → 起这个模型的服务 → 冒烟 2 个请求 → 两条正式命令。按第 2 节表格里的 `SERVED_NAME`、revision、`--ar-ratio` 和特殊参数替换。

```bash
pkill -f "vllm serve" ; sleep 10 ; nvidia-smi --query-gpu=memory.used --format=csv
```

起下一个之前，确认显存已经放干净（已用接近 0）。12-22 在本机试过，这条命令 10 秒内就放干净了；进程列表里可能留一行 `[vllm] <defunct>`，那是已经结束的进程，不占显存，可忽略。举例，第 4 个模型 Qwen3.5-9B（要现场转 FP8）：

```bash
SERVED_NAME="Qwen/Qwen3.5-9B" QUANTIZATION=fp8 \
  nohup bash scripts/02_serve_vllm.sh /workspace/models/Qwen3.5-9B \
  > /workspace/logs/qwen35.log 2>&1 &
```

**过关：** 6 个模型各有 2 个正式结果文件（共 12 个 `bench-*.json`），每个模型的 KV 缓存 token 数都记进了 `notes.md`。

**出错：**
- 现场转 FP8 的模型启动特别慢：正常，它要把 BF16 权重边读边压成 FP8。
- 哪个模型起不来，**跳过它，先把能跑的跑完**，在 `notes.md` 里写清楚哪个没跑成、报什么错。不要在一个模型上耗掉按小时计费的时间。
- 时间不够（看一眼自动停机还剩多久）：优先保证 6 个模型都有 1–32 档的结果，高并发档可以缺，结论里注明。

## 5. C 段：收尾（15–16 步）

### 第 15 步　结果取回本机并打开核对

Pod 里：

```bash
cd /workspace && tar czf week2_h100.tar.gz results logs && ls -lh week2_h100.tar.gz
runpodctl send week2_h100.tar.gz
```

启动日志（`logs/`）也一起打包：里面有每个模型实际的启动参数和 KV 缓存 token 数，是结果的一部分证据。

本机：

```powershell
cd <本仓库的文件夹>
runpodctl receive <口令>
tar xzf week2_h100.tar.gz        # 解出 results\week2_h100、results\smoke、logs
```

**过关（删机器之前必须做完）：** 本机 `results/week2_h100/` 下有 12 个 `bench-*.json`（6 个模型 × 2 条命令）和 `notes.md`，`logs/` 下有 6 份启动日志；随手打开 2 个结果文件，确认 `environment.image`、`launch_args`、`prefix_caching_disabled_flag`、`gpu`（应为 H100）都有值，`cells` 里有数据。

**出错：** 文件没收全 → 重发。**核对没通过就先不要删 Pod**，多花几分钟的钱比重跑一整天便宜。

### 第 16 步　Terminate Pod，确认不再计费

**为什么：** Stop 只是停机，卷盘还在、还按月收硬盘钱；Terminate 才是彻底删除。

**做法：** 控制台 Pods 页面 → 对这个 Pod 选 **Terminate**（不是 Stop），确认删除。

**过关：**
- Pods 页面为空（或至少没有这台）。
- Storage 页面没有残留的卷。
- Billing 页面没有还在计费的项目；记下这次总共花了多少，记进自己的进度记录。

**出错：** 页面上删不掉 → 在 Pod 里跑 `runpodctl pod delete "$RUNPOD_POD_ID"`；还不行就联系客服，并**守着 Billing 页面**直到不再计费。

## 6. 这份操作单不能保证什么

- **库存、镜像指纹能不能填、JSON 启动命令生不生效、Pod 的密钥有没有停机权限** —— 这 4 件只查了文档或根本查不了，都带着【待上云核实】和退路。开机后第 6、7、9 步会暴露出来。
- **时间和钱是估算**：下载速度、27B 模型的推理速度都没实测过。真实花费可能超出 26–31 美元，所以充了 40。
- **三个现场转 FP8 的模型**（ALLaM、Qwen3.5、Fanar-2）和官方 FP8 的模型**不能直接比精度和速度**，量化做法不同。
- 这份单子只覆盖"跑出结果文件"。画图、算每百万 token 成本是回本机之后的事。
