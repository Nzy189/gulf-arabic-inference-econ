"""Arabic vs English serving benchmark against a running vLLM OpenAI server.

One call runs a matrix: every (group, concurrency) cell sends the same number of
English and Arabic requests. Inputs are *same content*: each request is a block of
consecutive FLORES sentence pairs, English and Arabic carry the same sentences, so
the Arabic prompt is longer in tokens exactly by the tokenizer's Arabic tax.

Groups
  A  speed:  English and Arabic both generate --output-tokens (ignore_eos)
  B  cost:   Arabic generates round(--output-tokens * --ar-ratio), i.e. the same
             amount of content as English; use the tested model's own ratio

Per request it streams and records TTFT, TPOT (= (e2e - ttft) / (out - 1)), e2e.
Per cell it reports P50/P90/P99, client-side input/output throughput, goodput,
and server-side token counters diffed from /metrics.
"""
# =====================================================================
# 中文说明：
# 这个脚本是“压测工具”：向一个已经启动好的 vLLM 服务（OpenAI 兼容接口）
# 发大量请求，比较【同样内容】用阿拉伯语和英语提问时，速度和成本差多少。
#
# - 输入：data/processed/parallel.tsv（prepare_parallel.py 产出的阿英对照句子）
# - 做法：把连续几句话拼成一段 prompt，英文版和阿语版内容完全相同，
#         阿语 token 更多，多出来的部分就是“阿语税”。
# - 两组实验：
#     A 组（比速度）：阿语和英语都生成同样多的 token
#     B 组（比成本）：阿语生成 英文 token 数 × 阿语倍数，代表“说同样多的内容”
# - 并发档位：默认 1 / 8 / 16 / 32 个请求同时跑
# - 记录指标（每个请求）：
#     TTFT = 首字延迟（发出请求到收到第一个字的时间）
#     TPOT = 每个输出 token 平均耗时（相当于“打字速度”）
#     e2e  = 整个请求从头到尾的总耗时
# - 汇总指标（每个档位）：P50/P90/P99 分位数、吞吐量（每秒多少 token）、
#     goodput（满足延迟要求的“合格请求”每秒有多少个）、服务端计数器变化
# - 输出：results/dryrun_5080/bench-<时间戳>.json
# =====================================================================
import argparse                                          # 命令行参数
from concurrent.futures import ThreadPoolExecutor        # 线程池：模拟多个用户同时发请求
import csv                                               # 读 TSV
from datetime import datetime, timezone                  # 记录时间（统一用 UTC）
import hashlib                                           # 算 tokenizer 文件指纹
import json                                              # 收发 JSON、写报告
import os                                                # 读环境变量（API key）
from pathlib import Path                                 # 路径处理
import platform                                          # 记录操作系统、Python 版本
import re                                                # 正则：解析 /metrics 和 nvidia-smi 输出
import subprocess                                        # 调用外部命令（nvidia-smi、git、docker）
import threading                                         # 后台线程：测试期间抽样排队/KV 指标
from time import perf_counter                            # 高精度计时器，用来测延迟
from urllib.request import Request, urlopen              # 发 HTTP 请求（标准库）

ROOT = Path(__file__).resolve().parents[1]               # 项目根目录（本文件在 scripts/ 下，往上一级）

# ---------- 1. 命令行参数 ----------
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # 帮助信息直接用上面的文档字符串，保留换行格式
parser.add_argument("model", help="Model name advertised by vLLM (GET /v1/models)")  # 必填：vLLM 里注册的模型名
parser.add_argument("--tokenizer", required=True,
                    help="Local model folder holding tokenizer.json, or a Hub repo id")  # 必填：分词器位置（本地文件夹或 HuggingFace 仓库名）
parser.add_argument("--revision", required=True, help="Model revision (commit hash) that was served")  # 必填：模型版本号，保证可复现
parser.add_argument("--ar-ratio", type=float, required=True,
                    help="Arabic/English token ratio of THIS model's tokenizer (results/tokenizer/summary.csv)")  # 必填：该模型的阿语/英语 token 倍数，从 summary.csv 抄
parser.add_argument("--groups", nargs="+", choices=["A", "B"], default=["A", "B"])  # 跑哪几组实验，默认 A、B 都跑
parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 16, 32])  # 并发档位
parser.add_argument("--requests", type=int, default=64, help="Measured requests per language per cell")  # 每个档位每种语言正式测多少个请求
parser.add_argument("--warmup", type=int, default=2, help="Unrecorded requests per language per cell")  # 预热请求数（不计入结果，让服务先“热身”）
parser.add_argument("--input-tokens", type=int, default=512,
                    help="English tokens per prompt (lower bound); Arabic gets the same sentences")  # 每段 prompt 英文至少多少 token
parser.add_argument("--output-tokens", type=int, default=256, help="English output tokens")  # 英文生成多少 token
parser.add_argument("--slo-ttft-ms", type=float, default=1500)  # 服务标准：首字延迟不超过 1500 毫秒
parser.add_argument("--slo-tpot-ms", type=float, default=50)    # 服务标准：每个 token 不超过 50 毫秒
parser.add_argument("--input", type=Path, default=ROOT / "data/processed/parallel.tsv")  # 输入语料
parser.add_argument("--base-url", default="http://127.0.0.1:8000")  # vLLM 服务地址
parser.add_argument("--container", help="Docker container name running vLLM, for image digest and launch args")  # 可选：vLLM 的 Docker 容器名，用来记录镜像版本和启动参数
parser.add_argument("--image", help="Image reference (pin the digest) of the vLLM container, when Docker is unavailable")  # 没有 Docker 时（如 RunPod 的 Pod 里），手填镜像名，带 sha256 指纹
parser.add_argument("--launch-args",
                    help='vLLM launch arguments actually used, when Docker is unavailable; '
                         'write it as --launch-args="--flag --flag" (a value starting with a dash '
                         'is taken as an option unless it is glued on with = or contains a space)')  # 没有 Docker 时，手填服务实际用的启动参数（02_serve_vllm.sh 启动时会打印出来）
parser.add_argument("--timeout", type=float, default=600)  # 单个请求最多等多少秒
parser.add_argument("--out", type=Path, default=ROOT / "results/dryrun_5080")  # 结果输出目录
args = parser.parse_args()
if min(args.input_tokens, args.output_tokens, args.requests, *args.concurrency) < 1 or args.warmup < 0:  # 参数合法性检查：数量必须为正
    parser.error("Token counts, requests and concurrency must be positive")
if args.ar_ratio <= 0:                                   # 倍数必须为正
    parser.error("--ar-ratio must be positive")
if not args.container and not (args.image and args.launch_args):  # 三个都没给 → 报告里会缺镜像和启动参数，结果就不可复现
    print("WARNING: no --container and no --image/--launch-args; "
          "the report will not record the image or the launch args", flush=True)
BASE = args.base_url.rstrip("/")                         # 去掉地址末尾的 /，避免拼出 //v1
HEADERS = {"Content-Type": "application/json"}           # 请求头：发的是 JSON
if api_key := os.environ.get("VLLM_API_KEY"):            # 如果环境变量里设了 API key（密钥不写进代码）
    HEADERS["Authorization"] = f"Bearer {api_key}"       # 就带上认证头


# ---------- 2. 分词器和 prompt 准备 ----------
def load_tokenizer(source, revision):
    """Use the plain `tokenizers` library so no model-repo code is executed."""
    # 只用轻量的 tokenizers 库读 tokenizer.json，不执行模型仓库里的任何代码（更安全）
    from tokenizers import Tokenizer
    path = Path(source)
    if path.is_dir():                                    # 给的是本地文件夹 → 直接用里面的 tokenizer.json
        file = path / "tokenizer.json"
    else:                                                # 否则当作 HuggingFace 仓库名，按指定版本下载 tokenizer.json
        from huggingface_hub import hf_hub_download
        file = Path(hf_hub_download(source, "tokenizer.json", revision=revision))
    return Tokenizer.from_file(str(file)), hashlib.sha256(file.read_bytes()).hexdigest()  # 返回分词器 + 文件指纹（证明用的是哪个分词器）


tokenizer, tokenizer_sha256 = load_tokenizer(args.tokenizer, args.revision)  # 加载分词器
with args.input.open(encoding="utf-8-sig", newline="") as stream:          # 读语料 TSV
    pairs = list(csv.DictReader(stream, delimiter="\t"))                   # 每行变成 {"ar": ..., "en": ...}


def encode(text):
    return tokenizer.encode(text, add_special_tokens=False).ids            # 文字 → token 编号列表（不加开头/结尾特殊符号）


# 把句子一句句攒起来，英文攒够 --input-tokens 个 token 就封成一个“块”
blocks, current = [], {"en": [], "ar": []}               # blocks：做好的块；current：正在攒的块
for pair in pairs:
    for lang in current:                                 # 英文、阿语同步加入同一句话
        current[lang].append(pair[lang])
    if len(encode(" ".join(current["en"]))) >= args.input_tokens:  # 英文够长了
        blocks.append({lang: encode(" ".join(texts)) for lang, texts in current.items()}  # 两种语言都转成 token 编号存起来
                      | {"sentences": len(current["en"])})                                 # 顺便记下这块有几句话
        current = {"en": [], "ar": []}                   # 清空，开始攒下一块（最后不够长的尾巴会被丢掉）
if not blocks:                                           # 语料太少，一块都凑不出来
    parser.error(f"Corpus too small for --input-tokens {args.input_tokens}")
# With prefix caching off, reusing a block only repeats identical work; record how many are unique.
# （关掉前缀缓存时，重复用同一块只是重复同样的计算，不影响结果；报告里会记录实际用了几个不同的块）
prompt_ratio = sum(len(b["ar"]) for b in blocks) / sum(len(b["en"]) for b in blocks)  # 实际 prompt 的阿语/英语 token 倍数
max_prompt = max(len(b[lang]) for b in blocks for lang in ("en", "ar"))               # 最长的 prompt 有多少 token（后面检查是否超出模型上限）


# ---------- 3. 和服务器打交道的工具函数 ----------
def get(path, timeout=10):
    # 发一个 GET 请求，返回文本
    with urlopen(Request(BASE + path, headers=HEADERS), timeout=timeout) as response:
        return response.read().decode()


# vLLM 在 /metrics 暴露的累计计数器：我们关心这 4 个
COUNTERS = {
    "prompt_tokens": "vllm:prompt_tokens_total",              # 服务端累计处理的输入 token
    "generation_tokens": "vllm:generation_tokens_total",      # 服务端累计生成的输出 token
    "prefix_cache_hits": "vllm:prefix_cache_hits_total",      # 前缀缓存命中数（应为 0，否则结果偏乐观）
    "prefix_cache_queries": "vllm:prefix_cache_queries_total",  # 前缀缓存查询数
    "preemptions": "vllm:num_preemptions_total",              # 抢占次数：KV 缓存不够时把请求踢出去重算
}

# 随时间变化的瞬时值（gauge），要在测试过程中反复抽样，取峰值和平均
GAUGES = {
    "running": ["vllm:num_requests_running"],                 # 正在生成的请求数
    "waiting": ["vllm:num_requests_waiting"],                 # 排队等 KV 空位的请求数
    "kv_usage": ["vllm:kv_cache_usage_perc", "vllm:gpu_cache_usage_perc"],  # KV 缓存占用比例（新旧两种名字）
}


def read_metric(text, name):
    # 正则匹配形如 `vllm:prompt_tokens_total{model="x"} 12345` 的行，取出数值；多行（不同标签）加总
    values = [float(m.group(1)) for m in re.finditer(rf"^{re.escape(name)}(?:\{{[^}}]*\}})? (\S+)$", text, re.M)]
    return sum(values) if values else None


def scrape_metrics():
    # 抓一次 /metrics，把上面的计数器读出来
    try:
        text = get("/metrics")
    except OSError:                                      # 服务没开 metrics 或连不上 → 返回空，不影响主流程
        return None
    return {key: read_metric(text, name) for key, name in COUNTERS.items()}


class GaugeSampler:
    """测试期间每隔 interval 秒抓一次 /metrics，记录 running / waiting / kv_usage 的峰值和平均。"""

    def __init__(self, interval=0.5):
        self.interval, self.samples = interval, []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def loop(self):
        while not self.stop_event.is_set():
            try:
                text = get("/metrics", timeout=5)
                row = {}
                for key, names in GAUGES.items():
                    row[key] = next((v for v in (read_metric(text, n) for n in names) if v is not None), None)
                self.samples.append(row)
            except OSError:
                pass
            self.stop_event.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        self.thread.join()

    def summary(self):
        out = {"n_samples": len(self.samples)}
        for key in GAUGES:
            values = [s[key] for s in self.samples if s[key] is not None]
            out[key] = {"max": max(values), "mean": sum(values) / len(values)} if values else None
        return out


def diff(after, before):
    # 测试前后各抓一次计数器，相减 = 这段测试期间服务端实际处理了多少
    if after is None or before is None:
        return None
    return {k: (after[k] - before[k]) if after[k] is not None and before[k] is not None else None for k in after}


def stream_request(prompt_ids, max_tokens):
    # 发一个流式请求，测这个请求的 TTFT / TPOT / e2e
    payload = {
        "model": args.model, "prompt": prompt_ids, "max_tokens": max_tokens,
        "ignore_eos": True,                              # 不许提前结束，强制生成满 max_tokens 个，保证可比
        "temperature": 0,                                # 不随机
        "stream": True,                                  # 流式返回，才能测首字时间
        "stream_options": {"include_usage": True},       # 最后一块附带 token 用量统计
    }
    request = Request(BASE + "/v1/completions", data=json.dumps(payload).encode(), headers=HEADERS)
    started = perf_counter()                             # 开始计时
    ttft = None
    usage = None
    with urlopen(request, timeout=args.timeout) as response:
        for raw in response:                             # 一行一行读服务端推过来的数据（SSE 格式）
            line = raw.decode().strip()
            if not line.startswith("data:"):            # 只处理 data: 开头的行
                continue
            data = line[5:].strip()
            if data == "[DONE]":                         # 结束标记
                break
            chunk = json.loads(data)
            if ttft is None and chunk.get("choices"):    # 第一次收到生成内容 → 记下首字延迟
                ttft = perf_counter() - started
            if chunk.get("usage"):                       # 记下用量统计
                usage = chunk["usage"]
    e2e = perf_counter() - started                       # 总耗时
    if usage is None or ttft is None:                    # 没收到内容或用量 → 服务配置有问题
        raise RuntimeError("Stream ended without tokens or usage; is stream_options supported?")
    if (usage["prompt_tokens"], usage["completion_tokens"]) != (len(prompt_ids), max_tokens):  # 核对：服务端算的 token 数必须和我们发的一致
        raise RuntimeError(f"Unexpected token counts {usage}, wanted {(len(prompt_ids), max_tokens)}")
    out = usage["completion_tokens"]
    return {
        "ttft_ms": ttft * 1000, "e2e_ms": e2e * 1000,    # 秒 → 毫秒
        "tpot_ms": (e2e - ttft) * 1000 / (out - 1) if out > 1 else None,  # 首字之后的时间 ÷ 剩下的 token 数
        "prompt_tokens": usage["prompt_tokens"], "completion_tokens": out,
    }


def percentile(values, q):
    # 算第 q 百分位数（线性插值）。P99 = 99% 的请求都比这个快
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    k = (len(values) - 1) * q / 100
    lo = int(k)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def dist(samples, key):
    # 对某个指标算 P50 / P90 / P99，外加样本数
    return {f"p{q}": percentile([s[key] for s in samples], q) for q in (50, 90, 99)} | {"n": len(samples)}


def goodput(samples, elapsed, tpot_limit):
    # goodput：首字延迟和打字速度都达标的“合格请求”有多少、占比多少、每秒几个
    ok = sum(1 for s in samples if s["ttft_ms"] <= args.slo_ttft_ms
             and (s["tpot_ms"] is None or s["tpot_ms"] <= tpot_limit))
    return {"tpot_limit_ms": tpot_limit, "ttft_limit_ms": args.slo_ttft_ms,
            "ok_requests": ok, "ok_fraction": ok / len(samples), "ok_requests_per_s": ok / elapsed}


def gauge_note(gauges, server):
    # 打印用：峰值在跑几个、峰值排队几个、KV 峰值占用、抢占次数
    parts = []
    for key, label in (("running", "跑"), ("waiting", "排队")):
        if gauges.get(key):
            parts.append(f"{label}≤{gauges[key]['max']:.0f}")
    if gauges.get("kv_usage"):
        parts.append(f"KV≤{gauges['kv_usage']['max']:.0%}")
    if server and server.get("preemptions") is not None:
        parts.append(f"抢占 {server['preemptions']:.0f}")
    return ", " + " ".join(parts) if parts else ""


def run_cell(group, concurrency):
    # 跑一个“格子”：某一组实验（A/B）× 某一个并发档位，英文和阿语各跑一遍
    output = {"en": args.output_tokens,                  # 英文生成数
              "ar": args.output_tokens if group == "A" else round(args.output_tokens * args.ar_ratio)}  # 阿语：A 组同样多；B 组乘以倍数
    cell = {"group": group, "concurrency": concurrency, "output_tokens": output, "languages": {}}
    with ThreadPoolExecutor(max_workers=concurrency) as pool:  # 开 concurrency 个线程 = 同时在线的用户数
        for lang in ("en", "ar"):
            prompts = [blocks[i % len(blocks)][lang] for i in range(args.warmup + args.requests)]  # 轮流取块，不够就循环复用
            list(pool.map(lambda p: stream_request(p, output[lang]), prompts[:args.warmup]))  # 先跑预热请求，结果丢掉
            before = scrape_metrics()                    # 正式测试前抓一次服务端计数器
            started = perf_counter()
            with GaugeSampler() as gauges:               # 测试期间后台抽样：正在跑几个、排队几个、KV 占多少
                samples = list(pool.map(lambda p: stream_request(p, output[lang]), prompts[args.warmup:]))  # 正式测试
            elapsed = perf_counter() - started           # 这一轮总耗时
            server = diff(scrape_metrics(), before)      # 测试后再抓一次，相减
            prompt_total = sum(s["prompt_tokens"] for s in samples)     # 总输入 token
            output_total = sum(s["completion_tokens"] for s in samples)  # 总输出 token
            result = {
                "elapsed_s": elapsed,
                "ttft_ms": dist(samples, "ttft_ms"), "tpot_ms": dist(samples, "tpot_ms"),
                "e2e_ms": dist(samples, "e2e_ms"),
                "input_tokens_per_s": prompt_total / elapsed, "output_tokens_per_s": output_total / elapsed,  # 吞吐量
                "requests_per_s": len(samples) / elapsed,
                "goodput_same_tpot": goodput(samples, elapsed, args.slo_tpot_ms),  # 用同一个 TPOT 标准算合格率
                "server_counters_delta": server,
                "server_gauges": gauges.summary(),       # 排队、抢占的证据：看拐点用
                "samples": samples,                    # 原始数据全部保留，方便以后重新分析
            }
            if lang == "ar":
                # Same reading speed per unit of content: Arabic needs ratio-times more tokens.
                # 阿语额外算一版：同样内容阿语 token 更多，所以每个 token 要更快才算“读起来一样快”
                result["goodput_content_adjusted"] = goodput(samples, elapsed, args.slo_tpot_ms / args.ar_ratio)
            cell["languages"][lang] = result
            print(f"  {group} c={concurrency:<3} {lang}: TTFT p50 {result['ttft_ms']['p50']:.0f} ms, "
                  f"TPOT p50 {result['tpot_ms']['p50'] or 0:.1f} ms, out {result['output_tokens_per_s']:.0f} tok/s, "
                  f"in {result['input_tokens_per_s']:.0f} tok/s"
                  f"{gauge_note(result['server_gauges'], server)}", flush=True)  # 实时打印这一格的关键数字
    return cell


# ---------- 4. 记录运行环境（让结果可复现、可审计） ----------
def run(cmd):
    # 执行一个外部命令，返回输出；失败就返回 None（比如机器上没装 docker）
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment():
    smi = run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])  # 显卡型号、驱动、显存
    header = run(["nvidia-smi"]) or ""
    cuda = re.search(r"CUDA(?: UMD)? Version:\s*([\d.]+)", header)  # 从 nvidia-smi 输出里找 CUDA 版本
    env = {
        "date_utc": datetime.now(timezone.utc).isoformat(),          # 运行时间
        "gpu": smi, "cuda_driver_api": cuda.group(1) if cuda else None,
        "host": platform.platform(), "python": platform.python_version(),  # 系统和 Python 版本
        "repo_commit": run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),  # 代码当前的 git 提交号
        "repo_dirty": bool(run(["git", "-C", str(ROOT), "status", "--porcelain", "--", "scripts"])),  # scripts/ 下有没有未提交的改动
    }
    try:
        env["vllm_version"] = json.loads(get("/version")).get("version")  # vLLM 版本
    except (OSError, ValueError):
        env["vllm_version"] = None
    if args.container:                                   # 如果给了 Docker 容器名，记录镜像和启动参数
        info = run(["docker", "inspect", args.container, "--format",
                    "{{json .Config.Image}}|{{json .Image}}|{{json .Args}}"])
        if info:
            image, image_id, launch = (json.loads(part) for part in info.split("|", 2))
            env |= {"image": image, "image_id": image_id, "launch_args": launch,
                    "image_repo_digests": run(["docker", "image", "inspect", image_id,
                                               "--format", "{{json .RepoDigests}}"]),  # 镜像的唯一摘要
                    "prefix_caching_disabled_flag": "--no-enable-prefix-caching" in launch,  # 确认前缀缓存是否关掉了
                    "env_recorded_from": "docker inspect"}                               # 这几项是机器读出来的
    if "image" not in env:                               # Docker 读不到（Pod 里本来就没有 Docker）→ 用命令行给的值
        env |= {"image": args.image, "image_id": None, "image_repo_digests": None,
                "launch_args": args.launch_args,
                # 只有拿到启动参数才判断前缀缓存；什么都没给就记 null，不假装是 false
                "prefix_caching_disabled_flag":
                    ("--no-enable-prefix-caching" in args.launch_args) if args.launch_args else None,
                # 标明来源：flags 是人手填的，可能和服务实际参数不符；none 是连填都没填
                "env_recorded_from": "--image/--launch-args flags" if (args.image or args.launch_args) else None}
    return env


# ---------- 5. 主流程 ----------
models = json.loads(get("/v1/models"))                   # 问服务端：你在跑哪些模型？
served = [m["id"] for m in models.get("data", [])]
if args.model not in served:                             # 要测的模型不在 → 直接退出
    raise SystemExit(f"Model {args.model!r} not served; server has {served}")
if max_prompt + max(args.output_tokens, round(args.output_tokens * args.ar_ratio)) > (
        models["data"][served.index(args.model)].get("max_model_len") or 10**9):  # 最长输入 + 最长输出 不能超过模型的上下文长度上限
    raise SystemExit("Longest prompt + output exceeds the server's max_model_len")

env = environment()                                      # 记录环境
print(f"{len(blocks)} same-content prompt blocks, Arabic/English prompt token ratio {prompt_ratio:.3f}")
cells = [run_cell(g, c) for g in args.groups for c in args.concurrency]  # 核心：把所有 组×并发 的格子挨个跑完
hits = [lang["server_counters_delta"]["prefix_cache_hits"] for cell in cells for lang in cell["languages"].values()
        if lang["server_counters_delta"] and lang["server_counters_delta"]["prefix_cache_hits"] is not None]
env["prefix_cache_hits_during_run"] = sum(hits) if hits else None  # 整个测试期间缓存命中总数（理想为 0）

# ---------- 6. 写报告 ----------
args.out.mkdir(parents=True, exist_ok=True)              # 建输出目录
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")  # 时间戳，用作文件名，避免覆盖旧结果
settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}  # 所有参数存档（路径转成字符串才能写 JSON）
report = {
    "settings": settings | {"load": "closed-loop: fixed concurrency, next request starts when one finishes"},  # 说明压测方式：闭环，完成一个才发下一个
    "prompts": {"blocks": len(blocks), "requests_per_language": args.requests,
                "unique_blocks_used": min(len(blocks), args.warmup + args.requests),  # 实际用到几个不同的块
                "en_tokens_mean": sum(len(b["en"]) for b in blocks) / len(blocks),    # 英文 prompt 平均 token 数
                "ar_tokens_mean": sum(len(b["ar"]) for b in blocks) / len(blocks),    # 阿语 prompt 平均 token 数
                "ar_en_prompt_ratio": prompt_ratio,
                "sentences_mean": sum(b["sentences"] for b in blocks) / len(blocks),  # 每块平均几句话
                "tokenizer_sha256": tokenizer_sha256},
    "environment": env,
    "cells": cells,                                      # 所有测试结果
}
path = args.out / f"bench-{stamp}.json"
path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")  # 写出 JSON 报告
print(path)                                              # 打印报告位置
