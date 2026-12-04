# Windows 版启动脚本：用 Docker 在本机 5080 上起 vLLM 服务（替代 02_serve_vllm.sh）
# 用法：powershell -File scripts\02_serve_vllm.ps1            起服务（后台容器）
#       powershell -File scripts\02_serve_vllm.ps1 -Chat      对话模式（配合 tools/chat）
#       docker logs -f jais-fp8                                 看日志
#       docker rm -f jais-fp8                                   停服务
param(
    [string]$ModelDir = "F:\HFSandbox\Models\Jais-3-7B-FP8",       # 已核对为 IFM/Jais-3-7B-FP8 @ 93f9b22
    [string]$ServedName = "IFM/Jais-3-7B-FP8",
    # v0.34.0 正式版；tag 后面钉死 digest，防止同名 tag 被换掉
    [string]$Image = "vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1",
    [string]$Name = "jais-fp8",
    [int]$MaxModelLen = 4096,          # 默认 512K，16 GB 显存撑不住
    # 直接指定 KV 缓存大小，不用 --gpu-memory-utilization 百分比
    # 实测显存账（GiB）：权重+基础开销 10.52，运算峰值 1.99，CUDA 图 0.16，启动时空闲 14.5/15.89
    # 0.78、0.85 都失败；vLLM 建议最多 1.68 GiB。取 1.4，给桌面（1.7–3.3 GB 波动）留余量
    # 每 token KV = 36 层 × 8 头 × 128 × 2(K,V) × 2 字节 = 144 KiB → 1.4 GiB ≈ 1 万 token
    [double]$KvCacheGiB = 1.4,
    # 指定 KV 大小后，启动检查仍按这个比例要求空闲显存（默认 0.92 = 14.6 GiB，桌面占着时不够）
    [double]$GpuMemUtil = 0.85,
    # 同时处理的请求上限。默认 256，会按 256 个请求预留运算显存（25 万词表的概率表很大），16 GB 卡上 KV 缓存只剩负数
    # 压测最高并发 32，设 32 刚好；它也是服务端并发上限，要写进结论
    [int]$MaxNumSeqs = 32,
    # 对话模式：加 Jais 官方的思考解析器，把"思考过程"和"回答"分开返回（给 tools/chat 用）
    # 压测走 /v1/completions，不经过对话模板，用不用这个开关不影响压测；但正式压测时不加，保持启动参数和冒烟测试一致
    [switch]$Chat
)
$ErrorActionPreference = "Stop"
$chatArgs = @()
if ($Chat) { $chatArgs = @("--reasoning-parser", "k2_horizon", "--chat-template-content-format", "string") }

docker run -d --name $Name --gpus all --ipc=host `
    -p 127.0.0.1:8000:8000 `
    -v "${ModelDir}:/models/jais:ro" `
    $Image `
    --model /models/jais `
    --served-model-name $ServedName `
    --trust-remote-code `
    --max-model-len $MaxModelLen `
    --kv-cache-memory ([int64]($KvCacheGiB * 1GB)) `
    --gpu-memory-utilization $GpuMemUtil `
    --max-num-seqs $MaxNumSeqs `
    --no-enable-prefix-caching `
    @chatArgs
# --trust-remote-code：运行模型自带代码，已通读确认无联网/执行命令/读写文件
# --no-enable-prefix-caching：关前缀缓存，否则同开头的请求会复用计算，测出来虚高
