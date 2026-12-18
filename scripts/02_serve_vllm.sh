#!/usr/bin/env bash
# Linux/云上版启动脚本：在 GPU 机器上起 vLLM 服务（Windows 本机用 02_serve_vllm.ps1）
# RunPod 的 Pod 里跑不了 Docker，所以这里直接在 Pod 内执行 vllm serve，不套容器。
#
# 用法：bash scripts/02_serve_vllm.sh MODEL [额外的 vLLM 参数...]
#   MODEL 可以是本地模型目录（如 /workspace/models/jais）或 Hub 仓库名
#   日志里会打印本次实际用的启动参数，原样抄给 run_bench.py 的 --launch-args
#
# 可用环境变量（都有默认值，按需覆盖）：
#   SERVED_NAME       /v1/models 里对外显示的模型名，默认就是 MODEL；
#                     MODEL 填本地目录时必须设成 configs/models_week2.json 里的仓库名
#   MAX_MODEL_LEN     上下文长度上限，默认 4096（和第 1 周本机压测一致）
#   MAX_NUM_SEQS      同时处理的请求上限，默认 128（云上最高并发档位就是 128）
#   QUANTIZATION      现场转 FP8 的模型填 fp8；官方已经是 FP8 的留空
#   TRUST_REMOTE_CODE 要运行模型自带代码的填 1（6 个模型里只有 Jais 需要）
#   HOST / PORT       监听地址和端口，默认 127.0.0.1:8000
#
# 不设 --kv-cache-memory：整张卡归自己用，走 vLLM 默认的显存比例（0.92），
# 更接近真实部署；KV 缓存能存多少 token 从启动日志里抄进结果。
set -euo pipefail
model=${1:?Usage: bash scripts/02_serve_vllm.sh MODEL [vLLM args...]}
shift

args=(
    --host "${HOST:-127.0.0.1}"
    --port "${PORT:-8000}"
    --served-model-name "${SERVED_NAME:-$model}"
    --max-model-len "${MAX_MODEL_LEN:-4096}"
    --max-num-seqs "${MAX_NUM_SEQS:-128}"
    --no-enable-prefix-caching
)
# --no-enable-prefix-caching：关前缀缓存，否则同开头的请求会复用计算，测出来虚高
if [[ -n "${QUANTIZATION:-}" ]]; then
    args+=(--quantization "$QUANTIZATION")   # 启动时把 BF16 权重现场转成 FP8（整张量一个缩放，和官方 FP8 的分块缩放不同，结论里要注明）
fi
if [[ -n "${TRUST_REMOTE_CODE:-}" ]]; then
    args+=(--trust-remote-code)              # 运行模型自带代码；Jais 的已通读确认无联网/执行命令/读写文件
fi

# 把本次实际参数打到 stderr，照抄给 run_bench.py --launch-args
echo "launch args: ${args[*]} $*" >&2
exec vllm serve "$model" "${args[@]}" "$@"
