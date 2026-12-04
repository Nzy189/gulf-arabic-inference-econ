#!/usr/bin/env bash
set -euo pipefail
model=${1:?Usage: bash scripts/02_serve_vllm.sh MODEL [vLLM args...]}
shift
exec vllm serve "$model" --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" "$@"
