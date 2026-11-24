import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Benchmark equal-length Arabic and English token prompts.")
parser.add_argument("model", help="Model name advertised by vLLM")
parser.add_argument("--tokenizer", help="Tokenizer ID or local path, defaults to model")
parser.add_argument("--revision", default="main")
parser.add_argument("--input", type=Path, default=ROOT / "data/processed/parallel.tsv")
parser.add_argument("--base-url", default="http://127.0.0.1:8000")
parser.add_argument("--input-tokens", type=int, default=128)
parser.add_argument("--output-tokens", type=int, default=32)
parser.add_argument("--requests", type=int, default=20, help="Requests per language")
parser.add_argument("--concurrency", type=int, default=4)
parser.add_argument("--out", type=Path, default=ROOT / "results/dryrun_5080")
args = parser.parse_args()
if min(args.input_tokens, args.output_tokens, args.requests, args.concurrency) < 1:
    parser.error("Token counts, requests and concurrency must be positive")

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model, revision=args.revision)
with args.input.open(encoding="utf-8-sig", newline="") as stream:
    pairs = list(csv.DictReader(stream, delimiter="\t"))
prompts = {"ar": [], "en": []}
for pair in pairs:
    encoded = {lang: tokenizer.encode(pair[lang], add_special_tokens=False) for lang in prompts}
    if all(len(tokens) >= args.input_tokens for tokens in encoded.values()):
        for lang, tokens in encoded.items():
            prompts[lang].append(tokens[:args.input_tokens])
    if len(prompts["ar"]) == args.requests:
        break
if len(prompts["ar"]) < args.requests:
    parser.error(f"Found only {len(prompts['ar'])} eligible aligned pairs. Lower --input-tokens or --requests.")

headers = {"Content-Type": "application/json"}
if api_key := os.environ.get("VLLM_API_KEY"):
    headers["Authorization"] = f"Bearer {api_key}"


def measure(tokens):
    payload = {
        "model": args.model, "prompt": tokens, "max_tokens": args.output_tokens,
        "ignore_eos": True, "temperature": 0, "stream": False,
    }
    request = Request(
        args.base_url.rstrip("/") + "/v1/completions",
        data=json.dumps(payload).encode(), headers=headers,
    )
    started = perf_counter()
    with urlopen(request, timeout=120) as response:
        usage = json.load(response)["usage"]
    latency_ms = (perf_counter() - started) * 1000
    if (usage["prompt_tokens"], usage["completion_tokens"]) != (args.input_tokens, args.output_tokens):
        raise RuntimeError(f"Server returned unexpected token lengths: {usage}")
    return {"latency_ms": latency_ms, **usage}


results = {}
with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
    for lang, inputs in prompts.items():
        started = perf_counter()
        samples = list(pool.map(measure, inputs))
        elapsed = perf_counter() - started
        latencies = sorted(sample["latency_ms"] for sample in samples)
        results[lang] = {
            "p95_request_latency_ms": latencies[math.ceil(len(samples) * 0.95) - 1],
            "output_tokens_per_second": sum(row["completion_tokens"] for row in samples) / elapsed,
            "elapsed_seconds": elapsed, "samples": samples,
        }

args.out.mkdir(parents=True, exist_ok=True)
stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
metadata = vars(args) | {"input": str(args.input), "out": str(args.out)}
path = args.out / f"bench-{stamp}.json"
path.write_text(json.dumps({"settings": metadata, "results": results}, indent=2), encoding="utf-8")
print(path)
