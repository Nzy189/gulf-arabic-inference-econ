# Gulf Arabic Inference Economics

**English** | [简体中文](README.zh-CN.md)

**What does it really cost to serve Arabic with an LLM, compared with English, for the same content?**

[![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![vLLM](https://img.shields.io/badge/vLLM-0.34.0-30A2FF)](https://github.com/vllm-project/vllm)
[![Docker](https://img.shields.io/badge/Docker-pinned%20digest-2496ED?logo=docker&logoColor=white)](https://hub.docker.com/r/vllm/vllm-openai)
[![CUDA](https://img.shields.io/badge/CUDA-13.4-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![GPU](https://img.shields.io/badge/GPU-RTX%205080%2016%20GB-76B900?logo=nvidia&logoColor=white)](#hardware-and-software)
[![Model](https://img.shields.io/badge/Model-Jais--3--7B--FP8-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/IFM/Jais-3-7B-FP8)
[![Dataset](https://img.shields.io/badge/Dataset-FLORES--200-F97316)](https://github.com/facebookresearch/flores)
[![Languages](https://img.shields.io/badge/Languages-Arabic%20%7C%20English-8A2BE2)](#method)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Week%201%20rehearsal-lightgrey)](#roadmap)

Many tokenizers split Arabic into more tokens than English. Because LLMs are billed per token and served per GPU, every extra token is a cost. This project measures that **"Arabic token tax"** at two levels and connects them:

1. **Tokenizer level:** how many more tokens the same text needs in Arabic, across seven models (7B to 27B).
2. **Serving level:** what those tokens mean for latency, throughput and GPU capacity under real concurrent load.

> **Status: preliminary.** All serving numbers below come from a single rehearsal on one consumer GPU (RTX 5080, Windows + Docker). They validate the method and the tooling, not production capacity. Week 2 repeats the matrix on rented data-center GPUs.

---

## TL;DR

| # | Finding | Evidence |
|---|---|---|
| 1 | **The Arabic token tax depends on the model, not the language.** Same Modern Standard Arabic text, Arabic-to-English token ratio from **0.96** to **1.63**. Qwen3-8B uses **61% more tokens** than Jais for the same Arabic content. An Arabic-focused model does not guarantee an Arabic-efficient tokenizer: Fanar-2, which reuses Gemma 3's tokenizer, sits at **1.47**. | 1,012 FLORES-200 sentence pairs, 95% bootstrap intervals, 3 independent cross-checks |
| 2 | **For Jais, an Arabic token is exactly as fast as an English one** (11.4 ms/token at concurrency 1, identical at every load level). The tax is only in the token count: the same content takes **+4.5% time**, against a measured repeat-noise floor of **0.2%**. | 16-cell A/B matrix, 1,056 requests, server and client token counts reconciled |
| 3 | **Concurrency throughput is capped by KV cache memory, not compute.** With a 1.4 GiB KV cache the GPU saturates at concurrency 16 (~880 tok/s). Raising the KV cache to 3.1 GiB lifts concurrency-32 throughput by **51%** and cuts median time-to-first-token from **4.1 s to 0.4 s**. | Controlled KV experiment: 1.4 / 2.5 / 3.1 / 3.8 GiB |
| 4 | **"Use all the VRAM" is a trap on Windows.** At 3.8 GiB the KV cache silently spilled into shared system memory: no error, but concurrency-16 throughput fell from 1,069 to 790 tok/s (**−26%**) and per-token latency rose by a third. The optimum is the largest size that does *not* spill. | Dedicated vs shared GPU memory counters during the run |

![Bar chart of Arabic to English token ratios for seven models, from 0.96 (ALLaM-7B) to 1.63 (Qwen3-8B)](analysis/arabic_token_tax.png)

![Line charts of throughput and median time to first token for KV cache sizes from 1.4 to 3.8 GiB, at 16 and 32 concurrent requests](analysis/kv_cache_size.png)

---

## Method

```mermaid
flowchart LR
    A[FLORES-200<br/>1,012 aligned<br/>EN / MSA /<br/>Egyptian pairs] --> B[Tokenizer audit<br/>7 models<br/>bootstrap 95% CI]
    B --> C[Per-model<br/>Arabic/English<br/>ratio<br/>Jais = 1.0482]
    A --> D[Same-content<br/>prompts<br/>~526 EN tokens<br/>~546 AR tokens]
    C --> E[Serving<br/>benchmark<br/>vLLM, streaming<br/>groups A/B<br/>x 4 concurrency<br/>x 2 languages]
    D --> E
    E --> F[TTFT, TPOT,<br/>throughput,<br/>goodput,<br/>preemptions,<br/>cost per unit<br/>of content]
```

### Design decisions, and why

The reasoning behind the design, the decisions that changed and the checks are in [`docs/engineering_notes.md`](docs/engineering_notes.md).

| Decision | Why it matters |
|---|---|
| **Same-content prompts.** English and Arabic prompts carry the *same* FLORES sentences, so the Arabic prompt is longer exactly by the tokenizer tax. | Compares languages, not different texts. |
| **Two experiment groups.** Group A: both languages generate 256 tokens (*is an Arabic token slower?*). Group B: Arabic generates 256 x the model's own ratio = 268 tokens (*what does the same content cost?*). | Separates per-token speed from per-content cost. Mixing the two hides where the tax comes from. |
| **Each model uses its own ratio.** Jais 1.0482 gives 268 output tokens; Qwen3-8B (1.628) would give 417. | The tax is model-specific (finding 1). Borrowing another model's ratio would be wrong. |
| **Prefix caching disabled, and verified.** Launch flag plus server counter: 0 cache hits in every cell. | Repeated prompts would otherwise skip prefill and flatter time-to-first-token. |
| **Pre-tokenized prompts plus reconciliation.** Prompts are sent as token IDs; per cell, the server's `prompt_tokens` and `generation_tokens` counters must equal the client's own counts. | Proves every request ran at its intended length (they matched exactly in all 16 cells). |
| **Fixed output length** (`ignore_eos`). | Removes answer-length variance, so the timing differences are the tokenizer's alone. |
| **A built-in noise ruler.** Group A English and Group B English are the same experiment run twice. | Measured noise: TPOT within 0.1 ms, throughput within 0.5%. A difference smaller than that is not a finding. |
| **Content-adjusted SLO.** Arabic is also scored against a TPOT limit of 50 / 1.0482 = 47.7 ms. | An Arabic token carries less content, so a fair latency bar is tighter. |
| **Full provenance in every result file.** GPU, driver, CUDA, vLLM version, Docker image digest, model revision, launch flags, git commit plus a "dirty tree" flag. | Any number can be traced back to its exact code and setup. The formal run was made from a clean commit. |
| **Written predictions before every run.** | The misses are the most useful part (see below). |

### Tokenizer audit quality checks

- **Bootstrap 95% intervals:** 1,000 resamples of the 1,012 pairs, with replacement and kept as pairs.
- **Three independent cross-checks:**
  - before and after a script rewrite, all 10,120 per-sentence rows were identical;
  - a separate numpy implementation reproduced the intervals within 0.003;
  - ALLaM re-counted with its native tooling differed by only 2 tokens in total.

---

## Results

### 1. Tokenizer: Arabic-to-English token ratio (FLORES-200 devtest, 1,012 pairs)

| Model | English tokens | MSA tokens | MSA ratio [95% CI] | Egyptian ratio | MSA tokens vs Jais |
|---|---:|---:|---|---:|---:|
| ALLaM-7B | 29,443 | 28,370 | 0.964 [0.954, 0.973] | 0.965 | +2% |
| **Jais-3-7B** | 26,573 | **27,855** | 1.048 [1.037, 1.059] | 1.041 | baseline (lowest) |
| Ministral-3-8B | 27,827 | 34,554 | 1.242 [1.229, 1.255] | 1.279 | +24% |
| Qwen3.5-9B | 27,530 | 36,028 | 1.309 [1.296, 1.322] | 1.340 | +29% |
| Qwen3-8B | 27,621 | 44,978 | 1.628 [1.611, 1.648] | 1.630 | +61% |
| Qwen3.8-27B | 27,530 | 36,028 | 1.309 [1.296, 1.322] | 1.340 | +29% |
| Fanar-2-27B | 27,114 | 39,881 | 1.471 [1.454, 1.487] | 1.433 | +43% |

Llama-3.1-8B was on the initial shortlist but is excluded: Arabic is not among its officially supported languages. Qwen3.8-27B and Fanar-2-27B were added on 2026-12-17; re-running the audit left every number for the original five models unchanged. Qwen3.8-27B matches Qwen3.5-9B exactly because the two share the same vocabulary and merge rules (Qwen3.8 only adds seven audio special tokens). Fanar-2-27B is an Arabic-focused model built on Gemma 3 and keeps Gemma 3's tokenizer unchanged.

Two different questions, two different winners:

- **Lowest Arabic/English ratio:** ALLaM. But that is partly because its tokenizer splits *English* finely, which inflates the denominator.
- **Fewest Arabic tokens in absolute terms:** Jais.

For cost, the absolute count is the number that pays the bill.

### 2. Serving: where one 16 GB GPU saturates (Jais-3-7B-FP8, Group A English, KV cache 1.4 GiB)

![Line charts of throughput and time to first token at 1, 8, 16 and 32 concurrent requests](analysis/concurrency_limit.png)

| Concurrency | TTFT p50 / p99 | TPOT p50 / p99 | Output throughput | Preemptions | Goodput* |
|---:|---|---|---:|---:|---:|
| 1 | 51 / 62 ms | 11.4 / 11.4 ms | 87 tok/s | 0 | 100% |
| 8 | 145 / 230 ms | 12.5 / 12.9 ms | 612 tok/s | 0 | 100% |
| 16 | 267 / 2,481 ms | 14.0 / 24.9 ms | 885 tok/s | 16 | 94% |
| 32 | 4,129 / 7,714 ms | 14.0 / 25.6 ms | 883 tok/s | 19 | 27% |

\*Goodput = share of requests meeting TTFT ≤ 1,500 ms **and** TPOT ≤ 50 ms (rehearsal SLO).

**How to read it:**

- **Concurrency 1 to 8:** throughput grows **7x** while each token gets only 10% slower. Continuous batching shares one pass over the weights across all requests in the batch.
- **Concurrency 16 to 32:** throughput is **flat**. The extra requests only queue, and median TTFT grows 15x.
- **Arabic rows:** identical to English within noise in all 16 cells.

### 3. The Arabic tax in time (Group B vs Group A, Arabic, median end-to-end latency)

![Bar chart of extra time for the same content in Arabic (4.3% to 4.8%) next to repeat noise (0.1% to 0.2%)](analysis/arabic_time_tax.png)

| Concurrency | Arabic, 256 tokens | Arabic, 268 tokens (same content as English) | Extra |
|---:|---:|---:|---:|
| 1 | 2,949 ms | 3,082 ms | +4.5% |
| 8 | 3,352 ms | 3,499 ms | +4.4% |
| 16 | 3,862 ms | 4,030 ms | +4.3% |
| 32 | 7,766 ms | 8,136 ms | +4.8% |

**Theory check:** at concurrency 1, the 12 extra tokens should cost 12 x 11.4 ms = 137 ms. Measured: 133 ms.

**What it means for cost:** per GPU-hour, Jais serves about **4.6% less Arabic content** than English content. The tax is small but clearly measurable.

### 4. KV cache size vs capacity (concurrency 32, Group A English, non-formal experiment)

| KV cache | Token capacity | Running at once | Preemptions | Output throughput | TTFT p50 / p99 | TPOT p50 | Goodput | Shared GPU memory |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| 1.4 GiB | 10,176 | 17 | 19 | 883 tok/s | 4,129 / 7,714 ms | 14.0 ms | 27% | 249 MiB (baseline) |
| 2.5 GiB | 18,176 | 31 | 17 | 1,253 tok/s | 523 / 4,150 ms | 17.2 ms | 86% | 249 MiB |
| **3.1 GiB** | **22,528** | **32** | **10** | **1,334 tok/s** | **421 / 873 ms** | 17.6 ms | **100%** | 249 MiB |
| 3.8 GiB | 27,648 | 32 | 0 | 1,146 tok/s | 541 / 1,286 ms | 26.0 ms | 100% | **760 MiB (spilled)** |

**Concurrency 1 did not change at all** (11.5 vs 11.4 ms/token). A single request uses less than 10% of the KV cache.

**The mental model:**

- **Single-request speed is set by memory bandwidth.** Every decoded token reads about 9 GB of weights; at 960 GB/s that gives a floor of about 9.4 ms per token, against 11.4 ms measured.
- **Concurrent throughput is set by how much VRAM is left for the KV cache.**

---

## What I got wrong, and what it taught me

I wrote predictions before each run and compared them afterwards:

| Prediction | Reality | Lesson |
|---|---|---|
| The KV cache holds about 13 full requests (10,176 / ~780 tokens), so 13 run at once and the rest wait. | **16–17 ran at once.** | vLLM appears to admit a request once its *prompt* fits, then **preempts** (evicts it and resumes it later) when the cache fills mid-generation; the exact admission rule is still to be confirmed in the source. Either way, overload shows up as preemption *and* queueing, not queueing alone. |
| Concurrency-16 p99 TTFT ≈ 3.6 s, from queueing. | 2.0–2.8 s, from preemption and recompute. | The right number for the wrong reason is still a wrong model. |
| A/B Arabic difference (~5%) "may be lost in noise". | +4.5% with a 0.2% noise floor. | Measure the noise floor first. It turned a "maybe" into a finding. |
| Two SLO definitions would barely differ. | Identical in every cell. | Correct, but only because TTFT, not TPOT, was the binding constraint here. |
| More KV cache is always better. | 3.8 GiB was slower than 3.1 GiB. | Under Windows/WDDM, over-allocation spills silently. Watch the shared-memory counter, not just "out of memory" errors. |

Also learned along the way: a "98% GPU utilization" reading only means the GPU always had work. It does not mean compute was saturated, since concurrency 16 and 32 showed the same utilization and the same throughput.

---

## Limitations

- **One GPU, one run:** a consumer RTX 5080 under Windows + WSL2 Docker. The 1.4 GiB KV cache in the formal matrix was deliberately conservative.
- **Synthetic workload:**
  - prompts are concatenated news sentences that the model continues, not real chat;
  - `ignore_eos` forces fixed lengths and reasoning mode is off;
  - load is closed-loop with fixed concurrency, not random user arrivals.
- **No quality evaluation yet.** Fewer tokens does not mean better Arabic.
- **Jais has an unusually small tax (1.05).** The serving-level tax for general-purpose models (1.24–1.63) has not been measured yet.
- **Gulf Arabic itself is not measured yet.** FLORES-200 covers Modern Standard Arabic and Egyptian Arabic only; a Gulf-dialect corpus (MADAR) is planned. Egyptian results must not be generalized to Gulf dialects.
- **Before publishing externally:**
  - calibration against published tokenizer numbers is still pending;
  - model and dataset licenses still need review.

## Roadmap

- [x] Week 1: tokenizer audit (7 models; two added on 2026-12-17) and serving-benchmark rehearsal on RTX 5080 (Jais only)
- [x] Token-ratio chart with confidence intervals, and a cloud runbook (quotes, auto-shutdown, teardown checklist) — [`docs/week2_cloud_runbook.md`](docs/week2_cloud_runbook.md), 16 steps
- [ ] Week 2: rerun the A/B matrix on a data-center GPU (H100 SXM) for six models, all with 8-bit (FP8) weights: Jais-3-7B, ALLaM-7B, Ministral-3-8B, Qwen3.5-9B, Qwen3.8-27B, Fanar-2-27B (Arabic same-content output: 247 to 377 tokens, from each model's own ratio)
- [ ] Cost per unit of content (USD per million English-equivalent tokens) from `configs/hardware_prices.json`
- [ ] Arabic quality evaluation, so cost can be traded against quality
- [ ] Gulf-dialect corpus (MADAR) and calibration against published numbers

---

## Reproduce

**Tokenizer audit** (reads FLORES-200 devtest from `data/flores200_dataset/devtest`):

```sh
python -m pip install -r requirements.txt
python scripts/01_tokenizer_audit.py
python data/prepare_parallel.py path/to/aligned.tsv --license LICENSE_ID
```

**Serving benchmark, Windows + Docker** (the setup used for the results above):

```powershell
powershell -File scripts\02_serve_vllm.ps1 -KvCacheGiB 1.4
python scripts\run_bench.py IFM/Jais-3-7B-FP8 --tokenizer <local model dir> --revision 93f9b223e097ffa344e9dfb83b794dd212c3a55b --ar-ratio 1.0482 --container jais-fp8
```

**Serving benchmark, Linux GPU host:**

```sh
bash scripts/02_serve_vllm.sh <model> --no-enable-prefix-caching
bash scripts/03_run_bench.sh <model> --tokenizer <dir> --revision <rev> --ar-ratio <ratio>
```

One benchmark call runs the full matrix: 2 groups x 4 concurrency levels x 2 languages, with 64 measured requests plus 2 warm-up requests per cell. It writes one JSON file with every percentile, the server counters, sampled queue/KV gauges and the environment metadata.

### Hardware and software

| Component | Version |
|---|---|
| GPU | NVIDIA GeForce RTX 5080, 16 GB (driver 617.42, CUDA driver API 13.4) |
| Serving | vLLM 0.34.0, `vllm/vllm-openai` image pinned by digest |
| Model | `IFM/Jais-3-7B-FP8` at revision `93f9b22`, max context 4,096, max 32 sequences |
| Host | Windows 11, Docker Desktop (WSL2), Python 3.14 |

## Repository layout

```text
configs/        Model revisions, hardware price assumptions, SLA thresholds
data/           Parallel-corpus preparation (raw and processed data are git-ignored)
scripts/        01 tokenizer audit · 02 vLLM launch (PowerShell / bash) · run_bench.py benchmark
analysis/       Plotting scripts and the charts above
results/        Local outputs (git-ignored; only folder placeholders are tracked)
docs/           Engineering notes (English) and cloud benchmark runbook (Chinese)
tools/chat/     Minimal local chat page for manually probing the served model
```

## Data hygiene

- Corpus text, model weights, credentials and large logs are never committed.
- Every prepared corpus records its source, license, Arabic variety, checksum and pair count.
- Text is normalized to NFC; empty and duplicate pairs are dropped; pairing is preserved.
- Model and tokenizer revisions are pinned to immutable commit hashes.

## License

Code and documentation: [MIT](LICENSE) © 2026 Montana.

Models and datasets keep their own licenses: FLORES-200, Jais, ALLaM, Qwen, Ministral and Fanar are each governed by their publishers' terms.
