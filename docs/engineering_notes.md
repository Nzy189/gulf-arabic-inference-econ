# Engineering notes: how this experiment was designed, and why it changed

The [README](../README.md) reports the method and the results. This page explains the reasoning behind them, including the decisions I reversed and how I checked the numbers.

> **Status (2026-12-24):** the tokenizer audit and the single-GPU rehearsal are done. The six-model cloud run has not happened yet, so nothing here is a production capacity claim.

## 1. The question

**If a company serves the same content in Arabic instead of English, how much more GPU does it pay for?**

I split the cost into two factors, because they have different causes and need different experiments:

```text
cost of the same content  =  tokens needed for that content  x  cost of one token
                             (decided by the tokenizer)         (decided by GPU, model and load)
```

Terms used below:

| Term | Meaning |
|---|---|
| Token | The unit a model reads and writes. Each model's tokenizer splits text differently |
| Token ratio | Arabic tokens divided by English tokens for the same content. 1.31 means 31% more tokens |
| TTFT | Time to first token: how long a user waits before anything appears |
| TPOT | Time per output token after the first one |
| KV cache | GPU memory that holds what the model has read and written for each running request |
| Preemption | The server evicts a running request because the KV cache is full, then recomputes it later |
| FP8 / BF16 | Weights stored in 8 or 16 bits. FP8 needs about half the memory |

### Timeline

| Date (2026) | Step | What it settled |
|---|---|---|
| Nov 25 | Tokenizer audit, five models | The ratio depends on the model: 0.96 to 1.63 |
| Nov 26 | First server start and smoke test on an RTX 5080 | Where 16 GB of GPU memory goes |
| Dec 4 | Formal 16-cell matrix, then a KV cache experiment | Throughput was limited by KV cache memory |
| Dec 17 | Cloud plan: six models, GPU choice; two models added to the audit | What to rent and what to compare |
| Dec 22 | Rehearsal of the cloud runbook in the same container image | Which steps would have failed on paid hardware |
| Next | Six-model matrix on an H100 | Speed and cost per unit of content |

## 2. Design choices that shape the answer

**Same content in both languages.** Cutting every prompt to 512 tokens would have been easier, but for most of these models 512 Arabic tokens carry less content than 512 English ones, which is the effect I wanted to measure. So the English and Arabic prompts contain the same sentences, and the Arabic prompt is allowed to be longer.

**Two groups.** An Arabic token could be slower to produce, or the same content could simply need more tokens. The two groups test these separately:

| Group | English output | Arabic output | Question |
|---|---:|---:|---|
| A | 256 tokens | 256 tokens | Is an Arabic token slower to produce? |
| B | 256 tokens | 256 x the model's own ratio (268 for Jais) | What does the same content cost? |

For Jais, an Arabic token was no slower, and the same content took about 4.5% more time. With only one group I could not have said where the 4.5% came from.

**Ratio and absolute count.** ALLaM has the lowest ratio (0.96), partly because it splits English into more pieces than any of the other six models (29,443 tokens). Jais has a higher ratio but uses the fewest Arabic tokens (27,855 against ALLaM's 28,370). The ratio compares a model with itself, so I use the absolute count when comparing models.

**Arabic models with general tokenizers.** Fanar-2 is built for Arabic but keeps Gemma 3's tokenizer. Its ratio is 1.47, higher than Ministral (1.24) and Qwen3.5 (1.31), so being marketed as an Arabic model says little about token count.

## 3. Reasoning about capacity: a prediction, a miss, and a follow-up

I learned the most from this part, so it is written out step by step.

**Step 1: account for the memory.** On the 16 GB card, weights and base overhead took 10.5 GiB, peak working memory about 2 GiB and compiled graphs 0.16 GiB. After leaving room for the desktop, 1.4 GiB remained for the KV cache.

**Step 2: derive capacity from the model's config file.**

```text
per token   = layers x KV heads x head size x 2 (K and V) x 2 bytes
            = 36 x 8 x 128 x 2 x 2  =  147,456 bytes  (144 KiB)
1.4 GiB / 144 KiB                   =  about 10,194 tokens
reported by vLLM at startup         =  10,176 tokens   (0.2% apart)
```

**Step 3: predict.** A request needs about 780 tokens (prompt plus answer), and 10,176 / 780 is about 13. So I expected 13 requests to run and the rest to queue.

**Step 4: measure.** 16 to 17 ran at once. The capacity figure was right, but I had the wrong idea of how requests are admitted. A request arrives with only its prompt, about 547 tokens in Arabic, and takes up more space with every token it writes.

At concurrency 16, all the prompts fit at first (16 x 547 = 8,752 tokens). The remaining space then fills at 16 tokens per step, which takes about 90 steps, or roughly 1.3 seconds. After that the server has to evict a request.

**Step 5: test the explanation.** If KV memory is the limit, adding KV memory should reduce the evictions and raise throughput. I changed the KV cache size and kept the other launch settings:

| KV cache | Concurrency 16: preemptions | Concurrency 16: output | Concurrency 32: output | Concurrency 32: median TTFT |
|---:|---:|---:|---:|---:|
| 1.4 GiB | 16 | 885 tok/s | 883 tok/s | 4.1 s |
| 2.5 GiB | 0 | 1,069 tok/s | 1,253 tok/s | 0.5 s |
| 3.1 GiB | 0 | 1,026 tok/s | 1,334 tok/s | 0.4 s |
| 3.8 GiB | 0 | 790 tok/s | 1,146 tok/s | 0.5 s |

(Group A, English. KV cache runs above 1.4 GiB are a side experiment, not part of the formal matrix.)

At concurrency 16, 16 requests ran at once in both of the first two rows. Without evictions the output was 21% higher, which fits the explanation, since evicted work has to be redone.

**Step 6: explain the last row.** At 3.8 GiB, dedicated GPU memory stopped growing at about 15.3 GB while shared system memory rose from 249 to 760 MiB. Windows had moved part of the cache off the GPU without reporting an error, and output dropped. On this machine the best setting was the largest one that did not spill, and the shared memory counter is what shows a spill.

In this setup, a single request is limited by how fast the weights can be read from memory, while many concurrent requests are limited by how much memory is left for the KV cache. A faster GPU does not necessarily help with the second limit.

## 4. Decisions that changed

| Topic | Earlier | Now | Why it changed |
|---|---|---|---|
| Models to serve | Two: Jais and Qwen3-8B | Six | See below |
| Llama-3.1-8B | On the shortlist | Dropped | Arabic is not one of its officially supported languages, so it would not be a realistic candidate |
| Qwen3-8B | Main comparison model | Tokenizer audit only | Superseded by Qwen3.5-9B; benchmarking a model nobody would newly deploy answers the wrong question |
| Highest concurrency | 32 | 128 | A larger GPU may not saturate at 32, so the turning point could be missed |
| Requests per cell | 64 everywhere | 256 at concurrency 64 and 128 | 64 requests cannot fill even one full round at 128 |
| KV cache on the cloud GPU | Fixed size, as on the 5080 | vLLM default share of memory | The fixed size worked around a small card shared with a desktop; the default is closer to a real deployment |
| Where models are downloaded | Separate network volume and a cheap machine | Directly on the GPU machine | For a one-off run, fewer moving parts were worth some idle GPU time |

**From two models to six.** While reviewing the cloud plan I noticed that it listed two models, which I had never agreed to. The line had first appeared in a README rewrite and was then copied into two later documents and the budget, until it read like a settled decision. I reopened the question, had the current releases checked, and chose six:

- two with Arabic-specific tokenizers (Jais, ALLaM);
- one Arabic model on a general tokenizer (Fanar-2);
- three general-purpose models, including two Qwen sizes with identical token counts.

The two Qwen models have the same token ratio, so if their Arabic penalties differ, the tokenizer can be ruled out as the cause.

**Precision.** All six run with 8-bit weights, so the comparison does not mix 8-bit and 16-bit models. Only three have an official FP8 release. The other three are converted when the server starts, using a coarser scaling method. Comparing Arabic with English within one model is still fair. Comparing raw speed between an official and a converted model needs a caveat.

## 5. Choosing the GPU

On-demand prices from RunPod's price page, checked 2026-12-17:

| GPU | Memory | USD/hour | Decision |
|---|---:|---:|---|
| **H100 SXM** | 80 GB | 4.39 | **Chosen.** Widely deployed, so results are easier to compare |
| H200 | 141 GB | 5.29 | Fallback if no H100 is available; must be stated in the results |
| H100 PCIe | 80 GB | 2.89 | Slower memory, which matters directly for TPOT |
| RTX Pro 6000 | 96 GB | 2.69 | Cheaper with more memory, but less representative of the deployments in question |

An early argument against the H200 was that its results would be "too optimistic". I doubted that. It turned out to be half right, depending on the kind of result:

- **The Arabic/English ratio** is measured on the same card for both languages, so the card's speed should mostly cancel out.
- **Absolute numbers**, such as tokens per second or requests served, do depend on the card. Quoting H200 numbers as if they described an H100 would be too optimistic.

There is probably an exception, which I have not tested: once memory is full, Arabic's extra tokens fill it sooner, and a card with more memory delays that point.

I do not claim that the H100 is the best value, because that would need measured throughput on each card:

```text
USD per million output tokens = price per hour / (tokens per second x 3,600) x 1,000,000
```

## 6. Deciding whether to trust a number

Each check covers one kind of error, so the table also lists what it leaves open.

| Check | What it supports | What it does not |
|---|---|---|
| Old and new audit scripts agree on all 10,120 sentence counts | The rewrite broke nothing | That the original was right |
| A separate numpy implementation gives intervals within 0.003 | The interval calculation | The token counts themselves |
| ALLaM recounted with its native tokenizer: 2 tokens apart in total | ALLaM's counts | The other models |
| Server and client token counts match in all 16 cells | Every request had its intended length | That the workload is realistic |
| Zero prefix-cache hits | No request skipped work | Performance with caching on, which many real services use |
| The same English test run twice, about 0.2% apart in request time | 4.5% is a real difference | That it holds on other hardware |

Two readings are easy to misinterpret:

- **Narrow confidence intervals.** They mean the result would be similar on similar sentences. A script with a bug can still produce a narrow interval around a wrong number, and the interval says nothing about whether news and encyclopedia text resembles customer chats.
- **GPU utilization of 98%.** Concurrency 16 and 32 showed about the same utilization and the same throughput, yet the median wait for the first token was 15 times longer at 32.

## 7. Finding failures before paying for them

A rented GPU bills by the second, so I put the checks that would be most expensive to fail late at the front.

| Found before renting | What would have happened | Fix |
|---|---|---|
| A cloud pod is itself a container and cannot run Docker | The benchmark read its settings from Docker, so results would not show whether prefix caching was off | Added `--image` and `--launch-args`, and a field recording where the values came from |
| The Linux launch script left prefix caching on | Repeated prompts would have looked faster than they are | Caching is now off in the script, and every result file records it |
| The corpus is git-ignored, so it is not in the code bundle | No input data on the paid machine | Transferred separately, with a size check |
| The vLLM image has no `git` and no `python`, only `python3` | Several runbook commands would have failed | Runbook corrected, main steps rerun locally |
| The image always starts `vllm serve` | A plain `sleep infinity` start command would probably have been passed to vLLM as arguments | Start command replaces the entrypoint as well |
| The download check read whole weight files into memory | Possible crash on multi-gigabyte files | Reads in 1 MB blocks |

**Shutdown test first.** The first action on the cloud machine is a two-minute automatic shutdown test, before the 140 GB download. If it fails there, I lose a couple of minutes instead of the time spent downloading.

**Running the benchmark inside the pod.** Going through the provider's web proxy would add the same delay to both languages and dilute the ratio. To illustrate with made-up numbers, 200 ms against 260 ms is a ratio of 1.30, but adding 300 ms to both brings it down to 1.12.

**Testing without a GPU.** A small fake server with canned responses was enough to test whether results record their settings without Docker. It tests the recording logic only and says nothing about speed.

**Rehearsal result (Dec 22).** The main benchmark steps ran end to end on the RTX 5080 with Jais, in the exact image planned for the cloud: install `git`, restore the code, start the server, smoke test, reduced matrix, stop, restart. A deliberately missing model failed in 8 seconds and did not block the next start. This does not show that the other five models start, that concurrency 64 and 128 work, or that the cloud platform behaves as documented.

## 8. Still open

- **vLLM internals:** the exact rule for admitting a request (why 17 and not 18), and whether an evicted request is recomputed fully or partly. My explanation fits the measurements, but I have not confirmed it in the source.
- **One unexplained result:** at concurrency 16, English throughput was 4% lower with 3.1 GiB than with 2.5 GiB.
- **Calibration:** the audit has not been checked against published ratios.
- **Coverage:** the corpus has Modern Standard Arabic and Egyptian Arabic. Gulf Arabic is not measured, and Egyptian results should not be used in its place.
- **Quality:** this project does not measure answer quality, and fewer tokens does not mean better answers.
- **Licensing:** corpus and model terms still need a final review.

## 9. How the work was done

I set the scope and made the calls on models, hardware, budget and what may be claimed. I used an AI coding assistant for much of the code, the documentation drafts and the cross-checks. The numbers come from the scripts in this repository, and each benchmark result file records its code version, model revision and launch settings.
