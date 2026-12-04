# Gulf Arabic inference economics

This repository measures tokenizer inflation and serving performance for aligned Arabic and English text. Identify the Arabic variety in each corpus before drawing conclusions about Gulf Arabic.

## Day 1 workflow

```text
configs/                  Model revisions, hardware price assumptions, and SLA thresholds
data/                     Parallel corpus preparation
scripts/01_tokenizer_audit.py
scripts/02_serve_vllm.sh
scripts/03_run_bench.sh
results/tokenizer/         Per-pair audit JSON and CSV, plus comparison chart
results/dryrun_5080/       Local RTX 5080 rehearsal results
analysis/plot_tokenizer.py
```

Install the audit dependencies with `python -m pip install -r requirements.txt`. Select a public, licensed Arabic–English corpus in UTF-8 TSV format with Arabic first and English second. Use one aligned pair per line, with an optional `ar` and `en` header. Preparation accepts a local file or a direct HTTPS link to the TSV.

```sh
python scripts/01_tokenizer_audit.py
python analysis/plot_tokenizer.py --input results/tokenizer/msa/audit.csv --output results/tokenizer/msa/inflation.png
python data/prepare_parallel.py path/to/aligned.tsv --license LICENSE_ID
```

The audit reads FLORES-200 devtest from `data/flores200_dataset/devtest` (English, Modern Standard Arabic, Egyptian Arabic) and counts tokens without special tokens. It writes `summary.csv` with token ratios and 95% bootstrap intervals, per-pair counts under `msa/` and `egy/`, and `run_meta.json` with corpus hashes and package versions. Gated models are skipped unless `--include-gated` is set. The prepared TSV feeds the serving benchmark. The chart reports total Arabic tokens divided by total English tokens for each model revision.

On a GPU host with vLLM installed, start the server and run the benchmark from another terminal.

```sh
bash scripts/02_serve_vllm.sh Qwen/Qwen2.5-1.5B-Instruct
bash scripts/03_run_bench.sh Qwen/Qwen2.5-1.5B-Instruct --input-tokens 32 --output-tokens 16 --requests 5
```

The benchmark takes the first eligible aligned pairs, truncates each prompt to the requested token count, and sends token IDs to the completions endpoint. It verifies both token counts against server usage and records latency and throughput by language. Record GPU, driver, vLLM version, model revision, server flags, and run order when reporting results. Treat RTX 5080 rehearsal results as operational checks. Hardware rates and SLA thresholds are unset until project assumptions are approved.

## Data hygiene

- Store downloaded corpus files under `data/raw/` and normalized files under `data/processed/`. Git ignores both directories, local results, and PDFs.
- Record source, license, Arabic variety, and source checksum. Preparation writes source, license, checksum, and pair count beside the processed TSV. Supply `--sha256` to verify a known source checksum.
- Preserve pairing, normalize to NFC, collapse whitespace, and drop empty or duplicate pairs. Keep corpus text, model weights, credentials, and oversized logs out of commits.
- Pin model and tokenizer revisions to immutable identifiers and record dependency versions for published results. The starter model uses `main` for smoke testing.
- Review licenses, repository history, and any artifacts selected for publication before changing remote visibility.
