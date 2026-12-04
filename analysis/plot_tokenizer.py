import argparse
from collections import defaultdict
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Plot Arabic/English token ratios by model.")
parser.add_argument("--input", type=Path, default=ROOT / "results/tokenizer/msa/audit.csv")
parser.add_argument("--output", type=Path, default=ROOT / "results/tokenizer/msa/inflation.png")
args = parser.parse_args()

import matplotlib.pyplot as plt

totals = defaultdict(lambda: [0, 0])
with args.input.open(encoding="utf-8", newline="") as stream:
    for row in csv.DictReader(stream):
        counts = totals[f"{row['model']} @ {row['revision']}"]
        counts[0] += int(row["ar_tokens"])
        counts[1] += int(row["en_tokens"])
ratios = {label: ar / en for label, (ar, en) in totals.items() if en}
if not ratios:
    parser.error("No models with a positive English token total")

fig, ax = plt.subplots(figsize=(9, max(2.5, len(ratios) * 0.5 + 1.5)), layout="constrained")
ax.barh(list(ratios), list(ratios.values()), color="#167D8D")
ax.axvline(1, color="#555555", linestyle="--")
ax.set_xlabel("Total Arabic tokens / total English tokens")
args.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.output, dpi=160)
