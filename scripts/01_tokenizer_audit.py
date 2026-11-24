import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Measure Arabic and English token counts on aligned pairs.")
parser.add_argument("--input", type=Path, default=ROOT / "data/processed/parallel.tsv")
parser.add_argument("--models", type=Path, default=ROOT / "configs/models.json")
parser.add_argument("--out", type=Path, default=ROOT / "results/tokenizer")
args = parser.parse_args()

from transformers import AutoTokenizer

raw = args.input.read_bytes()
pairs = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), delimiter="\t"))
models = json.loads(args.models.read_text(encoding="utf-8"))
if not pairs or not models or any(not row.get("ar") or not row.get("en") for row in pairs):
    parser.error("Supply a nonempty model list and aligned TSV with nonempty ar and en columns")

rows = []
for model in models:
    tokenizer = AutoTokenizer.from_pretrained(model["id"], revision=model["revision"])
    for pair_id, pair in enumerate(pairs, 1):
        ar = len(tokenizer.encode(pair["ar"], add_special_tokens=False))
        en = len(tokenizer.encode(pair["en"], add_special_tokens=False))
        rows.append({
            "model": model["id"], "revision": model["revision"], "pair_id": pair_id,
            "ar_tokens": ar, "en_tokens": en, "ar_en_ratio": ar / en if en else None,
        })

args.out.mkdir(parents=True, exist_ok=True)
with (args.out / "audit.csv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
(args.out / "audit.json").write_text(json.dumps({
    "input_sha256": hashlib.sha256(raw).hexdigest(), "rows": rows,
}, indent=2), encoding="utf-8")
