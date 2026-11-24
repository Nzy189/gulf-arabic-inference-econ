import argparse
import csv
import hashlib
import json
import unicodedata
from pathlib import Path
from urllib.request import urlopen

parser = argparse.ArgumentParser(description="Prepare an aligned UTF-8 TSV from a local file or public HTTPS URL.")
parser.add_argument("source")
parser.add_argument("--license", required=True)
parser.add_argument("--sha256", help="Expected SHA-256 of the source bytes")
args = parser.parse_args()

if args.source.startswith("https://"):
    with urlopen(args.source, timeout=60) as response:
        raw = response.read()
else:
    raw = Path(args.source).read_bytes()
digest = hashlib.sha256(raw).hexdigest()
if args.sha256 and digest != args.sha256.lower():
    parser.error("Source SHA-256 mismatch")

pairs = {}
for line_number, row in enumerate(csv.reader(raw.decode("utf-8-sig").splitlines(), delimiter="\t"), 1):
    if line_number == 1 and row == ["ar", "en"]:
        continue
    if len(row) != 2:
        parser.error(f"Expected two tab-separated fields on line {line_number}")
    pair = tuple(" ".join(unicodedata.normalize("NFC", value).split()) for value in row)
    if all(pair):
        pairs[pair] = None
if not pairs:
    parser.error("No nonempty aligned pairs")

out = Path(__file__).resolve().parent / "processed"
out.mkdir(exist_ok=True)
with (out / "parallel.tsv").open("w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream, delimiter="\t")
    writer.writerow(["ar", "en"])
    writer.writerows(pairs)
(out / "parallel.meta.json").write_text(
    json.dumps({"source": args.source, "license": args.license, "sha256": digest, "pairs": len(pairs)}, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
