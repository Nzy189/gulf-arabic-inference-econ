"""画阿语 token 倍数对比图：7 个模型 × 标准阿语、埃及方言，带 95% 区间（模型以 summary.csv 为准）。

用法：.venv\\Scripts\\python.exe analysis\\plot_token_tax.py
读 results/tokenizer/summary.csv（01_tokenizer_audit.py 的输出），写 analysis/arabic_token_tax.png。
运行时把画进图里的每个数打印出来，方便和 summary.csv 核对。
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Plot Arabic/English token ratios with 95% intervals.")
parser.add_argument("--input", type=Path, default=ROOT / "results/tokenizer/summary.csv")
parser.add_argument("--output", type=Path, default=ROOT / "analysis/arabic_token_tax.png")
args = parser.parse_args()

import matplotlib.pyplot as plt  # 放在参数解析之后：只看 --help 时不用加载 matplotlib

# 专门为阿语训练的模型；其余都算通用模型。
# Fanar-2 是阿语模型，但分词器原样用的 Gemma 3，所以它的倍数反映的是 Gemma 3 分词器
ARABIC_MODELS = {"inception42/Jais-3-7B", "humain-ai/ALLaM-7B-Instruct-preview", "QCRI/Fanar-2-27B-Instruct"}
# 两种阿语各一个颜色（已用 dataviz 校验脚本检查过色盲区分度）
LANGS = {"arb_Arab": ("Modern Standard Arabic", "#257de0"),
         "arz_Arab": ("Egyptian Arabic (dialect check)", "#f47230")}
# 图上用的短名字（和 README 倍数表一致）；没列的模型用仓库名
SHORT = {"humain-ai/ALLaM-7B-Instruct-preview": "ALLaM-7B",
         "mistralai/Ministral-3-8B-Instruct-2512-BF16": "Ministral-3-8B",
         "QCRI/Fanar-2-27B-Instruct": "Fanar-2-27B"}
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

# ---------- 读数据：{模型: {语言: (倍数, 下限, 上限)}} ----------
data = {}
with args.input.open(encoding="utf-8", newline="") as stream:
    for row in csv.DictReader(stream):
        if row["lang"] in LANGS:
            data.setdefault(row["model"], {})[row["lang"]] = (
                float(row["ratio_vs_en"]), float(row["ci_low"]), float(row["ci_high"]))
missing = [model for model, langs in data.items() if set(langs) != set(LANGS)]
if not data or missing:
    parser.error(f"summary.csv is missing Arabic rows for: {missing or 'all models'}")

# ---------- 排序：阿语模型一组、通用模型一组，组内按标准阿语倍数从小到大 ----------
def by_msa(model):
    return data[model]["arb_Arab"][0]

groups = [("Arabic-focused models", sorted((m for m in data if m in ARABIC_MODELS), key=by_msa)),
          ("General-purpose models", sorted((m for m in data if m not in ARABIC_MODELS), key=by_msa))]

# 每个模型占一行，两组之间空一行放组名；y 从上往下排
rows, headers, y = [], [], 0.0
for title, models in groups:
    if not models:
        continue
    headers.append((y, title))
    y += 0.8
    for model in models:
        rows.append((y, model))
        y += 1.0
    y += 0.4

# ---------- 画图 ----------
height = 0.62 * len(rows) + 2.6
fig, ax = plt.subplots(figsize=(9, height))
# 手动留边：上面放标题，下面放坐标轴名和图注（约束布局不会给图注留位置）
fig.subplots_adjust(left=0.17, right=0.97, top=1 - 0.75 / height, bottom=1.05 / height)
bar_h, offset = 0.34, 0.19  # 两根条之间留出空隙
print(f"{'model':<46} {'lang':<9} {'ratio':>7}  95% interval")
for y_pos, model in rows:
    for shift, (lang, (label, color)) in zip((-offset, offset), LANGS.items()):
        ratio, low, high = data[model][lang]
        yy = y_pos + shift
        ax.barh(yy, ratio, height=bar_h, color=color, zorder=2)
        ax.errorbar(ratio, yy, xerr=[[ratio - low], [high - ratio]], fmt="none",
                    ecolor=TEXT, elinewidth=1, capsize=2.5, zorder=3)
        ax.text(high + 0.02, yy, f"{ratio:.2f}", va="center", ha="left", fontsize=9, color=TEXT)
        print(f"{model:<46} {lang:<9} {ratio:>7.4f}  [{low:.4f}, {high:.4f}]")

for y_pos, title in headers:
    ax.text(0, y_pos, title, ha="left", va="center", fontsize=10, fontweight="bold", color=TEXT_2)

ax.set_yticks([y_pos for y_pos, _ in rows])
ax.set_yticklabels([SHORT.get(model, model.split("/", 1)[1]) for _, model in rows], fontsize=10, color=TEXT)
ax.set_ylim(y - 0.2, -0.6)  # 反转 y 轴：第一组在上
ax.tick_params(axis="y", length=0)

# 英文基准线
ax.axvline(1.0, color=TEXT_2, linestyle="--", linewidth=1, zorder=1)
ax.text(1.0, -0.6, " English = 1.0", ha="left", va="top", fontsize=9, color=TEXT_2)

x_max = max(high for langs in data.values() for _, _, high in langs.values())
ax.set_xlim(0, x_max + 0.2)
ax.set_xlabel("Arabic tokens ÷ English tokens for the same content", color=TEXT)
ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(TEXT_2)
ax.tick_params(axis="x", colors=TEXT_2)

handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, color in LANGS.values()]
ax.legend(handles, [label for label, _ in LANGS.values()], loc="upper right", bbox_to_anchor=(1, 0.9),
          frameon=False, fontsize=9)
fig.suptitle("Arabic token tax: tokens needed for the same text, Arabic vs English",
             x=0.01, y=1 - 0.2 / height, ha="left", va="top", fontsize=12, color=TEXT)
fig.text(0.01, 0.005,
         "FLORES-200 devtest, 1,012 aligned sentences (encyclopedic/news text). Error bars: 95% bootstrap interval "
         "(1,000 resamples of sentence pairs).\nEgyptian Arabic is a dialect check only; it does not represent Gulf Arabic, "
         "which FLORES-200 does not cover.",
         ha="left", va="bottom", fontsize=7.5, color=TEXT_2)

args.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.output, dpi=160, facecolor="white")
print(f"Wrote {args.output}")
