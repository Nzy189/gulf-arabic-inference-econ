"""画阿语 token 倍数对比图：7 个模型 × 标准阿语、埃及方言，带 95% 区间（模型以 summary.csv 为准）。

用法：.venv\\Scripts\\python.exe analysis\\plot_token_tax.py
读 results/tokenizer/summary.csv（01_tokenizer_audit.py 的输出），写 analysis/arabic_token_tax.png；
加 --lang zh 则写中文版 analysis/arabic_token_tax.zh-CN.png。
运行时把画进图里的每个数打印出来，方便和 summary.csv 核对。
"""
import argparse
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Plot Arabic/English token ratios with 95% intervals.")
parser.add_argument("--input", type=Path, default=ROOT / "results/tokenizer/summary.csv")
parser.add_argument("--lang", choices=["en", "zh"], default="en", help="language of the chart text")
parser.add_argument("--output", type=Path, help="default: analysis/arabic_token_tax[.zh-CN].png")
args = parser.parse_args()
if args.output is None:
    args.output = ROOT / "analysis" / ("arabic_token_tax.png" if args.lang == "en" else "arabic_token_tax.zh-CN.png")

import matplotlib.pyplot as plt  # 放在参数解析之后：只看 --help 时不用加载 matplotlib

if args.lang == "zh":
    plt.rcParams["font.family"] = ["Segoe UI", "Microsoft YaHei", "DejaVu Sans"]

# 专门为阿语训练的模型；其余都算通用模型。
# Fanar-2 是阿语模型，但分词器原样用的 Gemma 3，所以它的倍数反映的是 Gemma 3 分词器
ARABIC_MODELS = {"inception42/Jais-3-7B", "humain-ai/ALLaM-7B-Instruct-preview", "QCRI/Fanar-2-27B-Instruct"}
# 两种阿语各一个颜色（已用 dataviz 校验脚本检查过色盲区分度）
WORDS = {
    "en": {"arb_Arab": "Modern Standard Arabic", "arz_Arab": "Egyptian Arabic (dialect check)",
           "arabic": "Arabic-focused models", "general": "General-purpose models",
           "base": " English = 1.0", "x": "Arabic tokens ÷ English tokens for the same content",
           "title": "Arabic token tax: tokens needed for the same text, Arabic vs English",
           "note": "FLORES-200 devtest, 1,012 aligned sentences (encyclopedic/news text). Error bars: 95% bootstrap "
                   "interval (1,000 resamples of sentence pairs).\nEgyptian Arabic is a dialect check only; it does "
                   "not represent Gulf Arabic, which FLORES-200 does not cover."},
    "zh": {"arb_Arab": "现代标准阿语", "arz_Arab": "埃及阿语（方言对照）",
           "arabic": "主打阿语的模型", "general": "通用模型",
           "base": " 英文 = 1.0", "x": "同样内容：阿语 token 数 ÷ 英文 token 数",
           "title": "阿语税：同样的文字，阿语要用多少倍的 token",
           "note": "FLORES-200 devtest，1,012 组对齐句子（百科和新闻文字）。误差线：95% bootstrap 区间（对句子对重抽样 "
                   "1,000 次）。\n埃及阿语只用来对照方言，不能代表海湾阿语；FLORES-200 不含海湾阿语。"},
}[args.lang]
LANGS = {"arb_Arab": (WORDS["arb_Arab"], "#257de0"), "arz_Arab": (WORDS["arz_Arab"], "#f47230")}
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

groups = [(WORDS["arabic"], sorted((m for m in data if m in ARABIC_MODELS), key=by_msa)),
          (WORDS["general"], sorted((m for m in data if m not in ARABIC_MODELS), key=by_msa))]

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
ax.text(1.0, -0.6, WORDS["base"], ha="left", va="top", fontsize=9, color=TEXT_2)

x_max = max(high for langs in data.values() for _, _, high in langs.values())
ax.set_xlim(0, x_max + 0.2)
ax.set_xlabel(WORDS["x"], color=TEXT)
ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
for side in ("top", "right", "left"):
    ax.spines[side].set_visible(False)
ax.spines["bottom"].set_color(TEXT_2)
ax.tick_params(axis="x", colors=TEXT_2)

handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, color in LANGS.values()]
ax.legend(handles, [label for label, _ in LANGS.values()], loc="upper right", bbox_to_anchor=(1, 0.9),
          frameon=False, fontsize=9)
fig.suptitle(WORDS["title"],
             x=0.01, y=1 - 0.2 / height, ha="left", va="top", fontsize=12, color=TEXT)
fig.text(0.01, 0.005, WORDS["note"], ha="left", va="bottom", fontsize=7.5, color=TEXT_2)

args.output.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(args.output, dpi=160, facecolor="white")
print(f"Wrote {args.output}")
