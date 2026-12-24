"""Plot the serving results used in the README (English and Chinese versions).

Usage: python analysis/plot_serving.py
Reads the raw benchmark JSON files under results/ (git-ignored) and writes, for each language:
  analysis/arabic_time_tax*.png      extra time for the same content in Arabic, against repeat noise
  analysis/concurrency_limit*.png    throughput and time to first token as concurrency grows
  analysis/kv_cache_size*.png        the same two measures as the KV cache grows
Every plotted number is printed so it can be checked against the README tables.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description="Plot serving benchmark results for the README.")
parser.add_argument("--formal", type=Path,
                    default=ROOT / "results/dryrun_5080/bench-20261204T083033Z.json",
                    help="formal 16-cell matrix (KV cache 1.4 GiB)")
parser.add_argument("--kv-dir", type=Path, default=ROOT / "results/experiments",
                    help="folder holding kv2.5_c16_32, kv3.1_c16_32 and kv3.8_c16_32")
parser.add_argument("--output-dir", type=Path, default=ROOT / "analysis")
args = parser.parse_args()

import matplotlib.pyplot as plt  # imported after argument parsing so --help stays fast

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, TEXT_2, GRID, WASH = "#191919", "#666666", "#e6e6e6", "#f3f3f3"
plt.rcParams.update({"font.family": ["Segoe UI", "Microsoft YaHei", "DejaVu Sans"],
                     "axes.unicode_minus": False})


# ---------- Data ----------
def load(path):
    """Return {(group, concurrency): languages} for one result file."""
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return {(cell["group"], cell["concurrency"]): cell["languages"] for cell in cells}


formal = load(args.formal)
LEVELS = sorted(c for group, c in formal if group == "A")

kv = {1.4: formal}
for size in (2.5, 3.1, 3.8):
    files = sorted((args.kv_dir / f"kv{size}_c16_32").glob("bench-*.json"))
    if len(files) != 1:
        parser.error(f"expected one result file for KV cache {size} GiB, found {len(files)}")
    kv[size] = load(files[0])
SIZES = sorted(kv)


def e2e(group, concurrency, lang):
    return formal[(group, concurrency)][lang]["e2e_ms"]["p50"]


# Group B Arabic writes 268 tokens, group A 256; English writes 256 in both, so it measures noise
tax = [100 * (e2e("B", c, "ar") / e2e("A", c, "ar") - 1) for c in LEVELS]
noise = [100 * abs(e2e("B", c, "en") / e2e("A", c, "en") - 1) for c in LEVELS]
out_by_level = [formal[("A", c)]["en"]["output_tokens_per_s"] for c in LEVELS]
ttft_by_level = {p: [formal[("A", c)]["en"]["ttft_ms"][p] / 1000 for c in LEVELS] for p in ("p50", "p99")}
out_by_kv = {c: [kv[s][("A", c)]["en"]["output_tokens_per_s"] for s in SIZES] for c in (16, 32)}
ttft_by_kv = {c: [kv[s][("A", c)]["en"]["ttft_ms"]["p50"] / 1000 for s in SIZES] for c in (16, 32)}

for name, values in (("extra time % (B/A, Arabic)", tax), ("repeat noise % (B/A, English)", noise),
                     ("output tok/s by concurrency", out_by_level),
                     ("TTFT p50 s by concurrency", ttft_by_level["p50"]),
                     ("TTFT p99 s by concurrency", ttft_by_level["p99"]),
                     ("output tok/s by KV size, c16", out_by_kv[16]), ("output tok/s by KV size, c32", out_by_kv[32]),
                     ("TTFT p50 s by KV size, c16", ttft_by_kv[16]), ("TTFT p50 s by KV size, c32", ttft_by_kv[32])):
    print(f"{name:<32}", "  ".join(f"{value:.3f}" for value in values))

# ---------- Text ----------
WORDS = {
    "en": {
        "suffix": "",
        "tax_title": "Same content in Arabic: about 4.5% more time on Jais",
        "tax_series": ("Arabic: 268 vs 256 output tokens", "Noise: the same English test run twice"),
        "tax_y": "Extra time per request (median, %)",
        "level_x": "Concurrent requests",
        "level_title": "Throughput stops growing at 16 concurrent requests, but waiting time keeps rising",
        "out": "Output throughput (tokens/s)",
        "ttft": "Time to first token (s)",
        "pct": ("Median", "99th percentile"),
        "kv_title": "More KV cache helps until it spills out of GPU memory",
        "kv_x": "KV cache size (GiB)",
        "kv_series": ("16 concurrent", "32 concurrent"),
        "ttft_med": "Median time to first token (s)",
        "spill": "spills into\nsystem\nmemory",
        "note": "Jais-3-7B-FP8 on one RTX 5080 (Windows + Docker), {}. One preliminary run, not production capacity.",
        "tax_note": "KV cache 1.4 GiB",
        "level_note": "English, 256 output tokens, KV cache 1.4 GiB",
        "kv_note": "English, 256 output tokens",
    },
    "zh": {
        "suffix": ".zh-CN",
        "tax_title": "同样的内容换成阿语：Jais 多花约 4.5% 的时间",
        "tax_series": ("阿语：输出 268 对 256 个 token", "误差：同一个英文测试跑两遍"),
        "tax_y": "每个请求多花的时间（中位数，%）",
        "level_x": "并发请求数",
        "level_title": "并发到 16，吞吐就不再增长；等待时间还在涨",
        "out": "输出吞吐（token/秒）",
        "ttft": "首字延迟（秒）",
        "pct": ("中位数", "第 99 百分位"),
        "kv_title": "KV 缓存加大有用，直到它溢出显存",
        "kv_x": "KV 缓存大小（GiB）",
        "kv_series": ("并发 16", "并发 32"),
        "ttft_med": "首字延迟中位数（秒）",
        "spill": "溢出到\n系统内存",
        "note": "Jais-3-7B-FP8，一张 RTX 5080（Windows + Docker），{}。单次初步测试，不代表生产环境的容量。",
        "tax_note": "KV 缓存 1.4 GiB",
        "level_note": "英文，输出 256 个 token，KV 缓存 1.4 GiB",
        "kv_note": "英文，输出 256 个 token",
    },
}


# ---------- Drawing ----------
def style(ax, xlabel, title):
    ax.set_title(title, loc="left", fontsize=10.5, color=TEXT, pad=10)
    ax.set_xlabel(xlabel, color=TEXT_2, fontsize=10)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#b5b5b5")
    ax.tick_params(colors=TEXT_2, length=0, labelsize=9.5)
    ax.tick_params(axis="x", pad=8)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")


def line(ax, x, y, color, label=None):
    ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=8, markeredgecolor="white",
            markeredgewidth=1.5, label=label, zorder=3, clip_on=False)


def tag(ax, x, y, text, dx=0, dy=10, ha="center"):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                fontsize=9.5, color=TEXT, zorder=4)


def finish(fig, w, title, note, name):
    fig.suptitle(title, x=0.015, y=0.975, ha="left", va="top", fontsize=13, fontweight="bold", color=TEXT)
    fig.text(0.015, 0.02, w["note"].format(note), ha="left", va="bottom", fontsize=8.5, color=TEXT_2)
    path = args.output_dir / f"{name}{w['suffix']}.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    print(f"Wrote {path}")


def plot_tax(w):
    fig, ax = plt.subplots(figsize=(9, 4))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.79, bottom=0.21)
    for shift, values, color, label in ((-0.14, tax, BLUE, w["tax_series"][0]),
                                        (0.14, noise, ORANGE, w["tax_series"][1])):
        xs = [i + shift for i in range(len(LEVELS))]
        ax.bar(xs, values, width=0.25, color=color, label=label, zorder=2)
        for x, value in zip(xs, values):
            tag(ax, x, value, f"{value:.1f}%", dy=8)
    style(ax, w["level_x"], w["tax_y"])
    ax.set_xticks(range(len(LEVELS)), LEVELS)
    ax.set_ylim(0, 6)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncols=2, frameon=False, fontsize=9.5, labelcolor=TEXT)
    finish(fig, w, w["tax_title"], w["tax_note"], "arabic_time_tax")


def plot_levels(w):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.2))
    fig.subplots_adjust(left=0.065, right=0.955, top=0.8, bottom=0.21, wspace=0.2)
    line(left, LEVELS, out_by_level, BLUE)
    for c, value in zip(LEVELS, out_by_level):
        tag(left, c, value, f"{value:,.0f}", dy=0 if c == LEVELS[0] else 12, dx=20 if c == LEVELS[0] else 0)
    style(left, w["level_x"], w["out"])
    left.set_ylim(0, 1050)
    for key, color, label in (("p50", BLUE, w["pct"][0]), ("p99", ORANGE, w["pct"][1])):
        line(right, LEVELS, ttft_by_level[key], color, label)
        tag(right, LEVELS[-1], ttft_by_level[key][-1], f"{ttft_by_level[key][-1]:.1f}", dy=13)
        tag(right, 16, ttft_by_level[key][2], f"{ttft_by_level[key][2]:.1f}", dy=13)
    style(right, w["level_x"], w["ttft"])
    right.set_ylim(0, 9)
    right.legend(loc="upper left", frameon=False, fontsize=9.5, labelcolor=TEXT)
    for ax in (left, right):
        ax.set_xticks(LEVELS)
        ax.set_xlim(0, 33)
    finish(fig, w, w["level_title"], w["level_note"], "concurrency_limit")


def plot_kv(w):
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4.2))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.8, bottom=0.21, wspace=0.17)
    for c, color, label in ((16, ORANGE, w["kv_series"][0]), (32, BLUE, w["kv_series"][1])):
        line(left, SIZES, out_by_kv[c], color, label)
        line(right, SIZES, ttft_by_kv[c], color, label)
    for i in (1, 2, 3):
        tag(left, SIZES[i], out_by_kv[32][i], f"{out_by_kv[32][i]:,.0f}", dy=13)
        tag(left, SIZES[i], out_by_kv[16][i], f"{out_by_kv[16][i]:,.0f}", dy=-14)
    tag(left, SIZES[0], out_by_kv[32][0], f"{out_by_kv[32][0]:,.0f}", dy=14)
    for i in range(4):
        tag(right, SIZES[i], ttft_by_kv[32][i], f"{ttft_by_kv[32][i]:.1f}", dy=13)
    style(left, w["kv_x"], w["out"])
    style(right, w["kv_x"], w["ttft_med"])
    left.set_ylim(0, 1600)
    right.set_ylim(0, 5)
    for ax in (left, right):
        ax.axvspan(3.55, 4.05, color=WASH, zorder=0)
        ax.set_xticks(SIZES)
        ax.set_xlim(1.2, 4.05)
    left.text(3.8, 60, w["spill"], ha="center", va="bottom", fontsize=9, color=TEXT_2)
    right.text(3.8, 4.85, w["spill"], ha="center", va="top", fontsize=9, color=TEXT_2)
    left.legend(loc="lower left", frameon=False, fontsize=9.5, labelcolor=TEXT)
    finish(fig, w, w["kv_title"], w["kv_note"], "kv_cache_size")


args.output_dir.mkdir(parents=True, exist_ok=True)
for words in WORDS.values():
    plot_tax(words)
    plot_levels(words)
    plot_kv(words)
