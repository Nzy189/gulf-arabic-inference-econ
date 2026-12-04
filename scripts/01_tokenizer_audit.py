"""Count Arabic and English tokens on FLORES-200 and report the Arabic token ratio.

Run from the project root:  .venv\\Scripts\\python.exe scripts\\01_tokenizer_audit.py
"""
# ===== 1. 导入工具包（都是 Python 自带的标准库）=====
import argparse  # 读取命令行参数
import csv  # 写出 CSV 表格
import hashlib  # 给数据文件算 SHA-256 指纹
import json  # 读模型清单、写运行记录
import platform  # 获取 Python 版本号
import random  # 随机抽样，用来算误差范围
import sys  # 提前退出程序、输出错误信息
import unicodedata  # 统一文字的编码写法
from datetime import datetime, timezone  # 获取当前 UTC 时间
from importlib.metadata import version  # 查已安装包的版本号
from pathlib import Path  # 处理文件路径

# ===== 2. 固定设置 =====
ROOT = Path(__file__).resolve().parents[1]  # 项目根目录：从本文件往上两层
ENGLISH = "eng_Latn"  # 英语在 FLORES 里的代号，作为比较基准
# Output folder -> FLORES code. ars_Arab is Najdi, not Gulf Arabic, so it is left out.
ARABIC = {"msa": "arb_Arab", "egy": "arz_Arab"}  # 输出文件夹名 -> 语言代号：msa=标准阿语，egy=埃及阿语
LANGS = [ENGLISH, *ARABIC.values()]  # 要统计的全部语言：英语、标准阿语、埃及阿语
PACKAGES = ["transformers", "tokenizers", "sentencepiece", "protobuf"]  # 会影响分词结果的包，运行记录里要写明版本


# ===== 3. 小工具函数 =====
# 读一个语料文件，返回清洗好的句子和文件指纹
def load_sentences(path):
    """Read one sentence per line, cleaned the same way as data/prepare_parallel.py."""
    raw = path.read_bytes()  # 按原始字节读，保证指纹和分析用的是同一份内容
    lines = raw.decode("utf-8-sig").split("\n")  # 字节转文字（去掉开头可能有的 BOM 标记），再按换行切成一句一行
    if lines[-1] == "":  # 文件末尾的换行会多切出一个空行
        lines.pop()  # 把这个空行删掉
    # NFC 统一编码写法，并把连续空白压成一个空格
    sentences = [" ".join(unicodedata.normalize("NFC", line).split()) for line in lines]
    return sentences, hashlib.sha256(raw).hexdigest()  # 返回两样东西：句子列表、文件指纹


# 数一组句子各有多少 token
def count_tokens(tokenizer, sentences):
    # 特殊 token 是模型自动加的开头/结尾标记，会让短句的比值失真，所以不计入
    # Special tokens (BOS/EOS) would distort the ratio on short sentences.
    # 每句切成 token 并数个数，返回一串数字
    return [len(tokenizer.encode(sentence, add_special_tokens=False)) for sentence in sentences]


# 用 bootstrap（反复随机抽句子再计算）估计比值的 95% 误差范围
def ratio_interval(numerator, denominator, resamples):
    """95% bootstrap interval of sum(numerator) / sum(denominator), resampling sentence pairs."""
    ratios = sorted(  # 对每次抽样算一个总量比值，然后从小到大排序
        sum(numerator[i] for i in sample) / sum(denominator[i] for i in sample) for sample in resamples
    )
    # 去掉最低和最高的 2.5%，剩下的就是 95% 区间
    return ratios[int(len(ratios) * 0.025)], ratios[int(len(ratios) * 0.975)]


# 把一组字典写成 CSV 表格
def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)  # 输出文件夹不存在就创建，已存在也不报错
    with path.open("w", encoding="utf-8", newline="") as stream:  # newline='' 防止 Windows 上多出空行
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))  # 用第一行数据的键当表头
        writer.writeheader()  # 写表头
        writer.writerows(rows)  # 写所有数据行


# ===== 4. 主流程 =====
def main():
    # 4.1 定义并读取命令行参数
    parser = argparse.ArgumentParser(description="Measure Arabic and English token counts on FLORES-200 devtest.")
    # 语料文件夹
    parser.add_argument("--data", type=Path, default=ROOT / "data/flores200_dataset/devtest")
    # 模型清单
    parser.add_argument("--models", type=Path, default=ROOT / "configs/models.json")
    # 结果文件夹
    parser.add_argument("--out", type=Path, default=ROOT / "results/tokenizer")
    # 加上它才会跑需要申请权限的模型
    parser.add_argument("--include-gated", action="store_true", help="Also run models that need access approval")
    # 重复抽样次数
    parser.add_argument("--resamples", type=int, default=1000, help="Bootstrap resamples")
    parser.add_argument("--seed", type=int, default=0)  # 随机种子：种子相同，抽样结果就相同
    args = parser.parse_args()  # 解析用户实际输入的参数
    if args.resamples < 100:  # 次数太少，95% 区间不可靠
        parser.error("Use at least 100 resamples for a 95% interval")

    # 4.2 读入三种语言的句子，并检查数据是否完整
    text, source_sha256 = {}, {}  # 两个空字典：各语言的句子、各语言文件的指纹
    for lang in LANGS:
        path = args.data / f"{lang}.devtest"  # 拼出文件路径，例如 arb_Arab.devtest
        if not path.is_file():  # 文件不存在就报错退出
            parser.error(f"Missing corpus file: {path}")
        text[lang], source_sha256[lang] = load_sentences(path)  # 读入句子和指纹
    sizes = {lang: len(sentences) for lang, sentences in text.items()}  # 统计每种语言有多少句
    if len(set(sizes.values())) != 1 or not sizes[ENGLISH]:  # 句数必须全部相同且不为 0，否则句子对不上
        parser.error(f"Corpus files must have the same number of sentences: {sizes}")
    for lang, sentences in text.items():
        if not all(sentences):  # 某种语言里有空句子就报错，并指出第几行
            parser.error(f"Empty sentence in {lang} on line {sentences.index('') + 1}")

    # 4.3 读入模型清单，去掉需要申请权限的模型
    models = json.loads(args.models.read_text(encoding="utf-8"))  # 读入模型清单
    # 找出需要权限、又没加 --include-gated 的模型
    skipped = [model["id"] for model in models if model.get("gated") and not args.include_gated]
    models = [model for model in models if model["id"] not in skipped]  # 从清单里去掉这些模型
    if not models:  # 一个能跑的模型都没有就退出
        parser.error("No models to run")
    for model_id in skipped:  # 告诉用户跳过了哪些模型
        print(f"SKIP {model_id} (needs access approval)")

    from transformers import AutoTokenizer  # 放在这里才导入：它加载慢，参数有错时不用白等

    # 4.4 准备随机抽样、词数统计和存结果的容器
    rng, size = random.Random(args.seed), sizes[ENGLISH]  # rng=固定种子的随机数生成器，size=句子总数
    # 预先抽好每一轮的句子编号（可重复抽到），所有模型共用
    resamples = [rng.choices(range(size), k=size) for _ in range(args.resamples)]
    # 每种语言的总词数（按空格数词）
    words = {lang: sum(len(sentence.split()) for sentence in text[lang]) for lang in LANGS}
    summary, pairs, failed = [], {folder: [] for folder in ARABIC}, {}  # 三个容器：汇总表、逐句明细、失败的模型

    # 4.5 核心循环：每个模型都数一遍 token
    for model in models:
        # 用 try 包住：一个分词器出错，不影响其他模型的结果
        # One broken tokenizer must not lose the other models' results.
        try:
            # 按锁定的版本下载/加载分词器，不加载模型权重
            tokenizer = AutoTokenizer.from_pretrained(model["id"], revision=model["revision"])
            # 数出三种语言每句的 token 数
            counts = {lang: count_tokens(tokenizer, text[lang]) for lang in LANGS}
            if not all(counts[ENGLISH]):  # 英语有句子是 0 个 token，后面会除以 0，所以当作失败
                raise ValueError("Tokenizer returned no tokens for an English sentence")
        except Exception as error:  # 这个模型出任何错都在这里接住
            failed[model["id"]] = f"{type(error).__name__}: {error}"  # 记下错误类型和原因
            # 打印到错误输出
            print(f"FAIL {model['id']}: {failed[model['id']]}", file=sys.stderr)
            continue  # 跳过它，继续下一个模型

        # 取出英语逐句计数，并算每种语言的 token 总数
        english, totals = counts[ENGLISH], {lang: sum(counts[lang]) for lang in LANGS}
        # 每种语言往汇总表里加一行
        for lang in LANGS:
            # 这门语言相对英语的比值区间；英语比自己恒为 1
            low, high = ratio_interval(counts[lang], english, resamples)
            summary.append({
                # 模型、版本、语言
                "model": model["id"], "revision": model["revision"], "lang": lang,
                # 句数、总词数、总 token 数
                "sentences": size, "words": words[lang], "tokens": totals[lang],
                # 核心指标：该语言 token 总数 / 英语 token 总数
                "ratio_vs_en": round(totals[lang] / totals[ENGLISH], 4),
                "ci_low": round(low, 4), "ci_high": round(high, 4),  # 95% 区间的下限和上限
                # 表达同样内容时，每 1000 个英语词对应多少 token
                "tokens_per_1k_en_words": round(totals[lang] / words[ENGLISH] * 1000, 1),
                # 该语言自己每 100 万词要多少 token
                "tokens_per_1m_own_words": round(totals[lang] / words[lang] * 1_000_000),
            })
        # 两种阿语各自保存逐句明细，并在屏幕上打印结果
        for folder, lang in ARABIC.items():
            pairs[folder].extend({
                # pair_id 是第几句
                "model": model["id"], "revision": model["revision"], "pair_id": pair_id,
                # 这一句的阿语、英语 token 数和比值
                "ar_tokens": ar, "en_tokens": en, "ar_en_ratio": ar / en,
            # 把阿语和英语逐句配对，从 1 开始编号
            } for pair_id, (ar, en) in enumerate(zip(counts[lang], english), 1))
            row = summary[-len(LANGS) + LANGS.index(lang)]  # 从汇总表末尾找回本模型、本语言那一行
            print(f"OK   {model['id']} {folder}: {totals[lang]} / {totals[ENGLISH]} = {row['ratio_vs_en']:.3f} "
                  f"[{row['ci_low']:.3f}, {row['ci_high']:.3f}]")

    if not summary:  # 所有模型都失败就退出，不写文件
        sys.exit("No model succeeded, nothing written")

    # 4.6 保存结果：汇总表、逐句明细、运行记录（方便以后复现）
    write_csv(args.out / "summary.csv", summary)  # 写汇总表
    for folder, rows in pairs.items():
        write_csv(args.out / folder / "audit.csv", rows)  # 写逐句明细，标准阿语、埃及阿语各一份
    (args.out / "run_meta.json").write_text(json.dumps({
        # 完成时间（UTC）
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # 语料名称和各文件指纹
        "corpus": "FLORES-200 devtest", "source_sha256": source_sha256,
        # 文字怎么清洗的、是否计入特殊 token
        "normalization": "NFC, collapse whitespace", "add_special_tokens": False,
        # 误差区间的计算参数
        "bootstrap": {"resamples": args.resamples, "seed": args.seed, "interval": 0.95},
        # 成功的模型（去重并保持顺序）
        "models_ok": list(dict.fromkeys(row["model"] for row in summary)),
        "models_skipped": skipped, "models_failed": failed,  # 跳过的模型、失败的模型和原因
        # Python 和关键包的版本
        "versions": {"python": platform.python_version(), **{name: version(name) for name in PACKAGES}},
    }, ensure_ascii=False, indent=2), encoding="utf-8")  # 保留非英文字符，缩进 2 格便于阅读
    print(f"Wrote {args.out / 'summary.csv'}")  # 告诉用户汇总表写到哪了
    if failed:  # 有模型失败时，最后以错误状态退出
        sys.exit(f"{len(failed)} model(s) failed: {', '.join(failed)}")


if __name__ == "__main__":  # 直接运行本文件时才执行；被别的文件导入时不执行
    main()  # 程序入口
