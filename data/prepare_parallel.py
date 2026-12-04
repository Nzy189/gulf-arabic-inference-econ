# =====================================================================
# 作用：把一份“阿拉伯语-英语”平行语料（每行：阿语句子<Tab>英文句子）
#       清洗、去重后，输出为统一格式的 data/processed/parallel.tsv，
#       并附带一份元数据 parallel.meta.json（来源、许可证、校验值、条数）。
# 用法示例：
#   python data/prepare_parallel.py raw.tsv --license CC-BY-4.0
#   python data/prepare_parallel.py https://example.com/x.tsv --license MIT --sha256 <哈希值>
# =====================================================================

import argparse                      # 解析命令行参数
import csv                           # 读写 TSV/CSV 表格
import hashlib                       # 计算 SHA-256 哈希（文件“指纹”）
import json                          # 写元数据 JSON 文件
import unicodedata                   # Unicode 规范化（阿拉伯文字符统一写法）
from pathlib import Path             # 跨平台的路径操作
from urllib.request import urlopen   # 从网上下载文件（标准库，无需额外安装）

# ---------- 1. 命令行参数 ----------
parser = argparse.ArgumentParser(description="Prepare an aligned UTF-8 TSV from a local file or public HTTPS URL.")
parser.add_argument("source")                         # 必填：数据来源，本地路径或 https:// 链接
parser.add_argument("--license", required=True)       # 必填：数据的许可证（如 CC-BY-4.0），强制记录版权来源
parser.add_argument("--sha256", help="Expected SHA-256 of the source bytes")  # 可选：期望的文件哈希，用来核对文件没被改过
args = parser.parse_args()                            # 真正读取用户传入的参数

# ---------- 2. 读取原始数据（拿到的是原始字节） ----------
if args.source.startswith("https://"):                # 只接受 https 链接（http 不安全，不支持）
    with urlopen(args.source, timeout=60) as response:  # 下载，最多等 60 秒
        raw = response.read()                         # 整个文件读成字节
else:
    raw = Path(args.source).read_bytes()              # 否则当作本地文件读取

# ---------- 3. 校验文件完整性 ----------
digest = hashlib.sha256(raw).hexdigest()              # 算出这份数据的 SHA-256 指纹
if args.sha256 and digest != args.sha256.lower():     # 如果用户给了期望值，但对不上
    parser.error("Source SHA-256 mismatch")           # 报错退出：文件可能被篡改或版本不同

# ---------- 4. 逐行解析 + 清洗 + 去重 ----------
pairs = {}                                            # 用字典当“有序去重集合”：键是(阿语,英文)，值无意义
for line_number, row in enumerate(                    # 逐行遍历，行号从 1 开始
        csv.reader(raw.decode("utf-8-sig").splitlines(),  # 按 UTF-8 解码（utf-8-sig 会自动去掉开头的 BOM 标记），再按行切开
                   delimiter="\t"),                   # 每行按 Tab 切成多个字段
        1):
    if line_number == 1 and row == ["ar", "en"]:      # 第一行如果是表头 ar/en，跳过
        continue
    if len(row) != 2:                                 # 每行必须正好两列（阿语、英文），否则说明格式坏了
        parser.error(f"Expected two tab-separated fields on line {line_number}")
    pair = tuple(                                     # 对两列分别做清洗，得到 (阿语, 英文)：
        " ".join(                                     #   ③ 再用单个空格拼回去 → 多余空格/换行/Tab 被压成一个空格，首尾空白去掉
            unicodedata.normalize("NFC", value)       #   ① NFC 规范化：同一个字符的不同编码方式统一成一种（阿语带音符时尤其重要）
            .split())                                 #   ② 按任意空白切分
        for value in row)
    if all(pair):                                     # 两边都非空才保留（丢掉只有一边有内容的行）
        pairs[pair] = None                            # 放进字典；重复的句对会自动合并，只保留第一次出现的位置
if not pairs:                                         # 一条有效句对都没有 → 报错
    parser.error("No nonempty aligned pairs")

# ---------- 5. 写出清洗后的数据 ----------
out = Path(__file__).resolve().parent / "processed"   # 输出目录：本脚本所在目录下的 processed/（即 data/processed/）
out.mkdir(exist_ok=True)                              # 目录不存在就创建，已存在也不报错
with (out / "parallel.tsv").open("w", encoding="utf-8", newline="") as stream:  # 打开输出文件（newline="" 防止 Windows 多出空行）
    writer = csv.writer(stream, delimiter="\t")       # 用 Tab 分隔写出
    writer.writerow(["ar", "en"])                     # 先写表头
    writer.writerows(pairs)                           # 再写所有去重后的句对（遍历字典 = 遍历键）

# ---------- 6. 写元数据（记录这份数据从哪来、能不能用） ----------
(out / "parallel.meta.json").write_text(
    json.dumps({"source": args.source,                # 来源路径或链接
                "license": args.license,              # 许可证
                "sha256": digest,                     # 原始文件指纹，方便以后复现/核对
                "pairs": len(pairs)},                 # 最终保留的句对数量
               ensure_ascii=False, indent=2),         # 允许非 ASCII 字符原样写出，缩进 2 格便于阅读
    encoding="utf-8",
)
