# 资料

2026-11-26 核对过：下面的网址都能打开。

## Knowledge

- [Hugging Face LLM 课程：Tokenizers（中文）](https://huggingface.co/learn/llm-course/zh-CN/chapter2/4)
  讲按词、按字符、按子词三种切法。用在：一个词为什么会切成好几块。**第 1 课首选。**
- [论文：Language Model Tokenizers Introduce Unfairness Between Languages](https://arxiv.org/abs/2305.15425)
  同一段文本译成不同语言，切出的长度可以差很多。用在：说明“不同语言 token 数不同”不是我们的新发现。
- [FLORES-200 官方说明](https://github.com/facebookresearch/flores/blob/main/flores200/README.md)
  语料从哪来、怎么分组。用在：说明数据来源和局限。
- [SciPy bootstrap 文档](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)
  有放回抽样和置信区间的实现说明。用在：第 2 课。
- 本机结果：`results/tokenizer/summary.csv`
  课程里 5 个模型的数字都来自这里。

## Wisdom (Communities)

- [SIGARAB](https://www.sigarab.org/)
  阿拉伯语自然语言处理的学术社群。用在：方言、阿语语料的问题。
- [Hugging Face 论坛](https://discuss.huggingface.co/)
  用在：分词器和模型的具体问题。

## Gaps

- 还没有一份可靠来源，把海湾方言和标准阿语的 token 差异说清楚。
