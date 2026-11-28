# LangChain 多类型文本分割

> **TL;DR**
> RAG（检索增强生成，让 AI 回答问题时能翻自己的"参考书"）的效果好不好，文本怎么切片几乎决定了上限。不同类型的文档有完全不同的最优切法——Markdown 按标题切、PDF 按段落切、代码按函数切。这篇笔记把每种场景的最佳配置和踩坑经验都整理好了，配套代码可以直接用进企业级项目。

下面我把 **LangChain 多类型文本分割（Multi-Type Text Splitting）** 讲透，从底层机制到最佳实践，再到可落地代码示例，让你直接能在企业级 RAG 系统里用。

内容不绕弯子，直接说清楚每种数据如何切片、为什么这么切，以及 LangChain 实战里的常见坑。

---

# 🚀 一、为什么"多类型文本分割"非常关键？

**文本切分（Chunking，把长文档切成小块喂给 AI）几乎决定了 RAG 的上限。**

> 类比一下：RAG 就像考试时允许翻参考书——但如果参考书被随机撕碎、乱序装订，你翻起来照样找不到答案。切分方式决定了 AI 能不能快速找到正确那页。

文档不同 → 最优分割方式完全不同：

| 文档类型               | 最推荐的分割策略              |
| ---------------------- | ----------------------------- |
| Markdown / Wiki        | 按标题层级拆（Header-aware）  |
| PDF（结构混乱）        | 按段落/语义分割               |
| HTML / 网页            | DOM-aware 分割                |
| 表格（CSV/Excel）      | 按行 / 按字段语义             |
| 代码文件               | AST/函数级切分                |
| 长对话                 | 按完整发言 / Session-based    |
| 法律/规范              | 按条目（Article/Chapter）分割 |
| 网页爬虫文本（噪声强） | 清洗 + 语义切片               |

通用的做法（纯字符分割）已经过时，效果会非常差。

---

# 📦 二、LangChain 常用的文本分割工具汇总

LangChain 支持多种切分器：

### 1）RecursiveCharacterTextSplitter（最常用）

按层级字符切分（先试最大粒度，再逐步细化）：

- 先尝试按段落
- 再按句子
- 再按短句
- 实在不行按字符

👉 兼容性最强，不知道用哪个就先用这个。

---

### 2）MarkdownHeaderTextSplitter（Markdown / Wiki 最强）

按标题层级自动分割：

- `# 一级标题`
- `## 二级标题`
- `### 三级标题`

适合结构清晰的知识手册、Wiki、技术文档。

---

### 3）HTMLSectionSplitter（网页专用）

按 **DOM 树结构**（网页的骨架层级，就像文章的大纲树）提取内容：

- section
- nav
- p
- li
- table

避免乱糟糟的文本提取。

---

### 4）TokenTextSplitter（按 Token 分割）

Token（语言模型实际处理的最小文本单位，大约 1 个英文单词 ≈ 1~2 个 token）分割，用于精确控制 LLM（大语言模型）的 token 限制。

---

### 5）PythonCodeTextSplitter（代码文件）

按：

- 类
- 函数
- 方法块

分割，效果远好于普通字符切片。

---

### 6）Semantic Chunking（语义分割）

使用 Embedding（把文字转成数字向量，让机器能计算语义相似度）进行语义段落划分。

LangChain 已支持：

```python
from langchain.text_splitter import SemanticChunker
```

效果是目前最强的，不依赖人工定义的结构，AI 自己判断哪里该断句。

---

# 🧩 三、各类型文本的最佳分割策略

下面是实战最强的配置，你可以直接用。

---

## 【类型 1】Markdown / Wiki 分割（最推荐）

这段代码的作用：按 Markdown 标题层级自动拆分文档，并把标题信息保存进 metadata（文档的附加标签信息）。

```python
from langchain.text_splitter import MarkdownHeaderTextSplitter

splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "h1"),
        ("##", "h2"),
        ("###", "h3"),
    ]
)
docs = splitter.split_text(markdown_text)
```

**关键点解释：**
- `headers_to_split_on` 告诉分割器遇到哪级标题就切一刀
- 切出来的每块自动带有所属标题的 metadata，检索时 AI 知道这段话在哪个章节下，上下文更精准

🚀 特点：

- 根据标题自动构建 metadata（上下文更精准）
- 检索效果显著提升

---

## 【类型 2】PDF 分割（段落 + Recursive）

PDF 通常结构混乱，所以推荐"两段式方案"：

> 类比：PDF 就像扫描进来的纸质文件，格式乱、换行随机——得先"整理"再"切割"。

### Step1: 提取纯文本（避免乱码）

这段代码的作用：用 PyPDFLoader 把 PDF 文件读进来，转成 LangChain 能处理的文档对象。

```python
from langchain.document_loaders import PyPDFLoader

docs = PyPDFLoader("a.pdf").load()
```

### Step2: 用 Recursive 分割

这段代码的作用：把提取出来的文本按段落、句号等分隔符递归切分成小块。

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=80,
    separators=["\n\n", "\n", ".", "。", "!", "?"]
)
chunks = splitter.split_documents(docs)
```

**关键点解释：**
- `chunk_size=500`：每块最多 500 个字符
- `chunk_overlap=80`：相邻两块重叠 80 个字符，防止一句话被切断后意思丢失
- `separators`：优先按这些符号切，尽量保留完整句子

---

## 【类型 3】网页 HTML 分割（DOM-aware）

这段代码的作用：把 HTML 源码按网页的 DOM 结构（标签层级）智能拆分，而不是暴力提取所有文字。

```python
from langchain.text_splitter import HTMLSectionSplitter

splitter = HTMLSectionSplitter()
docs = splitter.split_text(html_source)
```

优点：

- 可以保留 DOM metadata，例如 `<h1>`, `<p>`, `<li>`
- 检索网页、百科类文档效果非常好

---

## 【类型 4】代码文件分割（AST-aware）

> 类比：普通字符切分代码，就像随机把一本书撕成等大小的碎片——可能一个函数被切成了三块。按 AST（抽象语法树，代码的"结构骨架"）切，才能保证每块代码都是有完整语义的片段。

这段代码的作用：按 Python 的类、函数、方法块为边界切分代码文件。

```python
from langchain.text_splitter import PythonCodeTextSplitter

splitter = PythonCodeTextSplitter()
chunks = splitter.split_text(python_code)
```

适合：

- 代码 QA（问代码怎么用）
- 调试辅助
- 文档自动生成

---

## 【类型 5】表格类（CSV / Excel）

推荐行级切片（每行数据作为一个独立单元）：

这段代码的作用：用 CSVLoader 把 CSV 文件按行读取，每行变成一条文档。

```python
from langchain.document_loaders.csv_loader import CSVLoader

loader = CSVLoader("data.csv")
docs = loader.load()
```

如果表格太长，按行块进一步分割：

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=0  # 表格行之间通常无需重叠
)
chunks = splitter.split_documents(docs)
```

---

## 【类型 6】长对话（session-based）

按发言拆分 + 保留会话 metadata（发言人、时间戳等上下文信息）：

这段代码的作用：把长对话记录切成适合检索的小片段，同时保留上下文信息。

```python
dialog_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)
chunks = dialog_splitter.split_documents(dialog_docs)
```

---

## 【类型 7】法律文档（按"条/款/章"分割）

自定义正则（Regular Expression，用来匹配特定文字模式的规则语法）匹配法律条文分隔符：

这段代码的作用：让分割器优先在"第X条"这样的法律条文边界处切割，而不是随机断句。

```python
legal_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
    separators=["第[一二三四五六七八九十]+条", "\n\n", "\n"]
)
```

**关键点解释：**
- `"第[一二三四五六七八九十]+条"` 是正则表达式，能匹配"第一条"、"第十二条"等所有格式
- 分割器会优先在这里切，完整保留每一条的法律语义

---

# 🔥 四、多类型文本分割组合器（Multi-Source Hybrid Splitter）

实际业务中你会同时处理：

- PDF
- 网页
- Markdown
- 代码
- 数据库内容

你需要按类型自动选择对应分割器——就像快递分拣系统，扫码识别包裹种类，再送到对应的传送带上。

这段代码的作用：根据文档的文件类型，自动路由到最合适的分割器，是企业级知识库的核心调度函数。

```python
def multi_type_splitter(doc):
    text = doc.page_content
    metadata = doc.metadata
    filetype = metadata.get("source", "")

    if filetype.endswith(".md"):
        return md_splitter.split_text(text)
    elif filetype.endswith(".html") or metadata.get("html"):
        return html_splitter.split_text(text)
    elif filetype.endswith(".py"):
        return code_splitter.split_text(text)
    elif filetype.endswith(".pdf"):
        return pdf_splitter.split_documents([doc])
    else:
        return default_splitter.split_documents([doc])
```

**关键点解释：**
- 通过 `metadata.get("source", "")` 读取文件名后缀来判断类型
- 兜底用 `default_splitter`，保证任何未知类型也不会报错
- 这是企业级知识库的常用做法，扩展新类型只需加一个 `elif`

---

# 🧠 五、如何选择最佳 chunk_size？（核心）

### 文档结构强 → chunk 大

如：

- Markdown
- 网页（HTML）
- Wiki

推荐：**800~1200**（结构本身已经帮你划定了语义边界，可以放心切大块）

---

### 文档结构弱 → chunk 小

如：

- PDF（OCR 识别，Optical Character Recognition，把扫描图片转成文字）
- 爬虫内容
- 对话

推荐：**300~500**（内容杂乱，切小一点防止噪声污染整块）

---

### 推理困难 → chunk 更小（提高密度）

例如：

- 方案对比
- 技术规范
- 代码解释

推荐：**200~400 + 核心句子提升**（密集知识点要切得更细，让检索更精准）

---

# ⚠️ 六、常见坑（你很可能踩过）

❌ **切片太大，检索不准**——AI 检索回来一大段，里面真正有用的只有两句
❌ **切片太小，语义破碎（hallucination 幻觉增加）**——句子被切断，AI 拿到半句话开始"脑补"
❌ **没有 metadata → 上下文判断失败**——AI 不知道这段话出自哪个文档哪个章节
❌ **所有文档用一个 splitter → 效果非常差**——一把剪刀剪所有东西，肯定有剪不好的
❌ **PDF 转文本不清洗 → embedding 质量变差**——乱码和格式噪声直接污染向量数据库
❌ **网页 HTML 没去标签 → 噪声拉低检索准确度**——把 `<div class="nav">` 这种标签当内容喂进去，纯属干扰

---

# 🎯 七、最终给你一份最强"多类型切片器"统一配置

这段代码的作用：一次性初始化所有类型对应的分割器实例，配合上面的 `multi_type_splitter()` 函数，就是一套完整的企业级文本切分系统。

```python
from langchain.text_splitter import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    HTMLSectionSplitter,
    PythonCodeTextSplitter
)

md_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[
        ("#", "h1"), ("##", "h2"), ("###", "h3")
    ]
)

html_splitter = HTMLSectionSplitter()

code_splitter = PythonCodeTextSplitter()

pdf_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

default_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)
```

把这份配置和第四节的 `multi_type_splitter()` 函数放在一起，就可以直接在项目里用了。