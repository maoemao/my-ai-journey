# LangChain 多模态输入以及自定义输出

> **TL;DR**
> LangChain 现在不只能处理文字——图片、音频、文件都能塞进去一起问模型。问完之后，你还能让模型按你想要的格式（JSON、Python 对象）输出，而不是一堆没法用的散文。这篇笔记带你把这两件事串起来，配合 LCEL 管道，搭出可用于生产的工作流。

------

## **🧩 一、LangChain 多模态输入（Multi-modal Input）**

### **1️⃣ 背景**

LangChain 以前（v0.x）主要面向文本输入。

在 2024–2025 年的版本中（尤其配合 **LCEL**（LangChain Expression Language，一种像搭积木一样把提示词、模型、解析器串联起来的链式写法）+ **ChatOpenAI**），已经可以无缝支持：

- 图像（image）
- 音频（audio）
- 文本（text）
- 文件（pdf、excel、json 等结构化输入）

多模态就像是你跟朋友发微信——以前只能发文字，现在可以同时发文字、图片、语音，朋友（模型）能同时看完再回复你。

------

### **2️⃣ 图像输入示例（OpenAI GPT-4o / Claude 3 / Gemini 等）**

> 这段代码做什么：把一张图片的 URL 和一段提问文字打包成一条消息，发给支持视觉的模型，让它描述图片内容。

```python
from langchain.chat_models import ChatOpenAI
from langchain.schema import HumanMessage
from langchain.schema.messages import HumanMessage

llm = ChatOpenAI(model="gpt-4o")  # 支持多模态

msg = HumanMessage(
    content=[
        {"type": "text", "text": "描述这张图片的内容"},
        {"type": "image_url", "image_url": "https://example.com/dog.jpg"},
    ]
)

response = llm.invoke([msg])
print(response.content)
```

**关键点解释：**
- `content` 是一个列表，每个元素是一种"通道"，文字是 `"type": "text"`，图片是 `"type": "image_url"`
- 只需要换 `model` 名称就能切换到 Claude 3 或 Gemini，消息结构不变

> ✅ GPT-4o、Claude 3、Gemini Pro Vision 都可以直接用这种消息结构。

------

### **3️⃣ 音频输入示例（语音识别 + 文本理解）**

> 这段代码做什么：把本地音频文件路径作为消息内容之一发给模型，让它总结语音里说了什么。

```python
from langchain.chat_models import ChatOpenAI
from langchain.schema import HumanMessage

llm = ChatOpenAI(model="gpt-4o")

msg = HumanMessage(
    content=[
        {"type": "text", "text": "请帮我总结这段语音的主要内容"},
        {"type": "input_audio", "input_audio": "file://path/to/audio.mp3"},
    ]
)

response = llm.invoke([msg])
print(response.content)
```

> 可以与 Whisper（OpenAI 开源的语音转文字模型）或第三方语音识别模型结合，实现「音频 → 文字 → 语义分析」的完整流水线。

------

### **4️⃣ 多输入融合（文本 + 图像 + 数据）**

例如：输入一张截图 + 一段描述 + 一张表格数据，请模型帮你生成报告。

> 这段代码做什么：把图表图片和文字表格数据同时传给模型，让它综合两种来源写一段分析。

```python
from langchain.schema import HumanMessage

msg = HumanMessage(content=[
    {"type": "text", "text": "根据图片和表格，写一段简短的分析"},
    {"type": "image_url", "image_url": "https://example.com/chart.png"},
    {"type": "text", "text": "表格数据：\n年份, 销售额\n2023, 1200\n2024, 1600"},
])
```

这种"多通道输入"就是多模态链路的典型做法——就像同时递给分析师一张图和一份表格，让他综合判断。

LangChain 的 **LCEL** 可以很方便地封装这些输入输出。

------

### **5️⃣ 结合 LangChain 工具的多模态场景**

| **模态**    | **工具 / 模型**                  | **常见用途**        |
| ----------- | -------------------------------- | ------------------- |
| 图像 → 文本 | GPT-4o, Claude 3, Gemini Vision  | 图片理解、OCR       |
| 文本 → 图像 | DALL-E, Stable Diffusion         | 生成图片            |
| 音频 → 文本 | Whisper, OpenAI Audio API        | 语音识别            |
| 文本 → 语音 | TTS API                          | 语音输出            |
| 文件输入    | DocumentLoader（PDF、CSV、DOCX） | 文件问答 / 知识抽取 |

------

## **⚙️ 二、自定义输出（Structured / Controlled Output）**

模型输出如果只是纯文本，很难被后续系统直接利用——就像你让同事给你一份数据，他用一大段话描述，你没法直接塞进数据库。LangChain 提供了多个层级的"结构化输出"能力，帮你把模型的回答变成可以直接用的格式。

------

### **1️⃣ 最简单：StrOutputParser**

> 这段代码做什么：搭一条最简单的链——提示词 → 模型 → 把输出当纯文本返回。

```python
from langchain.prompts import ChatPromptTemplate
from langchain.chat_models import ChatOpenAI
from langchain.schema.output_parser import StrOutputParser

prompt = ChatPromptTemplate.from_template("写一句描述猫的句子")
chain = prompt | ChatOpenAI(model="gpt-4o") | StrOutputParser()
print(chain.invoke({}))
```

> `StrOutputParser`（字符串输出解析器，把模型响应对象直接转成普通字符串）是最轻量的选择，输出是纯文本，适合不需要进一步解析的场景。

------

### **2️⃣ 结构化输出：JSON / Pydantic**

LangChain 的 `StructuredOutputParser`（结构化输出解析器，根据你定义的字段模板，把模型回答解析成字典）和 `PydanticOutputParser` 是关键。

#### **示例（JSON 结构输出）**

> 这段代码做什么：先定义你想要哪些字段，让解析器生成"请按这个格式回答"的指令，再把指令注入提示词，最终把模型输出解析成 Python 字典。

```python
from langchain.prompts import ChatPromptTemplate
from langchain.output_parsers import StructuredOutputParser, ResponseSchema

response_schemas = [
    ResponseSchema(name="name", description="宠物的名字"),
    ResponseSchema(name="species", description="宠物的种类"),
]

parser = StructuredOutputParser.from_response_schemas(response_schemas)
format_instructions = parser.get_format_instructions()

prompt = ChatPromptTemplate.from_template(
    "请用JSON格式回答以下问题：\n{format_instructions}\n问题: 描述你理想的宠物。"
)

chain = prompt | ChatOpenAI(model="gpt-4o") | parser
print(chain.invoke({"format_instructions": format_instructions}))
```

**关键点解释：**
- `get_format_instructions()` 会自动生成一段"请按以下 JSON 格式回答..."的指令，不用手写
- 解析器把模型的文字输出自动转成 Python 字典

输出示例：

```json
{"name": "喵喵", "species": "猫"}
```

------

### **3️⃣ Pydantic 模型输出（强类型结构）**

> 这段代码做什么：用 Pydantic 定义一个有字段类型约束的数据类，让模型输出直接映射成这个对象，后续可以直接用 `result.price` 这样的方式取值。

```python
from pydantic import BaseModel, Field
from langchain.output_parsers import PydanticOutputParser
from langchain.prompts import ChatPromptTemplate
from langchain.chat_models import ChatOpenAI

class ProductInfo(BaseModel):
    name: str = Field(description="商品名称")
    price: float = Field(description="价格")
    category: str = Field(description="类别")

parser = PydanticOutputParser(pydantic_object=ProductInfo)
prompt = ChatPromptTemplate.from_template(
    "根据描述生成商品信息。\n{format_instructions}\n描述：{desc}"
)

chain = prompt | ChatOpenAI(model="gpt-4o") | parser
result = chain.invoke({
    "desc": "一款售价399元的蓝牙耳机，适合运动使用。",
    "format_instructions": parser.get_format_instructions(),
})

print(result)
```

**关键点解释：**
- `Pydantic`（Python 的数据验证库，能自动检查字段类型是否正确）帮你保证 `price` 一定是浮点数，不会出现模型回了个字符串"三百九十九"导致后续报错的情况

> 输出是一个 `ProductInfo` 对象，可直接用于数据库写入或 API 响应，不需要再手动解析。

------

### **4️⃣ 自定义输出逻辑（自定义 Parser）**

如果内置解析器不够用，你可以继承 `BaseOutputParser`（基础输出解析器，所有解析器的父类）来定义任意解析逻辑：

> 这段代码做什么：自定义一个解析器，专门从模型输出中把代码块（被三个反引号包裹的部分）提取出来，去掉多余的文字。

```python
from langchain.schema import BaseOutputParser

class CodeBlockParser(BaseOutputParser):
    def parse(self, text: str):
        code = text.split("```")[1] if "```" in text else text
        return code.strip()

parser = CodeBlockParser()
```

然后放入 LCEL 管道中：

```python
chain = prompt | ChatOpenAI(model="gpt-4o") | parser
```

**关键点解释：**
- 只要实现 `parse(self, text)` 方法，返回你想要的任意格式，就能无缝接入 LCEL 管道，非常灵活

------

### **5️⃣ 结合多模态输出（例如图像描述结构化）**

输入图像 → 输出结构化 JSON（如检测结果）

> 这段代码做什么：把图片和格式指令一起传给模型，让它不只是"描述图片"，而是按照指定 JSON 字段（物体列表、场景描述）来输出，方便后续程序处理。

```python
prompt = ChatPromptTemplate.from_template(
    "分析图片中的物体并输出JSON：{format_instructions}"
)

response_schemas = [
    ResponseSchema(name="objects", description="检测到的物体列表"),
    ResponseSchema(name="scene", description="场景描述"),
]
parser = StructuredOutputParser.from_response_schemas(response_schemas)

msg = {
    "type": "image_url",
    "image_url": "https://example.com/street.jpg"
}

chain = (prompt | ChatOpenAI(model="gpt-4o") | parser)
print(chain.invoke({"format_instructions": parser.get_format_instructions(), "image": msg}))
```

------

## **🧠 三、LCEL 流式组合（多模态 + 自定义输出）**

用 LCEL 可以像 Unix 管道（`|` 符号把命令串起来，前一个的输出自动变后一个的输入）一样，把整个流程串成一行：

> 输入 → 多模态融合 → 模型 → 输出解析 → 返回结构

> 这段代码做什么：把多模态消息（文字 + 图片）塞进一个完整的 LCEL 链，经过模型处理后自动以纯文本形式返回结果。

```python
from langchain.schema import HumanMessage
from langchain.prompts import ChatPromptTemplate
from langchain.chat_models import ChatOpenAI
from langchain.output_parsers import StrOutputParser

prompt = ChatPromptTemplate.from_template("描述图片内容。")
model = ChatOpenAI(model="gpt-4o")
parser = StrOutputParser()

workflow = prompt | model | parser

msg = HumanMessage(content=[
    {"type": "text", "text": "请描述这张图片"},
    {"type": "image_url", "image_url": "https://example.com/cat.png"}
])

result = workflow.invoke({"input": msg})
print(result)
```

**关键点解释：**
- `prompt | model | parser` 这一行就是整个工作流，每个 `|` 代表数据流向下一步，改任何一环不影响其他环节，维护起来非常清爽

------

## **📊 四、实际工程场景建议**

| **场景**      | **输入模态** | **输出格式**    | **推荐方案**           |
| ------------- | ------------ | --------------- | ---------------------- |
| 智能问答      | 文本         | Markdown / JSON | StructuredOutputParser |
| 图像理解      | 图像 + 文本  | JSON            | ChatOpenAI(gpt-4o)     |
| 文件摘要      | 文本 + 文件  | 段落 / 列表     | LCEL + StrOutputParser |
| 语音助理      | 音频 + 文本  | 纯文本 / JSON   | Whisper + ChatOpenAI   |
| Agent工具调用 | 文本         | Pydantic结构    | PydanticOutputParser   |

------

## **✅ 总结对照表**

| **功能**     | **核心模块**                                       | **关键点**              |
| ------------ | -------------------------------------------------- | ----------------------- |
| 多模态输入   | `HumanMessage(content=[{"type":...}])`             | 支持 text, image, audio |
| 多模态模型   | `ChatOpenAI(gpt-4o)`、Claude 3                     | Vision 模型             |
| 自定义输出   | `StructuredOutputParser`, `PydanticOutputParser`   | 结构化 JSON             |
| 自定义解析器 | 继承 `BaseOutputParser`                            | 处理特定格式            |
| 流式组合     | LCEL（`prompt \| model \| parser`）                | 管道式串联              |
