# DeepSeek结合llamaIndex构建RAG应用

> **TL;DR**
> 这篇文章手把手教你用 DeepSeek 和 LlamaIndex 搭一个 RAG（检索增强生成）应用——简单说就是让 AI 能"查你自己的文档"再回答问题。从架构设计、代码实现到生产部署，一套流程全部覆盖，复制代码就能跑。

下面给你 **一套真正可落地的《DeepSeek + LlamaIndex 构建 RAG 应用》完整方案**，从架构 → 代码 → 部署一步到位，让你直接能在实际项目里用。

内容全部以 **DeepSeek（OpenAI 格式 API） + LlamaIndex（RAG 框架）** 为核心。

---

# 🚀 一、整体架构（最符合你实际开发需求）

RAG（Retrieval-Augmented Generation，检索增强生成——就像考试时允许翻参考书，AI 先从你的文档里找到相关内容，再结合这些内容来回答你的问题，而不是凭空瞎编）的完整链路如下：

```
文档 → 解析 → 切片 → embedding → 向量库 → 检索 → Prompt 组装 → DeepSeek 回答
```

对应到 LlamaIndex（一个专门做 RAG 的 Python 框架，帮你把上面每一步都封装好了）：

| RAG 阶段 | LlamaIndex 组件  | 说明                            |
| -------- | ---------------- | ------------------------------- |
| 文档读取 | Reader           | PDF / MD / 网页                 |
| 文档切片 | NodeParser       | chunk + metadata                |
| 向量化   | Embedding        | DeepSeek/Other                  |
| 存储     | VectorStore      | Chroma/Milvus/Weaviate/PGVector |
| 索引构建 | VectorStoreIndex | 核心检索结构                    |
| 检索     | VectorRetriever  | Top-K 搜索                      |
| 生成     | LLM（DeepSeek）  | 最终回答                        |

你需要做的只是 **拼装这几个组件**，LlamaIndex 会把检索 + Prompt 组装全部处理掉。

---

# ⭐ 二、最推荐的技术组合（给你直接答案）

### LLM（大语言模型，负责最终生成回答的那个 AI）：

**DeepSeek Chat API**
（OpenAI 兼容，调用简单、成本低）

### Embedding（嵌入模型——把文字转成数字向量，让机器能计算两段文字有多"相似"）：

- **DeepSeek embedding**
- 或者更强：OpenAI text-embedding-3-large
- 或本地 BGE：bge-large-zh-v1.5（中文效果最好）

### 向量库（专门存储和检索向量的数据库，可以理解成"AI 专用搜索引擎"）：

- **Chroma（本地开发首选）**
- Milvus（生产环境）
- PGVector（企业可控、Postgres 一体化）

推荐从 Chroma 开始，轻量又够快。

---

# 🔧 三、安装依赖

这段命令安装项目所需的所有 Python 包：

```bash
pip install llama-index
pip install llama-index-llms-openai
pip install llama-index-embeddings-openai
pip install chromadb
```

如果你想用本地的 BGE 中文向量模型，再加一条：

```bash
pip install sentence-transformers
```

---

# 🔐 四、DeepSeek 配置（兼容 OpenAI API）

这段代码把 DeepSeek 的接口地址和密钥注入到环境变量里，让 LlamaIndex 以为自己在调用 OpenAI：

```python
import os

os.environ["OPENAI_API_KEY"] = "你的deepseek key"
os.environ["OPENAI_BASE_URL"] = "https://api.deepseek.com/v1"
```

**关键点：DeepSeek API 是 OpenAI 格式 → LlamaIndex 直接能用，完全不需要额外适配。**

---

# 🧠 五、完整 RAG 构建代码（你能立即运行）

下面是一套可工作的最小代码，复制下去直接跑。

---

## 1. 加载文档

这段代码从本地 `docs` 文件夹里批量读取文档，支持多种格式：

```python
from llama_index.core import SimpleDirectoryReader

documents = SimpleDirectoryReader("docs").load_data()
```

`docs` 目录可以放：

- `.pdf`
- `.md`
- `.txt`
- 公司内部文档

---

## 2. LlamaIndex 内部组件初始化（DeepSeek + Chroma）

### LLM：DeepSeek

这段代码初始化 DeepSeek 作为回答问题的大模型，`temperature=0.2` 让答案更稳定、少胡说：

```python
from llama_index.llms.openai import OpenAI

llm = OpenAI(
    model="deepseek-chat",
    api_base="https://api.deepseek.com/v1",
    api_key=os.environ["OPENAI_API_KEY"],
    temperature=0.2
)
```

### Embedding：DeepSeek embedding

这段代码初始化向量化模型，负责把文档和问题都转成数字，方便后续做相似度检索：

```python
from llama_index.embeddings.openai import OpenAIEmbedding

embed_model = OpenAIEmbedding(
    model="deepseek-embedding",
    api_base="https://api.deepseek.com/v1",
    api_key=os.environ["OPENAI_API_KEY"]
)
```

> **提示：** 如果你的文档以中文为主，可以把 `embed_model` 换成本地的 `bge-large-zh-v1.5`，中文检索效果更稳。

---

## 3. 构建向量库（Chroma）

这段代码在本地磁盘上创建一个持久化的 Chroma 向量数据库，重启程序后数据不会丢失：

```python
import chromadb
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import StorageContext

chroma_client = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = chroma_client.get_or_create_collection("rag_demo")

vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
```

**关键点解释：**
- `PersistentClient(path="./chroma_db")`：数据存到本地 `chroma_db` 目录，不会因为重启消失
- `get_or_create_collection`：有则复用，没有则新建，避免重复初始化

---

## 4. 构建 RAG 索引（核心）

这是整个 RAG 的"建库"步骤——把文档切片、向量化，全部写入 Chroma：

```python
from llama_index.core import VectorStoreIndex

index = VectorStoreIndex.from_documents(
    documents,
    storage_context=storage_context,
    embed_model=embed_model
)
```

**关键点解释：** 这一步会调用 `embed_model` 把每段文档都转成向量存进 Chroma，文档多的话会需要一点时间，但只用跑一次。

---

## 5. 构建 Query Engine

这段代码把索引包装成一个"问答引擎"，配置每次检索时取最相关的 Top 5 段落：

```python
query_engine = index.as_query_engine(
    llm=llm,
    similarity_top_k=5,
    response_mode="compact"
)
```

**关键点解释：**
- `similarity_top_k=5`：每次问问题，从向量库里捞出最相关的 5 个文档片段
- `response_mode="compact"`：把多个片段拼紧凑再给 LLM，省 token

---

## 6. 开始问问题

万事俱备，一行代码发问：

```python
response = query_engine.query("文档中提到的关键功能是什么？")
print(response)
```

到这里，你已经跑通了一个完整的 LlamaIndex + DeepSeek RAG 应用——它能查你的文档，然后给出有据可查的回答。

---

# 🎯 六、如何提升效果（关键升级点）

## 1）设置 Metadata（提升检索准确度）

给文档切片时加上 `chunk_overlap`（相邻切片之间有 80 个字符的重叠），避免关键信息刚好被切断：

```python
from llama_index.core.node_parser import SimpleNodeParser

parser = SimpleNodeParser.from_defaults(chunk_size=512, chunk_overlap=80)
nodes = parser.get_nodes_from_documents(documents)
```

**关键点解释：**
- `chunk_size=512`：每个片段最多 512 个 token（大约 300-400 中文字）
- `chunk_overlap=80`：相邻片段有 80 token 的重叠区，防止断句导致语义丢失

## 2）开启上下文增强（QueryTransform）

LlamaIndex 内置了几种让检索效果大幅提升的策略——就像考试时，聪明的同学不只查关键词，还会换个角度来搜：

- **HyDE**（先让 AI 生成一个"假答案"，再用这个假答案去检索，往往能找到更准的片段）
- **Multi-Query**（把你的问题自动扩展成多个问法，增大检索覆盖面）
- **StepBack**（先把问题抽象概括，再检索，适合宏观类问题）

例如开启 Multi-Query：

```python
from llama_index.query_engine.transform_query_engine import MultiStepQueryEngine

query_engine = MultiStepQueryEngine.from_defaults(base_query_engine)
```

实测效果提升很明显，强烈推荐在文档量大的项目里开启。

---

# 🔥 七、DeepSeek 的最佳配置（实战经验）

### 选哪个模型：

- **deepseek-chat**：日常问答、文档 Q&A，性价比首选
- **deepseek-reasoner**：有内置的 chain-of-thought（思维链，让模型一步步推理再给答案），适合需要逻辑说明的场景

> 日常 RAG 用 `deepseek-chat` 就够了，需要带推理过程的场景才换 `deepseek-reasoner`。

### 关键参数配置：

这段代码展示了生产环境推荐的参数设置：

```python
llm = OpenAI(
    model="deepseek-chat",
    temperature=0.2,
    max_tokens=1024
)
```

**关键点解释：**
- `temperature=0.2`：值越低，答案越稳定保守，不容易跑偏；RAG 场景追求准确，建议保持低温
- `max_tokens=1024`：限制每次回答的最大长度，避免输出过长撑爆上下文

---

# 🏭 八、生产级架构（你之后需要的）

等功能跑稳之后，推荐把整个服务包一层 FastAPI（一个轻量级 Python Web 框架）对外提供 HTTP 接口：

```
FastAPI 服务
├── /query  (POST)   ← 输入问题，返回 AI 回答
├── /update (POST)   ← 文档更新，重新建索引
├── /health          ← 服务健康检查
```

LlamaIndex 完全支持扩展，你可以接：

```python
from llama_index.core.api import OpenAIAgent
```

后续还能接：

- **工具**（数据库查询、调用外部 Web API）
- **工作流**（多步骤任务编排）
- **多 Agent 协作**（让多个 AI 分工协作解决复杂问题）

也可以通过 Dify 的 RAG 插件方式加载这个索引，接入可视化管理界面。