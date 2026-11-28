# LangChain 基于rag实现文档问答

> **TL;DR**
> RAG 让大模型能"翻着你的文件回答问题"，而不是凭空瞎编。这篇笔记从原理到代码，完整走一遍用 LangChain 搭建 PDF 问答系统的全流程，还包括对话记忆、自定义 Prompt、向量缓存、部署等进阶玩法。

---

## **🧠 一、RAG 是什么？为什么重要？**

RAG（Retrieval-Augmented Generation，**检索增强生成**）——简单说就像考试时允许翻参考书：模型不再死背知识，而是先去你的文档里找相关内容，再结合这些内容给你答案。

它解决了大模型的两大痛点：

1. **模型不知道最新信息**（比如本地文件内容）
2. **模型容易胡编乱造（幻觉）**

### **🔍 RAG 原理流程：**

```
用户问题 → 检索相关文档 → 构造上下文 → 交给 LLM → 输出最终回答
```

---

## **🧩 二、LangChain RAG 架构图**

```
        ┌────────────────────┐
        │  用户问题（Query） │
        └────────┬───────────┘
                 │
         [Retriever 检索模块]
                 │
        ┌────────▼──────────┐
        │  向量数据库 (FAISS/Chroma) │
        └────────┬──────────┘
                 │
          [文档片段匹配]
                 │
        ┌────────▼────────┐
        │  构造上下文 Prompt │
        └────────┬────────┘
                 │
             [LLM生成回答]
                 │
        ┌────────▼────────┐
        │     最终回答     │
        └─────────────────┘
```

---

## **⚙️ 三、LangChain RAG 核心组件**

| **模块**        | **作用**   | **示例类**                                          |
| --------------- | ---------- | --------------------------------------------------- |
| **Loader**      | 读取文档   | PyPDFLoader, TextLoader, UnstructuredMarkdownLoader |
| **Splitter**    | 文本切分   | RecursiveCharacterTextSplitter                      |
| **Embedding**   | 向量化文本 | OpenAIEmbeddings, OllamaEmbeddings                  |
| **VectorStore** | 存储与检索 | FAISS, Chroma, Milvus, Pinecone                     |
| **Retriever**   | 检索文档块 | .as_retriever()                                     |
| **LLM**         | 生成回答   | ChatOpenAI, Ollama, Gemini                          |
| **Chain**       | 串联逻辑   | RetrievalQA, ConversationalRetrievalChain           |

---

## **🧰 四、最小可运行示例：PDF 问答系统**

### **1️⃣ 安装依赖**

```
pip install langchain langchain-openai faiss-cpu PyPDF2
```

---

### **2️⃣ 加载文档**

> 用 `PyPDFLoader` 把 PDF 文件读进来，每页会自动变成一个文档对象。

```python
from langchain.document_loaders import PyPDFLoader

loader = PyPDFLoader("docs/人工智能白皮书.pdf")
docs = loader.load()
print(f"文档数量: {len(docs)} 段")
```

**关键点解释：** `loader.load()` 返回的是一个列表，每个元素对应 PDF 的一页，包含页面文字和元数据（页码等）。

---

### **3️⃣ 切分文本**

> 整篇文档太长，模型一次"看"不完，所以要把它切成小块（chunk）——就像把一本书撕成一页页便利贴，方便按需取用。

```python
from langchain.text_splitter import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,     # 每块最多 800 个字符
    chunk_overlap=100   # 相邻块之间重叠 100 个字符，避免语义被硬切断
)
chunks = splitter.split_documents(docs)
print(f"切分后 {len(chunks)} 段")
```

**关键点解释：** `chunk_overlap=100` 是让相邻两块共享 100 个字符的"缓冲区"，防止一句话被切成两半、丢失语义。

---

### **4️⃣ 向量化与存储**

> 把文字变成数字向量——Embedding（把文字转成数字向量，让机器能计算语义相似度）——然后存进向量数据库（FAISS），这样之后就能快速找到"语义最接近"的文档块。

```python
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import FAISS

embedding = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(chunks, embedding)
```

**关键点解释：** `FAISS.from_documents` 会一次性把所有 chunks 转成向量并建立索引，之后检索速度极快，即使有几十万条也毫秒级响应。

---

### **5️⃣ 构建检索问答链**

> 把"检索器"和"大模型"串联成一条流水线——Retriever（检索器，负责从向量库里找出最相关的文档块），Chain（链，负责把各个模块按顺序串起来）。

```python
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),  # 把向量库转成检索器
    return_source_documents=True           # 同时返回引用的原文片段
)
```

**关键点解释：** `return_source_documents=True` 非常实用——模型给出回答的同时，你还能看到它"抄"的是哪几段原文，方便核实真假。

---

### **6️⃣ 运行查询**

> 一切准备就绪，现在正式提问！

```python
query = "这份白皮书中提到了人工智能的核心方向是什么？"
result = qa_chain.invoke({"query": query})

print("回答：", result["result"])
print("\n引用文档片段：")
for doc in result["source_documents"]:
    print("-", doc.page_content[:120])
```

**关键点解释：** `result["source_documents"]` 里存着所有被检索出来的原文块，打印前 120 个字符就能快速确认模型参考了哪些内容。

---

## **💬 五、进阶版：支持对话记忆的 RAG**

> 普通 RAG 每次问答都是"失忆"状态，不记得上一轮说了什么。加上 Memory（记忆模块，把历史对话存起来让模型参考）就能实现连续追问。

```python
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

qa_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    memory=memory,
)
```

你现在可以实现：

```
用户：这份白皮书的重点是什么？
模型：主要包括AI基础设施、伦理监管等方面。
用户：那它提到的监管原则有哪些？
```

模型会自动参考上文，不需要你重复背景信息。

---

## **🔍 六、常用优化技巧**

| **优化方向**       | **方法**                                                 |
| ------------------ | -------------------------------------------------------- |
| **提高召回准确度** | 增大 chunk_overlap；使用多路检索（MaxMarginalRelevance） |
| **减少幻觉**       | 增加 context_limit，只返回最相关前 N 段                  |
| **增强响应质量**   | 在 Prompt 中显式要求"仅基于上下文回答"                   |
| **多文档支持**     | 同时加载多个 PDF / MD 文件合并向量库                     |
| **向量缓存**       | 将 FAISS 保存到本地磁盘，避免每次重建                    |

> 向量库建一次要花不少时间和 API 费用，存到本地磁盘是必备操作。

```python
# 保存到本地，下次直接加载，不用重新 Embedding
vectorstore.save_local("vector_db")

# 重新加载
db = FAISS.load_local("vector_db", embedding, allow_dangerous_deserialization=True)
```

**关键点解释：** `allow_dangerous_deserialization=True` 是 FAISS 加载本地文件时的必要参数，表示你信任这个本地文件（自己保存的当然放心）。

---

## **🧠 七、加上自定义 Prompt（控制输出风格）**

> 默认的 Prompt 有时太"通用"，自定义 Prompt 就像给模型下达工作守则——比如"只能用文档里的内容回答，不许发挥"。

```python
from langchain.prompts import PromptTemplate

# 定义一个模板，{context} 会被检索到的文档填充，{question} 是用户问题
prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=(
        "你是AI专家，请基于以下内容回答问题。\n"
        "内容：{context}\n"
        "问题：{question}\n"
        "请用简明专业的方式回答，不要编造。"
    )
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever(),
    chain_type_kwargs={"prompt": prompt}  # 把自定义 Prompt 注入进去
)
```

**关键点解释：** `chain_type_kwargs={"prompt": prompt}` 是注入自定义模板的入口，`{context}` 和 `{question}` 是 LangChain 会自动填充的两个占位符。

---

## **🧩 八、部署思路**

搭好之后想让别人也能用？有几条路：

- 用 **LangServe** 把整个 qa_chain 一键部署为 REST API
- 用 **FastAPI** 自建 Web 服务，灵活定制接口
- 或嵌入到 **Streamlit / Gradio** 做一个可视化前端界面

> 以下是最简单的一键部署方式——LangServe，三行代码跑起来一个 API 服务：

```python
from langserve import serve

# 在本地 8080 端口启动，外部可以直接 POST 请求
serve(qa_chain, port=8080)
```

---

## **📊 九、RAG 流程总结表**

| **阶段** | **模块**    | **LangChain 类**                          |
| -------- | ----------- | ----------------------------------------- |
| 文档加载 | Loader      | PyPDFLoader, TextLoader                   |
| 切分     | Splitter    | RecursiveCharacterTextSplitter            |
| 向量化   | Embedding   | OpenAIEmbeddings / OllamaEmbeddings       |
| 存储     | VectorStore | FAISS, Chroma                             |
| 检索     | Retriever   | .as_retriever()                           |
| 问答链   | Chain       | RetrievalQA, ConversationalRetrievalChain |
| 部署     | Serve       | LangServe                                 |

---

## **✅ 十、可以拓展的方向**

| **目标**   | **方法**                                 |
| ---------- | ---------------------------------------- |
| 多模态 RAG | 加入图像 OCR + 向量检索                  |
| 增量更新   | 动态追加新文档                           |
| 企业搜索   | 用 Milvus / Weaviate 代替 FAISS          |
| 智能体化   | 将 QA 链封装为一个 Tool，交给 Agent 使用 |
| 自动调优   | 用 LangSmith 追踪召回质量和幻觉率        |