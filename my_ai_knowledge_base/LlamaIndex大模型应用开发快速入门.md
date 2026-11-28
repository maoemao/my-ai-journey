# LlamaIndex 大模型应用开发快速入门

> **一句话大白话**：如果说 LangChain 是个“什么都能拼的万能乐高工具箱”，那 **LlamaIndex 就是专门把“把私有文档喂给大模型问答（RAG）”做到极致的专业级搜索引擎框架**——它以“数据索引”为核心，几行代码就能搭出高精度的知识库问答。

---

## 一、LlamaIndex 到底帮你干了哪 3 件事？

做知识库问答最烦的就是写一堆读 PDF、切片、存向量、拼 Prompt 的脏活。LlamaIndex 把整套流程高度抽象成了 3 步（前端同学可以把它类比成 **专攻文档搜索的“一站式 ORM + 查询引擎”**）：

```text
① 读数据（Readers）    ：把文件夹里的 PDF / Markdown / 网页 / 数据库一键读进来
② 建索引（Index）      ：自动切分成小节点（Node）→ 向量化 → 存进向量库并建立多种索引
③ 查着答（QueryEngine）：用户一提问，自动搜出最相关片段 → 组装 Prompt → 让大模型回答
```

### 6 个常听到的核心组件（大白话对照）
* **Reader（加载器）**：负责从各种文件、数据库里把资料读进来。
* **Node（节点）**：其实就是切分后的文档小块（等价于 LangChain 里的 Chunk），自带上下文和元数据。
* **VectorStore（向量库接口）**：对接 Chroma、Milvus、PGVector 等底层存储。
* **Index（索引结构）**：不只是普通向量索引（VectorIndex），还内置了树状摘要索引、关键词索引、知识图谱索引，适合复杂文档。
* **QueryEngine（查询引擎）**：把“检索 + 精排 + 让大模型组织回答”打包成一个开箱即用的提问入口。

---

## 二、实战感受：5 步极简心智流程

假设你本地 `docs/` 文件夹里放了 10 份产品说明 PDF，用 LlamaIndex 搭问答只需要：
1. **指定大模型和 Embedding**：完全兼容 OpenAI 格式，想接国产 **DeepSeek** 或 **Qwen**，只需改一下 `api_base` 和 `model` 名字；
2. **批量读目录**：`SimpleDirectoryReader("docs").load_data()` 一行全读进来；
3. **一键建索引**：`VectorStoreIndex.from_documents(documents)` 自动帮你切块并向量化；
4. **持久化存盘**：把索引存进 Chroma/Milvus 或本地磁盘，避免下次重启重算；
5. **直接提问**：调用 `query_engine.query("产品有哪些核心特点？")`，直接拿到基于文档的准确回答。

---

## 三、绕不开的问题：LlamaIndex 和 LangChain 怎么选？

| 对比维度 | LlamaIndex | LangChain / LangGraph |
| --- | --- | --- |
| **核心基因** | **以数据为中心**（把文档解析、索引、检索优化做得很深） | **以流程和 Agent 为中心**（编排、工具调用、多步骤状态机极强） |
| **搭高精度 RAG 体验** | ⭐⭐⭐⭐⭐（开箱即用、高级检索策略丰富） | ⭐⭐⭐⭐（灵活，但高级功能需要自己多拼装几步） |
| **复杂多步 Agent / 人工审批** | ⭐⭐⭐ | ⭐⭐⭐⭐⭐（尤其是 LangGraph） |

**行业里最常见的组合拳**：
* 纯做企业知识库问答、文档分析 → 直接用 **LlamaIndex** 最省心；
* 既要超强知识库，又要复杂客服流程/人工审批 → **用 LlamaIndex 做底层文档检索引擎，把它封装成工具塞进 LangGraph 工作流里**，两边优势全占！

---

## 四、新手落地 3 条建议

1. **中文场景别用默认英文 Embedding**：换成 `bge-large-zh-v1.5`、`text-embedding-3-large` 或国产 Qwen/DeepSeek Embedding。
2. **记得落盘持久化**：索引建好后一定要存到本地 Chroma 或企业 Milvus/PGVector 里，别只放内存。
3. **上线套一层 FastAPI**：把 `query_engine` 包成 `/query` 接口给前端调用，再配一个 `/update` 接口用于运营上传新文档增量入库。

> **一句话速记**：**做复杂 Agent 编排找 LangChain/LangGraph，做高精度文档检索与知识库问答找 LlamaIndex**，两者混搭效果最好。
