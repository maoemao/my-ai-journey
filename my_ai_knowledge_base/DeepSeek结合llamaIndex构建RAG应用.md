# DeepSeek 结合 LlamaIndex 构建 RAG 应用

> **一句话大白话**：**DeepSeek（便宜好用的国产大模型，原生兼容 OpenAI 接口） + LlamaIndex（专攻知识库问答的框架） + Chroma（零配置本地向量库）**，是目前性价比极高、十几分钟就能跑通的一套本地/企业 RAG 黄金组合。

---

## 一、整套架构长什么样？

整个流程就像**“把公司资料做成可搜索的电子索引，提问时先精准查资料，再让 DeepSeek 照着资料讲人话”**：

```text
本地 docs/ 文件夹（PDF / Markdown / TXT）
   ↓ ① 读取与切分（SimpleDirectoryReader + 512字切片/80字重叠）
   ↓ ② 向量化（Embedding：中文推荐本地 bge-large-zh-v1.5 或云端 Embedding）
   ↓ ③ 持久化存库（开发用 Chroma 落盘到本地目录；生产换 Milvus / PGVector）
   ↓ ④ 提问检索（QueryEngine 捞出最相关的 Top 5 片段）
   ↓ ⑤ DeepSeek 生成回答（deepseek-chat，temperature=0.2 稳稳输出不瞎编）
```

---

## 二、为什么 DeepSeek 接 LlamaIndex 几乎零门槛？

因为 **DeepSeek 的 API 100% 兼容 OpenAI 规范**！
你根本不需要等官方出专用插件，直接用 LlamaIndex 现成的 OpenAI 模块，把两行配置改一下就行：
* `api_base` 指向 `https://api.deepseek.com/v1`；
* `api_key` 填你的 DeepSeek 密钥；
* `model` 填 `deepseek-chat`（日常文档问答首选，又快又省钱）；只有遇到需要展示复杂逻辑推导的场景，再换成 `deepseek-reasoner`。

---

## 三、从“能跑”到“好用”的 4 个关键调优

1. **向量库一定要持久化（`PersistentClient`）**：建索引要把所有文档切块算向量，又花时间又花钱；指定一个本地路径（如 `./chroma_db`）存下来，以后重启服务直接秒加载。
2. **切块保留重叠（Overlap）**：建议每块 `512` Token、首尾重叠 `80` Token，防止一句话刚好被切断导致搜不到。
3. **检索搜不准？开启查询改写（QueryTransform）**：LlamaIndex 内置了几种现成提分外挂：
   * **Multi-Query**：把用户的模糊提问自动换 3 种问法去搜，防漏检；
   * **HyDE**：先让模型猜一段“理想答案长啥样”，拿这段假答案去搜真实文档，语义匹配往往更准。
4. **把温度调低（`temperature=0.2`）**：RAG 问答追求的是**忠于文档原文、少自由发挥**，温度调低能大幅压制瞎编（幻觉），同时设好 `max_tokens` 防止啰嗦。

---

## 四、上线给前端调用的标准接口形态

本地跑通后，在外面套一层 **FastAPI** 暴露 3 个极简接口，前端就能直接对接成一个完整的知识库问答应用：
* `POST /query`：前端传用户问题，后端走 LlamaIndex + DeepSeek 流式返回答案与引用出处；
* `POST /update`：运营在后台上传新 PDF 时触发，增量切片写入向量库；
* `GET /health`：服务健康检查。

> **一句话速记**：DeepSeek + LlamaIndex 搭 RAG 没啥神秘的——**改两行 Base URL 接上 DeepSeek、切块存进持久化 Chroma、调低温度加查询改写**，就是一套高性价比的企业问答底座。
