# LangChain基于SQL实现数据分析回答

> **TL;DR**
> 这篇笔记教你把"用户随口一问"变成"数据库精准查询+AI解读"的完整流水线。核心思路是：LLM 负责把自然语言翻译成 SQL，数据库负责真实计算，LLM 再把结果翻译回人话。从最基础的 SQLChain 到企业级三段式 Pipeline，一套走通。

下面是一份 **LangChain 基于 SQL 实现"数据分析问答（SQL + LLM）"的完整工程级方案**，从原理到可落地代码，一套走通。
这是企业最常用的 **自然语言 → SQL → 执行 → 分析 → LLM 解读回答** 流水线。

内容直说重点、不绕弯子。

---

# 🚀 一、整体架构（你要实现的能力）

用户输入一句自然语言：

> "统计 2024 年每个月的销售额趋势，并给出分析。"

系统自动完成：

1. **将 NL（自然语言，Natural Language）转 SQL（LLM 生成）**
2. **在真实数据库执行 SQL（Postgres / MySQL / SQLite）**
3. **拿到结果表格**
4. **LLM 解释、分析、总结结果**

最终输出：

- SQL 查询
- 表格结果
- 趋势分析（同比、环比、建议）

这就是 LangChain 中的 **SQL Database Chain / Agent**。

---

# 🧠 二、为什么 LLM + SQL 是目前最强 data QA 方案？

> 把它想象成一个聪明的数据分析师助理：他不自己扒数据——他写好查询语句让数据库去跑，然后把结果给你讲清楚。

因为：

- 模型负责**理解问题** & **生成 SQL**
- 数据库负责**真实计算**（不会幻觉，不会瞎编数字）
- LLM 最后负责**解释结果**

> 这是"AI 数据分析"的底层必备结构，工程界通用。

---

# 📦 三、依赖安装

安装核心库：

```bash
pip install langchain langchain-openai sqlalchemy pandas
```

Postgres 所需驱动：

```bash
pip install psycopg2
```

MySQL：

```bash
pip install mysqlclient
```

SQLite：Python 自带，不需要额外安装。

---

# 🏗 四、连接数据库（以 SQLite 为例）

> `SQLDatabase`（LangChain 封装的数据库连接对象，让 LLM 能直接"看到"表结构并生成对应 SQL）

这段代码建立 LangChain 与数据库之间的连接，后续所有 SQL 操作都通过这个 `db` 对象进行：

```python
from langchain import SQLDatabase

db = SQLDatabase.from_uri("sqlite:///sales.db")
```

**关键点解释：** `from_uri` 接受标准数据库连接字符串，格式是 `数据库类型://用户名:密码@地址:端口/数据库名`。

PostgreSQL 连接方式：

```python
db = SQLDatabase.from_uri("postgresql://user:pwd@host:5432/dbname")
```

MySQL 连接方式：

```python
db = SQLDatabase.from_uri("mysql://user:pwd@host:3306/dbname")
```

---

# 🤖 五、构建 LLM（DeepSeek / OpenAI 都可）

这段代码初始化语言模型，`temperature=0` 让它每次输出尽量稳定（不瞎发挥），适合生成 SQL 这类需要精确的任务：

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="deepseek-chat",
    temperature=0,        # 0 = 确定性最强，不乱猜
    api_key="你的key",
    api_base="https://api.deepseek.com/v1"
)
```

> `temperature`（温度参数，控制 LLM 输出的随机程度：0 最保守精确，1+ 越来越天马行空）——生成 SQL 一定要设 0，否则它可能给你写出"创意 SQL"。

---

# 🔗 六、LangChain SQLChain（最基础）

> `SQLDatabaseChain` 就像一个一键帮你"问 → 查 → 答"的快捷键，适合简单查询场景。

LangChain 内置 SQL 解释执行链，把"提问→生成SQL→执行→汇总回答"串成一步：

```python
from langchain.chains import SQLDatabaseChain

chain = SQLDatabaseChain(
    llm=llm,
    database=db,
    verbose=True    # 开启后会打印中间步骤，调试必备
)
```

提问：

```python
chain.run("统计 2024 年每个月销售额，并按从高到低排序")
```

系统会自动生成 SQL → 执行 → 返回汇总结果。

---

# ⚙️ 七、升级版：使用 SQL Agent（更智能）

> `SQL Agent`（SQL 智能体）就像一个会自己看说明书、会自己改错、会多轮思考的数据库专家，而不是照本宣科的执行工具。

SQL Agent 相比 SQLChain 能做到：

- 自动查看表结构
- 生成复杂 SQL
- 自动修复 SQL 错误
- 多步推理

这段代码创建一个能自主规划步骤的 SQL Agent：

```python
from langchain.agents import create_sql_agent
from langchain.agents.agent_types import AgentType

agent = create_sql_agent(
    llm=llm,
    db=db,
    agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,  # 零样本ReAct推理模式
    verbose=True
)
```

**关键点解释：** `ZERO_SHOT_REACT_DESCRIPTION` 是一种 ReAct（Reasoning + Acting，推理+行动交替进行）策略，让 Agent 在每一步都先思考再执行，遇到错误会自动回退重试。

使用：

```python
agent.run("对比 2023 和 2024 的季度销售额趋势，并给出图表风格的结论")
```

---

# 🔥 八、强力增强：结构化结果 + LLM 分析

LLM 的最佳角色不是"执行 SQL"，而是"理解 SQL 的结果"。

> 把这三步想象成流水线：翻译员（NL→SQL）→ 计算机（执行查询）→ 分析师（解读数据）。各司其职，效果最好。

---

## Step 1：LLM 生成 SQL（但不执行）

这段代码创建一个专门负责"把问题翻译成 SQL"的 LLM 链，通过提示词模板把表结构和问题一起喂给它：

```python
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain

sql_prompt = PromptTemplate(
    input_variables=["question", "table_info"],
    template="""
你是一名 SQL 专家。根据数据库的表结构回答用户问题。
表结构:
{table_info}

问题:
{question}

生成最合适的 SQL 查询语句，不需要解释。
"""
)

sql_gen = LLMChain(llm=llm, prompt=sql_prompt)
```

**关键点解释：** `PromptTemplate`（提示词模板，像填空题一样把变量插入固定格式的提示词中）。把表结构 `{table_info}` 注入进去，是减少 LLM 乱猜字段名的关键。

调用：

```python
table_info = db.get_table_info()   # 获取数据库中所有表的结构信息

sql = sql_gen.run({
    "question": "统计 2024 年销售额最高的商品类别",
    "table_info": table_info
})
print(sql)
```

---

## Step 2：执行 SQL（用 SQLAlchemy）

> `SQLAlchemy`（Python 最流行的数据库工具包，负责真正连数据库、跑 SQL、把结果变成 Python 能处理的格式）

这段代码拿 Step 1 生成的 SQL 去数据库里真正执行，并把结果存成 DataFrame（表格格式，方便后续处理）：

```python
import pandas as pd

def execute_sql(db, sql):
    engine = db._engine          # 从 LangChain db 对象里取出底层数据库引擎
    with engine.connect() as conn:
        df = pd.read_sql(sql, conn)   # 执行 SQL，结果直接转成 DataFrame
    return df
```

**关键点解释：** `DataFrame`（数据框，可以理解为 Python 里的"内存表格"，行列结构，支持各种数据操作）。用 `pd.read_sql` 一步到位，省去手动解析结果集。

---

## Step 3：让 LLM 分析结果（DataFrame → 自然语言）

这段代码创建"数据分析师"角色的 LLM 链，把表格数据喂进去，让它输出有洞察力的结论：

```python
analysis_prompt = PromptTemplate(
    input_variables=["question", "dataframe"],
    template="""
你是专业数据分析师。
根据以下 DataFrame 的结果，回答用户问题并给出关键原因与结论：

问题: {question}

数据结果:
{dataframe}

请给出：
1. 清晰结论
2. 一句话解释原因
3. 业务建议
"""
)

analysis_chain = LLMChain(llm=llm, prompt=analysis_prompt)
```

调用：

```python
df = execute_sql(db, sql)
answer = analysis_chain.run({
    "question": "统计 2024 年销售额最高的商品类别",
    "dataframe": df.to_string()    # DataFrame 转成纯文本喂给 LLM
})
print(answer)
```

现在你有了完整的业务级数据分析问答系统：

- ✅ 生成 SQL
- ✅ 执行 SQL
- ✅ 解释 SQL

---

# 🧠 九、增强检索力的技巧（非常关键）

### 1) **错误检测自动修复（Agent 会做）**

比如 SQL 语法错、字段不存在时，Agent 会自动识别报错信息并重新生成修正版 SQL，不需要人工介入。

### 2) **SQL + 文本 RAG 结合**

> `RAG`（Retrieval-Augmented Generation，检索增强生成——就像考试时允许翻参考书，LLM 答题前先去查相关文档再回答）

数据 + 文档问答混合，让 LLM 既能查数据库，又能查业务文档，回答更全面。

### 3) **自动多步分析**

问题 → SQL1 → SQL2 → SQL3 → 最终结论，Agent 自动拆解复杂问题为多个子查询，逐步推理汇总。

### 4) **LLM 生成可视化语法（echarts / matplotlib）**

下一步就能直接绘图——让 LLM 顺带输出画图代码，数据分析结果直接可视化。

---

# 🔐 十、企业生产经验（你应该知道）

真正上线须注意：

| 点              | 原因                                           |
| --------------- | ---------------------------------------------- |
| 限制 LLM 权限   | 防止 LLM 生成危险 SQL（如 `DELETE` / `DROP`）  |
| 提前注入 schema | 给 LLM 看表结构，减少字段名幻觉（hallucination，即 AI 一本正经地编造内容） |
| SQL sandbox     | 沙箱环境执行，防止误操作生产库                 |
| 加缓存          | 热 SQL（高频重复查询）不必每次都调用 LLM 重新生成 |
| 加审计日志      | 对话 + SQL 全记录，出问题有据可查              |

---

# 📌 总结一句话

> **LangChain + SQL = 企业级自然语言数据分析最稳方案。
> LLM 生成 SQL → SQL 执行 → LLM 解释结果，是刚需架构。**

选哪个方案，看业务复杂度：

- **基础版**：用 `SQLDatabaseChain`，一行搞定简单问答
- **智能版**：用 `SQL Agent`，自动修错、多步推理
- **最强版**：用"生成 SQL + 执行 + 结果分析"三段式 Pipeline，灵活可控、最适合生产环境

这是目前业内最通用的做法。