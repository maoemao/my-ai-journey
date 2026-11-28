# LangChain 自定义工具调试

> **TL;DR**
> 这篇笔记教你给 LangChain Agent 装上"手"——自定义 Tool，让大模型能真正执行查天气、调 API 这类操作。同时带你掌握三种调试姿势：控制台打印、自定义回调、LangSmith 可视化平台，彻底搞清楚模型到底调没调你的工具、传了什么参数。

好问题，这个是你在用 LangChain 开发智能 Agent 时必定会碰到的实际环节。

主题是：

> **LangChain 自定义工具（Custom Tools）调试与可视化链路追踪**

---

## **🧩 一、工具（Tool）的本质**

在 LangChain 的设计中：

> **Tool = 一个 LLM 可以调用的可执行函数（Function）**
>
> 🔧 类比：Tool 就像你给一个聪明的助理配备了一套"工具箱"，助理会根据任务需要自己伸手拿合适的工具用。

它允许大模型具备**执行能力**，比如：

- 访问数据库
- 查询天气
- 调用外部 API
- 执行 Python 计算

**每个 Tool 都有输入、输出、描述文档**，LLM（大语言模型）会根据描述决定何时调用它。

---

## **⚙️ 二、创建一个自定义 Tool**

LangChain 提供了两种主流方式：

### **✅ 1️⃣ 使用 `@tool` 装饰器（推荐）**

> 装饰器（Decorator）：Python 里一种在函数定义上方加 `@xxx` 的语法糖，能在不改函数本体的情况下"附加"额外能力，这里就是把普通函数升级成 LangChain 能识别的 Tool。

这段代码做什么：定义一个汇率查询工具，LLM 看到它的描述后就知道"哦，问汇率就调这个"。

```python
from langchain.tools import tool

@tool("get_exchange_rate", return_direct=False)
def get_exchange_rate(currency: str) -> str:
    """
    获取美元兑指定货币的汇率。
    参数:
        currency: 货币代码，如 CNY, EUR, JPY。
    """
    rates = {"CNY": 7.1, "EUR": 0.9, "JPY": 151.3}
    return f"1 USD = {rates.get(currency.upper(), '未知')} {currency}"
```

> LLM 在看到这个函数的描述后，会自动学会如何调用它。

---

### **✅ 2️⃣ 手动继承 `BaseTool`（高级控制）**

> BaseTool：LangChain 提供的"Tool 模板基类"，继承它就像填一张规范表格，能精确控制输入格式验证、同步/异步执行等细节。

这段代码做什么：用更完整的面向对象方式定义一个天气查询工具，同时用 Pydantic Schema 约束输入参数格式，防止模型传错参数。

```python
from langchain.tools import BaseTool
from typing import Type
from pydantic import BaseModel, Field

class WeatherInput(BaseModel):
    city: str = Field(..., description="城市名称")

class WeatherTool(BaseTool):
    name = "get_weather"
    description = "获取城市天气信息"
    args_schema: Type[BaseModel] = WeatherInput

    def _run(self, city: str):
        return f"{city} 今天晴，25°C"

    async def _arun(self, city: str):
        return self._run(city)
```

**关键点解释：**
- `args_schema`：告诉 LangChain 这个工具期望接收什么格式的参数，模型传参前会先做校验
- `_run`：同步调用入口；`_arun`：异步调用入口，两个都要实现，以防 Agent 用不同方式调用

---

## **🧠 三、将 Tool 注入到 Agent 中**

这段代码做什么：把上面两个工具"装"进一个 Agent，让它能根据用户问题自动选择调用哪个工具。

```python
from langchain.agents import initialize_agent, AgentType
from langchain.chat_models import ChatOpenAI

llm = ChatOpenAI(model="gpt-4o-mini")
tools = [get_exchange_rate, WeatherTool()]

agent = initialize_agent(
    tools,
    llm,
    agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=True
)
```

> `ZERO_SHOT_REACT_DESCRIPTION`：Agent 的推理策略之一，意思是"不需要示例，直接靠工具描述来决定怎么用"，就像一个新员工没受过专项培训，但只要给他岗位说明书就能上手。

现在 Agent 已经可以自动决定调用哪个工具，例如：

```python
agent.invoke("告诉我上海的天气，并换算成美元价格下的旅游预算。")
```

---

## **🧩 四、调试工具调用过程**

### **✅ 1️⃣ `verbose=True` 模式（最简单）**

执行时会在控制台打印：

- 模型思考过程（Thought）
- 工具调用名称与参数
- 工具返回值
- 最终回答

够用，适合快速验证工具有没有被调用到。

---

### **✅ 2️⃣ 使用 `CallbackHandler` 自定义日志调试**

LangChain 的回调系统（Callback System）允许你在工具调用前后插入钩子（Hook）——可以把它想成"埋点"，工具每次启动或结束时都会触发你写的代码。

这段代码做什么：自定义一个调试回调，在工具开始调用和返回结果时分别打印日志，方便精确定位问题。

```python
from langchain.callbacks.base import BaseCallbackHandler

class MyDebugHandler(BaseCallbackHandler):
    def on_tool_start(self, serialized, input_str, **kwargs):
        print(f"🧰 [Tool Start]: {serialized['name']}({input_str})")

    def on_tool_end(self, output, **kwargs):
        print(f"✅ [Tool Result]: {output}")

agent = initialize_agent(
    tools,
    llm,
    agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    callbacks=[MyDebugHandler()],
)
```

**关键点解释：**
- `on_tool_start`：工具刚被调用时触发，`serialized['name']` 是工具名，`input_str` 是传入参数
- `on_tool_end`：工具执行完毕时触发，`output` 是返回值

这能帮你准确定位工具调用输入输出。

---

### **✅ 3️⃣ 使用 LangSmith 可视化调试（推荐）**

LangSmith 是 LangChain 官方推出的链路监控平台（可以理解为 Agent 版的"行车记录仪"，把每次调用的完整过程都录下来，在网页上回放）。

这段代码做什么：安装 LangSmith 并配置环境变量，之后所有 Agent 调用会自动上传到平台。

```bash
pip install langsmith
export LANGCHAIN_TRACING_V2="true"
export LANGCHAIN_API_KEY="你的LangSmith密钥"
```

执行任意 agent 调用时，会自动上传到 LangSmith 平台，你可以在 Web 界面看到：

- 每个工具调用的参数
- LLM 生成的思考链
- 输入输出延迟
- Token（模型计费单位，大约 4 个英文字母 = 1 token）消耗情况

这在团队协作开发 Agent 时非常有用，不用每个人都在本地加调试代码，直接共享链路记录就行。

---

## **🧠 五、调试要点与常见问题**

| **问题**                      | **可能原因**                  | **解决建议**                                |
| ----------------------------- | ----------------------------- | ------------------------------------------- |
| 工具从未被调用                | 描述不够清晰，LLM 不理解何时用 | 修改 `description`，用自然语言清楚说明用途   |
| 工具被调用但参数错误          | 模型未正确解析输入格式        | 定义 `args_schema` 并描述字段含义           |
| 工具输出乱码或报错            | 返回类型不标准                | 确保 `_run()` 返回 `str`                    |
| Agent 死循环调用同一个 Tool   | 工具描述或输出误导模型        | 限制 Tool 使用次数或手动终止                |
| 想在外部可视化调试            | 需要链路监控                  | 开启 LangSmith tracing 上传调用链路         |

---

## **🔧 六、进阶技巧**

1. **组合 Tool（复合功能）**

   - 让一个 Tool 内部再调用多个 API；
   - 或者让 LLM 自行选择使用多个 Tool 的顺序。

2. **使用动态 Tool**

   这段代码做什么：在运行时动态创建一个工具，而不是提前用装饰器定义好，适合工具逻辑需要根据配置灵活变化的场景。

   ```python
   from langchain.tools import Tool
   
   Tool.from_function(
       func=my_function,
       name="dynamic_tool",
       description="动态生成的工具"
   )
   ```

3. **多模态 Tool**

   工具可以返回图片/音频链接，配合 ChatOpenAI 支持多模态输出（如 DALL·E 文生图、Whisper 语音识别）。

4. **链式调试**

   可把 Tool 嵌入 Chain（链，即多步骤流程的组合）中，通过 SequentialChain（顺序链，按固定顺序执行多个步骤）管理逻辑顺序。

---

## **📊 七、总结**

| **目标**                  | **工具/机制**               | **调试方式**           |
| ------------------------- | --------------------------- | ---------------------- |
| 快速定义函数型工具        | `@tool` 装饰器              | `verbose=True`         |
| 精确控制输入输出          | 继承 `BaseTool`             | 自定义 `CallbackHandler` |
| 可视化链路调试            | LangSmith                   | Web 界面查看链路       |
| 实时日志追踪              | `BaseCallbackHandler`       | 控制台输出             |
| 集成多模态 / 复合调用     | `Tool.from_function` + Agent | LangSmith 监控         |
