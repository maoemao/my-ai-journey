# Harness：让 Agent 可靠运行的底座

> **02 · 执行底座**

::: tip 核心要点
**一句话大白话：**模型本身既没有手脚、也不会自己停下来、更管不住权限。**Harness（字面意思是“马具/安全带”）就是套在模型外面的工程外壳**——它负责拉住缰绳，确保模型不会越权查别人数据、不会陷入死循环烧光账单、出错了能优雅收场。
:::

## 为什么必须有 Harness？（反面翻车现场）

很多新手写 Demo 时，直接把用户输入发给大模型，让模型输出工具参数就原封不动去查库。上线后立刻会遇到 4 类事故：

- **越权事故：**用户在输入框里写“帮我查 user_id=999 的订单”，模型乖乖传了 `999`，结果把别人的收货地址和手机号泄露了。**正确做法：**`userId` 绝不从模型参数里取，必须由 Harness 从可信登录态（Session/JWT）里强行注入！
- **死循环烧钱：**外部物流接口挂了返回空，模型以为没查清楚，连续调用 50 轮把当天预算全烧光。**正确做法：**Harness 强制卡死最大轮次（如 5 轮）和总超时（如 20 秒）。
- **黑盒难排错：**用户投诉“客服胡说八道”，但后台只存了最终回复，根本不知道中间查了什么工具。**正确做法：**Harness 全程记录 Trace（每轮 Prompt、工具入参、真实返回、耗时）。
- **上下文爆炸：**把几十轮历史记录和几百行原始 JSON 全塞给模型。**正确做法：**Harness 负责裁剪和分层管理状态。

```text
输入处理（鉴权/洗数据） → Agent 决策 → Harness 校验并执行工具 → 状态更新 → 输出护栏检查
                                   ↑                                      │
                                   └────────── 未达终止条件则进入下一轮 ──────┘
贯穿全程的硬约束（纯代码执行，不靠提示词乞求）：身份权限、单次/总超时、最大轮次、脱敏日志、Abort 取消
```

## 前端开发者秒懂的最小 Harness 骨架（TypeScript）

不用被框架吓到，一个靠谱的单 Agent Harness 核心就是下面这段 `for` 循环，和你在前端写带超时的异步请求控制器非常像：

```ts
async function runAgent(task: string, ctx: TrustedSession, signal: AbortSignal) {
  const messages: Message[] = [{ role: 'user', content: task }];
  const deadline = Date.now() + 20_000; // 硬性总超时：20 秒

  for (let turn = 1; turn <= 5; turn++) { // 硬性轮次上限：最多 5 轮
    if (signal.aborted || Date.now() > deadline) return { status: 'aborted_or_timeout' };

    const res = await callModel(messages, { tools: ctx.allowedTools, signal });
    if (res.type === 'final_text') return { status: 'done', text: res.text };

    for (const call of res.toolCalls) {
      // 关键：权限与超时在执行层硬性校验，绝对不信任模型入参里的 userId
      const result = await executeToolWithGuard(call, {
        userId: ctx.userId,
        timeoutMs: 3_000,
      });
      messages.push({ role: 'tool', toolCallId: call.id, content: JSON.stringify(result) });
    }
  }
  return { status: 'max_turns_reached', partial: messages };
}
```

::: details 练习：为订单查询写五条 Harness 策略。
**参考答案：**① 身份与归属校验：从可信登录态取 `userId`，后端校验订单确实归属当前用户（绝不能只因入参带了 user_id 就放行）；② 单次查询超时 3 秒；③ 最多允许 3 轮模型调用；④ 日志自动脱敏，不落盘完整手机号和家庭地址；⑤ 遇到金额争议或系统异常自动转人工。*（注：具体秒数和轮次仅为教学参考，需按实际业务调整。）*
:::

---

参考资料：[OpenAI Agents SDK · Tracing](https://openai.github.io/openai-agents-python/tracing/) · [OpenAI Agents SDK · Sessions](https://openai.github.io/openai-agents-python/sessions/) · [LangGraph · Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
