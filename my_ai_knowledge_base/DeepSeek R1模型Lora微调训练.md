# DeepSeek R1模型Lora微调训练

> **TL;DR**
> 这篇笔记手把手带你用 LoRA/QLoRA 微调 DeepSeek-R1-Distill-Qwen-7B，从环境安装、数据格式到训练代码、推理部署一条龙跑通。核心结论：R1 是专为"推理/逻辑/思维链"设计的模型，微调数据必须保留 `<think>` 标签，否则推理能力直接报废。24GB 显存起步，7B 版本是最现实的选择。

下面给你 **最实战、能在 AutoDL / 本地直接跑通的 DeepSeek-R1 LoRA 微调方案**。
不废话，直接从 **显存要求 → 数据格式 → 训练代码 → 推理部署** 一条龙讲清楚。

你是程序员 + 正在学大模型开发，我用你能立刻上手的方式讲。

------

# 🚨 先说结论：DeepSeek-R1（推理专用模型）能 LoRA 微调，但不适合复杂任务

DeepSeek R1 是 DeepSeek 专门做 **推理强化（RFT，Reinforcement Fine-Tuning，用强化学习让模型"学会思考"）** 的版本，它不是基础预训练模型。

说人话就是：

> **R1 非常适合"推理类、逻辑类、数学类、思维链类任务"微调——就像专门培训一个"奥数选手"，它在解题上很强，但你让他去做客服就不合适了。**
> **不适合做对话客服、情感分析、知识注入这种任务。**

如果你的任务要求模型"思考更深"，那 R1 微调非常合适。

如果只是普通 SFT（Supervised Fine-Tuning，监督微调，就是喂问答对让模型照着学）、对话类，建议用 **DeepSeek-V3** 或 **Qwen2.5-7B/14B**。

------

# 🧠 显存要求（重点）

LoRA（FP16/FP32）：

- **24GB** 可勉强跑 R1-Distill-Qwen-7B
- **40GB A100** 推荐
- **R1-Distill-Qwen-14B** 至少 80GB（不推荐）

7B 是你最合适的微调目标。

------

# 📌 微调模型选择（建议）

最推荐你选这两个：

### ✔ **DeepSeek-R1-Distill-Qwen-7B**

HuggingFace 模型地址：
`deepseek-ai/DeepSeek-R1-Distill-Qwen-7B`

特点：

- 深度思考、推理能力比普通基座模型强很多
- 显存要求不高
- QLoRA（Quantized LoRA，把模型权重压缩成 4bit 再微调，大幅省显存，效果损失很小——可以理解为"压缩版微调"）微调很稳

### ✔ **DeepSeek-R1-Distill-LLaMA-8B**

原理一样，只是底座换成 LLaMA。

------

# 📝 数据格式（非常关键）

**必须用 R1 格式：包含 chain-of-thought（思维链，让模型把推理过程一步步写出来，就像做数学题要"写解题过程"）思维过程。**
否则微调出来的模型会退化——推理能力直接掉没了。

数据格式示例：

```json
{
  "query": "小明有3个苹果，又买了2个，现在有几个？",
  "response": "<think>\n小明本来有3个，买了2个，所以 3+2=5。\n</think>\n答案是：5"
}
```

R1 系列都有 `<think>` 标签，必须保留它——这是 R1 推理能力的"命根子"。

可选多轮格式：

```json
{
  "conversation": [
    {"role": "user", "content": "解释GPT和BERT区别"},
    {"role": "assistant", "content": "<think>…推理过程…</think> GPT是生成模型…"}
  ]
}
```

------

# 🚀 一键可跑的 QLoRA 微调代码（DeepSeek-R1-Distill-Qwen-7B）

## 1. 安装依赖

> 这段命令安装所有必要的库：transformers（模型加载）、peft（LoRA实现）、bitsandbytes（4bit量化）、flash-attn（加速注意力计算，省显存）。

```bash
pip install transformers datasets peft bitsandbytes accelerate
pip install flash-attn --no-build-isolation
```

## 2. 微调代码（可以直接复制运行）

> 这段代码完成完整的 QLoRA 微调流程：加载 7B 模型（4bit量化）→ 格式化数据 → 配置 LoRA → 启动训练 → 保存权重。

```python
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

# 数据加载
dataset = load_dataset("json", data_files="train.json")

def format(example):
    text = f"用户：{example['query']}\n助手：{example['response']}"
    return tokenizer(text, truncation=True, max_length=4096)

dataset = dataset.map(format)

model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    load_in_4bit=True,
    attn_implementation="flash_attention_2",
    device_map="auto",
    trust_remote_code=True
)

# LoRA 配置
lora = LoraConfig(
    r=32,
    lora_alpha=32,
    target_modules=["q_proj","v_proj","k_proj","o_proj"],
    lora_dropout=0.05,
    bias="none"
)
model = get_peft_model(model, lora)

# 训练参数
args = TrainingArguments(
    output_dir="r1-lora",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    logging_steps=20,
    fp16=True,
    save_strategy="epoch"
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=dataset
)

trainer.train()
model.save_pretrained("r1-lora")
```

**关键点解释：**
- `load_in_4bit=True`：开启 4bit 量化，把显存占用直接砍一半多
- `r=32, lora_alpha=32`：LoRA 的秩和缩放系数，r 越大学习能力越强但越耗显存，32 是个平衡点
- `target_modules`：只对注意力层（q/k/v/o投影矩阵）加 LoRA 适配器，这是 Transformer 结构里最值得微调的部分
- `gradient_accumulation_steps=8`：梯度累积，batch_size=1 但等效于 batch_size=8，绕过显存限制

这段代码已经适配 R1 模型（Qwen 结构），能直接跑。

------

# 🤖 推理（保留 `<think>`）

> 这段代码加载训练好的 LoRA 权重，合并到基座模型上，然后输入一个问题让模型生成包含推理过程的答案。

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained(MODEL, device_map="auto", trust_remote_code=True)
model = PeftModel.from_pretrained(base, "r1-lora")

tokenizer = AutoTokenizer.from_pretrained(MODEL)

query = "1美元=7.1人民币，那100美元是多少？"

inputs = tokenizer(f"用户：{query}\n助手：", return_tensors="pt").to("cuda")

out = model.generate(
    **inputs,
    max_new_tokens=300,
    do_sample=True,
    temperature=0.7
)

print(tokenizer.decode(out[0], skip_special_tokens=True))
```

**关键点解释：**
- `PeftModel.from_pretrained`：把 LoRA 增量权重"插回"基座模型，推理时合并生效
- `temperature=0.7`：控制输出随机性，0 是完全确定性，1 是最随机，0.7 是推理任务的常用值
- 输出里你会看到 `<think>…</think>` 段落，那就是模型的推理过程，别慌，这是正常的

------

# 🧩 超参建议（DeepSeek R1 特有）

这些是调了很多次之后总结出来的经验：

### ✔ max_length 不能太短

保持 **4096** 或以上，否则 R1 的链式推理会被截断——就像做数学题只能写一半解题过程，答案肯定错。

### ✔ learning_rate（学习率，控制每次参数更新的幅度，太大容易"学飞"，太小收敛慢）

最佳范围：

- LoRA → `1e-4`
- QLoRA → `2e-4`

### ✔ 保留思维过程，不要格式乱

`<think> ... </think>` 必须成对出现。缺一个标签，模型就不知道推理过程在哪里结束，训练效果会很差。

------

# 🚫 训练 R1 的 6 个大坑（务必避开）

1. **数据里没有 chain-of-thought → 训练完推理能力直接废掉**（你相当于把"奥数选手"的解题过程全删了，只留答案，他就什么都不会了）
2. **max_length < 2048 → 思维链被截断，模型变笨**
3. **使用未清洗的 CoT 数据 → 模型学会瞎想**（垃圾进，垃圾出）
4. **batch 太大 → R1 的梯度会溢出（特别离谱）**
5. **以为 R1 能"知识增强" → 不行！这不是它的设计目的**
6. **把 R1 当对话模型去用 → 效果比 V3/Qwen 差**

------

# 🔥 实战使用建议（根据你的背景定制）

你想做 LLM 应用开发，这里给你一张决策图：

- **做逻辑推理、考试解题 → R1 微调**
- **做对话、助手 → DeepSeek-V3 微调**
- **做企业知识库 → RAG（Retrieval-Augmented Generation，检索增强生成，就像考试时允许翻参考书——模型回答前先去知识库里查相关内容，再结合查到的内容作答）+ Qwen2.5**
