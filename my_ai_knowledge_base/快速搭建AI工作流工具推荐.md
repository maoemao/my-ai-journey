# 快速搭建 AI 工作流（Mac 本地零成本实战）

> **一句话大白话**：用 **原生 Ollama（负责跑大模型） + Docker 版 Flowise（负责拖拽画工作流）**，30 分钟就能在你的苹果 M 芯片 Mac 上搭出一套**完全免费、断网也能用**的私人 AI 工作流系统。

---

## 一、为什么在 Mac 上推荐这套组合？

苹果 M 系列芯片（M1/M2/M3/M4）有个天然优势：**统一内存**——你的 32GB/48GB 内存可以直接当显存用，不用像 Windows 那样花几万块买独立显卡。

* **Ollama 原生装在 Mac 宿主机上**（别放 Docker 里）：才能吃满苹果的 Metal GPU 硬件加速，生成速度快得像开挂。
* **Flowise 装在 Docker 里**：它只是个轻量级可视化拖拽前端/编排层，用 Docker 一键启停，干净不污染本机环境。

```text
浏览器打开 localhost:3000 (Flowise 拖拽工作流)
        ↓ 通过 host.docker.internal:11434 发请求
Mac 本机原生 Ollama 服务 (Metal GPU 全速推理)
        ↓
本地模型 (如 qwen2.5:14b / 32b)
```

---

## 二、4 步搞定：从零跑通第一个工作流

### 第 1 步：装原生 Ollama 并拉一个中文好用的模型

1. 去官网 [ollama.com](https://ollama.com/download) 下载 Mac 版，像装普通软件一样拖进应用程序并打开。
2. 打开终端，下载并试跑一个模型（按你的 Mac 内存选）：
   * **16GB 内存**：推荐 `ollama run qwen2.5:14b`（中文强、速度快，日常够用）
   * **32GB / 48GB 内存**：直接上 `ollama run qwen2.5:32b`（理解力和代码能力很强，Mac 上依然非常流畅）
   * **想看图说话（多模态）**：可以再拉一个 `ollama run llama3.2-vision`

终端里能直接打字聊天，就说明本地模型已经就绪了。

### 第 2 步：装 Docker Desktop

去官网下载 Apple Silicon（M 芯片专用）版本的 Docker Desktop，安装并启动，确保顶部菜单栏出现小鲸鱼图标。

### 第 3 步：一条命令启动 Flowise

在终端运行：

```bash
docker run -d --name flowise -p 3000:3000 -v flowise_data:/root/.flowise flowiseai/flowise
```

等十几秒，浏览器打开 `http://localhost:3000`，首次进入随便设个本地账号密码就能看到画布了。

### 第 4 步：把 Flowise 连上本机的 Ollama（关键避坑！）

1. 在 Flowise 里新建一个 Flow，拖出 3 个节点：**Chat Input** → **ChatOllama** → **Chat Output**，依次连线。
2. 双击 **ChatOllama** 节点配置：
   * **Base URL**：填 `http://host.docker.internal:11434`
     > ⚠️ **新手头号大坑**：因为 Flowise 跑在 Docker 容器里，填 `localhost` 指的是容器自己，连不到 Mac 宿主机；必须用 `host.docker.internal` 才能穿透出来找到 Ollama！
   * **Model Name**：填你刚才下载的模型名（比如 `qwen2.5:14b`）。
3. 点击保存，在右侧聊天窗直接发一句“你好”，秒回就代表整条链路打通了！

---

## 三、跑通之后，5 分钟就能直接套用的 4 个实用模板

不用从零画线，直接在 Flowise 左侧 **Templates（模板市场）** 搜名字一键导入，把里面的模型节点换成你的 `ChatOllama` 就能用：

1. **本地隐私文档问答**（搜 `Document Q&A`）：上传公司合同、PDF 手册，断网也能精准提问，完全不怕数据泄露。
2. **会查资料的个人助理**（搜 `ReAct Agent`）：给本地模型接上搜索或计算工具，让它自己查完再总结。
3. **看图说话助手**（搜 `Vision Chat`）：换上视觉模型，拖张报错截图或设计稿进去直接问。
4. **每日资讯自动汇总**：用定时触发 + RSS 节点抓取文章，让本地模型提炼要点后推送到你的聊天工具或邮箱。

---

## 四、后续升级路线（玩熟之后）

* **想要更漂亮的本地聊天界面 + 图形化下模型**：可以装 **LM Studio**（Mac 原生客户端，体验很丝滑）。
* **想要更强的单步调试和复杂 Agent 编排**：把 Flowise 换成 **Langflow**。
* **想把苹果芯片性能压榨到极致**：进阶可以了解苹果官方开源的 **mlx-lm** 推理框架。

> **一句话速记**：Mac 跑本地 AI 最省心的起步配方 = **宿主机原生 Ollama + Docker 跑 Flowise**，记住容器连宿主机一定要用 `host.docker.internal:11434`。
