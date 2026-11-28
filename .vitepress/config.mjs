import { defineConfig } from 'vitepress'

export default defineConfig({
  lang: 'zh-CN',
  title: 'My AI Journey',
  description: 'AI 工程实战大白话笔记与 Agent 系统学习手册',
  lastUpdated: true,
  cleanUrls: true,
  srcExclude: ['README.md'],

  themeConfig: {
    nav: [
      { text: '首页', link: '/' },
      { text: 'AI 笔记合集 (41篇)', link: '/my_ai_knowledge_base/如何写好提示词' },
      { text: 'Agent 工程精讲 (27课)', link: '/agent_handbook/00-阅读说明' }
    ],

    sidebar: {
      '/my_ai_knowledge_base/': [
      {
            "text": "基础概念与本地工具",
            "collapsed": false,
            "items": [
                  {
                        "text": "如何写好提示词",
                        "link": "/my_ai_knowledge_base/如何写好提示词"
                  },
                  {
                        "text": "什么是向量数据库",
                        "link": "/my_ai_knowledge_base/什么是向量数据库"
                  },
                  {
                        "text": "RAG 已死 vs 上下文工程",
                        "link": "/my_ai_knowledge_base/如果看待RAG已死，上下文工程才是未来这个观点"
                  },
                  {
                        "text": "运行 AI 大模型的工具怎么选",
                        "link": "/my_ai_knowledge_base/运行AI大模型的工具该怎么选"
                  },
                  {
                        "text": "本地部署 AI 工作流平台",
                        "link": "/my_ai_knowledge_base/本地部署AI工作流平台有哪些"
                  },
                  {
                        "text": "Mac 快速搭建 AI 工作流",
                        "link": "/my_ai_knowledge_base/快速搭建AI工作流工具推荐"
                  }
            ]
      },
      {
            "text": "LangChain 核心开发",
            "collapsed": false,
            "items": [
                  {
                        "text": "LangChain 工作流编排",
                        "link": "/my_ai_knowledge_base/LangChain工作流编排有哪些"
                  },
                  {
                        "text": "消息管理与聊天历史存储",
                        "link": "/my_ai_knowledge_base/LangChain 消息管理与聊天历史存储"
                  },
                  {
                        "text": "多模态输入与自定义输出",
                        "link": "/my_ai_knowledge_base/LangChain 多模态输入以及自定义输出"
                  },
                  {
                        "text": "自定义工具与调试排错",
                        "link": "/my_ai_knowledge_base/LangChain 自定义工具调试"
                  },
                  {
                        "text": "开发 Agent 智能体",
                        "link": "/my_ai_knowledge_base/如何用LangChain 开发agent智能体"
                  },
                  {
                        "text": "自定义 Callback 组件",
                        "link": "/my_ai_knowledge_base/LangChain自定义Callback组件"
                  },
                  {
                        "text": "自定义会话管理与 Retriever",
                        "link": "/my_ai_knowledge_base/LangChain自定义会话管理以及Retriever"
                  },
                  {
                        "text": "服务端部署与链路监控",
                        "link": "/my_ai_knowledge_base/LangChain服务端部署以及链路监控"
                  }
            ]
      },
      {
            "text": "LangChain RAG 与数据集成",
            "collapsed": false,
            "items": [
                  {
                        "text": "基于 RAG 实现文档问答",
                        "link": "/my_ai_knowledge_base/LangChain 基于rag实现文档问答"
                  },
                  {
                        "text": "多类型文本分割",
                        "link": "/my_ai_knowledge_base/LangChain 多类型文本分割"
                  },
                  {
                        "text": "向量管理高阶指南",
                        "link": "/my_ai_knowledge_base/LangChain向量管理高阶指南"
                  },
                  {
                        "text": "高效检索器最佳实践",
                        "link": "/my_ai_knowledge_base/LangChain高效检索器最佳实践"
                  },
                  {
                        "text": "自定义 RAG 加载器",
                        "link": "/my_ai_knowledge_base/LangChain自定义RAG加载器"
                  },
                  {
                        "text": "整合维基百科网页问答",
                        "link": "/my_ai_knowledge_base/LangChain整合维基百科实现网页问答"
                  },
                  {
                        "text": "基于 SQL 实现数据分析问答",
                        "link": "/my_ai_knowledge_base/LangChain基于SQL实现数据分析回答"
                  },
                  {
                        "text": "多数据源集成",
                        "link": "/my_ai_knowledge_base/LangChain多数据源集成"
                  }
            ]
      },
      {
            "text": "LangGraph 智能体工作流",
            "collapsed": false,
            "items": [
                  {
                        "text": "快速入门与底层原理",
                        "link": "/my_ai_knowledge_base/LangGraph快速入门以及底层原理解析"
                  },
                  {
                        "text": "LangGraph 核心组件",
                        "link": "/my_ai_knowledge_base/LangGraph核心组件"
                  },
                  {
                        "text": "快速构建 Agent 工作流",
                        "link": "/my_ai_knowledge_base/LangGraph如何快速构建agent 工作流"
                  },
                  {
                        "text": "持久化管理",
                        "link": "/my_ai_knowledge_base/LangGraph持久化管理"
                  },
                  {
                        "text": "检查点与恢复机制",
                        "link": "/my_ai_knowledge_base/LangGraph检查点与Send机制"
                  },
                  {
                        "text": "流式处理（Streaming）",
                        "link": "/my_ai_knowledge_base/LangGraph流式处理"
                  },
                  {
                        "text": "工作流人机交互（HITL）",
                        "link": "/my_ai_knowledge_base/LangGraph工作流人机交互"
                  },
                  {
                        "text": "LangGraph ReAct 应用",
                        "link": "/my_ai_knowledge_base/LangGraph ReAct应用"
                  },
                  {
                        "text": "多代理协作（Multi-Agent）",
                        "link": "/my_ai_knowledge_base/LangGraph多代理协作"
                  },
                  {
                        "text": "子图可控性（SubGraph）",
                        "link": "/my_ai_knowledge_base/LangGraph子图可控性"
                  },
                  {
                        "text": "基于 RAG 构建智能客服",
                        "link": "/my_ai_knowledge_base/LangGraph基于RAG构建一个智能客服"
                  }
            ]
      },
      {
            "text": "模型微调、算力平台与 LlamaIndex",
            "collapsed": false,
            "items": [
                  {
                        "text": "微调 BERT 进行文本分类",
                        "link": "/my_ai_knowledge_base/如何微调BERT模型进行文本分类"
                  },
                  {
                        "text": "针对超长文本进行微调训练",
                        "link": "/my_ai_knowledge_base/如何针对超长文本进行微调训练"
                  },
                  {
                        "text": "基于 GPT / 开源模型定制微调",
                        "link": "/my_ai_knowledge_base/如何基于GPT定制化微调训练"
                  },
                  {
                        "text": "ModelScope 魔搭平台指南",
                        "link": "/my_ai_knowledge_base/modelscope模型训练平台是干什么用的"
                  },
                  {
                        "text": "AutoDL 高效训练大模型",
                        "link": "/my_ai_knowledge_base/如何用AutoDL 高效训练大模型"
                  },
                  {
                        "text": "DeepSeek R1 LoRA 微调",
                        "link": "/my_ai_knowledge_base/DeepSeek R1模型Lora微调训练"
                  },
                  {
                        "text": "LlamaIndex 快速入门",
                        "link": "/my_ai_knowledge_base/LlamaIndex大模型应用开发快速入门"
                  },
                  {
                        "text": "DeepSeek + LlamaIndex RAG",
                        "link": "/my_ai_knowledge_base/DeepSeek结合llamaIndex构建RAG应用"
                  }
            ]
      }
],
      '/agent_handbook/': [
      {
            "text": "阅读说明",
            "collapsed": false,
            "items": [
                  {
                        "text": "如何使用这本精讲版手册",
                        "link": "/agent_handbook/00-阅读说明"
                  }
            ]
      },
      {
            "text": "第一部分 · 基础与答疑",
            "collapsed": false,
            "items": [
                  {
                        "text": "01 四个概念如何组成一个系统",
                        "link": "/agent_handbook/01-四个概念如何组成一个系统"
                  },
                  {
                        "text": "02 Harness：让 Agent 可靠运行的底座",
                        "link": "/agent_handbook/02-Harness让Agent可靠运行的底座"
                  },
                  {
                        "text": "答疑 · 自己写还是交给 Coding Agent？",
                        "link": "/agent_handbook/答疑01-自己写还是交给CodingAgent"
                  },
                  {
                        "text": "答疑 · Loop 与定时任务的区别",
                        "link": "/agent_handbook/答疑02-Loop与定时任务的区别"
                  },
                  {
                        "text": "03 Loop：反馈、进展与三种退出",
                        "link": "/agent_handbook/03-Loop反馈进展与三种退出"
                  },
                  {
                        "text": "04 Graph：节点、边与状态",
                        "link": "/agent_handbook/04-Graph节点边与状态"
                  }
            ]
      },
      {
            "text": "第二部分 · 核心工程实践",
            "collapsed": false,
            "items": [
                  {
                        "text": "05 状态、Checkpoint 与幂等恢复",
                        "link": "/agent_handbook/05-状态Checkpoint与幂等恢复"
                  },
                  {
                        "text": "06 长期记忆治理：偏好写入、冲突与遗忘",
                        "link": "/agent_handbook/06-长期记忆治理"
                  },
                  {
                        "text": "07 代码规则与模型判断如何分工",
                        "link": "/agent_handbook/07-代码规则与模型判断如何分工"
                  },
                  {
                        "text": "08 Eval 与版本回归：证明任务做对了",
                        "link": "/agent_handbook/08-Eval与版本回归"
                  },
                  {
                        "text": "09 工具设计、规模化与 MCP",
                        "link": "/agent_handbook/09-工具设计规模化与MCP"
                  },
                  {
                        "text": "10 RAG 与非结构化知识检索",
                        "link": "/agent_handbook/10-RAG与非结构化知识检索"
                  },
                  {
                        "text": "11 上下文管理：保存与展示可以不同",
                        "link": "/agent_handbook/11-上下文管理保存与展示可以不同"
                  },
                  {
                        "text": "12 人工介入与动作风险分级",
                        "link": "/agent_handbook/12-人工介入与动作风险分级"
                  },
                  {
                        "text": "13 并行与汇合：先看依赖",
                        "link": "/agent_handbook/13-并行与汇合先看依赖"
                  },
                  {
                        "text": "14 重试与重新规划",
                        "link": "/agent_handbook/14-重试与重新规划"
                  },
                  {
                        "text": "15 子 Agent 调用与 Handoff",
                        "link": "/agent_handbook/15-子Agent调用与Handoff"
                  },
                  {
                        "text": "16 Trace：从哪里开始偏离",
                        "link": "/agent_handbook/16-Trace从哪里开始偏离"
                  },
                  {
                        "text": "17 结构化输出：格式合法不等于正确",
                        "link": "/agent_handbook/17-结构化输出格式合法不等于正确"
                  },
                  {
                        "text": "18 Plan–Execute–Replan",
                        "link": "/agent_handbook/18-Plan-Execute-Replan"
                  }
            ]
      },
      {
            "text": "第三部分 · 生产落地与收尾",
            "collapsed": false,
            "items": [
                  {
                        "text": "19 流式输出与前端交互状态",
                        "link": "/agent_handbook/19-流式输出与前端交互状态"
                  },
                  {
                        "text": "20 权限边界、提示注入与输出护栏",
                        "link": "/agent_handbook/20-权限边界提示注入与输出护栏"
                  },
                  {
                        "text": "21 成本、延迟、缓存与执行预算",
                        "link": "/agent_handbook/21-成本延迟缓存与执行预算"
                  },
                  {
                        "text": "22 固定工作流、单 Agent、多 Agent 怎么选",
                        "link": "/agent_handbook/22-固定工作流单Agent多Agent怎么选"
                  },
                  {
                        "text": "23 完整案例：查延迟，必要时建工单",
                        "link": "/agent_handbook/23-完整案例查延迟与建工单"
                  },
                  {
                        "text": "24 总复盘与三轮实践路线",
                        "link": "/agent_handbook/24-总复盘与三轮实践路线"
                  }
            ]
      },
      {
            "text": "第四部分 · 后台自动化与运维",
            "collapsed": false,
            "items": [
                  {
                        "text": "25 触发模式、增量水位线与分页完整性",
                        "link": "/agent_handbook/25-触发模式增量水位线与分页完整性"
                  },
                  {
                        "text": "26 通知状态机、灰度发布与回退边界",
                        "link": "/agent_handbook/26-通知状态机灰度发布与回退边界"
                  },
                  {
                        "text": "27 自动化设计模板与上线前检查清单",
                        "link": "/agent_handbook/27-自动化设计模板与上线前检查清单"
                  }
            ]
      },
      {
            "text": "随查随用",
            "collapsed": false,
            "items": [
                  {
                        "text": "术语速查（大白话版）",
                        "link": "/agent_handbook/28-术语速查"
                  },
                  {
                        "text": "原始参考资料",
                        "link": "/agent_handbook/29-原始参考资料"
                  }
            ]
      }
]
    },

    search: {
      provider: 'local',
      options: {
        translations: {
          button: { buttonText: '搜索全部文档', buttonAriaLabel: '搜索全部文档' },
          modal: {
            noResultsText: '没有找到相关内容',
            resetButtonTitle: '清空关键词',
            footer: { selectText: '选择', navigateText: '切换', closeText: '关闭' }
          }
        }
      }
    },

    outline: {
      level: [2, 3],
      label: '本页目录'
    },
    docFooter: {
      prev: '上一篇',
      next: '下一篇'
    },
    darkModeSwitchLabel: '外观主题',
    sidebarMenuLabel: '目录',
    returnToTopLabel: '回到顶部',
    lastUpdatedText: '最后更新'
  }
})
