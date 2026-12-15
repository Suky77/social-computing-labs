# social-computing-labs

> 社会计算课程实验：大模型评论分析、RAG 知识库投毒与群体决策安全评估。

## 实验清单

| 实验 | 主题 | 主要文件 |
|---|---|---|
| exp2-1 | 使用 DeepSeek 大模型对外卖差评做多标签问题识别，并抽取核心诉求 | `analyze.py`、`batch_analyze.py`、`preprocess_reviews.py` |
| RAG-Poisoning | 面向公共议题的 RAG 知识库投毒与群体决策安全评估：构建可追溯 RAG 知识库，模拟虚假事实/选择性证据/来源伪装等污染，评估检索污染、回答准确性、群体决策偏差、公平性及防御机制 | `src/`、`scripts/`、`configs/`、`results/` |

## 技术栈

Python 3、OpenAI SDK（DeepSeek API）、pandas、BM25 检索、多智能体仿真

## 运行方式

```bash
pip install -r requirements.txt   # 各实验可能另有依赖，见对应目录
```

1. 复制 `.env.example` 为 `.env`，填入自己的 `LLM_API_KEY`
2. exp2-1：按顺序运行预处理与批量分析脚本
3. RAG-Poisoning：见 `RAG-Poisoning/README.md`（配置在 `configs/`，入口为 `src/run.py`）

## 安全说明

- 仓库仅保留占位模板 `.env.example`

## 数据与模型

评论数据 CSV 未入库；使用 DeepSeek 在线模型，无本地权重。`RAG-Poisoning` 包含可复现实验的合成知识库数据、配置与结果数据文件。

## 目录结构

```text
SC-Labs/
├── exp2-1/                  # 外卖差评分析与核心诉求抽取
└── RAG-Poisoning/     # RAG 知识库投毒与群体决策安全评估
```
