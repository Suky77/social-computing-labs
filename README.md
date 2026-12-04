# social-computing-labs

> 社会计算课程实验：基于大语言模型的外卖差评问题识别与核心诉求分析。

## 课程信息

- 课程：社会计算
- 学期：待补充
- 原始目录：`D:\VSCode\Social Compution`（原目录拼写有误，仓库名已更正）

## 实验清单

| 实验 | 主题 | 主要文件 |
|---|---|---|
| exp2-1 | 使用 DeepSeek 大模型对外卖差评做多标签问题识别，并抽取核心诉求 | `analyze.py`、`batch_analyze.py`、`preprocess_reviews.py` |

## 技术栈

Python 3 · OpenAI SDK（DeepSeek API）· pandas

## 运行方式

```bash
pip install openai python-dotenv pandas
```

1. 复制 `.env.example` 为 `.env`，填入自己的 `DEEPSEEK_API_KEY`
2. 按顺序运行预处理与批量分析脚本

## 安全说明

- `.env` 含真实 API Key，已被 `.gitignore` 排除，**不会提交**
- 仓库仅保留占位模板 `.env.example`

## 数据与模型

评论数据 CSV 未入库；使用 DeepSeek 在线模型，无本地权重。

## 目录结构

```text
social-computing-labs/
└── exp2-1/                  # 外卖差评分析与核心诉求抽取
```
