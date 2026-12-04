
import os
import json
import time
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

# =========================
# 1. 初始化
# =========================

load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")
if not api_key:
    raise ValueError(
        "没有读取到 DEEPSEEK_API_KEY，请检查 .env 文件"
    )

client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)

# =========================
# 2. 参数设置
# =========================

INPUT_FILE = "负向评论_清洗后.csv"
OUTPUT_FILE = "负向评论_模型预测结果.csv"

TEST_LIMIT = None
BATCH_SIZE = 10
MAX_RETRIES = 3

CATEGORIES = ["餐品问题", "配送问题", "包装问题", "服务问题"]
CORES = ["餐品", "配送", "包装", "服务", "无法判断"]

# =========================
# 3. 提示词
# =========================

SYSTEM_PROMPT = """
你是一名中文外卖差评分析助手。

请对每条评论进行分类，任务包括：

一、判断四类问题是否出现，分别填写“有”或“无”。
1. 餐品问题：口味、食材、温度、分量、价格等。
2. 配送问题：配送延迟、送错餐、漏送、未按要求送达等订单履约问题。
3. 包装问题：包装破损、漏汤、漏液、封口不严等。
4. 服务问题：服务态度差、沟通问题、不看备注、漏放餐具、
   拒绝处理问题等。

同一条评论可以同时存在多个问题。
只根据评论内容判断，不要自行推测没有提到的问题。

二、判断核心诉求，只能选择以下一个：
“餐品”“配送”“包装”“服务”“无法判断”。

核心诉求是评论主要表达不满的方面。
如果评论涉及多个问题，请选择最主要的一个。
如果信息不足，无法确定主要诉求，选择“无法判断”。

三、输出要求：
只输出合法 JSON，不要输出解释或 Markdown 代码块。
必须保留输入中的 id，每条输入评论对应且只对应一条结果。
不得遗漏、重复或擅自更改 id。

输出格式如下：
{
  "results": [
    {
      "id": 0,
      "餐品问题": "有",
      "配送问题": "无",
      "包装问题": "无",
      "服务问题": "无",
      "核心诉求": "餐品"
    }
  ]
}
"""

# =========================
# 4. 安全读取 CSV
# =========================

def read_csv_safely(path):
    encodings = ["utf-8-sig", "utf-8", "gb18030"]

    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue

    raise ValueError(
        f"无法读取文件 {path}，请检查文件编码。"
    )


# =========================
# 5. 分析一批评论
# =========================

def analyze_batch(rows):
    payload = [
        {"id": i, "评论": str(review)}
        for i, review in rows
    ]

    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": json.dumps(
                    payload,
                    ensure_ascii=False
                )
            }
        ],
        temperature=0,
        max_tokens=4000,
        response_format={"type": "json_object"},

        # 关键修改：关闭思考模式，避免输出 Token
        # 被思考过程占满，导致没有返回 JSON。
        extra_body={
            "thinking": {"type": "disabled"}
        }
    )

    choice = response.choices[0]
    message = choice.message.content

    # 检查模型是否返回空内容
    if not message or not message.strip():
        print("模型返回空内容。")
        print("结束原因：", choice.finish_reason)
        print("Token 使用情况：", response.usage)

        raise ValueError(
            f"模型返回空内容，结束原因：{choice.finish_reason}"
        )

    content = message.strip()

    # 兼容模型偶尔返回 Markdown 代码块的情况
    if content.startswith("```"):
        lines = content.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        content = "\n".join(lines).strip()

    # 解析 JSON
    try:
        data = json.loads(content)
    except json.JSONDecodeError as e:
        print("模型返回内容无法解析为 JSON：")
        print(content[:1000])
        raise ValueError(f"JSON 解析失败：{e}")

    # 兼容两种返回结构
    if isinstance(data, dict):
        results = data.get("results")
    elif isinstance(data, list):
        results = data
    else:
        results = None

    if not isinstance(results, list):
        raise ValueError(
            "模型返回的 JSON 中没有有效的 results 列表。"
        )

    # 检查结果条数
    expected_ids = [i for i, _ in rows]

    if len(results) != len(expected_ids):
        raise ValueError(
            f"结果条数不匹配：预期 {len(expected_ids)} 条，"
            f"实际 {len(results)} 条。"
        )

    # 检查字段、id 和标签
    required_fields = {
        "id",
        "餐品问题",
        "配送问题",
        "包装问题",
        "服务问题",
        "核心诉求"
    }

    actual_ids = []

    for item in results:
        if not isinstance(item, dict):
            raise ValueError("结果中存在非字典格式的数据。")

        missing_fields = required_fields - set(item.keys())

        if missing_fields:
            raise ValueError(
                f"结果缺少字段：{missing_fields}"
            )

        item_id = item["id"]

        if isinstance(item_id, bool) or not isinstance(item_id, int):
            raise ValueError(f"id 格式错误：{item_id}")

        actual_ids.append(item_id)

        for category in CATEGORIES:
            if item[category] not in ["有", "无"]:
                raise ValueError(
                    f"id={item_id} 的 {category} 标签错误："
                    f"{item[category]}"
                )

        if item["核心诉求"] not in CORES:
            raise ValueError(
                f"id={item_id} 的核心诉求错误："
                f"{item['核心诉求']}"
            )

    if len(set(actual_ids)) != len(actual_ids):
        raise ValueError("模型返回了重复的 id。")

    if set(actual_ids) != set(expected_ids):
        raise ValueError(
            f"id 不匹配，预期 {expected_ids}，实际 {actual_ids}"
        )

    # 按输入顺序排列
    results_by_id = {item["id"]: item for item in results}
    results = [results_by_id[i] for i in expected_ids]

    return results


# =========================
# 6. 保存已完成的结果
# =========================

def save_results(all_results, source_df, output_file):
    if not all_results:
        return

    result_df = pd.DataFrame(all_results)

    source = source_df.reset_index(drop=True).copy()
    source["id"] = range(len(source))

    # 将预测结果与原评论合并
    merged = source.merge(
        result_df,
        on="id",
        how="inner",
        validate="one_to_one",
        suffixes=("_原始", "_预测")
    )

    # 保留原始评论和标签，方便后续抽查
    columns = [
        "id",
        "label",
        "review",
        "餐品问题",
        "配送问题",
        "包装问题",
        "服务问题",
        "核心诉求"
    ]

    merged = merged[columns].sort_values("id")
    merged.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )


# =========================
# 7. 主程序
# =========================


def main():
    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"找不到输入文件：{INPUT_FILE}"
        )

    df = read_csv_safely(INPUT_FILE)

    if not {"review", "label"}.issubset(df.columns):
        raise ValueError(
            "输入 CSV 必须包含 review 和 label 两列。"
        )

    if not df["label"].eq(0).all():
        raise ValueError(
            "输入文件中存在 label 不等于 0 的记录，"
            "请确认使用的是负向评论_清洗后.csv。"
        )

    # 清理规则必须与上次运行保持一致
    df = df.dropna(subset=["review"]).copy()
    df["review"] = df["review"].astype(str).str.strip()
    df = df[df["review"] != ""].reset_index(drop=True)

    # 续跑时必须处理完整数据集
    if TEST_LIMIT is not None:
        raise ValueError(
            "续跑时请将 TEST_LIMIT 设置为 None。"
        )

    total = len(df)

    if total == 0:
        print("没有需要分析的评论。")
        return

    # 为每条清洗后的评论分配稳定 ID
    df = df.reset_index(drop=True)

    result_columns = [
        "id",
        "餐品问题",
        "配送问题",
        "包装问题",
        "服务问题",
        "核心诉求"
    ]

    all_results = []
    completed_ids = set()

    # 如果结果文件存在，读取已完成的部分
    if os.path.exists(OUTPUT_FILE):
        print("发现已有结果文件，正在检查并读取进度……")

        existing = read_csv_safely(OUTPUT_FILE)

        required_columns = [
            "id", "label", "review",
            "餐品问题", "配送问题",
            "包装问题", "服务问题", "核心诉求"
        ]

        missing = set(required_columns) - set(existing.columns)

        if missing:
            raise ValueError(
                f"已有结果文件缺少字段：{missing}。"
                "为避免覆盖数据，程序已停止。"
            )

        existing["id"] = pd.to_numeric(
            existing["id"], errors="coerce"
        )

        if existing["id"].isna().any():
            raise ValueError(
                "已有结果文件中存在无效 ID，程序已停止。"
            )

        existing["id"] = existing["id"].astype(int)

        if existing["id"].duplicated().any():
            raise ValueError(
                "已有结果文件存在重复 ID，程序已停止。"
            )

        # 检查已有结果的 ID 是否属于当前数据集
        for _, row in existing.iterrows():
            item_id = int(row["id"])

            if item_id < 0 or item_id >= total:
                raise ValueError(
                    f"已有结果的 ID={item_id} 超出当前数据范围。"
                    "请检查是否使用了不同版本的数据文件。"
                )

            # 防止原始评论顺序发生变化，导致结果对应错行
            if str(row["review"]).strip() != df.loc[item_id, "review"]:
                raise ValueError(
                    f"ID={item_id} 的评论与当前原始数据不一致。"
                    "请勿直接续跑，请先核对文件。"
                )

            if int(row["label"]) != int(df.loc[item_id, "label"]):
                raise ValueError(
                    f"ID={item_id} 的 label 与原始数据不一致。"
                )

        # 只保留模型预测字段
        all_results = existing[result_columns].to_dict(
            orient="records"
        )

        for item in all_results:
            item["id"] = int(item["id"])

        completed_ids = {
            item["id"] for item in all_results
        }

        print(f"已读取完成结果：{len(completed_ids)} 条")

    else:
        print("未发现已有结果文件，将从头开始。")

    # 只挑出还没有完成的评论
    pending_ids = [
        i for i in range(total)
        if i not in completed_ids
    ]

    remaining = len(pending_ids)

    print(f"数据总量：{total} 条")
    print(f"已经完成：{len(completed_ids)} 条")
    print(f"还需分析：{remaining} 条")

    if remaining == 0:
        print("所有评论均已完成，无需再次调用 API。")
        return

    # 对未完成的评论分批处理
    for start in range(0, remaining, BATCH_SIZE):
        batch_ids = pending_ids[start:start + BATCH_SIZE]

        rows = [
            (i, df.loc[i, "review"])
            for i in batch_ids
        ]

        print(
            f"\n正在分析 ID：{batch_ids[0]} - {batch_ids[-1]}"
        )

        success = False

        for attempt in range(MAX_RETRIES):
            try:
                batch_results = analyze_batch(rows)

                all_results.extend(batch_results)

                # 每完成一批，立即保存所有已完成结果
                save_results(
                    all_results,
                    df,
                    OUTPUT_FILE
                )

                completed_count = len(all_results)

                print(
                    f"当前已完成：{completed_count}/{total} 条"
                )

                success = True
                break

            except Exception as e:
                print(
                    f"本批第 {attempt + 1}/{MAX_RETRIES} "
                    f"次尝试失败：{e}"
                )

                # 余额不足时，无需反复请求同一批
                if "Insufficient Balance" in str(e):
                    save_results(
                        all_results,
                        df,
                        OUTPUT_FILE
                    )
                    raise RuntimeError(
                        "API 余额不足，已保存此前结果。"
                        "充值后重新运行即可续跑。"
                    ) from e

                if attempt < MAX_RETRIES - 1:
                    wait_seconds = 2 * (attempt + 1)
                    print(f"{wait_seconds} 秒后重试……")
                    time.sleep(wait_seconds)

        if not success:
            save_results(
                all_results,
                df,
                OUTPUT_FILE
            )

            raise RuntimeError(
                f"本批评论处理失败。已有结果已保存到 {OUTPUT_FILE}。"
                "修复问题后重新运行即可续跑。"
            )

    print("\n全部分析完成！")
    print(f"最终结果：{OUTPUT_FILE}")

if __name__ == "__main__":
    main()
