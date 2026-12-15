
import pandas as pd
import matplotlib.pyplot as plt

# 1. 读取标注表格
df = pd.read_excel("差评人工标注.xlsx")

# 2. 统一文字格式，避免空格影响统计
categories = ["餐品问题", "配送问题", "包装问题", "服务问题"]

for col in categories + ["核心诉求"]:
    df[col] = df[col].fillna("").astype(str).str.strip()

# 将“无”作为未确定的核心诉求处理
df.loc[df["核心诉求"] == "无", "核心诉求"] = "无法判断"

# 3. 统计四类问题的出现次数
counts = {}
for col in categories:
    counts[col] = (df[col] == "有").sum()

problem_stats = pd.DataFrame({
    "问题类别": list(counts.keys()),
    "出现次数": list(counts.values()),
    "出现比例(%)": [
        round(v / len(df) * 100, 1) for v in counts.values()
    ]
})

print("===== 四类问题统计 =====")
print(problem_stats.to_string(index=False))

# 4. 统计核心诉求分布
core_stats = (
    df["核心诉求"]
    .value_counts()
    .rename_axis("核心诉求")
    .reset_index(name="数量")
)
core_stats["比例(%)"] = (
    core_stats["数量"] / len(df) * 100
).round(1)

print("\n===== 核心诉求统计 =====")
print(core_stats.to_string(index=False))

# 5. 统计问题同时出现的次数
cooccurrence = pd.DataFrame(
    index=categories, columns=categories, dtype=int
)

for a in categories:
    for b in categories:
        cooccurrence.loc[a, b] = (
            (df[a] == "有") & (df[b] == "有")
        ).sum()

print("\n===== 问题共现次数 =====")
print(cooccurrence)

# 6. 设置中文字体并绘制问题频率柱状图
plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei", "SimHei", "Arial Unicode MS"
]
plt.rcParams["axes.unicode_minus"] = False

plt.figure(figsize=(8, 5))
bars = plt.bar(
    problem_stats["问题类别"],
    problem_stats["出现次数"]
)
plt.bar_label(bars)
plt.title("外卖差评中各类问题的出现频率")
plt.xlabel("问题类别")
plt.ylabel("出现次数（条）")
plt.tight_layout()
plt.savefig("问题类别统计.png", dpi=200)
plt.close()

# 7. 绘制核心诉求柱状图
plt.figure(figsize=(8, 5))
bars = plt.bar(core_stats["核心诉求"], core_stats["数量"])
plt.bar_label(bars)
plt.title("外卖差评中的核心诉求分布")
plt.xlabel("核心诉求")
plt.ylabel("评论数量（条）")
plt.tight_layout()
plt.savefig("核心诉求统计.png", dpi=200)
plt.close()

# 8. 保存统计结果
with pd.ExcelWriter("差评统计结果.xlsx") as writer:
    problem_stats.to_excel(
        writer, sheet_name="问题类别统计", index=False
    )
    core_stats.to_excel(
        writer, sheet_name="核心诉求统计", index=False
    )
    cooccurrence.to_excel(
        writer, sheet_name="问题共现统计"
    )

print("\n统计完成！已生成：")
print("1. 差评统计结果.xlsx")
print("2. 问题类别统计.png")
print("3. 核心诉求统计.png")
