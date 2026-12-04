
import pandas as pd

INPUT_FILE = "waimai_10k.csv"
OUTPUT_FILE = "负向评论_清洗后.csv"

# 读取数据
df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

# 检查必要字段
if not {"review", "label"}.issubset(df.columns):
    raise ValueError("数据集必须包含 review 和 label 两列")

print("原始数据量：", len(df))
print("原始标签分布：")
print(df["label"].value_counts(dropna=False))

# 删除评论为空的数据
df = df.dropna(subset=["review"]).copy()

# 去除评论首尾空格
df["review"] = df["review"].astype(str).str.strip()

# 删除清洗后为空的评论
df = df[df["review"] != ""].copy()

# 统计重复评论，但暂时不删除
# 相同内容不一定代表重复记录，避免误删
print("清除空评论后：", len(df))

# 请先确认数据集说明：label=0 是否代表负向
NEGATIVE_LABEL = 0

negative_df = df[df["label"] == NEGATIVE_LABEL].copy()

# 重置索引，生成连续编号
negative_df = negative_df.reset_index(drop=True)

print("负向评论数量：", len(negative_df))
print("负向评论占清洗后数据的比例：",
      f"{len(negative_df) / len(df):.2%}")

negative_df.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("已保存：", OUTPUT_FILE)
