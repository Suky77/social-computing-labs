
import pandas as pd

# 1. 读取数据
df = pd.read_csv("waimai_10k.csv")

# 2. 查看数据基本情况
print("数据总量：", len(df))
print("\n各标签数量：")
print(df["label"].value_counts())

# 3. 筛选差评
negative = df[df["label"] == 0].copy()

print("\n差评数量：", len(negative))

# 4. 随机抽取100条差评，供人工标注
sample = negative.sample(
    n=min(100, len(negative)),
    random_state=42
).copy()

sample.insert(0, "样本编号", range(1, len(sample) + 1))

# 5. 保存成Excel
sample.to_excel("差评人工标注.xlsx", index=False)

# 6. 查看几条评论
print("\n随机抽取的5条差评：")
for i, text in enumerate(sample["review"].head(5), start=1):
    print(f"{i}. {text}")

print("\n已生成：差评人工标注.xlsx")
