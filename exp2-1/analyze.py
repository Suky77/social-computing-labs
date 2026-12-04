import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter

PRED_FILE = "负向评论_模型预测结果.csv"
HUMAN_FILE = "差评人工标注(1).xlsx"  # 如果你的文件名不同，请修改
OUT_XLSX = "差评全量统计与模型验证.xlsx"
CATEGORIES = ["餐品问题", "配送问题", "包装问题", "服务问题"]
CORES = ["餐品", "配送", "包装", "服务", "无法判断"]

pred = pd.read_csv(PRED_FILE, encoding="utf-8-sig")
human = pd.read_excel(HUMAN_FILE)
for df in (pred, human):
    df["review"] = df["review"].astype(str).str.strip()
    for c in CATEGORIES + ["核心诉求"]:
        df[c] = df[c].astype(str).str.strip()

quality = pd.DataFrame([
    ["模型结果记录数", len(pred)],
    ["重复 ID 数", int(pred["id"].duplicated().sum())],
    ["重复评论文本数", int(pred["review"].duplicated().sum())],
    ["缺失单元格数", int(pd.read_csv(PRED_FILE, encoding="utf-8-sig").isna().sum().sum())],
    ["label 不等于 0 的记录数", int((pd.to_numeric(pred["label"], errors="coerce") != 0).sum())],
    ["ID 最小值", int(pd.to_numeric(pred["id"], errors="coerce").min())],
    ["ID 最大值", int(pd.to_numeric(pred["id"], errors="coerce").max())],
    ["人工标注样本数", len(human)],
], columns=["检查项目", "结果"])
issue_stats = pd.DataFrame([{
    "问题类别": c, "出现评论数": int((pred[c] == "有").sum()),
    "占全部差评比例(%)": round((pred[c] == "有").mean()*100, 2),
    "未出现评论数": int((pred[c] == "无").sum()),
    "异常标签数": int((~pred[c].isin(["有", "无"])).sum())
} for c in CATEGORIES])
core_counts = pred["核心诉求"].value_counts()
core_stats = pd.DataFrame({
    "核心诉求": CORES,
    "评论数": [int(core_counts.get(c, 0)) for c in CORES],
    "占全部差评比例(%)": [round(int(core_counts.get(c, 0))/len(pred)*100, 2) for c in CORES]
})
other = int((~pred["核心诉求"].isin(CORES)).sum())
if other:
    core_stats.loc[len(core_stats)] = ["其他/异常标签", other, round(other/len(pred)*100, 2)]

binary = pred[CATEGORIES].eq("有").astype(int)
cooc = binary.T.dot(binary)
cooc.index.name = "问题类别"
pairs = []
for i, a in enumerate(CATEGORIES):
    for b in CATEGORIES[i+1:]:
        n = int(cooc.loc[a, b])
        pairs.append({"问题组合": f"{a} + {b}", "同时出现评论数": n,
                      "占全部差评比例(%)": round(n/len(pred)*100, 2)})
pair_stats = pd.DataFrame(pairs).sort_values("同时出现评论数", ascending=False)

pred_match = pred[["review"] + CATEGORIES + ["核心诉求"]].drop_duplicates("review", keep="first")
pred_match = pred_match.rename(columns={c: f"{c}_模型" for c in CATEGORIES + ["核心诉求"]})
match = human.merge(pred_match, on="review", how="left", indicator=True, validate="many_to_one")
matched = match[match["_merge"] == "both"].copy()
unmatched = match[match["_merge"] != "both"].copy()
match_summary = pd.DataFrame([
    ["人工标注样本数", len(human)], ["成功匹配数", len(matched)],
    ["未匹配数", len(unmatched)]
], columns=["项目", "数量"])

metrics = []
for c in CATEGORIES:
    yt, yp = matched[c], matched[f"{c}_模型"]
    valid = yt.isin(["有", "无"]) & yp.isin(["有", "无"])
    yt, yp = yt[valid], yp[valid]
    tp = int(((yt == "有") & (yp == "有")).sum())
    tn = int(((yt == "无") & (yp == "无")).sum())
    fp = int(((yt == "无") & (yp == "有")).sum())
    fn = int(((yt == "有") & (yp == "无")).sum())
    p = tp/(tp+fp) if tp+fp else 0
    r = tp/(tp+fn) if tp+fn else 0
    f1 = 2*p*r/(p+r) if p+r else 0
    metrics.append({"检验项目": c, "有效匹配样本数": len(yt),
        "一致率(%)": round((yt==yp).mean()*100,2) if len(yt) else np.nan,
        "精确率(%)": round(p*100,2), "召回率(%)": round(r*100,2),
        "F1(%)": round(f1*100,2), "TP":tp, "TN":tn, "FP":fp, "FN":fn})
issue_validation = pd.DataFrame(metrics)

raw_core = matched["核心诉求"].astype(str)
model_core = matched["核心诉求_模型"].astype(str)
norm_core = raw_core.replace({"无":"无法判断"})
core_validation = pd.DataFrame([
    ["核心诉求一致率（人工原始标签）", len(matched), round((raw_core==model_core).mean()*100,2) if len(matched) else np.nan],
    ["核心诉求一致率（人工“无”统一为“无法判断”）", len(matched), round((norm_core==model_core).mean()*100,2) if len(matched) else np.nan]
], columns=["检验项目","有效样本数","一致率(%)"])
core_cm = pd.crosstab(pd.Categorical(norm_core,categories=CORES,ordered=True),
    pd.Categorical(model_core,categories=CORES,ordered=True),
    rownames=["人工核心诉求"],colnames=["模型核心诉求"],dropna=False)

details = matched.copy()
for c in CATEGORIES:
    details[f"{c}是否一致"] = details[c] == details[f"{c}_模型"]
details["核心诉求人工（归一化）"] = details["核心诉求"].replace({"无":"无法判断"})
details["核心诉求是否一致（归一化）"] = details["核心诉求人工（归一化）"] == details["核心诉求_模型"]
keep = (["样本编号"] if "样本编号" in details.columns else []) + ["review"]
for c in CATEGORIES:
    keep += [c, f"{c}_模型", f"{c}是否一致"]
keep += ["核心诉求","核心诉求_模型","核心诉求人工（归一化）","核心诉求是否一致（归一化）"]
details = details[keep]

with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as w:
    quality.to_excel(w,sheet_name="数据质量检查",index=False)
    issue_stats.to_excel(w,sheet_name="问题类别统计",index=False)
    core_stats.to_excel(w,sheet_name="核心诉求统计",index=False)
    cooc.to_excel(w,sheet_name="共现矩阵")
    pair_stats.to_excel(w,sheet_name="问题组合排序",index=False)
    match_summary.to_excel(w,sheet_name="人工样本匹配",index=False)
    issue_validation.to_excel(w,sheet_name="问题标签验证",index=False)
    core_validation.to_excel(w,sheet_name="核心诉求验证",index=False)
    core_cm.to_excel(w,sheet_name="核心诉求混淆矩阵")
    details.to_excel(w,sheet_name="人工样本逐条对照",index=False)
    unmatched.to_excel(w,sheet_name="未匹配人工样本",index=False)

wb = load_workbook(OUT_XLSX)
for ws in wb.worksheets:
    ws.freeze_panes = "A2"
    if ws.max_row > 1 and ws.max_column > 1: ws.auto_filter.ref = ws.dimensions
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="center")
    for cells in ws.columns:
        letter = get_column_letter(cells[0].column)
        max_len = max((len(str(c.value)) for c in cells[:200] if c.value is not None), default=10)
        ws.column_dimensions[letter].width = min(max(max_len+2,12),48)
    ws.row_dimensions[1].height = 30
wb.save(OUT_XLSX)

plt.figure(figsize=(8,5))
plt.bar(issue_stats["问题类别"],issue_stats["出现评论数"])
plt.title("Negative Reviews: Issue Category Frequency")
plt.xlabel("Issue category"); plt.ylabel("Number of reviews")
plt.tight_layout(); plt.savefig("问题类别分布.png",dpi=180); plt.close()
plt.figure(figsize=(8,5))
plt.bar(core_stats["核心诉求"],core_stats["评论数"])
plt.title("Negative Reviews: Core Concern Distribution")
plt.xlabel("Core concern"); plt.ylabel("Number of reviews")
plt.tight_layout(); plt.savefig("核心诉求分布.png",dpi=180); plt.close()
plt.figure(figsize=(7,6))
plt.imshow(cooc.values,aspect="auto")
plt.xticks(range(len(CATEGORIES)),CATEGORIES,rotation=25,ha="right")
plt.yticks(range(len(CATEGORIES)),CATEGORIES)
plt.title("Issue Co-occurrence Matrix"); plt.colorbar(label="Number of reviews")
for i in range(len(CATEGORIES)):
    for j in range(len(CATEGORIES)):
        plt.text(j,i,str(int(cooc.iloc[i,j])),ha="center",va="center")
plt.tight_layout(); plt.savefig("问题共现热力图.png",dpi=180); plt.close()
print("统计完成，已生成 Excel 与 3 张图表。")
