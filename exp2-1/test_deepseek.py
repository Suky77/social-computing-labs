
import os
from dotenv import load_dotenv
from openai import OpenAI

# 读取本地密钥
load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise ValueError("没有读取到 API Key，请检查 .env 文件")

# 连接 DeepSeek API
client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"
)

# 先测试一条评论
response = client.chat.completions.create(
    model="deepseek-flash",
    messages=[
        {
            "role": "system",
            "content": """
    你是中文外卖评论标注助手。
    请根据评论内容进行标注，不推断评论没有提到的事实。

    分类规则：
    1. 餐品问题：口味、食材、温度、分量、价格等。
    2. 配送问题：配送慢、送错餐、漏送、未按要求送达等。
    3. 包装问题：包装破损、漏汤、封口不严等。
    4. 服务问题：态度差、沟通不畅、不看备注、拒绝处理问题等。

    一条评论可以同时有多个问题。
    核心诉求只能选择一个：
    餐品、配送、包装、服务、无法判断。
    选择评论中最主要的不满；如果无法区分主次，选择无法判断。

    只输出合法 JSON，不要输出 Markdown 或额外解释。
    格式如下：
    {
    "餐品问题": "有或无",
    "配送问题": "有或无",
    "包装问题": "有或无",
    "服务问题": "有或无",
    "核心诉求": "餐品、配送、包装、服务或无法判断"
    }
    """
        },
        {
            "role": "user",
            "content": "送了一个多小时，饭都凉了，商家还不看备注。"
        }
    ],
    max_tokens=300
)

result = response.choices[0].message.content
print(result)
