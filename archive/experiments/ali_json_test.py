import os
import dashscope

with open("./extract_prompt.txt") as f:
    extract_prompt = f.read()

with open("./paper_input_demo.txt") as f:
    input_text = f.read()
# 若使用新加坡地域的模型，请释放下列注释
# dashscope.base_http_api_url = "https://dashscope-intl.aliyuncs.com/api/v1"
messages=[
    {
        "role": "system",
        "content": extract_prompt
    },
    {
        "role": "user",
        "content": input_text
    },
]
response = dashscope.Generation.call(
    api_key=os.getenv("DASHSCOPE_API_KEY"),
    model="qwen-plus-2025-12-01",
    messages=messages,
    result_format="message",
    # 开启深度思考
    enable_thinking=True,
    )
json_string = response.output.choices[0].message.content
print(json_string)