import dashscope

dashscope.api_key = "sk-6e0bf6569ce34529b8dee7672889a911"

from dashscope import MultiModalEmbedding

resp = MultiModalEmbedding.call(
    model="qwen3-vl-embedding",
    input=[{"text": "测试"}],
    dimension=1024,
)

print(resp.status_code, resp.message)