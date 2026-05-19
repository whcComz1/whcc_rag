"""多模态嵌入 — qwen3-vl-embedding (DashScope)

文本和图片映射到同一个 1024 维语义空间，支持跨模态检索。
"""
import os
from http import HTTPStatus
from dotenv import load_dotenv

load_dotenv()

DASHSCOPE_API_KEY = os.getenv("API_KEY_ALI")
DIM = int(os.getenv("MULTIMODAL_EMBEDDING_DIM", "1024"))


class MultimodalEmbeddingService:
    def __init__(self):
        self._dim = DIM

    @property
    def dim(self) -> int:
        return self._dim

    def embed_text(self, text: str) -> list[float]:
        """文本 → 多模态向量"""
        import dashscope
        resp = dashscope.MultiModalEmbedding.call(
            model="qwen3-vl-embedding",
            api_key=DASHSCOPE_API_KEY,
            input=[{"text": text, "factor": 1.0}],
            enable_fusion=False,
            dimension=DIM,
        )
        if resp.status_code != HTTPStatus.OK:
            raise Exception(f"qwen3-vl text embedding failed: {resp.message}")
        return resp.output["embeddings"][0]["embedding"]

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """批量文本 → 向量"""
        import dashscope
        if not texts:
            return []
        resp = dashscope.MultiModalEmbedding.call(
            model="qwen3-vl-embedding",
            api_key=DASHSCOPE_API_KEY,
            input=[{"text": t, "factor": 1.0} for t in texts],
            enable_fusion=False,
            dimension=DIM,
        )
        if resp.status_code != HTTPStatus.OK:
            raise Exception(f"qwen3-vl batch text embedding failed: {resp.message}")
        return [e["embedding"] for e in resp.output["embeddings"]]

    def embed_image_from_url(self, image_url: str) -> list[float]:
        """图片 URL → 多模态向量"""
        import dashscope
        resp = dashscope.MultiModalEmbedding.call(
            model="qwen3-vl-embedding",
            api_key=DASHSCOPE_API_KEY,
            input=[{"image": image_url, "factor": 1.0}],
            enable_fusion=False,
            dimension=DIM,
        )
        if resp.status_code != HTTPStatus.OK:
            raise Exception(f"qwen3-vl image embedding failed: {resp.message}")
        return resp.output["embeddings"][0]["embedding"]


multimodal_service = MultimodalEmbeddingService()
