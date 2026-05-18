"""写入 Milvus — 支持文本/图片/表格三种类型"""
from .embedding import embedding_service
from .multimodal_service import multimodal_service
from .milvus_client import MilvusManager
from .oss_service import upload_image, get_presigned_url, generate_image_key
from PIL import Image

MAX_TEXT_LEN = 1900


def _truncate_text(text: str) -> str:
    """截断text字段，防止超过Milvus的2000字符限制"""
    text = (text or "").replace("\x00", "")
    if len(text) > MAX_TEXT_LEN:
        return text[:MAX_TEXT_LEN]
    return text


class MilvusWriter:
    def __init__(self, milvus_manager: MilvusManager):
        self._milvus = milvus_manager

    def write_documents(self, docs: list[dict], progress_callback=None) -> int:
        """按 content_type 分别处理：text→BGE-M3, table→BGE-M3, image→CLIP。
        progress_callback(processed, total) 用于上报进度。"""
        if not docs:
            return 0

        # 预处理：截断所有text字段
        for d in docs:
            d["text"] = _truncate_text(d.get("text", ""))

        total = len(docs)
        self._milvus.init_collection(dense_dim=embedding_service.dense_dim)

        text_docs = [d for d in docs if d.get("content_type", "text") == "text"]
        table_docs = [d for d in docs if d.get("content_type") == "table"]
        image_docs = [d for d in docs if d.get("content_type") == "image"]
        data = []
        processed = 0

        # ---- 文本（分批处理，每批10个） ----
        if text_docs:
            embedding_service.increment_add_documents([d["text"] for d in text_docs])
            batch_size = 10
            for i in range(0, len(text_docs), batch_size):
                batch = text_docs[i:i+batch_size]
                texts = [d["text"] for d in batch]
                dense = embedding_service.get_embeddings(texts)
                sparse = embedding_service.get_sparse_embeddings(texts)
                for d, dv, sv in zip(batch, dense, sparse):
                    data.append(self._row(d, dense_vec=dv, sparse_vec=sv, content_type="text"))
                    processed += 1
                    if progress_callback:
                        progress_callback(processed, total)

        # ---- 表格（分批处理） ----
        if table_docs:
            embedding_service.increment_add_documents([d["text"] for d in table_docs])
            batch_size = 10
            for i in range(0, len(table_docs), batch_size):
                batch = table_docs[i:i+batch_size]
                texts = [d["text"] for d in batch]
                dense = embedding_service.get_embeddings(texts)
                sparse = embedding_service.get_sparse_embeddings(texts)
                for d, dv, sv in zip(batch, dense, sparse):
                    data.append(self._row(d, dense_vec=dv, sparse_vec=sv, content_type="table"))
                    processed += 1
                    if progress_callback:
                        progress_callback(processed, total)

        # ---- 图片（上传 OSS → qwen3-vl-embedding） ----
        for d in image_docs:
            img_vec = None
            if not d.get("image_remote"):
                try:
                    oss_key = generate_image_key(d.get("filename", "unknown"))
                    upload_image(d["image_path"], oss_key)
                    img_vec = multimodal_service.embed_image_from_url(get_presigned_url(oss_key))
                    # 存 OSS key（非签名 URL），检索时实时签名
                    d["image_path"] = oss_key
                    d["oss_key"] = oss_key
                except Exception as e:
                    print(f"[MilvusWriter] 图片嵌入失败: {d.get('chunk_id', '?')} — {e}")
                    img_vec = None
            dense_cap = embedding_service.get_embeddings([d.get("text", "")])
            sparse_cap = embedding_service.get_sparse_embeddings([d.get("text", "")])
            data.append(self._row(
                d, dense_vec=dense_cap[0], sparse_vec=sparse_cap[0],
                img_vec=img_vec, content_type="image",
            ))
            processed += 1
            if progress_callback:
                progress_callback(processed, total)

        if data:
            result = self._milvus.insert(data)
            return result.get("insert_count", len(data))
        return 0

    @staticmethod
    def _row(doc: dict, dense_vec: list[float] = None, sparse_vec: dict = None,
             img_vec: list[float] = None, content_type: str = "text") -> dict:
        row = {
            "dense_embedding": dense_vec or [],
            "sparse_embedding": sparse_vec or {},
            "image_embedding": img_vec or [0.0] * 1024,  # 非图片用零向量占位
            "text": _truncate_text(doc.get("text", "")),
            "content_type": content_type,
            "filename": doc.get("filename", ""),
            "file_type": doc.get("file_type", ""),
            "file_path": doc.get("file_path", ""),
            "page_number": int(doc.get("page_number", 0)),
            "chunk_idx": int(doc.get("chunk_idx", 0)),
            "chunk_id": doc.get("chunk_id", ""),
            "parent_chunk_id": doc.get("parent_chunk_id", ""),
            "root_chunk_id": doc.get("root_chunk_id", ""),
            "chunk_level": int(doc.get("chunk_level", 0)),
        }
        if doc.get("image_path"):
            row["image_path"] = doc["image_path"]  # dynamic field → 前端可读取
        return row
