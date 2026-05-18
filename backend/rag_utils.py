"""
================================================================================
rag_utils.py  —  RAG 检索工具函数

检索链路:
  retrieve_documents(query)
    → hybrid_search / dense_fallback  (Milvus 召回)
    → _rerank_documents               (Jina Rerank 精排，可选)
    → _auto_merge_documents           (L3→L2→L1 叶子合并)
================================================================================
"""
import json
import os
from collections import defaultdict
from dotenv import load_dotenv
import requests

from .embedding import embedding_service
from .milvus_client import MilvusManager
from .parent_chunk_store import ParentChunkStore
from .multimodal_service import multimodal_service

load_dotenv()

LEAF_RETRIEVE_LEVEL = int(os.getenv("LEAF_RETRIEVE_LEVEL", "3"))
AUTO_MERGE_ENABLED = os.getenv("AUTO_MERGE_ENABLED", "true").lower() != "false"
AUTO_MERGE_THRESHOLD = int(os.getenv("AUTO_MERGE_THRESHOLD", "2"))
RERANK_MODEL = os.getenv("RERANK_MODEL")
RERANK_BINDING_HOST = os.getenv("RERANK_BINDING_HOST")
RERANK_API_KEY = os.getenv("RERANK_API_KEY")

_milvus_manager = MilvusManager()
_parent_chunk_store = ParentChunkStore()


# ====================================================================
# Rerank 精排 — 本地 BGE Reranker（优先）→ Jina API（备选）→ 跳过（兜底）
# ====================================================================

_RERANKER_MODEL = None
_RERANKER_MODEL_PATH = os.path.join(
    os.getenv("HF_CACHE_DIR", "D:/hf_cache"),
    "sentence_transformers", "models--BAAI--bge-reranker-base",
)


def _get_reranker():
    """
    懒加载本地 BGE Reranker 模型。
    自动探测 snapshots 子目录下的模型权重路径。
    """
    global _RERANKER_MODEL
    if _RERANKER_MODEL is None and os.path.isdir(_RERANKER_MODEL_PATH):
        # 查找 snapshots 目录下的实际模型路径
        model_root = _RERANKER_MODEL_PATH
        snapshots_dir = os.path.join(model_root, "snapshots")
        if os.path.isdir(snapshots_dir):
            for entry in os.listdir(snapshots_dir):
                candidate = os.path.join(snapshots_dir, entry)
                if os.path.isdir(candidate) and os.path.isfile(os.path.join(candidate, "model.safetensors")):
                    model_root = candidate
                    break
        if not os.path.isfile(os.path.join(model_root, "model.safetensors")):
            return None
        from sentence_transformers import CrossEncoder
        _RERANKER_MODEL = CrossEncoder(
            model_root,
            device=os.getenv("EMBEDDING_DEVICE", "cpu"),
        )
    return _RERANKER_MODEL


def _rerank_documents(query: str, docs: list[dict], top_k: int) -> tuple[list[dict], dict]:
    """
    精排：优先用本地 BGE Reranker，不可用时尝试 Jina API，都不可用则跳过。

    CrossEncoder vs Bi-Encoder:
      Bi-Encoder: query 和 doc 独立编码 → 向量内积算相似度（快，用于召回）
      CrossEncoder: query+doc 拼接后一次编码 → 输出匹配分数（慢但准，用于精排）
    """
    # enumerate表示给内容加上序号，从1开始
    docs_with_rank = [{**doc, "rrf_rank": i} for i, doc in enumerate(docs, 1)]
    if not docs_with_rank:
        return docs_with_rank, {"rerank_applied": False}

    # ---- 方案 1: 本地 BGE Reranker ----
    model = _get_reranker()
    if model is not None:
        try:
            pairs = [(query, doc.get("text", "")) for doc in docs_with_rank]
            scores = model.predict(pairs, show_progress_bar=False)
            # zip是把两个列表捆绑起来遍历
            for doc, score in zip(docs_with_rank, scores):
                doc["rerank_score"] = float(score)
            # 排序
            docs_with_rank.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
            return docs_with_rank[:top_k], {
                "rerank_applied": True,
                "rerank_model": "BAAI/bge-reranker-base (local)",
                "rerank_error": None,
            }
        except Exception as e:
            pass  # 本地失败，尝试 Jina API

    # ---- 方案 2: Jina Rerank API ----
    if RERANK_MODEL and RERANK_API_KEY and RERANK_BINDING_HOST:
        endpoint = RERANK_BINDING_HOST.strip().rstrip("/")
        if not endpoint.endswith("/v1/rerank"):
            endpoint = f"{endpoint}/v1/rerank"
        payload = {
            "model": RERANK_MODEL,
            "query": query,
            "documents": [doc.get("text", "") for doc in docs_with_rank],
            "top_n": min(top_k, len(docs_with_rank)),
            "return_documents": False,
        }
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {RERANK_API_KEY}"}
        try:
            response = requests.post(endpoint, headers=headers, json=payload, timeout=15)
            if response.status_code < 400:
                items = response.json().get("results", [])
                reranked = []
                for item in items:
                    idx = item.get("index")
                    if isinstance(idx, int) and 0 <= idx < len(docs_with_rank):
                        doc = dict(docs_with_rank[idx])
                        doc["rerank_score"] = item.get("relevance_score")
                        reranked.append(doc)
                if reranked:
                    return reranked[:top_k], {
                        "rerank_applied": True,
                        "rerank_model": RERANK_MODEL,
                        "rerank_error": None,
                    }
        except Exception:
            pass

    # ---- 兜底：跳过精排 ----
    return docs_with_rank[:top_k], {"rerank_applied": False}


# ====================================================================
# Auto-merging — 叶子块 → 父块合并
# ====================================================================

def _merge_to_parent_level(docs: list[dict], threshold: int = 2) -> tuple[list[dict], int]:
    """
    一轮合并：同一 parent_chunk_id 下 ≥ threshold 个叶子块时，
    用父块（更大上下文）替换这些叶子块。

    合并逻辑:
      1. 按 parent_chunk_id 分组
      2. 找到 ≥ threshold 个孩子的父节点
      3. 从 DocStore (PostgreSQL) 取父块文本
      4. 用父块替换子块，保留最高分
      5. 去重
    """
    groups: dict[str, list[dict]] = defaultdict(list) #  自动创建空列表的安全字典，如果访问没有的key，则返回空[]
    for doc in docs:
        parent_id = (doc.get("parent_chunk_id") or "").strip()
        if parent_id:
            groups[parent_id].append(doc)

    # 筛选需要合并的父节点
    merge_parent_ids = [pid for pid, children in groups.items() if len(children) >= threshold]
    if not merge_parent_ids:
        return docs, 0

    # 从 DocStore 取父块
    parent_docs = _parent_chunk_store.get_documents_by_ids(merge_parent_ids)
    parent_map = {item.get("chunk_id", ""): item for item in parent_docs if item.get("chunk_id")}

    merged_docs: list[dict] = []
    merged_count = 0
    for doc in docs:
        parent_id = (doc.get("parent_chunk_id") or "").strip()
        if not parent_id or parent_id not in parent_map:
            merged_docs.append(doc)  # 不满足合并条件，保留原样
            continue
        parent_doc = dict(parent_map[parent_id])
        # 父块继承子块最高分
        score = doc.get("score")
        if score is not None:
            parent_doc["score"] = max(float(parent_doc.get("score") or 0.0), float(score or 0.0))
        # 保留子块的content_type和image_path
        if doc.get("content_type"):
            parent_doc["content_type"] = doc["content_type"]
        if doc.get("image_path"):
            parent_doc["image_path"] = doc["image_path"]
        parent_doc["merged_from_children"] = True
        parent_doc["merged_child_count"] = len(groups[parent_id])
        merged_docs.append(parent_doc)
        merged_count += 1

    # 去重：同一 chunk_id 只保留一个
    deduped = []
    seen = set()
    for item in merged_docs:
        key = item.get("chunk_id") or (item.get("filename"), item.get("page_number"), item.get("text"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    return deduped, merged_count


def _auto_merge_documents(docs: list[dict], top_k: int) -> tuple[list[dict], dict]:
    """
    两轮自动合并：L3→L2，再 L2→L1，最后按分数排序取 top_k。

    例如：
      L3[A1, A2, B1, C1, C2, C3]  (6个叶子块)
      → L3→L2: [A2_parent, B1, C2_parent]  (3个，其中A和C触发合并)
      → L2→L1: [A2_parent, B1, C2_parent]  (可能不变，取决于是否同属一个L1)
    """
    if not AUTO_MERGE_ENABLED or not docs:
        return docs[:top_k], {
            "auto_merge_enabled": AUTO_MERGE_ENABLED,
            "auto_merge_applied": False,
            "auto_merge_threshold": AUTO_MERGE_THRESHOLD,
            "auto_merge_replaced_chunks": 0,
            "auto_merge_steps": 0,
        }

    # 第一轮：L3 → L2
    merged_docs, count_l3_l2 = _merge_to_parent_level(docs, threshold=AUTO_MERGE_THRESHOLD)
    # 第二轮：L2 → L1
    merged_docs, count_l2_l1 = _merge_to_parent_level(merged_docs, threshold=AUTO_MERGE_THRESHOLD)

    # 按分数降序，取 top_k
    merged_docs.sort(key=lambda item: item.get("score", 0.0), reverse=True)
    merged_docs = merged_docs[:top_k]

    replaced = count_l3_l2 + count_l2_l1
    return merged_docs, {
        "auto_merge_enabled": AUTO_MERGE_ENABLED,
        "auto_merge_applied": replaced > 0,
        "auto_merge_threshold": AUTO_MERGE_THRESHOLD,
        "auto_merge_replaced_chunks": replaced,
        "auto_merge_steps": int(count_l3_l2 > 0) + int(count_l2_l1 > 0),
    }


# ====================================================================
# 主入口：retrieve_documents
# ====================================================================

def retrieve_documents(query: str, top_k: int = 5) -> dict:
    """
    全链路检索：召回 → 精排 → 合并

    返回:
      {
        "docs": [...],   # 最终文档列表
        "meta": {        # 检索元信息
          "retrieval_mode": "hybrid"|"dense_fallback"|"failed",
          "rerank_applied": True/False,
          "auto_merge_applied": True/False,
          ...
        }
      }
    """
    _milvus_manager.init_collection(dense_dim=embedding_service.dense_dim)
    filter_expr = f"chunk_level == {LEAF_RETRIEVE_LEVEL}"
    candidate_k = max(top_k * 3, top_k)  # 多取一些供给精排和合并

    # ---- 1. 召回 ----
    try:
        dense_vec = embedding_service.embed_query(query)
        sparse_vec = embedding_service.get_sparse_embedding(query)
        # 跨模态：文本查询 → qwen3-vl-embedding → 能搜到图片
        img_vec = multimodal_service.embed_text(query) if multimodal_service else None
        retrieved = _milvus_manager.hybrid_search(
            dense_embedding=dense_vec,
            sparse_embedding=sparse_vec,
            image_embedding=img_vec,
            top_k=candidate_k,
            filter_expr=filter_expr,
        )
        retrieval_mode = "hybrid"
    except Exception:
        try:
            dense_vec = embedding_service.embed_query(query)
            retrieved = _milvus_manager.search(
                dense_embedding=dense_vec,
                top_k=candidate_k,
                filter_expr=filter_expr,
            )
            retrieval_mode = "dense_fallback"
        except Exception:
            return {"docs": [], "meta": {"retrieval_mode": "failed"}}

    # ---- 2. 精排 ----
    reranked, rerank_meta = _rerank_documents(query=query, docs=retrieved, top_k=top_k)

    # ---- 3. 叶子合并 ----
    merged_docs, merge_meta = _auto_merge_documents(docs=reranked, top_k=top_k)

    # ---- 4. 组装返回 ----
    meta = {
        "retrieval_mode": retrieval_mode,
        "candidate_k": candidate_k,
        "leaf_retrieve_level": LEAF_RETRIEVE_LEVEL,
    }
    # .update是字典合并另一个字典的api
    meta.update(rerank_meta)
    meta.update(merge_meta)

    return {"docs": merged_docs, "meta": meta}
