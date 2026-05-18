"""
================================================================================
milvus_client.py  —  Milvus 向量数据库连接与操作
================================================================================

职责:
  1. 连接管理：连接 Milvus 服务（当前: 192.168.100.128:19530）
  2. Collection 创建：定义 schema（字段类型、维度、索引）
  3. 数据读写：insert / search / hybrid_search / delete / query

Collection Schema:
  ┌─────────────────┬──────────────────────┬────────────────────────────┐
  │ 字段名           │ 类型                 │ 用途                        │
  ├─────────────────┼──────────────────────┼────────────────────────────┤
  │ id              │ INT64 (自动主键)      │ Milvus 自动生成              │
  │ dense_embedding │ FLOAT_VECTOR(1024)   │ BGE-M3 稠密向量              │
  │ sparse_embedding│ SPARSE_FLOAT_VECTOR  │ BM25 稀疏向量                │
  │ text            │ VARCHAR(2000)        │ chunk 文本内容               │
  │ filename        │ VARCHAR(255)         │ 来源文件名                   │
  │ file_type       │ VARCHAR(50)          │ PDF/Word/Excel               │
  │ file_path       │ VARCHAR(1024)        │ 文件路径                     │
  │ page_number     │ INT64                │ 页码                        │
  │ chunk_idx       │ INT64                │ chunk 全局序号               │
  │ chunk_id        │ VARCHAR(512)         │ 层级 ID（如 xxx::p1::l3::0） │
  │ parent_chunk_id │ VARCHAR(512)         │ 父块 ID (L3→L2, L2→L1)     │
  │ root_chunk_id   │ VARCHAR(512)         │ 根块 ID (全部指向 L1)        │
  │ chunk_level     │ INT64                │ 层级 (1/2/3)                │
  └─────────────────┴──────────────────────┴────────────────────────────┘

索引:
  - dense_embedding:  HNSW (分层可导航小世界图) + IP(内积)度量
  - sparse_embedding: SPARSE_INVERTED_INDEX (稀疏倒排索引) + IP 度量
"""
import os
import threading
from dotenv import load_dotenv
from pymilvus import MilvusClient, DataType, AnnSearchRequest, RRFRanker

load_dotenv()


class MilvusManager:
    def __init__(self):
        self.host = os.getenv("MILVUS_HOST", "localhost")
        self.port = os.getenv("MILVUS_PORT", "19530")
        self.collection_name = os.getenv("MILVUS_COLLECTION", "whcc_embeddings")
        self.uri = f"http://{self.host}:{self.port}"
        self.client = None
        # RLock 可重入锁：防止同一个线程在嵌套调用中死锁
        self._lock = threading.RLock()

    def _get_client(self) -> MilvusClient:
        """懒加载 Milvus 客户端，避免初始化时连接失败阻塞启动"""
        with self._lock:
            if self.client is None:
                self.client = MilvusClient(uri=self.uri)
            return self.client

    def init_collection(self, dense_dim: int | None = None):
        """
        初始化 Milvus 集合（首次调用时创建 schema + 索引）。

        特殊处理：
          - 如果集合已存在但缺少 sparse_embedding 字段（Stage 3 建的旧集合），
            自动删除并重建，因为 Milvus 不支持给已有集合加字段。
          - 这意味着首次升级到 Stage 4 时会清空旧数据。
        """
        if dense_dim is None:
            dense_dim = int(os.getenv("DENSE_EMBEDDING_DIM", "1024"))

        client = self._get_client()

        # 检查集合是否已存在且包含所需字段
        if client.has_collection(self.collection_name):
            desc = client.describe_collection(self.collection_name)
            field_names = {f["name"] for f in desc["fields"]}
            required = {"sparse_embedding", "image_embedding", "content_type"}
            if not required.issubset(field_names):
                missing = required - field_names
                print(f"[MilvusManager] 集合缺少字段 {missing}，重建中...")
                client.drop_collection(self.collection_name)
            else:
                # 检查 text 字段长度是否需要升级
                for f in desc["fields"]:
                    if f["name"] == "text":
                        old_len = f.get("params", {}).get("max_length", 0)
                        if old_len > 0 and old_len < 8000:
                            print(f"[MilvusManager] text字段长度 {old_len} -> 8000，重建中...")
                            client.drop_collection(self.collection_name)
                            break
                else:
                    client.load_collection(self.collection_name)
                    return  # 集合已存在且字段正确，无需操作

        # 创建 schema（定义字段结构）
        schema = client.create_schema(auto_id=True, enable_dynamic_field=True)

        schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field("dense_embedding", DataType.FLOAT_VECTOR, dim=dense_dim)
        schema.add_field("sparse_embedding", DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field("image_embedding", DataType.FLOAT_VECTOR, dim=512)  # CLIP 512维
        schema.add_field("content_type", DataType.VARCHAR, max_length=20)     # text/image/table  # ← Stage 4 新增
        schema.add_field("text", DataType.VARCHAR, max_length=8000)
        schema.add_field("filename", DataType.VARCHAR, max_length=255)
        schema.add_field("file_type", DataType.VARCHAR, max_length=50)
        schema.add_field("file_path", DataType.VARCHAR, max_length=1024)
        schema.add_field("page_number", DataType.INT64)
        schema.add_field("chunk_idx", DataType.INT64)
        schema.add_field("chunk_id", DataType.VARCHAR, max_length=512)
        schema.add_field("parent_chunk_id", DataType.VARCHAR, max_length=512)
        schema.add_field("root_chunk_id", DataType.VARCHAR, max_length=512)
        schema.add_field("chunk_level", DataType.INT64)

        # 创建索引（决定 Milvus 如何组织向量数据以加速搜索）
        index_params = client.prepare_index_params()

        # 稠密向量索引 - HNSW 图索引
        #   M=16: 每个节点在图中连 16 个邻居（越高精度越好，但内存越大）
        #   efConstruction=256: 构建时搜索宽度
        #   metric_type=IP(Inner Product): 内积度量，配合 L2 归一化等价于余弦相似度
        index_params.add_index(
            field_name="dense_embedding",   # 给哪个字段建索引
            index_type="HNSW",              # 用什么索引结构（核心）
            metric_type="IP",               # 用什么算相似度
            params={"M": 16, "efConstruction": 256},  # 索引精细参数
        )

        # 稀疏向量索引 - 倒排索引
        #   drop_ratio_build=0.2: 构建时丢弃 20% 低频维度，压缩索引
        index_params.add_index(
            field_name="sparse_embedding",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={"drop_ratio_build": 0.2},
        )
        index_params.add_index(
            field_name="image_embedding",
            index_type="HNSW",
            metric_type="IP",
            params={"M": 8, "efConstruction": 128},
        )

        # 先建集合（不带索引，避免自动 load 时索引不全报错）
        client.create_collection(
            collection_name=self.collection_name,
            schema=schema,
        )

        # 再建索引
        client.create_index(self.collection_name, index_params)

        # 最后加载到内存
        client.load_collection(self.collection_name)

    def insert(self, data: list[dict]):
        """
        写入数据。data 中每个 dict 的 key 必须与 schema 字段名匹配。
        返回 {'insert_count': N}
        """
        client = self._get_client()
        return client.insert(self.collection_name, data)

    # ====================================================================
    # 纯稠密检索 (Stage 3 方式，现作为降级兜底)
    # ====================================================================
    def search(self, dense_embedding: list[float], top_k: int = 5, filter_expr: str = "") -> list[dict]:
        """
        纯稠密向量搜索，仅用 dense_embedding 字段。
        注意: search() 返回的 hit 字段在 hit["entity"] 里。
        """
        client = self._get_client()
        results = client.search(
            collection_name=self.collection_name,
            data=[dense_embedding],
            anns_field="dense_embedding",
            search_params={"metric_type": "IP", "params": {"ef": 64}},  # ef=64: 搜索时 HNSW 的搜索宽度
            limit=top_k,
            output_fields=[
                "text", "filename", "file_type", "page_number",
                "chunk_id", "parent_chunk_id", "root_chunk_id", "chunk_level", "chunk_idx",
                "content_type", "image_path",
            ],
            filter=filter_expr,
        )
        formatted = []
        for hits in results:
            for hit in hits:
                formatted.append({
                    "id": hit.get("id"),
                    "text": hit.get("entity", {}).get("text", ""),
                    "filename": hit.get("entity", {}).get("filename", ""),
                    "file_type": hit.get("entity", {}).get("file_type", ""),
                    "page_number": hit.get("entity", {}).get("page_number", 0),
                    "chunk_id": hit.get("entity", {}).get("chunk_id", ""),
                    "parent_chunk_id": hit.get("entity", {}).get("parent_chunk_id", ""),
                    "root_chunk_id": hit.get("entity", {}).get("root_chunk_id", ""),
                    "chunk_level": hit.get("entity", {}).get("chunk_level", 0),
                    "chunk_idx": hit.get("entity", {}).get("chunk_idx", 0),
                    "score": hit.get("distance", 0.0),
                    "content_type": hit.get("entity", {}).get("content_type", "text"),
                    "image_path": hit.get("entity", {}).get("image_path", ""),
                })
        return formatted

    # ====================================================================
    # 混合检索 (Stage 4 核心)
    # ====================================================================
    def hybrid_search(
        self,
        dense_embedding: list[float],
        sparse_embedding: dict,
        top_k: int = 5,
        rrf_k: int = 60,
        filter_expr: str = "",
    ) -> list[dict]:
        """
        混合检索: 稠密向量 + BM25 稀疏向量 → RRF(Reciprocal Rank Fusion) 融合排名

        工作流程:
          1. 创建两个 AnnSearchRequest: 一个搜 dense_embedding, 一个搜 sparse_embedding
          2. 每个请求独立检索 top_k*2 个候选（多取一些给 RRF 融合空间）
          3. Milvus 执行 hybrid_search，内部用 RRFRanker 融合两路排名
          4. RRF 公式: score(doc) = Σ 1/(k + rank_i(doc))
             其中 rank_i(doc) 是文档在第 i 路检索中的排名，k=60 是平滑参数

        为什么用 RRF 而不是加权求和?
          加权求和需要调 α（dense 权重）和 β（sparse 权重），
          不同场景最优 α 不同。RRF 是无参数算法，直接用排名倒数融合，
          不需要调参，且实际效果通常不输精心调参的加权融合。

        注意: hybrid_search() 返回的 hit 字段直接在 hit dict 顶层，
             不同于 search() 的 hit["entity"] 结构。
        """
        output_fields = [
            "text", "filename", "file_type", "page_number",
            "chunk_id", "parent_chunk_id", "root_chunk_id", "chunk_level", "chunk_idx",
            "content_type", "image_path",
        ]

        # 稠密搜索请求 — 在 dense_embedding 字段上做 ANN 搜索
        dense_search = AnnSearchRequest(
            data=[dense_embedding],      # 查询向量（1×1024）
            anns_field="dense_embedding", # 在哪个字段上搜索
            param={"metric_type": "IP", "params": {"ef": 64}},
            limit=top_k * 2,            # 多取一些供 RRF 融合
            expr=filter_expr,           # 过滤条件，如 "chunk_level == 3"
        )

        # 稀疏搜索请求 — 在 sparse_embedding 字段上做倒排搜索
        sparse_search = AnnSearchRequest(
            data=[sparse_embedding],     # 稀疏向量 {下标: 分数, ...}
            anns_field="sparse_embedding",
            param={"metric_type": "IP", "params": {"drop_ratio_search": 0.2}},
            limit=top_k * 2,
            expr=filter_expr,
        )

        # RRF 排名融合器
        #   k=60: 排名倒数加常数（经典默认值，来自 RRF 原论文）
        #   含义: 在第 1 名贡献 1/61，第 10 名贡献 1/70，差距平滑
        ranker = RRFRanker(k=rrf_k)

        client = self._get_client()
        results = client.hybrid_search(
            collection_name=self.collection_name,
            reqs=[dense_search, sparse_search],  # 两个搜索请求
            ranker=ranker,                        # RRF 融合
            limit=top_k,                          # 最终返回 top_k 条
            output_fields=output_fields,
        )

        formatted = []
        for hits in results:
            for hit in hits:
                # 注意：hybrid_search 返回格式不同于 search，字段在顶层
                formatted.append({
                    "id": hit.get("id"),
                    "text": hit.get("text", ""),
                    "filename": hit.get("filename", ""),
                    "file_type": hit.get("file_type", ""),
                    "page_number": hit.get("page_number", 0),
                    "chunk_id": hit.get("chunk_id", ""),
                    "parent_chunk_id": hit.get("parent_chunk_id", ""),
                    "root_chunk_id": hit.get("root_chunk_id", ""),
                    "chunk_level": hit.get("chunk_level", 0),
                    "chunk_idx": hit.get("chunk_idx", 0),
                    "score": hit.get("distance", 0.0),
                    "content_type": hit.get("content_type", "text"),
                    "image_path": hit.get("image_path", ""),
                })
        return formatted

    def delete(self, filter_expr: str):
        """按表达式删除数据，如 filename == 'test.pdf'"""
        client = self._get_client()
        return client.delete(collection_name=self.collection_name, filter=filter_expr)

    def query(self, filter_expr: str = "", output_fields: list[str] = None, limit: int = 10000,
              offset: int = 0) -> list[dict]:
        """标量查询（不涉及向量搜索），按过滤条件获取字段值"""
        client = self._get_client()
        return client.query(
            collection_name=self.collection_name,
            filter=filter_expr,
            output_fields=output_fields or ["filename", "file_type"],
            limit=limit,
            offset=offset,
        )

    def query_all(self, filter_expr: str = "", output_fields: list[str] = None) -> list[dict]:
        """ 分页拉取匹配 filter 的全部行，避免单次 limit 超过 Milvus 服务端窗口上限
             专门用在删除 BM25 统计 只有把所有文本 text 查回来，才可以把这些文本从 BM25 统计里扣减掉
              分页： Milvus单次查询上限为16384，超过会分页
        """
        fields = output_fields or ["filename", "file_type"]
        out: list = []
        offset = 0
        limit = 16384  # Milvus 单次查询上限
        while True:
            batch = self.query(filter_expr=filter_expr, output_fields=fields, limit=limit, offset=offset)
            if not batch:
                break
            out.extend(batch)
            if len(batch) < limit:
                break
            offset += len(batch)
            offset += len(batch)
        return out
