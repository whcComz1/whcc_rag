"""
================================================================================
embedding.py  —  文本向量化服务：稠密向量 + BM25 稀疏向量
================================================================================

职责：
  1. 稠密向量 (Dense)：用 BGE-M3 本地模型把文本转成 1024 维浮点向量
  2. 稀疏向量 (Sparse/BM25)：手写 BM25 算法，把文本转成 {词ID: 分数} 的字典
  3. 统计持久化：词表、文档频次(df)、文档总数(N) 写入 data/bm25_state.json
                   服务重启后恢复，避免每次从零建词表

使用场景：
  - 入库时: get_embeddings(texts) + get_sparse_embeddings(texts)
  - 检索时: embed_query(query) + get_sparse_embedding(query)
"""
import json
import math
import os
import re
import threading
from collections import Counter
from pathlib import Path

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# BM25 统计文件的默认路径: <项目根>/data/bm25_state.json
_DEFAULT_STATE_PATH = Path(__file__).resolve().parent.parent / "data" / "bm25_state.json"


class EmbeddingService:
    """文本向量化服务 — 稠密 + 稀疏双模"""

    def __init__(self, state_path: Path | str | None = None):
        # ================================================================
        # 第一部分：稠密向量 — 基于 HuggingFace 的 BGE-M3 模型
        # ================================================================
        model_name = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
        device = os.getenv("EMBEDDING_DEVICE", "cpu")
        cache_dir = os.getenv("HF_CACHE_DIR", None)

        # 优先用本地已下载的模型，避免反复联网
        actual_path = model_name
        if cache_dir:
            local_path = os.path.join(cache_dir, "models--BAAI--bge-m3")
            if os.path.isdir(local_path) and os.path.isfile(os.path.join(local_path, "pytorch_model.bin")):
                actual_path = local_path

        # HuggingFaceEmbeddings 底层调用 sentence-transformers
        # model_kwargs 传给 SentenceTransformer(model_name, **model_kwargs)
        # encode_kwargs 传给 model.encode(sentences, **encode_kwargs)
        # normalize_embeddings=True → 输出向量做 L2 归一化，配合 Milvus IP(内积)度量
        self._embedder = HuggingFaceEmbeddings(
            model_name=actual_path,
            model_kwargs={"device": device, "local_files_only": True},
            encode_kwargs={"normalize_embeddings": True},
        )

        # ================================================================
        # 第二部分：BM25 稀疏向量 — 手写实现，不调任何库
        # ================================================================

        # 统计文件路径
        self._state_path = Path(state_path or os.getenv("BM25_STATE_PATH", _DEFAULT_STATE_PATH))

        # 线程锁：因为入库和检索可能在多线程中并发调用
        self._lock = threading.Lock()

        # BM25 核心超参数（经典默认值）：
        #   k1=1.5  控制词频饱和速度（值越大，高频词权重越接近线性增长）
        #   b=0.75  控制文档长度惩罚力度（b=0 忽略长度，b=1 完全归一化）
        self.k1 = 1.5
        self.b = 0.75

        # ---- BM25 全局统计 ----
        # _vocab:      词 → 稀疏维度下标，如 {"深度": 0, "学习": 1, "machine": 2}
        #              注意：下标一旦分配永不回收（避免 Milvus 旧向量维度冲突）
        # _vocab_counter: 下一个可用下标
        self._vocab: dict[str, int] = {}
        self._vocab_counter = 0

        # _doc_freq:   词 → 包含该词的文档数，如 {"深度": 150, "学习": 200}
        #             用于计算 IDF
        self._doc_freq: Counter[str] = Counter()  # Counter()： 统计一堆东西里，每个东西出现了多少次

        # _total_docs:   已入库文档（chunk）总数 N
        # _sum_token_len: 所有文档的 token 总数，用于算平均长度
        self._total_docs = 0
        self._sum_token_len = 0
        self._avg_doc_len = 1.0  # 初始值，防止除零

        # 从磁盘恢复上次的统计状态
        self._load_state()

    @property
    def dense_dim(self) -> int:
        """BGE-M3 输出向量维度（默认 1024）"""
        return int(os.getenv("DENSE_EMBEDDING_DIM", "1024"))

    # ====================================================================
    # 密集向量 API（供 milvus_writer / rag_utils 调用）
    # ====================================================================

    def get_embeddings(self, texts: list[str]) -> list[list[float]]:
        """
        批量生成稠密向量 — 用于文档入库
        输入: ["文本块1", "文本块2", ...]
        输出: [[0.12, -0.34, ...], [0.56, 0.78, ...]]  每行 1024 维
        """
        if not texts:
            return []
        return self._embedder.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        """
        用户问题转向量 — 用于检索
        注意：embed_query 和 embed_documents 内部处理可能不同
               (如 BGE 会给 query 加 instruction prefix)
        """
        return self._embedder.embed_query(text)

    # ====================================================================
    # BM25 稀疏向量实现
    #
    # 核心公式（逐词计算）:
    #   对于正文而言，每个汉字就是一个token，对于英文而言，token是单词
    #   BM25(token) = IDF(token) × ───────── tf × (k1+1) ─────────────
    #                               tf + k1 × (1-b + b × doc_len/avg_doc_len)
    #
    #   IDF(token) = log( (N - df + 0.5) / (df + 0.5) + 1 )
    #
    #   其中:
    #     tf   = 该词在当前文档中的出现次数（Term Frequency）
    #     df   = 包含该词的文档数（Document Frequency）
    #     N    = 总文档数
    #     doc_len = 当前文档的 token 数
    #     avg_doc_len = 所有文档的平均 token 数
    #     k1, b = 可调超参数
    # ====================================================================

    # 计算tokens
    def tokenize(self, text: str) -> list[str]:
        """
        中英混合分词策略:
          - 中文字符 → 逐字切分（"深度学习" → ["深","度","学","习"]）
          - 英文单词 → 按连续字母切分（"machine learning" → ["machine","learning"]）
          - 数字/标点 → 丢弃

        为什么中文逐字切分？
          中文 NLP 通常用 jieba 分词，但：
          1. jieba 对专业术语/缩写可能切不准
          2. 逐字切分粒度更细，对关键词匹配更友好
          3. BM25 的 IDF 天然会压低"的/了/是"等高频字的权重
        """
        text = text.lower()
        tokens = []
        chinese_pattern = re.compile(r"[\u4e00-\u9fff]")   # 匹配一个中文字
        english_pattern = re.compile(r"[a-zA-Z]+")          # 匹配连续英文字母
        i = 0
        while i < len(text):
            char = text[i]
            if chinese_pattern.match(char):
                tokens.append(char)  # 中文：单字
                i += 1
            elif english_pattern.match(char):
                match = english_pattern.match(text[i:])
                if match:
                    tokens.append(match.group())  # 英文：整词
                    i += len(match.group())
            else:
                i += 1  # 跳过标点/数字
        return tokens

    def _recompute_avg_len(self) -> None:
        """重新计算文档平均长度（N 变化后调用）"""
        self._avg_doc_len = self._sum_token_len / self._total_docs if self._total_docs > 0 else 1.0

    # ---- 统计持久化 ----

    def _load_state(self) -> None:
        """
        从 bm25_state.json 恢复词表和统计。
        文件格式:
          {
            "version": 1,
            "total_docs": 500,          ← 已入库 chunk 数
            "sum_token_len": 150000,    ← 所有 chunk 的 token 总数
            "vocab": {"深": 0, "度": 1, ...}      ← 词 → 维度下标
            "doc_freq": {"深": 50, "度": 30, ...}  ← 词 → 出现文档数
          }
        """
        path = self._state_path
        if not path.is_file():
            return
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return
        if raw.get("version") != 1:
            return
        self._vocab = {str(k): int(v) for k, v in raw.get("vocab", {}).items()}
        self._doc_freq = Counter({str(k): int(v) for k, v in raw.get("doc_freq", {}).items()})
        self._total_docs = int(raw.get("total_docs", 0))
        self._sum_token_len = int(raw.get("sum_token_len", 0))
        if self._vocab:
            self._vocab_counter = max(self._vocab.values()) + 1
        self._recompute_avg_len()

    def _persist_unlocked(self) -> None:
        """
        原子写入统计文件: 先写 .tmp，再 rename 替换原文件
        避免写入过程中进程崩溃导致文件损坏
        """
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "total_docs": self._total_docs,
            "sum_token_len": self._sum_token_len,
            "vocab": self._vocab,
            "doc_freq": dict(self._doc_freq),
        }
        tmp = self._state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._state_path)  # 原子替换

    # ---- 入库时增量更新统计 ----

    def increment_add_documents(self, texts: list[str]) -> None:
        """
        文档入库时调用：每个 L3 chunk 文本算作一篇 BM25 文档，
        增量更新 N、_sum_token_len、_doc_freq、_vocab。
        这样检索时的 IDF 就是基于全量语料计算的。
        """
        if not texts:
            return
        with self._lock:
            for text in texts:
                tokens = self.tokenize(text)
                doc_len = len(tokens)
                self._sum_token_len += doc_len
                self._total_docs += 1
                # set(tokens) 去重，因为 df 按"包含该词的文档数"计数
                for token in set(tokens):
                    if token not in self._vocab:
                        # 新词：分配一个维度下标
                        self._vocab[token] = self._vocab_counter
                        self._vocab_counter += 1
                    self._doc_freq[token] += 1
            self._recompute_avg_len()
            self._persist_unlocked()

    # ---- 删除时同步扣减统计 ----

    def increment_remove_documents(self, texts: list[str]) -> None:
        """
        删除文档时调用：扣减 N、sum_token_len、doc_freq。
        注意：_vocab 下标不回收（否则与 Milvus 中旧稀疏向量维度冲突）。
        遍历文本，然后对应删除词表中存的变量
        """
        if not texts:
            return
        with self._lock:
            for text in texts:
                tokens = self.tokenize(text)
                doc_len = len(tokens)
                self._sum_token_len = max(0, self._sum_token_len - doc_len)
                self._total_docs = max(0, self._total_docs - 1)
                for token in set(tokens):
                    if token not in self._doc_freq:
                        continue
                    self._doc_freq[token] -= 1
                    if self._doc_freq[token] <= 0:
                        del self._doc_freq[token]
            self._recompute_avg_len()
            self._persist_unlocked()

    # ---- 核心：文本 → BM25 稀疏向量 ----

    def _sparse_vector_for_text_unlocked(self, text: str) -> tuple[dict, bool]:
        """
        为单个文本生成 BM25 稀疏向量（假设已持有锁）。

        返回值:
          - dict: {维度下标: BM25分数, ...}  如 {0: 2.5, 15: 1.3}
          - bool: 是否发现新词（需持久化词表）

        为什么返回 dict 而不是稠密数组？
          BM25 向量的绝大部分维度都是 0（一个短文本包含的词比整个词表小得多），
          稀疏表示节省 Milvus 存储和计算。
        """
        tokens = self.tokenize(text)
        doc_len = len(tokens)
        tf = Counter(tokens)           # 词频统计
        sparse_vector: dict[int, float] = {}
        vocab_changed = False
        n = max(self._total_docs, 0)    # 总文档数
        avg = max(self._avg_doc_len, 1.0)  # 平均文档长度

        for token, freq in tf.items():
            # 如果 token 不在词表中（检索时的 query 可能出现新词），
            # 临时分配下标，不增加 df（因为还没入库）
            if token not in self._vocab:
                self._vocab[token] = self._vocab_counter
                self._vocab_counter += 1
                vocab_changed = True

            idx = self._vocab[token]     # 稀疏维度下标
            df = self._doc_freq.get(token, 0)  # 包含该词的文档数

            # IDF 计算（使用 BM25 常用变体，避免 df=0 时除零）
            if df == 0:
                idf = math.log((n + 1) / 1)
            else:
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1)

            # BM25 核心公式
            numerator = freq * (self.k1 + 1)
            denominator = freq + self.k1 * (1 - self.b + self.b * doc_len / avg)
            score = idf * numerator / denominator
            if score > 0:
                sparse_vector[idx] = float(score)

        return sparse_vector, vocab_changed

    # ---- 稀疏向量公开 API ----

    def get_sparse_embedding(self, text: str) -> dict:
        """
        检索用：用户问题 → BM25 稀疏向量
        例如: "什么是深度学习" → {12: 3.2, 45: 1.8, ...}
        """
        with self._lock:
            sparse_vector, vocab_changed = self._sparse_vector_for_text_unlocked(text)
            if vocab_changed:
                self._persist_unlocked()
        return sparse_vector

    def get_sparse_embeddings(self, texts: list[str]) -> list[dict]:
        """
        入库用：批量生成 BM25 稀疏向量
        """
        if not texts:
            return []
        with self._lock:
            out: list[dict] = []
            any_new_vocab = False
            for text in texts:
                sparse_vector, vocab_changed = self._sparse_vector_for_text_unlocked(text)
                out.append(sparse_vector)
                any_new_vocab = any_new_vocab or vocab_changed
            if any_new_vocab:
                self._persist_unlocked()
        return out

    def get_all_embeddings(self, texts: list[str]) -> tuple[list[list[float]], list[dict]]:
        """一次调用同时获取稠密向量 + 稀疏向量"""
        dense = self.get_embeddings(texts)
        sparse = self.get_sparse_embeddings(texts)
        return dense, sparse


# 全进程唯一实例 — 确保写入和检索共用同一份 BM25 统计，避免状态分裂
embedding_service = EmbeddingService()
