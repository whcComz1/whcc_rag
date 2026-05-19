# WHCC RAG — 项目实现全记录

## 项目概述

基于 **FastAPI + LangChain + Milvus + PostgreSQL** 的 RAG（检索增强生成）聊天机器人。

- 后端：Python 3.13
- 向量库：Milvus 2.6（`192.168.100.128:19530`）
- 数据库：PostgreSQL（`192.168.100.128:5432`，库 `whcc_rag`）
- 图片存储：阿里云 OSS（`ai-j-ava`）
- 模型：阿里百炼 qwen-plus + 多模态 qwen-vl-max（通过 OpenAI 兼容协议）
- 本地模型：BGE-M3、BGE-Reranker、CLIP（仅下载未使用）

---

## 目录结构

```
whcc_rag/
├── .env                          # 环境变量（API Key、数据库、Milvus、OSS 等）
├── .gitignore                    # Git 忽略规则
├── .dockerignore                 # Docker 忽略规则
├── Dockerfile                    # 后端容器镜像
├── docker-compose.yml            # 一键部署配置
├── pyproject.toml                # 项目依赖（uv 管理）
├── uv.lock                       # 依赖锁文件
├── test_main.http                # REST Client 测试文件
├── data/
│   ├── documents/                # 上传的原文件
│   ├── images/                   # 提取的图片（按文件名分子目录）
│   │   └── {文件stem}/
│   └── bm25_state.json           # BM25 词表+统计持久化
├── frontend/
│   ├── index.html                # Vue 3 单页应用
│   ├── script.js                 # 前端逻辑
│   └── style.css                 # 样式
└── backend/
    ├── __init__.py
    ├── app.py                    # FastAPI 入口，路由定义
    ├── agent.py                  # LangChain Agent + 对话存储 + 多模态精修
    ├── tools.py                  # 工具函数（天气、知识库检索、RAG 步骤推送）
    ├── rag_pipeline.py           # LangGraph RAG 决策流水线
    ├── rag_utils.py              # 检索核心（hybrid search + rerank + auto-merge）
    ├── embedding.py              # BGE-M3 稠密 + BM25 稀疏向量
    ├── image_service.py          # CLIP 向量化 + BLIP 描述（BLIP 已停用）
    ├── milvus_client.py          # Milvus 连接 + collection 管理 + 检索
    ├── milvus_writer.py          # 向量写入（文本/图片/表格）+ OSS 上传
    ├── document_loader.py        # 文档加载 + 三级分块 + 图/表提取
    ├── oss_service.py            # 阿里云 OSS 操作（上传/签名/删除）
    ├── parent_chunk_store.py     # PostgreSQL 父块存储
    ├── database.py               # SQLAlchemy 引擎 + 建表
    ├── models.py                 # ORM 模型（User/ChatSession/ChatMessage/ParentChunk）
    ├── cache.py                  # Redis 缓存（预留，未启用）
    ├── auth.py                   # JWT 鉴权（预留，未启用）
    ├── schemas.py                # Pydantic 请求/响应模型
    └── upload_jobs.py            # 上传/删除任务进度管理
```

---

## 实现阶段

### Stage 1：项目骨架

**目标**：最小可运行对话服务。

```
POST /chat → chat_with_agent() → agent.invoke() → 返回文本
```

| 文件 | 内容 |
|------|------|
| `app.py` | FastAPI + CORS + `POST /chat` 路由 |
| `agent.py` | `init_chat_model(openai 协议)` + `create_agent(tools=[weather])` + `agent.invoke()` |
| `tools.py` | `get_current_weather(location)` — 高德天气 API，两步法（地理编码→天气查询） |
| `pyproject.toml` | langchain, langchain-openai, fastapi, uvicorn |
| `.env` | API_KEY_ALI, BASE_URL_ALI, MODEL_ID_ALI, GAODE_API_KEY |

**关键决策**：Agent 在模块级创建单例（`agent, model = _create_agent()`），不在每次请求时新建。

---

### Stage 2：三级分块 + 文档入库

**目标**：上传 PDF/Word/Excel，自动切分为三层粒度 chunk，叶子块向量化写入 Milvus。

#### 三级滑动窗口分块

```
L1 (1200 tokens, overlap 240) ──→ 存入 DocStore（不向量化）
  ├── L2 (600 tokens, overlap 120) ──→ 存入 DocStore（不向量化）
  │     ├── L3 (300 tokens, overlap 60) ──→ 向量化写入 Milvus ← 检索入口
  │     ├── L3
  │     └── L3
  ├── L2
  │     └── ...
  └── ...
```

- 切分器：`RecursiveCharacterTextSplitter`，三层尺寸递减
- 优先级：`\n\n` → `\n` → `。` → `！` → `？` → `，` → 空格 → 字符
- chunk_id 格式：`文件名::p页码::l层级::序号`
- 层级链：L3.parent → L2.parent → L1（通过 parent_chunk_id 链）
- 所有 chunk 指向 L1 root_chunk_id

#### 文件支持

| 格式 | Loader | 分块方式 |
|------|--------|---------|
| PDF | `PyPDFLoader` | 逐页 → 三级分块 |
| Word | `Docx2txtLoader` | 整篇 → 三级分块 |
| Excel | `UnstructuredExcelLoader` | 逐 sheet → 三级分块 |
| Markdown/TXT | `TextLoader` | 整篇 → 三级分块 |

| 文件 | 内容 |
|------|------|
| `document_loader.py` | DocumentLoader 类，load_document + _split_page_to_three_levels |
| `embedding.py` | EmbeddingService — BGE-M3 稠密向量（本地 1024 维） |
| `milvus_client.py` | MilvusManager — 连接、collection 创建（HNSW 索引）、insert/search/delete |
| `milvus_writer.py` | MilvusWriter — L3 叶子块批量生成向量并写入 |
| `parent_chunk_store.py` | ParentChunkStore — L1/L2 父块存储（当前用 PostgreSQL） |

#### Milvus Schema

| 字段 | 类型 | 说明 |
|------|------|------|
| id | INT64 PK | 自动主键 |
| dense_embedding | FLOAT_VECTOR(1024) | BGE-M3 稠密向量 |
| sparse_embedding | SPARSE_FLOAT_VECTOR | BM25 稀疏向量（Stage 4） |
| image_embedding | FLOAT_VECTOR(1024) | CLIP 向量（Stage 多模态） |
| content_type | VARCHAR(20) | text/image/table |
| text | VARCHAR(2000) | chunk 文本 |
| filename | VARCHAR(255) | 来源文件 |
| file_type | VARCHAR(50) | PDF/Word/Excel/Markdown |
| page_number | INT64 | 页码 |
| chunk_idx | INT64 | 全局序号 |
| chunk_id | VARCHAR(512) | 层级 ID |
| parent_chunk_id | VARCHAR(512) | 父块 ID |
| root_chunk_id | VARCHAR(512) | 根块 ID |
| chunk_level | INT64 | 1/2/3 |

---

### Stage 3：PostgreSQL 替换 JSON

**目标**：父块存储、对话历史从 JSON 文件迁移到 PostgreSQL。

| 文件 | 内容 |
|------|------|
| `database.py` | SQLAlchemy 引擎 + `init_db()`，连接 `192.168.100.128:5432/whcc_rag` |
| `models.py` | User / ChatSession / ChatMessage / ParentChunk 四张 ORM 表 |
| `parent_chunk_store.py` | 重写为 PostgreSQL CRUD（upsert/get_by_ids/delete_by_filename） |
| `app.py` | `@app.on_event("startup")` 调用 `init_db()` 自动建表 |

---

### Stage 4：稠密检索

**目标**：Agent 能调用 `search_knowledge_base` 工具，从 Milvus 检索相关文档。

```
用户问 → search_knowledge_base(query)
  → embedding_service.embed_query(query) → 1024维向量
  → milvus_client.search(向量, chunk_level==3, top_k=5)
  → 返回格式化文本 → Agent 生成回答
```

| 文件 | 内容 |
|------|------|
| `rag_utils.py` | `retrieve_documents(query, top_k)` — 稠密检索主函数 |
| `tools.py` | 加 `search_knowledge_base` 工具 |
| `agent.py` | 工具列表加 `search_knowledge_base` |

---

### Stage 5：BM25 混合检索

**目标**：稠密 + 稀疏双路检索，RRF 融合，降级兜底。

#### BM25 手写实现

- 中文逐字切分 + 英文按词分割
- 词表 `vocab: {词 → 维度下标}`
- 文档频次 `doc_freq: {词 → 出现文档数}`
- 统计持久化 `data/bm25_state.json`（增量更新）
- IDF 公式：`log((N - df + 0.5) / (df + 0.5) + 1)`
- BM25 分数：`idf × tf×(k1+1) / (tf + k1×(1-b + b×doc_len/avg))`
- k1=1.5, b=0.75

#### 混合检索

```python
# Milvus Hybrid Search
dense_search = AnnSearchRequest(dense_embedding, anns_field="dense_embedding")
sparse_search = AnnSearchRequest(sparse_embedding, anns_field="sparse_embedding")
ranker = RRFRanker(k=60)
results = client.hybrid_search(reqs=[dense_search, sparse_search], ranker=ranker)
```

#### 降级链

```
1. hybrid (dense + sparse) → RRF
   ↓ 失败
2. dense_fallback (纯稠密)
   ↓ 失败
3. 返回空结果
```

| 文件 | 内容 |
|------|------|
| `embedding.py` | 加 tokenize / BM25 统计 / get_sparse_embedding / increment_add/remove |
| `milvus_client.py` | schema 加 sparse_embedding + SPARSE_INVERTED_INDEX；加 hybrid_search() |
| `milvus_writer.py` | 入库时同步写 sparse_embedding + increment_add_documents |
| `rag_utils.py` | retrieve_documents 改为 hybrid 优先，dense 兜底 |

---

### Stage 6：流式输出 + 实时 RAG 可视化

**目标**：逐 token 打字机 + RAG 步骤实时推送（跨线程事件调度）。

#### SSE 事件类型

```
data: {"type":"rag_step","step":{"icon":"🔍","label":"正在检索知识库..."}}
data: {"type":"content","content":"改"}
data: {"type":"content","content":"进"}
data: {"type":"content","content":"的"}
data: [DONE]
```

#### 跨线程事件调度

子线程的同步工具（`search_knowledge_base`）如何实时推送状态到异步主线程：

```python
# 主线程捕获 Loop
_RAG_STEP_LOOP = asyncio.get_running_loop()

# 子线程推送
_RAG_STEP_LOOP.call_soon_threadsafe(_RAG_STEP_QUEUE.put_nowait, step_data)
```

| 文件 | 内容 |
|------|------|
| `agent.py` | `chat_with_agent_stream()` — asyncio.Queue + agent.astream + SSE yield |
| `tools.py` | `set_rag_step_queue()` / `emit_rag_step()` — 跨线程步骤推送 |
| `app.py` | `POST /chat/stream` — StreamingResponse(text/event-stream) |

---

### Stage 7：BGE Reranker 精排 + Auto-merging

**目标**：Milvus 召回后用本地 CrossEncoder 二次打分，叶子块聚合为父块。

#### BGE Reranker 精排

```
召回 top_k*3 候选 → BGE-Reranker(CrossEncoder) 逐对打分 → 重排取 top_k
```

- 模型：`BAAI/bge-reranker-base`（XLMRobertaForSequenceClassification）
- 本地路径：`D:/hf_cache/sentence_transformers/models--BAAI--bge-reranker-base`
- API 方案备选：Jina Rerank（未配置则跳过）

#### Auto-merging（三级叶子合并）

```
同一 parent_chunk_id 下 ≥ threshold 个叶子块 → 用父块替换子块
L3→L2 合并 → L2→L1 合并 → 按分数排序取 top_k
```

- 父块从 PostgreSQL `parent_chunks` 表查询
- `AUTO_MERGE_THRESHOLD = 2`（默认）

| 文件 | 内容 |
|------|------|
| `rag_utils.py` | `_rerank_documents()` / `_auto_merge_documents()` / `_merge_to_parent_level()` |

---

### Stage 8：LangGraph RAG 决策流水线

**目标**：LLM 自主判断检索质量，不够好时换策略重新搜索。

```
retrieve_initial → grade_documents ─┬→ END (yes)
                                    └→ rewrite_question → retrieve_expanded → END
```

#### 查询重写策略

| 策略 | 触发条件 | 做法 |
|------|---------|------|
| step_back | 具体问题（有名称/数字） | 退一步问抽象问题（如"安徽省 GDP" 代替"合肥 2024 GDP"） |
| hyde | 模糊概念性问题 | 生成假设性文档片段，用"假文档"检索 |
| complex | 多步骤复杂问题 | 两种都用 |

- 路由选择：LLM 结构化输出 `{"strategy": "step_back"|"hyde"|"complex"}`
- 评分模型：`GradedDocuments(binary_score: "yes"/"no")`

| 文件 | 内容 |
|------|------|
| `rag_pipeline.py` | StateGraph 四节点：retrieve_initial / grade_documents / rewrite_question / retrieve_expanded |
| `tools.py` | search_knowledge_base 改为调用 run_rag_graph() |

---

### Stage 9：前端简约 UI

Vue 3 CDN 单页应用，无需构建工具：

- **对话标签**：打字机效果 + RAG 步骤实时卡片 + Markdown 渲染
- **文档标签**：上传 + 异步进度条 + 文档列表 + 删除按钮
- **历史**：会话侧边栏（切换/删除/新建）
- 配色：indigo 简约风格

| 文件 | 内容 |
|------|------|
| `frontend/index.html` | 布局结构 |
| `frontend/script.js` | Vue 3 逻辑（SSE 解析 / 上传进度轮询 / 会话管理） |
| `frontend/style.css` | 样式 |

---

### Stage 10：异步上传 + 进度追踪

**目标**：上传文档时立即返回 job_id，后台逐步处理，前端轮询实时进度。

```
POST /documents/upload/async → {"job_id":"abc123"}
前端每秒轮询 GET /documents/upload/jobs/abc123

步骤：upload → cleanup → parse → parent_store → vector_store
```

- XHR 显示文件上传进度（`xhr.upload.onprogress`）
- 后台任务（`BackgroundTasks`）处理解析、分块、向量化
- 进度回调解耦（`write_documents(progress_callback=...)`）

| 文件 | 内容 |
|------|------|
| `upload_jobs.py` | JobManager 步骤状态机（创建/更新/完成/失败） |
| `app.py` | `/upload/async`、`/upload/jobs/{id}`、`/delete/async/{filename}` |

---

### Stage 11：BM25 删除同步

**目标**：删除文档时同步扣减 BM25 统计，避免 IDF 失真。

| 文件 | 内容 |
|------|------|
| `embedding.py` | `increment_remove_documents()` — 扣减 N/sum_token_len/doc_freq |
| `milvus_client.py` | `query_all()` — 分页（16384 行一页）拉全量 chunk text |
| `app.py` | `_remove_bm25_stats()` — 查询所有 chunk → increment_remove → 删图目录 → 删 OSS 图片 |

---

### Stage 12：对话持久化

**目标**：对话历史存入 PostgreSQL，刷新页面不丢失，超 50 条自动摘要压缩。

| 文件 | 内容 |
|------|------|
| `database.py` | init_db 加创建默认用户 `default` |
| `agent.py` | ConversationStorage 类（save_messages / load_messages / list_sessions / delete_session） |
| `app.py` | `GET /sessions`、`GET /sessions/{id}`、`DELETE /sessions/{id}` |

---

### Stage 13：多模态（图片 + 表格）

**目标**：从 PDF/Word/Markdown 提取图片和表格，统一向量化入库。

#### 图片处理

```
PDF  → pymupdf 渲染区域(get_pixmap) → PNG → pymupdf 匹配图注 → text
Word → python-docx 拆内嵌图 → PNG → 前后文做 caption（最多 200 字）
MD   → 正则解析 ![](path) → alt 文字 → 本地文件 → PNG
```

- 图注匹配：图片下方最近的文本块（pymupdf page.get_text("dict") 获取文字块位置）
- 渲染而非拆原图：PDF 文字是浮在图片上的独立图层，必须 render 页面区域
- 所有图片统一转 PNG，按文件名分子目录 `data/images/{文件stem}/`
- 图片上传到阿里云 OSS，存 OSS key 到 Milvus

#### 表格处理

```
PDF/Word → pymupdf.find_tables() → 二维数组 → Markdown → BGE-M3
Excel → 原生表格 → BGE-M3
```

#### CLIP 向量化

- 模型：`openai/clip-vit-base-patch32`（本地 1024 维，与 BGE-M3 对齐）
- 远程图片（HTTP URL）跳过 CLIP
- 非图片 chunk 用 1024 维零向量占位
- 图片上传到 OSS，存 OSS key 到 Milvus

| 文件 | 内容 |
|------|------|
| `image_service.py` | CLIP 向量化 + BLIP 描述（BLIP 已停用） |
| `document_loader.py` | _extract_images_pdf / _extract_images_docx / _extract_images_md / _extract_tables_pdf / _extract_tables_docx |
| `milvus_client.py` | schema 加 image_embedding(1024) / content_type；索引：HNSW M=8 efConstruction=128 |
| `milvus_writer.py` | 按 content_type 分类处理：文本/表格批量 BGE-M3，图片单张 CLIP+BGE-M3 → 上传 OSS |
| `app.py` | 图片静态路由 `/data/images`；删除时 shutil.rmtree 清图片子目录 + OSS 清理 |

#### 图片检索 + 前端展示

检索结果中图片 chunk 带 OSS 预签名 URL，前端直接用 `<img>` 展示：

```python
# tools.py search_knowledge_base
if ctype == "image" and img:
    if not img.startswith("http"):
        img = get_presigned_url(img)  # OSS key → 预签名 URL
    formatted.append(f"... (如需要，可用 ![{source} 图{i}]({img}) 嵌入)")
```

---

## 完整检索链路

```
用户问题
  ↓
rag_pipeline.run_rag_graph(question)
  ├── retrieve_initial → hybrid_search(dense + sparse) → RRF
  │     ├── _rerank_documents → BGE-Reranker(CrossEncoder) 精排
  │     └── _auto_merge_documents → L3→L2→L1 叶子合并
  ├── grade_documents → LLM 评分 yes/no
  ├── rewrite_question → step_back / hyde / complex
  └── retrieve_expanded → 去重 → 返回
      ↓
Agent 生成回答（流式 SSE）
      ↓
多模态精修（如有图片 + MM_MODEL）
  → VL 模型看图 → 追加补充内容
      ↓
最终回答
```

---

## 关键设计决策

| 决策 | 原因 |
|------|------|
| Agent 模块级单例 | 避免每次请求重新初始化模型 |
| 三级分块 + Leaf-only 存储 | L3 精度高但碎片化，L1/L2 保留完整上下文但不向量化 |
| BM25 词表下标不回收 | 与 Milvus 稀疏向量维度对齐，避免冲突 |
| RRF > 加权求和 | 无需调参，排名倒数融合实际效果不输精心调权 |
| call_soon_threadsafe | 唯一允许从子线程向主事件循环投递回调的方法 |
| pymupdf 渲染区域 | PDF 文字浮在图上，拆原图丢失标签 |
| 图注 > BLIP | BLIP 对技术图描述全错，已移除 |
| 零向量占位 | Milvus FLOAT_VECTOR 要求所有行维度一致 |
| collection 先建再索引再 load | 自动 load 时索引必须齐全，否则报错 |
| OSS 替代本地存储 | 支持多实例部署，图片不丢失 |
| 预签名 URL 删除 OSS | 手写 V1 签名对中文 key 不稳定，预签名方式与上传一致 |
| Word 图片用上下文做 caption | 占位符无语义，检索命中率极低 |
| 多模态精修在 worker 内执行 | 避免阻塞事件循环，前端能显示加载提示 |

---

## API 速览

| 方法 | 路由 | 说明 |
|------|------|------|
| POST | `/chat` | 非流式对话 |
| POST | `/chat/stream` | SSE 流式对话 + 实时检索步骤 + 多模态精修 |
| GET | `/sessions` | 会话列表 |
| GET | `/sessions/{id}` | 会话消息 |
| DELETE | `/sessions/{id}` | 删除会话 |
| GET | `/documents` | 文档列表 |
| POST | `/documents/upload` | 同步上传 |
| POST | `/documents/upload/async` | 异步上传（返回 job_id） |
| GET | `/documents/upload/jobs/{id}` | 上传进度轮询 |
| DELETE | `/documents/delete/async/{filename}` | 异步删除（含 OSS 图片清理） |
| GET | `/documents/delete/jobs/{id}` | 删除进度轮询 |

---

## 环境变量

```env
# LLM
API_KEY_ALI=sk-xxx
BASE_URL_ALI=https://dashscope.aliyuncs.com/compatible-mode/v1
MODEL_ID_ALI=qwen-plus

# 多模态模型（可选，用于图片精修）
MM_MODEL=qwen-vl-max

# 嵌入模型
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DEVICE=cpu
HF_CACHE_DIR=D:/hf_cache
DENSE_EMBEDDING_DIM=1024

# Milvus
MILVUS_HOST=192.168.100.128
MILVUS_PORT=19530
MILVUS_COLLECTION=whcc_embeddings

# PostgreSQL
DATABASE_URL=postgresql+psycopg2://raguser:ragpass@192.168.100.128:5432/whcc_rag

# 阿里云 OSS
OSS_ACCESS_KEY_ID=LTAI5t...
OSS_ACCESS_KEY_SECRET=...
OSS_BUCKET=ai-j-ava
OSS_ENDPOINT=oss-cn-beijing.aliyuncs.com

# Rerank（可选）
RERANK_MODEL=BAAI/bge-reranker-base
RERANK_BINDING_HOST=
RERANK_API_KEY=

# Auto-merging
AUTO_MERGE_ENABLED=true
AUTO_MERGE_THRESHOLD=2
LEAF_RETRIEVE_LEVEL=3

# 天气
GAODE_API_KEY=xxx

# LangSmith（可选）
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=lsv2_pt_xxx
```

---

## 启动命令

### 本地开发

```powershell
# 同步依赖
uv sync

# 启动服务（前端 + 后端一起）
uv run uvicorn backend.app:app --reload

# 访问
http://127.0.0.1:8000      # 前端 UI
http://127.0.0.1:8000/docs  # API 文档
```

### Docker 部署

```bash
# 构建并启动
docker compose up -d --build

# 查看日志
docker compose logs -f backend

# 停止
docker compose down

# 访问
http://localhost:8002      # 前端 UI
http://localhost:8002/docs  # API 文档
```

---

## 本地模型清单

| 模型 | 路径 | 大小 | 用途 | 状态 |
|------|------|------|------|:--:|
| BAAI/bge-m3 | D:/hf_cache/models--BAAI--bge-m3 | 2.2GB | 文本稠密向量 | ✅ |
| BAAI/bge-reranker-base | D:/hf_cache/sentence_transformers/models--BAAI--bge-reranker-base | 1GB | 精排 | ✅ |
| openai/clip-vit-base-patch32 | D:/hf_cache/models--openai--clip-vit-base-patch32 | 1.7GB | 图片向量化 | ✅ |

---

### Stage 14：阿里云 OSS 集成

**目标**：图片存储从本地迁移到阿里云 OSS，支持预签名 URL 访问。

#### 实现

```
上传：本地文件 → oss_service.upload_image() → OSS PUT（HMAC-SHA1 签名）
检索：OSS key → get_presigned_url() → 实时签名 URL → 前端展示
删除：OSS key → delete_by_prefix() → 逐个 DELETE（预签名方式）
```

- 手写签名，不依赖 OSS SDK（避免依赖冲突）
- V1 签名：`Authorization: OSS {AccessKeyId}:{Signature}`
- `load_dotenv(override=True)` 解决系统环境变量覆盖 `.env` 的问题

| 文件 | 内容 |
|------|------|
| `oss_service.py` | upload_image / get_presigned_url / generate_image_key / delete_by_prefix |
| `milvus_writer.py` | 上传时图片转存 OSS，存 OSS key 到 Milvus |
| `tools.py` | 检索时 OSS key → 预签名 URL，前端可直接展示 |

#### 环境变量

```env
OSS_ACCESS_KEY_ID=LTAI5t...
OSS_ACCESS_KEY_SECRET=...
OSS_BUCKET=ai-j-ava
OSS_ENDPOINT=oss-cn-beijing.aliyuncs.com
```

---

### Stage 15：多模态精修

**目标**：检索到图片时，用多模态 VL 模型看图补充回答。

```
文本回答（第一轮）
  ↓
多模态模型看图精修（第二轮）
  ↓
最终回答 = 文本回答 + 图片分析补充
```

- 条件触发：仅当检索到图片 + 配置了 MM_MODEL + MM_MODEL ≠ LLM_MODEL
- 同步调用（dashscope.MultiModalConversation.call）用 `run_in_executor` 包装避免阻塞事件循环
- 前端显示橙色加载条「正在进行多模态图像理解...」

| 文件 | 内容 |
|------|------|
| `agent.py` | `_multimodal_refine()` — 多模态精修；在 agent worker 内部执行 |
| `frontend/script.js` | `isMultimodalLoading` 状态 + rag_step 检测 |
| `frontend/index.html` | multimodal-loading 加载条 HTML |
| `frontend/style.css` | 橙色加载条样式 |

---

### Stage 16：Word 图片检索优化

**目标**：Word 文档中的图片 chunk 能被正确检索到。

#### 问题

原实现：图片 chunk 的文本只是 `<<IMAGE:xxx>>` 占位符，无意义 → 向量相似度低 → 检索不到。

#### 修复

```
_parse_word_with_images()
  ↓
图片前的段落文字 → 作为 caption（最多 200 字）
  ↓
图片 chunk 存储时 text = caption（而非占位符）
  ↓
检索时图片 chunk 有语义 → 能被命中
```

| 文件 | 内容 |
|------|------|
| `document_loader.py` | `_parse_word_with_images` 记录 last_text 作为图片 caption |
| `document_loader.py` | 图片 chunk 统一用 caption 做 text，不再用占位符 |

---

### Stage 17：删除文档自动清理 OSS

**目标**：删除文档时同步清理 OSS 中的图片。

#### 修复

- `generate_image_key`：剥离文件扩展名，确保 key 格式 `rag_image/{stem}/{uuid}.png` 与删除 prefix 一致
- `delete_by_prefix`：列表用 Authorization Header 签名，删除用预签名 URL 方式（解决中文 key 签名 403 问题）
- `_remove_bm25_stats`：兼容旧格式 key（带扩展名）和新格式 key

| 文件 | 内容 |
|------|------|
| `oss_service.py` | generate_image_key 剥离扩展名；delete_by_prefix 改用预签名 DELETE |
| `app.py` | _remove_bm25_stats 兼容新旧两种 key 格式 |

---

### Stage 18：Docker 一键部署

**目标**：容器化部署，一键启动。

```bash
docker compose up -d --build     # 构建并启动
docker compose logs -f backend   # 查看日志
docker compose down              # 停止
```

- 前端由 FastAPI StaticFiles 提供，无需单独容器
- 后端通过 `host.docker.internal` 连接宿主机的 Milvus/PostgreSQL
- 端口：8002（8001 被 attu 占用）

| 文件 | 内容 |
|------|------|
| `Dockerfile` | Python 3.13-slim + uv 安装依赖 |
| `docker-compose.yml` | 后端服务 + 环境变量覆盖 |
| `.dockerignore` | 排除 .venv/.git/__pycache__/等 |

---

## 今日修复汇总（Stage 14-18）

| 问题 | 原因 | 修复 |
|------|------|------|
| `img_url` 未定义 | tools.py 变量名 typo | `img_url` → `img` |
| 引用来源图片不显示 | image_path 用本地路径 | 改用 OSS 预签名 URL |
| 多模态加载提示不显示 | isThinking 在 content 到达时置 false | 新增 isMultimodalLoading 状态 |
| Word 图片检索不到 | 图片 chunk 只有占位符 | 用前后文做 caption |
| OSS 删除签名 403 | V1 签名对中文 key 处理不稳定 | 改用预签名 URL 方式删除 |
| 删除文档 OSS 图片残留 | generate_image_key 带扩展名，与删除 prefix 不匹配 | 剥离扩展名 + 兼容旧格式 |
| 系统环境变量覆盖 .env | load_dotenv 默认不覆盖 | 改用 override=True |

