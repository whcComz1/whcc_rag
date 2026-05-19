# WHCC-RAG

<p align="center">
  <b>基于 FastAPI + LangChain + Milvus + PostgreSQL 的多模态 RAG 知识库问答系统</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13+-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-0.115-green?logo=fastapi" alt="FastAPI">
  <img src="https://img.shields.io/badge/Milvus-2.6-yellow" alt="Milvus">
  <img src="https://img.shields.io/badge/LangChain-0.3-orange?logo=langchain" alt="LangChain">
  <img src="https://img.shields.io/badge/License-MIT-blue" alt="License">
</p>

---

## 项目简介

WHCC-RAG 是一个端到端的检索增强生成（RAG）系统，能够上传 PDF、Word、Excel 等文档，自动切分为多层级语义块，通过混合检索 + 精排 + 自动合并，为 LLM 提供精准的上下文信息，生成高质量回答。

**核心亮点：**

- 文档上传后自动完成：解析 → 分块 → 向量化 → 存储
- 智能检索：LLM 自主判断检索质量，自动优化查询策略
- 多模态支持：检索到图片时，调用视觉语言模型看图补充回答
- 全链路可视化：实时展示检索、评分、重写等 RAG 步骤

### 效果展示

#### 对话界面 — 智能问答 + 多模态图片理解

<p align="center">
  <img src="docs/images/img.png" alt="对话界面" width="800">
</p>

> 用户提问后，系统自动检索知识库，生成详细回答，并调用多模态模型理解图片内容，底部展示引用来源（含图片预览）

#### 文档管理 — 上传 + 进度追踪

<p align="center">
  <img src="docs/images/img_1.png" alt="文档管理" width="800">
</p>

> 支持 PDF/Word/Excel/Markdown 等格式，异步上传实时显示进度条，文档列表展示文件类型和 chunk 数量

#### 问数据库中没有的问题

<p align="center">
  <img src="docs/images/img_2.png" alt="会话历史" width="800">
</p>


<p align="center">
  <img src="docs/images/img_3.png" alt="空白界面" width="800">
</p>
---

## 功能特性

### 文档处理

| 功能 | 说明 |
|------|------|
| 多格式支持 | PDF、Word（.docx）、Excel、Markdown、TXT |
| 三级分块 | L1（1200 tokens）→ L2（600 tokens）→ L3（300 tokens），滑动窗口 + 重叠 |
| 图片提取 | PDF 用 pymupdf 渲染、Word 提取内嵌图、Markdown 解析引用图 |
| 表格提取 | PDF/Word 表格自动识别，转为 Markdown 格式 |
| 图片云存储 | 提取的图片上传阿里云 OSS，支持多实例部署 |

### 检索系统

| 功能 | 说明 |
|------|------|
| 混合检索 | BGE-M3 稠密向量（1024维）+ BM25 稀疏向量，RRF 融合 |
| Reranker 精排 | BGE-Reranker CrossEncoder 二次打分，提升相关性 |
| Auto-merging | 同一父块下多个子块自动合并为父块，返回完整上下文 |
| 智能路由 | LLM 判断检索质量，自动选择 step_back / hyde / complex 策略重写查询 |

### 多模态

| 功能 | 说明 |
|------|------|
| 图片理解 | 检索到图片时，调用 qwen-vl-max 视觉模型看图补充回答 |
| OSS 集成 | 图片存储在阿里云 OSS，通过预签名 URL 安全访问 |
| 实时加载提示 | 前端显示橙色加载条，告知用户正在进行图片理解 |

### 用户体验

| 功能 | 说明 |
|------|------|
| 流式输出 | SSE 逐 token 打字机效果 |
| RAG 可视化 | 实时展示检索、评分、重写等步骤 |
| 多会话 | 支持创建、切换、删除会话 |
| 对话持久化 | PostgreSQL 存储，刷新不丢失，超 50 条自动摘要压缩 |

---

## 技术架构

```
┌─────────────────────────────────────────────────────────┐
│                      Frontend (Vue 3)                   │
│         index.html + script.js + style.css              │
└───────────────────────┬─────────────────────────────────┘
                        │ SSE Stream
┌───────────────────────▼─────────────────────────────────┐
│                  Backend (FastAPI)                       │
│  ┌─────────┐  ┌──────────┐  ┌─────────────────────┐   │
│  │ Agent   │  │ Tools    │  │ RAG Pipeline        │   │
│  │ (LLM)  │──│ (检索)   │──│ (LangGraph 决策)    │   │
│  └────┬────┘  └────┬─────┘  └──────────┬──────────┘   │
│       │            │                    │               │
│  ┌────▼────────────▼────────────────────▼──────────┐   │
│  │              RAG Utils                          │   │
│  │  hybrid_search → rerank → auto_merge            │   │
│  └────┬────────────┬────────────────────┬──────────┘   │
│       │            │                    │               │
│  ┌────▼────┐  ┌────▼─────┐  ┌──────────▼──────────┐   │
│  │ Milvus  │  │ BM25     │  │ PostgreSQL          │   │
│  │ (向量)  │  │ (稀疏)   │  │ (父块+对话)        │   │
│  └─────────┘  └──────────┘  └─────────────────────┘   │
│       │                                               │
│  ┌────▼────────────────────────────────────────────┐   │
│  │           OSS Service (阿里云)                   │   │
│  │      图片上传 / 预签名URL / 删除                 │   │
│  └─────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

---

## 快速开始

### 环境要求

| 依赖 | 版本要求 | 说明 |
|------|---------|------|
| Python | >= 3.13 | 运行时 |
| Milvus | >= 2.4 | 向量数据库 |
| PostgreSQL | >= 15 | 关系数据库 |
| 阿里云 OSS | - | 图片存储（可选） |

### 方式一：Docker 一键部署（推荐）

```bash
# 1. 克隆项目
git clone https://github.com/yourname/whcc_rag.git
cd whcc_rag

# 2. 配置环境变量
cp .env.example .env
# 编辑 .env，填入你的 API Key 和数据库连接信息

# 3. 启动所有服务
docker compose up -d --build

# 4. 查看日志
docker compose logs -f backend

# 5. 访问
# 前端：http://localhost:8002
# API 文档：http://localhost:8002/docs
```

**停止服务：**

```bash
docker compose down          # 停止（保留数据）
docker compose down -v       # 停止并删除数据
```

### 方式二：本地开发

```bash
# 1. 安装 uv（Python 包管理器）
pip install uv

# 2. 安装依赖
uv sync

# 3. 配置环境变量
cp .env.example .env
# 编辑 .env

# 4. 启动 Milvus 和 PostgreSQL（需要提前安装或用 Docker）
# 如果已有远程服务，跳过此步

# 5. 启动后端
uv run uvicorn backend.app:app --reload

# 6. 访问
# 前端：http://127.0.0.1:8000
# API 文档：http://127.0.0.1:8000/docs
```

---

## 环境变量配置

在项目根目录创建 `.env` 文件，参考 `.env.example`：

### 必填配置

```env
# ===== 大语言模型 =====
# 阿里百炼 API（通义千问）
API_KEY_ALI=sk-xxxxxxxxxxxx
BASE_URL_ALI=https://dashscope.aliyuncs.com/compatible-mode/v1
MODEL_ID_ALI=qwen-plus

# ===== 阿里云 OSS =====
# 用于存储文档提取的图片
OSS_ACCESS_KEY_ID=LTAI5txxxxxxxxxx
OSS_ACCESS_KEY_SECRET=xxxxxxxxxxxxxxxx
OSS_BUCKET=your-bucket-name
OSS_ENDPOINT=oss-cn-beijing.aliyuncs.com
```

### 可选配置

```env
# ===== 多模态模型 =====
# 启用后，检索到图片时会调用 VL 模型看图补充回答
# 留空或不配置则禁用多模态精修
MM_MODEL=qwen-vl-max

# ===== 向量嵌入 =====
EMBEDDING_MODEL=BAAI/bge-m3
EMBEDDING_DEVICE=cpu
HF_CACHE_DIR=D:/hf_cache
DENSE_EMBEDDING_DIM=1024

# ===== Milvus 向量数据库 =====
MILVUS_HOST=192.168.100.128
MILVUS_PORT=19530
MILVUS_COLLECTION=whcc_embeddings

# ===== PostgreSQL =====
DATABASE_URL=postgresql+psycopg2://raguser:ragpass@192.168.100.128:5432/whcc_rag

# ===== Reranker 精排模型（可选） =====
RERANK_MODEL=BAAI/bge-reranker-base

# ===== Auto-merging =====
AUTO_MERGE_ENABLED=true
AUTO_MERGE_THRESHOLD=2
LEAF_RETRIEVE_LEVEL=3

# ===== 高德天气（可选） =====
GAODE_API_KEY=your-amap-key

# ===== LangSmith 追踪（可选） =====
LANGSMITH_TRACING=false
LANGSMITH_API_KEY=lsv2_pt_xxxxxxxx
```

---

## 项目结构

```
whcc_rag/
├── .env                          # 环境变量（不提交到 Git）
├── .env.example                  # 环境变量模板
├── .gitignore                    # Git 忽略规则
├── .dockerignore                 # Docker 忽略规则
├── Dockerfile                    # 后端容器镜像
├── docker-compose.yml            # Docker Compose 编排
├── pyproject.toml                # Python 项目配置（uv 管理）
├── uv.lock                       # 依赖锁文件
├── README.md                     # 项目说明
│
├── data/                         # 数据目录
│   ├── documents/                # 上传的原始文档
│   ├── images/                   # 提取的图片（按文件名分子目录）
│   │   └── {文件名}/
│   └── bm25_state.json           # BM25 词频统计持久化
│
├── frontend/                     # 前端（Vue 3 CDN，无需构建）
│   ├── index.html                # 页面结构
│   ├── script.js                 # 前端逻辑（SSE / 上传 / 会话管理）
│   └── style.css                 # 样式
│
└── backend/                      # 后端
    ├── __init__.py
    ├── app.py                    # FastAPI 入口，路由定义
    ├── agent.py                  # LangChain Agent + 多模态精修
    ├── tools.py                  # 工具函数（知识库检索、RAG 步骤推送）
    ├── rag_pipeline.py           # LangGraph RAG 决策流水线（4 节点）
    ├── rag_utils.py              # 检索核心（hybrid search + rerank + auto-merge）
    ├── embedding.py              # BGE-M3 稠密向量 + BM25 稀疏向量
    ├── image_service.py          # CLIP 图片向量化
    ├── milvus_client.py          # Milvus 连接 + Collection 管理 + 检索
    ├── milvus_writer.py          # 向量写入 + OSS 图片上传
    ├── document_loader.py        # 文档加载 + 三级分块 + 图/表提取
    ├── oss_service.py            # 阿里云 OSS 操作（上传/签名/删除）
    ├── parent_chunk_store.py     # PostgreSQL 父块存储
    ├── database.py               # SQLAlchemy 引擎 + 建表
    ├── models.py                 # ORM 模型（User/Session/Message/ParentChunk）
    ├── schemas.py                # Pydantic 请求/响应模型
    └── upload_jobs.py            # 上传/删除任务进度管理
```

---

## 核心模块详解

### 1. 三级分块策略

```
L1（1200 tokens，overlap 240）
  ├── L2（600 tokens，overlap 120）
  │     ├── L3（300 tokens，overlap 60）← 向量化，检索入口
  │     ├── L3
  │     └── L3
  ├── L2
  │     └── ...
  └── ...
```

- **L3（叶子块）**：向量化写入 Milvus，作为检索入口
- **L2（中间块）**：存储在 PostgreSQL，保留中等粒度上下文
- **L1（父块）**：存储在 PostgreSQL，保留最完整的上下文
- **Auto-merging**：当同一父块下的子块被多次命中时，自动合并返回父块

### 2. 混合检索 + RRF 融合

```python
# 双路检索
dense_search = AnnSearchRequest(dense_embedding, anns_field="dense_embedding")
sparse_search = AnnSearchRequest(sparse_embedding, anns_field="sparse_embedding")

# RRF 融合（无需调参）
ranker = RRFRanker(k=60)
results = hybrid_search(reqs=[dense_search, sparse_search], ranker=ranker)
```

### 3. LangGraph 决策流水线

```
retrieve_initial → grade_documents ─┬→ END (质量OK)
                                    └→ rewrite_question → retrieve_expanded → END
```

| 策略 | 触发条件 | 做法 |
|------|---------|------|
| step_back | 具体问题 | 退一步问抽象问题（如"安徽省 GDP" → "安徽省经济发展"） |
| hyde | 模糊问题 | 生成假设性文档片段，用"假文档"检索 |
| complex | 复杂问题 | 同时使用 step_back 和 hyde |

### 4. 多模态精修

```
文本回答（第一轮 RAG）
  ↓
多模态模型看图精修（第二轮）
  → VL 模型分析图片内容
  → 补充文本回答中遗漏的信息
  ↓
最终回答 = 文本回答 + 图片分析补充
```

触发条件：检索到图片 + 配置了 `MM_MODEL` + `MM_MODEL ≠ LLM_MODEL`

### 5. 阿里云 OSS 集成

```
上传：本地文件 → HMAC-SHA1 签名 → OSS PUT
检索：OSS key → 预签名 URL → 前端展示
删除：OSS key → 逐个预签名 DELETE
```

- 图片存储在云端，支持多实例部署
- 预签名 URL 有效期可配置（默认 1 小时）
- 删除文档时自动清理 OSS 中的图片

---

## API 接口文档

### 对话

| 方法 | 路由 | 说明 |
|------|------|------|
| `POST` | `/chat/stream` | SSE 流式对话（主接口） |
| `POST` | `/chat` | 非流式对话 |

**请求体：**

```json
{
  "message": "什么是 RT-DETR？",
  "session_id": "可选，不传则新建会话",
  "username": "default"
}
```

**SSE 响应格式：**

```
data: {"type":"rag_step","step":{"icon":"🔍","label":"正在检索知识库..."}}
data: {"type":"rag_step","step":{"icon":"📚","label":"引用来源","sources":[...]}}
data: {"type":"content","content":"RT-DETR 是一种..."}
data: {"type":"rag_step","step":{"icon":"🖼️","label":"正在进行多模态图像理解..."}}
data: {"type":"content","content":"\n\n---\n多模态模型理解：\n图片显示..."}
data: [DONE]
```

### 会话管理

| 方法 | 路由 | 说明 |
|------|------|------|
| `GET` | `/sessions` | 获取会话列表 |
| `GET` | `/sessions/{session_id}` | 获取会话消息历史 |
| `DELETE` | `/sessions/{session_id}` | 删除会话 |

### 文档管理

| 方法 | 路由 | 说明 |
|------|------|------|
| `GET` | `/documents` | 获取已上传文档列表 |
| `POST` | `/documents/upload/async` | 异步上传文档（返回 job_id） |
| `GET` | `/documents/upload/jobs/{job_id}` | 查询上传进度 |
| `DELETE` | `/documents/delete/async/{filename}` | 异步删除文档（含 OSS 图片清理） |
| `GET` | `/documents/delete/jobs/{job_id}` | 查询删除进度 |

**上传进度响应：**

```json
{
  "job_id": "abc123",
  "status": "running",
  "steps": [
    {"label": "上传文件", "percent": 100, "status": "completed"},
    {"label": "解析文档", "percent": 60, "status": "running"},
    {"label": "存储父块", "percent": 0, "status": "pending"},
    {"label": "向量化入库", "percent": 0, "status": "pending"}
  ]
}
```

---

## 检索流程详解

```
用户提问
  │
  ▼
┌─────────────────────────────────────┐
│  Stage 1: 初始检索                   │
│  hybrid_search(dense + sparse) → RRF │
│  → top_k * 3 候选                    │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Stage 2: Reranker 精排              │
│  BGE-Reranker(CrossEncoder)         │
│  → 取 top_k                          │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Stage 3: Auto-merging              │
│  同一父块下 ≥ threshold 个子块       │
│  → 用父块替换子块                     │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Stage 4: LLM 评分                   │
│  评估检索结果是否足够回答问题         │
│  → yes: 直接生成回答                  │
│  → no: 重写查询，重新检索             │
└──────────────┬──────────────────────┘
               │
               ▼
┌─────────────────────────────────────┐
│  Agent 生成回答（流式 SSE）           │
│  ↓                                   │
│  多模态精修（如有图片）               │
│  → VL 模型看图补充                   │
└──────────────┬──────────────────────┘
               │
               ▼
            最终回答
```

---

## 常见问题

### Q: 为什么检索不到图片？

1. 确认文档中的图片已成功提取（上传时查看进度日志）
2. 确认图片已上传到 OSS（检查 OSS 控制台）
3. Word 文档的图片需要有意义的上下文描述才能被检索到

### Q: 多模态精修不生效？

检查 `.env` 中是否配置了 `MM_MODEL`，且与 `MODEL_ID_ALI` 不同。

### Q: Docker 部署后连不上 Milvus/PostgreSQL？

1. 确认宿主机的 Milvus/PostgreSQL 允许外部连接
2. 检查 `docker-compose.yml` 中的 IP 地址是否正确
3. 尝试使用 `host.docker.internal` 替代宿主机 IP

### Q: OSS 删除图片失败？

1. 检查 AccessKey 是否有效（RAM 控制台）
2. 检查 AccessKey 是否有 OSS 读写权限
3. 查看后端日志中的错误信息

### Q: 上传大文件很慢？

1. 文档解析和向量化是 CPU 密集型操作，首次上传较慢
2. 图片嵌入需要调用 VL 模型 API，可能较慢
3. 后续相同文档的检索是实时的

---

## 开发指南

### 添加新的文档格式支持

1. 在 `document_loader.py` 中添加对应的 `_extract_xxx` 方法
2. 在 `load_document` 中添加格式判断逻辑
3. 如果需要提取图片/表格，实现对应的提取方法

### 替换 LLM 模型

修改 `.env` 中的配置即可，无需改代码：

```env
# 通义千问
API_KEY_ALI=sk-xxx
BASE_URL_ALI=https://dashscope.aliyuncs.com/compatible-mode/v1
MODEL_ID_ALI=qwen-plus

# OpenAI
API_KEY_ALI=sk-xxx
BASE_URL_ALI=https://api.openai.com/v1
MODEL_ID_ALI=gpt-4o

# 本地模型（如 Ollama）
API_KEY_ALI=ollama
BASE_URL_ALI=http://localhost:11434/v1
MODEL_ID_ALI=qwen2.5
```

### 替换嵌入模型

修改 `.env` 中的 `EMBEDDING_MODEL`，支持所有 sentence-transformers 兼容模型。

---

## 致谢

本项目主要参考了以下开源项目，在此表示感谢：

- [CliffsCai/Rag_System](https://github.com/CliffsCai/Rag_System) — RAG 系统架构设计参考
- [icey1287/SuperMew](https://github.com/icey1287/SuperMew) — 功能实现参考

---

## License

[MIT](LICENSE)
