import json
import os
from pathlib import Path
from typing import Optional, List

from fastapi import FastAPI, HTTPException, File, UploadFile, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .agent import chat_with_agent, chat_with_agent_stream, storage
from .database import init_db
from .document_loader import DocumentLoader
from .embedding import embedding_service
from .milvus_client import MilvusManager
from .milvus_writer import MilvusWriter
from .parent_chunk_store import ParentChunkStore
from .upload_jobs import upload_jobs, delete_jobs, UPLOAD_STEPS, DELETE_STEPS

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "documents"
FRONTEND_DIR = BASE_DIR / "frontend"

loader = DocumentLoader()
milvus_manager = MilvusManager()
milvus_writer = MilvusWriter(milvus_manager)
parent_chunk_store = ParentChunkStore()


# ---- Schemas ----
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = "default_session"

class ChatResponse(BaseModel):
    response: str

class DocumentUploadResponse(BaseModel):
    filename: str
    chunks_processed: int
    message: str

class JobStartResponse(BaseModel):
    job_id: str
    filename: str
    message: str

class JobStep(BaseModel):
    key: str
    label: str
    percent: int
    status: str
    message: str = ""

class JobResponse(BaseModel):
    job_id: str
    filename: str
    status: str
    current_step: str
    message: str
    total_chunks: int = 0
    processed_chunks: int = 0
    error: Optional[str] = None
    created_at: str
    updated_at: str
    steps: List[JobStep]


# ---- App ----
app = FastAPI(title="WHCC RAG Bot API")

@app.on_event("startup")
async def _startup_init_db():
    init_db()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- 聊天 ----
@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        resp = chat_with_agent(request.message, session_id=request.session_id)
        return ChatResponse(**resp)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/stream")
async def chat_stream_endpoint(request: ChatRequest):
    async def event_generator():
        try:
            async for chunk in chat_with_agent_stream(request.message, session_id=request.session_id):
                yield chunk
        except Exception as e:
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---- 会话管理 ----
@app.get("/sessions")
async def list_sessions():
    return {"sessions": storage.list_sessions("default")}


@app.get("/sessions/{session_id}")
async def get_session(session_id: str):
    messages = storage.load_messages("default", session_id)
    return {
        "messages": [
            {"type": m.type, "content": m.content}
            for m in messages
        ]
    }


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str):
    ok = storage.delete_session("default", session_id)
    if not ok:
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"session_id": session_id, "message": "已删除"}


# ---- 文档列表 ----
@app.get("/documents")
async def list_documents():
    try:
        milvus_manager.init_collection()
        results = milvus_manager.query(output_fields=["filename", "file_type"], limit=10000)
        stats = {}
        for item in results:
            fn = item.get("filename", "")
            if fn not in stats:
                stats[fn] = {"filename": fn, "file_type": item.get("file_type", ""), "chunk_count": 0}
            stats[fn]["chunk_count"] += 1
        return {"documents": list(stats.values())}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ---- 同步上传（保留兼容） ----
@app.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or ""
    if not filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")
    if not _supported(filename):
        raise HTTPException(status_code=400, detail="仅支持 PDF、Word、Excel 和 Markdown 文档")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    file_path = UPLOAD_DIR / filename
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    return _process_and_store(str(file_path), filename)


# ---- 异步上传（新增） ----
# 使用BackgroundTasks
# 1. 前端传文件过来
# 2. FastAPI 接口先把文件完整保存到本地磁盘
# 3. 保存完立刻给前端返回 job_id，前端不用等，后台 _run_upload_job 拿着本地已经保存好的文件路径
# 4. 再对本地磁盘上的这个文件做RAG操作
@app.post("/documents/upload/async", response_model=JobStartResponse)
async def upload_async(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    filename = file.filename or ""
    if not filename:
        raise HTTPException(status_code=400, detail="文件名不能为空")
    if not _supported(filename):
        raise HTTPException(status_code=400, detail="仅支持 PDF、Word、Excel 和 Markdown 文档")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    job = upload_jobs.create(filename, steps=UPLOAD_STEPS, current_step="upload", message="等待上传")
    file_path = UPLOAD_DIR / filename

    # 保存文件
    try:
        upload_jobs.update_step(job["job_id"], "upload", 10, "running", "正在保存文件...")
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)
        upload_jobs.complete_step(job["job_id"], "upload", "文件已保存，等待后台处理")
    except Exception as e:
        upload_jobs.fail(job["job_id"], "upload", str(e))
        raise HTTPException(status_code=500, detail=str(e))

    # 后台任务处理剩余步骤
    background_tasks.add_task(_run_upload_job, job["job_id"], str(file_path), filename)
    return JobStartResponse(job_id=job["job_id"], filename=filename, message="文件已上传，正在后台处理")


@app.get("/documents/upload/jobs/{job_id}", response_model=JobResponse)
async def get_upload_job(job_id: str):
    job = upload_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在或已过期")
    return JobResponse(**job)


# ---- 异步删除 ----
@app.delete("/documents/delete/async/{filename}", response_model=JobStartResponse)
async def delete_async(filename: str, background_tasks: BackgroundTasks):
    job = delete_jobs.create(
        filename, steps=DELETE_STEPS,
        current_step="prepare", message="等待删除",
    )
    delete_jobs.update_step(job["job_id"], "prepare", 5, "running", "删除任务已提交")
    background_tasks.add_task(_run_delete_job, job["job_id"], filename)
    return JobStartResponse(job_id=job["job_id"], filename=filename, message=f"正在删除 {filename}")


@app.get("/documents/delete/jobs/{job_id}", response_model=JobResponse)
async def get_delete_job(job_id: str):
    job = delete_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="任务不存在或已过期")
    return JobResponse(**job)


# ---- 内部工具函数 ----

def _supported(filename: str) -> bool:
    f = filename.lower()
    return f.endswith(".pdf") or f.endswith((".docx", ".doc")) or f.endswith((".xlsx", ".xls")) or f.endswith((".md", ".markdown", ".txt"))


def _remove_bm25_stats(filename: str):
    """删除前扣减 BM25 统计 + 清理图片子目录 + OSS 图片"""
    try:
        rows = milvus_manager.query_all(
            filter_expr=f'filename == "{filename}"',
            output_fields=["text"],
        )
        texts = [r.get("text", "") for r in rows if r.get("text")]
        if texts:
            embedding_service.increment_remove_documents(texts)
    except Exception:
        pass
    # 删本地图片子目录
    try:
        import shutil
        img_subdir = IMAGE_DIR / Path(filename).stem
        if img_subdir.exists():
            shutil.rmtree(str(img_subdir))
    except Exception:
        pass
    # 删 OSS 图片（兼容旧格式 key 带扩展名）
    try:
        from .oss_service import delete_by_prefix
        stem = Path(filename).stem
        deleted = 0
        for prefix in [f"rag_image/{stem}/", f"rag_image/{filename}/"]:
            deleted += delete_by_prefix(prefix)
        print(f"[OSS] 已删除 {deleted} 张图片: {filename}")
    except Exception as e:
        print(f"[OSS] 删除图片失败: {e}")


def _process_and_store(file_path: str, filename: str) -> DocumentUploadResponse:
    try:
        docs = loader.load_document(file_path, filename)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文档处理失败: {e}")
    if not docs:
        raise HTTPException(status_code=500, detail="文档处理失败，未能提取内容")

    parents = [d for d in docs if d.get("chunk_level") in (1, 2)]
    leaves = [d for d in docs if d.get("chunk_level") == 3]
    if not leaves:
        raise HTTPException(status_code=500, detail="未生成可检索叶子分块")

    parent_chunk_store.upsert_documents(parents)
    milvus_writer.write_documents(leaves)
    return DocumentUploadResponse(
        filename=filename, chunks_processed=len(leaves),
        message=f"成功处理 {filename}：叶子分块 {len(leaves)} 个，父级分块 {len(parents)} 个",
    )


def _run_upload_job(job_id: str, file_path: str, filename: str):
    """后台处理：解析 → 分块 → 向量化入库，每步更新进度"""
    failed_step = "parse"
    try:
        # 清理旧版本
        failed_step = "cleanup"
        upload_jobs.update_step(job_id, "cleanup", 0, "running", "正在清理同名旧文档...")
        milvus_manager.init_collection()
        # ① 先扣减旧 BM25 统计
        _remove_bm25_stats(filename)
        try:
            milvus_manager.delete(f'filename == "{filename}"')
        except Exception:
            pass
        try:
            parent_chunk_store.delete_by_filename(filename)
        except Exception:
            pass
        upload_jobs.complete_step(job_id, "cleanup", "旧版本已清理")

        # 解析分块
        failed_step = "parse"
        upload_jobs.update_step(job_id, "parse", 0, "running", "正在解析文档并三级分块...")
        docs = loader.load_document(file_path, filename)
        parents = [d for d in docs if d.get("chunk_level") in (1, 2)]
        leaves = [d for d in docs if d.get("chunk_level") == 3]
        if not leaves:
            raise ValueError("未生成可检索叶子分块")
        upload_jobs.complete_step(job_id, "parse",
                                   f"解析完成：父块 {len(parents)}，叶子块 {len(leaves)}")

        # 父块入库
        failed_step = "parent_store"
        upload_jobs.update_step(job_id, "parent_store", 0, "running", "正在写入父级分块...")
        parent_chunk_store.upsert_documents(parents)
        upload_jobs.complete_step(job_id, "parent_store", f"父块已入库：{len(parents)} 个")

        # 向量化入库
        failed_step = "vector_store"
        total_leaf = len(leaves)
        upload_jobs.update_step(job_id, "vector_store", 0, "running",
                                 f"正在向量化入库：0 / {total_leaf}",
                                 total_chunks=total_leaf, processed_chunks=0)

        def _on_progress(processed: int, total: int):
            pct = round(processed * 100 / total) if total else 100
            upload_jobs.update_step(
                job_id, "vector_store", pct, "running",
                f"正在向量化入库：{processed} / {total}",
                total_chunks=total, processed_chunks=processed,
            )

        milvus_writer.write_documents(leaves, progress_callback=_on_progress)
        upload_jobs.complete_step(job_id, "vector_store",
                                   f"向量化入库完成：{total_leaf} 个叶子块")

        upload_jobs.complete_job(job_id, f"成功上传并处理 {filename}")
    except Exception as e:
        upload_jobs.fail(job_id, failed_step, str(e))


def _run_delete_job(job_id: str, filename: str):
    """后台处理：同步 BM25 → 删除向量 → 删除父块"""
    failed_step = "prepare"
    try:
        delete_jobs.update_step(job_id, "prepare", 20, "running", "准备删除...")
        milvus_manager.init_collection()
        delete_jobs.complete_step(job_id, "prepare")

        delete_jobs.update_step(job_id, "bm25", 30, "running", "正在同步 BM25 统计，扣减 chunk 词频...")
        _remove_bm25_stats(filename)
        delete_jobs.complete_step(job_id, "bm25", "BM25 统计已同步")

        failed_step = "milvus"
        delete_jobs.update_step(job_id, "milvus", 50, "running", "正在删除向量数据...")
        result = milvus_manager.delete(f'filename == "{filename}"')
        deleted = result.get("delete_count", 0) if isinstance(result, dict) else 0
        delete_jobs.complete_step(job_id, "milvus", f"已删除 {deleted} 条向量")

        failed_step = "parent_store"
        delete_jobs.update_step(job_id, "parent_store", 80, "running", "正在删除父级分块...")
        parent_chunk_store.delete_by_filename(filename)
        delete_jobs.complete_step(job_id, "parent_store")

        delete_jobs.complete_job(job_id, f"已删除 {filename}")
    except Exception as e:
        delete_jobs.fail(job_id, failed_step, str(e))


# 图片目录必须先于前端挂载，否则 "/" 会拦截所有请求
IMAGE_DIR = DATA_DIR / "images"
if IMAGE_DIR.exists():
    app.mount("/data/images", StaticFiles(directory=str(IMAGE_DIR)), name="images")

# ---- 挂载前端 ----
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
