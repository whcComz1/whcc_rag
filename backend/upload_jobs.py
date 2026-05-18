"""上传/删除任务进度管理。

每个 job 是一个由步骤组成的流水线。前端通过轮询 GET 接口获取实时进度。
"""
from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
from threading import Lock
from typing import Literal
from uuid import uuid4

StepStatus = Literal["pending", "running", "completed", "failed"]
JobStatus = Literal["pending", "running", "completed", "failed"]

UPLOAD_STEPS = [
    ("upload", "文档上传"),
    ("cleanup", "清理旧版本"),
    ("parse", "解析与分块"),
    ("parent_store", "父级分块入库"),
    ("vector_store", "向量化入库"),
]

DELETE_STEPS = [
    ("prepare", "准备删除"),
    ("bm25", "同步 BM25 统计"),
    ("milvus", "删除向量数据"),
    ("parent_store", "删除父级分块"),
]


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


class JobManager:
    """线程安全的任务状态容器。"""

    def __init__(self):
        self._jobs: dict[str, dict] = {}
        self._lock = Lock()

    def create(
        self, filename: str, steps: list[tuple[str, str]] | None = None,
        current_step: str = "", message: str = "",
    ) -> dict:
        step_defs = steps or UPLOAD_STEPS
        job_id = uuid4().hex
        now = _now_iso()
        job = {
            "job_id": job_id, "filename": filename,
            "status": "pending", "current_step": current_step or step_defs[0][0],
            "message": message,
            "total_chunks": 0, "processed_chunks": 0, "error": None,
            "created_at": now, "updated_at": now,
            "steps": [
                {"key": k, "label": l, "percent": 0, "status": "pending", "message": ""}
                for k, l in step_defs
            ],
        }
        with self._lock:
            self._jobs[job_id] = job
            return deepcopy(job)

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            j = self._jobs.get(job_id)
            return deepcopy(j) if j else None

    def update_step(
        self, job_id: str, key: str, percent: int,
        status: StepStatus = "running", message: str = "",
        total_chunks: int | None = None, processed_chunks: int | None = None,
    ) -> dict | None:
        percent = max(0, min(100, int(percent)))
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            step = next((s for s in job["steps"] if s["key"] == key), None)
            if not step:
                return None
            step.update(percent=percent, status=status, message=message)
            job["status"] = "failed" if status == "failed" else "running"
            job["current_step"] = key
            job["message"] = message
            job["updated_at"] = _now_iso()
            if total_chunks is not None:
                job["total_chunks"] = int(total_chunks)
            if processed_chunks is not None:
                job["processed_chunks"] = int(processed_chunks)
            return deepcopy(job)

    def complete_step(self, job_id: str, key: str, message: str = "") -> dict | None:
        return self.update_step(job_id, key, 100, "completed", message)

    def complete_job(self, job_id: str, message: str = "") -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            for s in job["steps"]:
                if s["status"] != "failed":
                    s.update(percent=100, status="completed")
            job["status"] = "completed"
            job["message"] = message or job.get("message", "完成")
            job["error"] = None
            job["updated_at"] = _now_iso()
            return deepcopy(job)

    def fail(self, job_id: str, step_key: str, error: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            step = next((s for s in job["steps"] if s["key"] == step_key), None)
            if step:
                step.update(status="failed", message=error)
            job["status"] = "failed"
            job["current_step"] = step_key
            job["message"] = error
            job["error"] = error
            job["updated_at"] = _now_iso()
            return deepcopy(job)

    def list(self) -> list[dict]:
        with self._lock:
            return [deepcopy(j) for j in self._jobs.values()]


upload_jobs = JobManager() # 【上传任务管理器】
delete_jobs = JobManager() # 【删除任务管理器】
