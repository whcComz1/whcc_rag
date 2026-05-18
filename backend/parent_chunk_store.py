from datetime import datetime
from .database import SessionLocal
from .models import ParentChunk


class ParentChunkStore:
    def upsert_documents(self, docs: list[dict]):
        db = SessionLocal()
        try:
            for doc in docs:
                chunk_id = doc.get("chunk_id")
                if not chunk_id:
                    continue
                existing = db.query(ParentChunk).filter(ParentChunk.chunk_id == chunk_id).first()
                if existing:
                    existing.text = doc.get("text", "")
                    existing.filename = doc.get("filename", "")
                    existing.file_type = doc.get("file_type", "")
                    existing.file_path = doc.get("file_path", "")
                    existing.page_number = int(doc.get("page_number", 0))
                    existing.parent_chunk_id = doc.get("parent_chunk_id", "")
                    existing.root_chunk_id = doc.get("root_chunk_id", "")
                    existing.chunk_level = int(doc.get("chunk_level", 0))
                    existing.chunk_idx = int(doc.get("chunk_idx", 0))
                    existing.updated_at = datetime.utcnow()
                else:
                    db.add(ParentChunk(
                        chunk_id=chunk_id,
                        text=doc.get("text", ""),
                        filename=doc.get("filename", ""),
                        file_type=doc.get("file_type", ""),
                        file_path=doc.get("file_path", ""),
                        page_number=int(doc.get("page_number", 0)),
                        parent_chunk_id=doc.get("parent_chunk_id", ""),
                        root_chunk_id=doc.get("root_chunk_id", ""),
                        chunk_level=int(doc.get("chunk_level", 0)),
                        chunk_idx=int(doc.get("chunk_idx", 0)),
                    ))
            db.commit()
        finally:
            db.close()

    def get_documents_by_ids(self, chunk_ids: list[str]) -> list[dict]:
        if not chunk_ids:
            return []
        db = SessionLocal()
        try:
            rows = db.query(ParentChunk).filter(ParentChunk.chunk_id.in_(chunk_ids)).all()
            return [
                {
                    "text": r.text,
                    "chunk_id": r.chunk_id,
                    "parent_chunk_id": r.parent_chunk_id,
                    "root_chunk_id": r.root_chunk_id,
                    "chunk_level": r.chunk_level,
                    "chunk_idx": r.chunk_idx,
                    "filename": r.filename,
                    "file_type": r.file_type,
                    "file_path": r.file_path,
                    "page_number": r.page_number,
                }
                for r in rows
            ]
        finally:
            db.close()

    def delete_by_filename(self, filename: str):
        db = SessionLocal()
        try:
            db.query(ParentChunk).filter(ParentChunk.filename == filename).delete()
            db.commit()
        finally:
            db.close()
