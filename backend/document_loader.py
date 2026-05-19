"""文档加载和分片服务 — 支持图片/表格提取"""
import os
import io
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, UnstructuredExcelLoader, TextLoader
from PIL import Image


class DocumentLoader:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        level_1_size = max(1200, chunk_size * 2)
        level_1_overlap = max(240, chunk_overlap * 2)
        level_2_size = max(600, chunk_size)
        level_2_overlap = max(120, chunk_overlap)
        level_3_size = max(300, chunk_size // 2)
        level_3_overlap = max(60, chunk_overlap // 2)

        self._splitter_level_1 = RecursiveCharacterTextSplitter(
            chunk_size=level_1_size, chunk_overlap=level_1_overlap, add_start_index=True,
            separators=["\n\n", "\n", "。", "！", "？", "，", "、", " ", ""],
        )
        self._splitter_level_2 = RecursiveCharacterTextSplitter(
            chunk_size=level_2_size, chunk_overlap=level_2_overlap, add_start_index=True,
            separators=["\n\n", "\n", "。", "！", "？", "，", "、", " ", ""],
        )
        self._splitter_level_3 = RecursiveCharacterTextSplitter(
            chunk_size=level_3_size, chunk_overlap=level_3_overlap, add_start_index=True,
            separators=["\n\n", "\n", "。", "！", "？", "，", "、", " ", ""],
        )

    @staticmethod
    def _build_chunk_id(filename: str, page_number: int, level: int, index: int) -> str:
        return f"{filename}::p{page_number}::l{level}::{index}"

    # ======== 图片提取 ========

    def _extract_images_pdf(self, file_path: str, image_dir: Path) -> list[dict]:
        """pymupdf 渲染图片区域（含叠加文字），提取图注为描述"""
        import fitz
        items = []
        image_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(file_path).stem
        doc = fitz.open(file_path)

        for page_num, page in enumerate(doc):
            # 获取页面文字块
            blocks = page.get_text("dict")["blocks"]
            text_blocks = []
            for b in blocks:
                if b.get("type") != 0:
                    continue
                lines = []
                for line in b.get("lines", []):
                    for span in line.get("spans", []):
                        lines.append(span["text"])
                text_blocks.append((b["bbox"], " ".join(lines)))

            for img_idx, img_info in enumerate(page.get_images(full=True)):
                try:
                    rects = page.get_image_rects(img_info)
                    if not rects:
                        continue
                    bbox = list(rects[0])

                    # 匹配图注
                    caption = ""
                    img_bottom = bbox[3]
                    candidates = []
                    for tb_bbox, tb_text in text_blocks:
                        gap = tb_bbox[1] - img_bottom
                        if 0 < gap < 100:
                            candidates.append((gap, tb_text))
                    candidates.sort(key=lambda x: x[0])
                    if candidates:
                        caption = candidates[0][1]

                    # 渲染图片区域（含 PDF 叠加文字）→ 比原图大一圈
                    margin = 10
                    clip = fitz.Rect(
                        max(0, bbox[0] - margin),
                        max(0, bbox[1] - margin),
                        min(page.rect.width, bbox[2] + margin),
                        min(page.rect.height, bbox[3] + margin + 60),  # 下方多取 60pt 留给图注
                    )
                    pix = page.get_pixmap(clip=clip, dpi=200)
                    img_path = image_dir / f"{stem}_p{page_num}_i{len(items)}.png"
                    pix.save(str(img_path))

                    items.append({
                        "path": str(img_path), "page": page_num,
                        "idx": len(items), "width": pix.width,
                        "caption": caption,
                    })
                except Exception:
                    continue

        doc.close()
        return items

    def _extract_images_docx(self, file_path: str, image_dir: Path) -> list[dict]:
        """从 Word 提取内嵌图片 — 统一转 PNG，无图注"""
        from docx import Document
        items = []
        image_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(file_path).stem
        doc = Document(file_path)
        for rel in doc.part.rels.values():
            if "image" not in rel.reltype:
                continue
            try:
                blob = rel.target_part.blob
                img = Image.open(io.BytesIO(blob)).convert("RGB")
                img_path = image_dir / f"{stem}_{rel.rId}.png"
                img.save(str(img_path), "PNG")
                items.append({
                    "path": str(img_path), "page": 0, "idx": len(items), "width": img.width,
                    "caption": "",  # Word 无图注，留空让 writer 用兜底描述
                })
            except Exception:
                continue
        return items

    def _extract_images_md(self, file_path: str, image_dir: Path) -> list[dict]:
        """从 Markdown 提取图片 — alt 文字作为描述，远程图片跳过"""
        import re
        items = []
        image_dir.mkdir(parents=True, exist_ok=True)
        content = Path(file_path).read_text(encoding="utf-8")
        for match in re.findall(r'!\[([^\]]*)\]\(([^)]+)\)', content):
            alt_text, img_ref = match
            alt_text = alt_text.strip()
            caption = alt_text or os.path.basename(img_ref)
            # 远程图片：只记录引用，无法本地处理
            if img_ref.startswith(("http://", "https://")):
                items.append({"path": img_ref, "page": 0, "idx": len(items), "width": 0,
                              "caption": caption, "remote": True})
                continue
            local_path = os.path.join(os.path.dirname(file_path), img_ref)
            if not os.path.isfile(local_path):
                continue
            try:
                img = Image.open(local_path).convert("RGB")
                img_name = os.path.basename(img_ref)
                dest = image_dir / img_name
                img.save(str(dest), "PNG" if not img_name.lower().endswith((".png",".jpg",".jpeg")) else None)
                items.append({"path": str(dest), "page": 0, "idx": len(items), "width": img.width,
                              "caption": caption})
            except Exception:
                continue
        return items

    # ======== 表格提取 ========

    def _extract_tables_pdf(self, file_path: str) -> list[dict]:
        """从 PDF 提取表格 → Markdown（pymupdf）"""
        import fitz
        items = []
        doc = fitz.open(file_path)
        for page_num, page in enumerate(doc):
            try:
                tabs = page.find_tables()
            except Exception:
                continue
            for tab in tabs:
                try:
                    rows = tab.extract()
                    if not rows or len(rows) < 2:
                        continue
                    md = self._table_to_markdown(rows).replace("\x00", "")
                    if md.strip():
                        items.append({"text": md, "page": page_num, "idx": len(items)})
                except Exception:
                    continue
        doc.close()
        return items

    def _extract_tables_docx(self, file_path: str) -> list[dict]:
        """从 Word 提取表格 → Markdown"""
        from docx import Document
        items = []
        doc = Document(file_path)
        for tab_idx, table in enumerate(doc.tables):
            rows = []
            for row in table.rows:
                cells = [cell.text.replace("\n", " ") for cell in row.cells]
                rows.append(cells)
            if rows:
                md = self._table_to_markdown(rows).replace("\x00", "")
                items.append({"text": md, "page": 0, "idx": tab_idx})
        return items

    @staticmethod
    def _table_to_markdown(table: list[list[str | None]]) -> str:
        """二维数组 → Markdown 表格"""
        if not table:
            return ""
        normalized = [[str(c or "").strip() for c in row] for row in table]
        col_count = max(len(row) for row in normalized)
        for row in normalized:
            while len(row) < col_count:
                row.append("")

        lines = []
        lines.append("| " + " | ".join(normalized[0]) + " |")
        lines.append("| " + " | ".join(["---"] * col_count) + " |")
        for row in normalized[1:]:
            lines.append("| " + " | ".join(row) + " |")
        return "\n".join(lines)

    def _parse_word_with_images(self, file_path: str, image_dir: Path, filename: str) -> tuple[str, list[dict]]:
        """Word: XML树遍历，文本+图片交错，图片用<<IMAGE:8hex>>占位"""
        from docx import Document
        import uuid

        W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
        A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
        W_P = f"{{{W_NS}}}p"
        W_T = f"{{{W_NS}}}t"
        A_BLIP = f"{{{A_NS}}}blip"
        R_EMBED = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed"

        image_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(file_path).stem
        doc = Document(file_path)

        parts = []
        images = []
        seen_rids = set()
        last_text = ""

        for node in doc.element.body.iter():
            if node.tag == W_P:
                text = "".join(child.text or "" for child in node.iter() if child.tag == W_T)
                if text.strip():
                    last_text = text.strip()
                    parts.append(text)
            elif node.tag == A_BLIP:
                r_id = node.get(R_EMBED)
                if not r_id or r_id in seen_rids:
                    continue
                seen_rids.add(r_id)
                try:
                    img_part = doc.part.related_parts[r_id]
                    blob = img_part.blob
                    if len(blob) < 1000:
                        continue
                    ph = f"<<IMAGE:{uuid.uuid4().hex[:8]}>>"
                    img = Image.open(io.BytesIO(blob)).convert("RGB")
                    img_path = image_dir / f"{stem}_{len(images)}.png"
                    img.save(str(img_path), "PNG")
                    parts.append(ph)
                    caption = last_text[:200] if last_text else f"图片来自 {filename}"
                    images.append({
                        "path": str(img_path), "page": 0,
                        "idx": len(images), "width": img.width,
                        "caption": caption, "placeholder": ph,
                    })
                except Exception:
                    continue

        return "\n\n".join(parts), images

    # ======== 主入口 ========

    def load_document(self, file_path: str, filename: str,
                      image_dir: str | None = None) -> list[dict]:
        """加载文档，返回所有 chunk + 图片 + 表格"""
        file_lower = filename.lower()
        is_pdf = file_lower.endswith(".pdf")
        is_word = file_lower.endswith((".docx", ".doc"))
        is_excel = file_lower.endswith((".xlsx", ".xls"))
        is_md = file_lower.endswith((".md", ".markdown", ".txt"))

        if is_pdf:
            doc_type, loader = "PDF", PyPDFLoader(file_path)
        elif is_word:
            doc_type, loader = "Word", Docx2txtLoader(file_path)
        elif is_excel:
            doc_type, loader = "Excel", UnstructuredExcelLoader(file_path)
        elif file_lower.endswith((".md", ".markdown", ".txt")):
            doc_type = "Markdown"
            loader = TextLoader(file_path, encoding="utf-8")
        else:
            raise ValueError(f"不支持的文件类型: {filename}")

        # 图片子目录: data/images/{文件stem}/
        images_root = Path(__file__).resolve().parent.parent / "data" / "images"
        img_dir = images_root / Path(filename).stem

        try:
            # ---- Word 特殊处理：文本中嵌入图片占位符 ----
            word_images: list[dict] = []
            if is_word:
                try:
                    combined_text, word_images = self._parse_word_with_images(file_path, img_dir, filename)
                    if combined_text.strip():
                        class _FakeDoc:
                            page_content = combined_text
                            metadata = {"page": 0}
                        raw_docs = [_FakeDoc()]
                    else:
                        raw_docs = loader.load()
                except Exception:
                    raw_docs = loader.load()
                    word_images = []
            elif is_pdf:
                raw_docs = loader.load()
            else:
                raw_docs = loader.load()

            # ---- 表格提取 ----
            tables: list[dict] = []
            try:
                if is_pdf:
                    tables = self._extract_tables_pdf(file_path)
                elif is_word:
                    tables = self._extract_tables_docx(file_path)
            except Exception:
                pass

            # ---- 图片提取 ----
            images: list[dict] = []
            try:
                if is_pdf:
                    images = self._extract_images_pdf(file_path, img_dir)
                elif is_md:
                    images = self._extract_images_md(file_path, img_dir)
            except Exception:
                pass

            # Word 占位符图片追加
            images.extend(word_images)

            # 文本分块
            documents = []
            page_global_chunk_idx = 0
            for doc in raw_docs:
                base_doc = {
                    "filename": filename, "file_path": file_path,
                    "file_type": doc_type,
                    "page_number": doc.metadata.get("page", 0) if hasattr(doc, 'metadata') else 0,
                    "content_type": "text",
                }
                page_chunks = self._split_page_to_three_levels(
                    text=(doc.page_content or "").strip(),
                    base_doc=base_doc,
                    page_global_chunk_idx=page_global_chunk_idx,
                )
                page_global_chunk_idx += len(page_chunks)
                documents.extend(page_chunks)

            # ---- 表格追加 ----
            for t in tables:
                documents.append({
                    "filename": filename, "file_path": file_path,
                    "file_type": doc_type, "page_number": t.get("page", 0),
                    "content_type": "table",
                    "text": t["text"],
                    "chunk_id": f"{filename}::table::{t.get('idx', len(documents))}",
                    "parent_chunk_id": "", "root_chunk_id": "", "chunk_level": 3,
                    "chunk_idx": len(documents),
                })

            # ---- 图片追加 ----
            for img in images:
                caption = img.get("caption", "") or f"图片来自 {filename}"
                extra = {"image_placeholder": True} if img.get("placeholder") else {}
                documents.append({
                    "filename": filename, "file_path": file_path,
                    "file_type": doc_type, "page_number": img.get("page", 0),
                    "content_type": "image",
                    "text": caption,
                    "image_path": img["path"],
                    "image_remote": img.get("remote", False),
                    "chunk_id": f"{filename}::img::{img.get('idx', len(documents))}",
                    "parent_chunk_id": "", "root_chunk_id": "", "chunk_level": 3,
                    "chunk_idx": len(documents),
                    **extra,
                })

            return documents
        except Exception as e:
            raise Exception(f"处理文档失败: {str(e)}")

    def _split_page_to_three_levels(self, text: str, base_doc: dict, page_global_chunk_idx: int) -> list[dict]:
        text = text.replace("\x00", "").strip()
        if not text:
            return []
        root_chunks: list[dict] = []
        page_number = int(base_doc.get("page_number", 0))
        filename = base_doc["filename"]

        level_1_docs = self._splitter_level_1.create_documents([text], [base_doc])
        level_1_counter = level_2_counter = level_3_counter = 0

        for level_1_doc in level_1_docs:
            l1_text = (level_1_doc.page_content or "").strip()
            if not l1_text:
                continue
            l1_id = self._build_chunk_id(filename, page_number, 1, level_1_counter)
            level_1_counter += 1
            root_chunks.append({**base_doc, "text": l1_text, "chunk_id": l1_id,
                                "parent_chunk_id": "", "root_chunk_id": l1_id,
                                "chunk_level": 1, "chunk_idx": page_global_chunk_idx})
            page_global_chunk_idx += 1

            level_2_docs = self._splitter_level_2.create_documents([l1_text], [base_doc])
            for level_2_doc in level_2_docs:
                l2_text = (level_2_doc.page_content or "").strip()
                if not l2_text:
                    continue
                l2_id = self._build_chunk_id(filename, page_number, 2, level_2_counter)
                level_2_counter += 1
                root_chunks.append({**base_doc, "text": l2_text, "chunk_id": l2_id,
                                    "parent_chunk_id": l1_id, "root_chunk_id": l1_id,
                                    "chunk_level": 2, "chunk_idx": page_global_chunk_idx})
                page_global_chunk_idx += 1

                level_3_docs = self._splitter_level_3.create_documents([l2_text], [base_doc])
                for level_3_doc in level_3_docs:
                    l3_text = (level_3_doc.page_content or "").strip()
                    if not l3_text:
                        continue
                    l3_id = self._build_chunk_id(filename, page_number, 3, level_3_counter)
                    level_3_counter += 1
                    root_chunks.append({**base_doc, "text": l3_text, "chunk_id": l3_id,
                                        "parent_chunk_id": l2_id, "root_chunk_id": l1_id,
                                        "chunk_level": 3, "chunk_idx": page_global_chunk_idx})
                    page_global_chunk_idx += 1
        return root_chunks

    def load_documents_from_folder(self, folder_path: str) -> list[dict]:
        all_documents = []
        for filename in os.listdir(folder_path):
            file_lower = filename.lower()
            if not (file_lower.endswith(".pdf") or file_lower.endswith((".docx", ".doc"))
                    or file_lower.endswith((".xlsx", ".xls"))
                    or file_lower.endswith((".md", ".markdown", ".txt"))):
                continue
            file_path = os.path.join(folder_path, filename)
            try:
                documents = self.load_document(file_path, filename)
                all_documents.extend(documents)
            except Exception:
                continue
        return all_documents
