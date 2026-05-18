"""图片向量化服务 — CLIP + BLIP（本地模型，offline）"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

_HF_BASE = os.getenv("HF_CACHE_DIR", "D:/hf_cache")
_CLIP_MODEL_ID = "models--openai--clip-vit-base-patch32"
_BLIP_MODEL_ID = "models--Salesforce--blip-image-captioning-base"


def _find_snapshot(model_id: str) -> str | None:
    """在 cache 目录下找模型实际路径：先找 snapshots/ 子目录，否则直接用根目录"""
    base = Path(_HF_BASE) / model_id
    # snapshots/ 结构
    snap_dir = base / "snapshots"
    if snap_dir.is_dir():
        for entry in snap_dir.iterdir():
            candidate = snap_dir / entry
            if candidate.is_dir() and (candidate / "config.json").exists():
                return str(candidate)
    # 直接在根目录
    if base.is_dir() and (base / "config.json").exists():
        return str(base)
    return None


class ImageService:
    """CLIP 向量化 + BLIP 图片描述，懒加载"""

    def __init__(self):
        self._clip = None
        self._clip_processor = None
        self._blip = None
        self._blip_processor = None

    @property
    def clip_dim(self) -> int:
        return 512  # clip-vit-base-patch32

    def _load_clip(self):
        if self._clip is not None:
            return
        model_path = _find_snapshot(_CLIP_MODEL_ID)
        if not model_path:
            raise ValueError(f"CLIP 模型未找到: {_CLIP_MODEL_ID}")
        from transformers import CLIPModel, CLIPProcessor
        self._clip = CLIPModel.from_pretrained(model_path, local_files_only=True)
        self._clip_processor = CLIPProcessor.from_pretrained(model_path, local_files_only=True)

    def _load_blip(self):
        if self._blip is not None:
            return
        model_path = _find_snapshot(_BLIP_MODEL_ID)
        if not model_path:
            raise ValueError(f"BLIP 模型未找到: {_BLIP_MODEL_ID}")
        from transformers import BlipProcessor, BlipForConditionalGeneration
        self._blip_processor = BlipProcessor.from_pretrained(model_path, local_files_only=True)
        self._blip = BlipForConditionalGeneration.from_pretrained(model_path, local_files_only=True)

    def embed_image(self, image):
        """图片 → CLIP 向量 (512维)"""
        self._load_clip()
        import torch
        inputs = self._clip_processor(images=image, return_tensors="pt")
        with torch.no_grad():
            output = self._clip.get_image_features(**inputs)
            vec = output.pooler_output if hasattr(output, 'pooler_output') else output
            vec = vec / vec.norm(dim=-1, keepdim=True)
        return vec.squeeze().tolist()

    def caption(self, image) -> str:
        """图片 → BLIP 描述文字"""
        self._load_blip()
        import torch
        inputs = self._blip_processor(images=image, return_tensors="pt")
        with torch.no_grad():
            tokens = self._blip.generate(**inputs, max_length=100)
        return self._blip_processor.decode(tokens[0], skip_special_tokens=True)


image_service = ImageService()
