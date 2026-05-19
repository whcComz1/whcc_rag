import os
import requests
from dotenv import load_dotenv

try:
    from langchain_core.tools import tool
except ImportError:
    from langchain.tools import tool

load_dotenv()
GAODE_API_KEY = os.getenv("GAODE_API_KEY")

# ---- RAG 步骤实时推送 ----
_RAG_STEP_QUEUE = None
_RAG_STEP_LOOP = None


def set_rag_step_queue(queue):
    """
    在流式生成开始前，主线程调用此函数：
    1. 保存 asyncio.Queue 引用 — 所有事件都投递到这里
    2. 捕获当前事件循环 — 用于跨线程安全调度
    """
    global _RAG_STEP_QUEUE, _RAG_STEP_LOOP
    _RAG_STEP_QUEUE = queue
    if queue:
        import asyncio
        try:
            _RAG_STEP_LOOP = asyncio.get_running_loop()  # 主线程正在运行的 Loop
        except RuntimeError:
            _RAG_STEP_LOOP = asyncio.get_event_loop()
    else:
        _RAG_STEP_LOOP = None

# 检索到的图片 OSS keys
_FOUND_IMAGE_KEYS: list[str] = []


def get_found_images() -> list[str]:
    """获取并清空检索到的图片 OSS key""" 
    global _FOUND_IMAGE_KEYS
    keys = _FOUND_IMAGE_KEYS
    _FOUND_IMAGE_KEYS = []
    return keys


def emit_rag_step(icon: str, label: str, detail: str = "", sources: list = None,
                  confidence: str = None, confidence_label: str = None):
    """
    从任意线程向主线程推送检索步骤。
    
    关键：search_knowledge_base 在线程池中运行（非主线程），
    不能直接访问主线程的 asyncio.Queue.put_nowait。
    
    解决方案：
      call_soon_threadsafe 是 asyncio 唯一允许从其他线程向事件循环
      注入回调的方法。它相当于「给主线程的待办箱塞张纸条」，
      主线程下次 tick 就会执行 queue.put_nowait。
    """
    global _RAG_STEP_QUEUE, _RAG_STEP_LOOP
    if _RAG_STEP_QUEUE is not None and _RAG_STEP_LOOP is not None:
        step = {"icon": icon, "label": label, "detail": detail}
        if sources:
            step["sources"] = sources
        if confidence:
            step["confidence"] = confidence
            step["confidence_label"] = confidence_label
        try:
            if not _RAG_STEP_LOOP.is_closed():
                _RAG_STEP_LOOP.call_soon_threadsafe(_RAG_STEP_QUEUE.put_nowait, step)
        except Exception:
            pass  # 推送失败不影响主流程


@tool("get_current_weather")
def get_current_weather(location: str) -> str:
    """获取指定城市天气"""
    try:
        geo_url = "https://restapi.amap.com/v3/geocode/geo"
        geo_resp = requests.get(
            geo_url,
            params={"key": GAODE_API_KEY, "address": location},
            timeout=10,
        )
        geo_data = geo_resp.json()
        if geo_data.get("status") != "1":
            return f"地理编码失败: {geo_data}"
        geocodes = geo_data.get("geocodes", [])
        if len(geocodes) == 0:
            return f"未找到城市：{location}"
        adcode = geocodes[0]["adcode"]

        weather_url = "https://restapi.amap.com/v3/weather/weatherInfo"
        weather_resp = requests.get(
            weather_url,
            params={"key": GAODE_API_KEY, "city": adcode, "extensions": "base"},
            timeout=10,
        )
        weather_data = weather_resp.json()
        if weather_data.get("status") != "1":
            return f"天气查询失败: {weather_data}"
        lives = weather_data.get("lives", [])
        if len(lives) == 0:
            return "没有天气数据"
        weather = lives[0]
        return (
            f"城市: {weather['province']} {weather['city']}\n"
            f"天气: {weather['weather']}\n"
            f"温度: {weather['temperature']}℃\n"
            f"湿度: {weather['humidity']}%\n"
            f"风向: {weather['winddirection']}\n"
            f"风力: {weather['windpower']}级\n"
            f"发布时间: {weather['reporttime']}"
        )
    except Exception as e:
        return f"天气查询异常: {str(e)}"


@tool("search_knowledge_base")
def search_knowledge_base(query: str) -> str:
    """搜索知识库，返回与问题相关的文档片段。检索过程中会实时推送步骤进度。"""
    from .rag_pipeline import run_rag_graph

    emit_rag_step("\U0001f50d", "正在启动 RAG 检索流水线...", f"查询: {query[:50]}")

    # 执行完整的 RAG 决策流水线: 检索 → 评分 → (重写 → 再检索)
    result = run_rag_graph(query)
    docs = result.get("docs", [])

    if not docs:
        return "知识库中没有找到相关内容。请尝试换一种方式提问。"

    # 推送引用来源
    sources = []
    for i, doc in enumerate(docs, 1):
        score = doc.get("score", 0.0) or 0.0
        try:
            score = float(score)
        except (TypeError, ValueError):
            score = 0.0
        source_item = {
            "index": i,
            "filename": doc.get("filename", "未知来源"),
            "page": doc.get("page_number", "N/A"),
            "content_type": doc.get("content_type", "text"),
            "text_preview": (doc.get("text", "") or "")[:100],
            "score": round(score, 4),
        }
        # 图片类型添加图片路径（OSS key → 预签名 URL）
        if doc.get("content_type") == "image" and doc.get("image_path"):
            img_path = doc["image_path"].replace("\\", "/")
            if not img_path.startswith("http"):
                try:
                    from .oss_service import get_presigned_url
                    img_path = get_presigned_url(img_path)
                except Exception:
                    pass
            source_item["image_path"] = img_path
        sources.append(source_item)

    # 计算整体置信度（基于最高分标准化）
    scores = []
    for doc in docs:
        s = doc.get("score", 0.0) or 0.0
        try:
            scores.append(float(s))
        except (TypeError, ValueError):
            pass
    max_score = max(scores) if scores else 0.0
    avg_score = sum(scores) / len(scores) if scores else 0.0

    # 标准化：相对于最高分计算置信度
    if max_score > 0:
        normalized_avg = avg_score / max_score
    else:
        normalized_avg = 0.0

    if normalized_avg >= 0.8:
        confidence = "high"
        confidence_label = "高置信度"
    elif normalized_avg >= 0.6:
        confidence = "medium"
        confidence_label = "中置信度"
    else:
        confidence = "low"
        confidence_label = "低置信度"

    emit_rag_step("📚", "引用来源", f"{len(sources)} 个片段", sources=sources,
                  confidence=confidence, confidence_label=confidence_label)

    # 拼接结果，标注检索路径
    route = result.get("route", "unknown")
    strategy = result.get("rewrite_strategy", "")
    header = "检索结果"
    if route == "rewrite_question" and strategy:
        header = f"检索结果 (已通过 {strategy} 重写查询后重新检索)"

    formatted = [f"{header}:"]
    for i, doc in enumerate(docs, 1):
        source = doc.get("filename", "未知来源")
        page = doc.get("page_number", "N/A")
        text = doc.get("text", "")
        ctype = doc.get("content_type", "text")
        img = doc.get("image_path", "")
        if ctype == "image" and img:
            _FOUND_IMAGE_KEYS.append(img)
            # OSS key → 实时签名 URL
            if not img.startswith("http"):
                try:
                    from .oss_service import get_presigned_url
                    img = get_presigned_url(img)
                except Exception:
                    pass
            formatted.append(
                f"[{i}] {source} (Page {page}) [图片] - 图片描述: {text}\n"
                f"    (如需要，可在回答中用 ![{source} 图{i}]({img}) 嵌入这张图片)"
            )
            # 强制把图片嵌入检索结果，LLM会看到这张图
            formatted.append(f"    ![{source} P{page}]({img})")
        elif ctype == "table":
            formatted.append(f"[{i}] {source} (Page {page}) [表格]:\n{text}")
        else:
            formatted.append(f"[{i}] {source} (Page {page}):\n{text}")

    return "\n\n---\n\n".join(formatted)
