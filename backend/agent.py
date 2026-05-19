import json
import os
import asyncio
from datetime import datetime
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk, SystemMessage

from .tools import get_current_weather, search_knowledge_base, set_rag_step_queue, get_found_images
from .database import SessionLocal
from .models import User, ChatSession, ChatMessage

load_dotenv()

API_KEY = os.getenv("API_KEY_ALI")
BASE_URL = os.getenv("BASE_URL_ALI")
LLM_MODEL = os.getenv("MODEL_ID_ALI")
# 多模态模型（检索到图片时使用）
MM_MODEL = os.getenv("MODEL_ID_MM", LLM_MODEL)


def _create_agent():
    model = init_chat_model(
        model=LLM_MODEL,
        model_provider="openai",
        base_url=BASE_URL,
        api_key=API_KEY,
        temperature=0.3,
        stream_usage=True,
    )
    agent = create_agent(
        model=model,
        tools=[get_current_weather, search_knowledge_base],
        system_prompt=(
            "你是一个基于知识库的 RAG 助手。你必须遵循以下规则：\n"
            "1. 当用户询问任何知识、文档、论文相关问题时，你必须在回答前先调用 search_knowledge_base 工具检索知识库。\n"
            "2. 严禁使用你自己的训练知识回答知识类问题，只能基于工具返回的检索结果回答。\n"
            "3. 天气查询使用 get_current_weather 工具。\n"
            "4. 如果检索结果为空，诚实告诉用户知识库暂未收录相关信息。\n"
            "5. 检索结果中如果有图片（![描述](URL)），在回答末尾保留这些图片。"
        ),
    )
    return agent, model


agent, model = _create_agent()


# ========== 对话持久化 ==========

class ConversationStorage:
    """对话存储 — PostgreSQL。"""

    def _ensure_user(self, username: str, db) -> User:
        user = db.query(User).filter(User.username == username).first()
        if not user:
            user = User(username=username, password_hash="", role="user")
            db.add(user)
            db.flush()
        return user

    def _ensure_session(self, user: User, session_id: str, db) -> ChatSession:
        session = (
            db.query(ChatSession)
            .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
            .first()
        )
        if not session:
            session = ChatSession(user_id=user.id, session_id=session_id)
            db.add(session)
            db.flush()
        return session

    def save_messages(self, username: str, session_id: str, messages: list):
        """保存对话消息"""
        db = SessionLocal()
        try:
            user = self._ensure_user(username, db)
            session = self._ensure_session(user, session_id, db)
            now = datetime.utcnow()

            # 清空旧消息再重写（保持最新状态）
            db.query(ChatMessage).filter(ChatMessage.session_ref_id == session.id).delete()

            for msg in messages:
                db.add(ChatMessage(
                    session_ref_id=session.id,
                    message_type=str(getattr(msg, 'type', 'ai')),
                    content=str(getattr(msg, 'content', '')),
                    timestamp=now,
                ))
            session.updated_at = now
            db.commit()
        finally:
            db.close()

    def load_messages(self, username: str, session_id: str) -> list:
        """加载对话历史，返回 LangChain Message 列表"""
        db = SessionLocal()
        try:
            user = db.query(User).filter(User.username == username).first()
            if not user:
                return []
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return []
            rows = (
                db.query(ChatMessage)
                .filter(ChatMessage.session_ref_id == session.id)
                .order_by(ChatMessage.id.asc())
                .all()
            )
            result = []
            for row in rows:
                if row.message_type == "human":
                    result.append(HumanMessage(content=row.content))
                elif row.message_type == "ai":
                    result.append(AIMessage(content=row.content))
                elif row.message_type == "system":
                    result.append(SystemMessage(content=row.content))
            return result
        finally:
            db.close()

    def list_sessions(self, username: str) -> list[dict]:
        """列出用户所有会话"""
        db = SessionLocal()
        try:
            user = db.query(User).filter(User.username == username).first()
            if not user:
                return []
            sessions = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id)
                .order_by(ChatSession.updated_at.desc())
                .all()
            )
            return [
                {
                    "session_id": s.session_id,
                    "updated_at": s.updated_at.isoformat(),
                    "message_count": db.query(ChatMessage)
                        .filter(ChatMessage.session_ref_id == s.id)
                        .count(),
                }
                for s in sessions
            ]
        finally:
            db.close()

    def delete_session(self, username: str, session_id: str) -> bool:
        """删除会话"""
        db = SessionLocal()
        try:
            user = db.query(User).filter(User.username == username).first()
            if not user:
                return False
            session = (
                db.query(ChatSession)
                .filter(ChatSession.user_id == user.id, ChatSession.session_id == session_id)
                .first()
            )
            if not session:
                return False
            db.delete(session)
            db.commit()
            return True
        finally:
            db.close()


storage = ConversationStorage()


# ========== 非流式（保留兼容） ==========

def chat_with_agent(user_text: str, username: str = "default", session_id: str = "default") -> dict:
    history = storage.load_messages(username, session_id)

    if len(history) > 50:
        summary = model.invoke(
            f"请用中文简要总结以下对话的关键信息：\n\n" +
            "\n".join(f"{'用户' if m.type == 'human' else 'AI'}: {m.content}" for m in history[:40])
        ).content
        history = [SystemMessage(content=f"之前的对话摘要：\n{summary}")] + history[40:]

    messages = history + [HumanMessage(content=user_text)]
    result = agent.invoke({"messages": messages}, config={"recursion_limit": 8})

    response_content = ""
    if isinstance(result, dict):
        if "output" in result:
            response_content = result["output"]
        elif "messages" in result and result["messages"]:
            msg = result["messages"][-1]
            response_content = getattr(msg, "content", str(msg))
        else:
            response_content = str(result)
    elif hasattr(result, "content"):
        response_content = result.content
    else:
        response_content = str(result)

    messages.append(AIMessage(content=response_content))
    storage.save_messages(username, session_id, messages)

    return {"response": response_content}


# ========== 流式 (Stage 5 新增) ==========

async def chat_with_agent_stream(user_text: str, username: str = "default", session_id: str = "default"):
    """
    流式对话生成器。
    支持历史消息持久化（PostgreSQL），超过 50 条自动摘要压缩。
    """
    # 加载历史
    history = storage.load_messages(username, session_id)

    # 超过 50 条消息时做摘要压缩
    if len(history) > 50:
        summary = model.invoke(
            f"请用中文简要总结以下对话的关键信息：\n\n" +
            "\n".join(f"{'用户' if m.type == 'human' else 'AI'}: {m.content}" for m in history[:40])
        ).content
        history = [SystemMessage(content=f"之前的对话摘要：\n{summary}")] + history[40:]

    messages = history + [HumanMessage(content=user_text)]
    full_response = ""

    # ---- 统一输出队列 ----
    output_queue = asyncio.Queue()

    class _RagStepProxy:
        def put_nowait(self, step):
            output_queue.put_nowait({"type": "rag_step", "step": step})

    set_rag_step_queue(_RagStepProxy())

    async def _agent_worker():
        nonlocal full_response
        try:
            async for msg, _metadata in agent.astream(
                {"messages": messages},
                stream_mode="messages",
                config={"recursion_limit": 8},
            ):
                if not isinstance(msg, AIMessageChunk):
                    continue
                if getattr(msg, "tool_call_chunks", None):
                    continue
                content = ""
                if isinstance(msg.content, str):
                    content = msg.content
                elif isinstance(msg.content, list):
                    for block in msg.content:
                        if isinstance(block, str):
                            content += block
                        elif isinstance(block, dict) and block.get("type") == "text":
                            content += block.get("text", "")
                if content:
                    full_response += content
                    await output_queue.put({"type": "content", "content": content})

            # ---- 多模态精炼：检索到图片时，用 VL 模型看图重答 ----
            img_keys = get_found_images()
            if img_keys and MM_MODEL and MM_MODEL != LLM_MODEL:
                from .oss_service import get_presigned_url as _oss_sign
                img_urls = []
                for k in img_keys[:4]:
                    try:
                        img_urls.append(_oss_sign(k))
                    except Exception:
                        pass
                if img_urls and full_response.strip():
                    await output_queue.put({"type": "rag_step", "step": {"icon": "🖼️", "label": "正在进行多模态图像理解..."}})
                    refined = await _multimodal_refine(user_text, full_response, img_urls)
                    if refined:
                        await output_queue.put({"type": "content", "content": "\n\n---\n多模态模型理解：\n" + refined})

        except Exception as e:
            await output_queue.put({"type": "error", "content": str(e)})
        finally:
            await output_queue.put(None)

    agent_task = asyncio.create_task(_agent_worker())

    try:
        while True:
            event = await output_queue.get()
            if event is None:
                break
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
    except GeneratorExit:
        agent_task.cancel()
        try:
            await agent_task
        except asyncio.CancelledError:
            pass
        raise
    finally:
        set_rag_step_queue(None)
        if not agent_task.done():
            agent_task.cancel()

    # 持久化到 PostgreSQL
    messages.append(AIMessage(content=full_response))
    storage.save_messages(username, session_id, messages)

    yield "data: [DONE]\n\n"


async def _multimodal_refine(question: str, answer: str, img_urls: list[str]) -> str:
    """用多模态模型（qwen-vl系列）看图精炼答案"""
    import dashscope
    from http import HTTPStatus
    import functools

    def _call_vl():
        content = [
            {"text": f"用户问题：{question}\n\n以下是基于知识库检索结果的初步回答：\n{answer}\n\n请根据以下图片内容，对上述回答进行补充和修正，重点描述图片中能看到的信息（图表数据、结构细节等）。只输出补充内容，不要重复已有文字。"}
        ]
        for url in img_urls:
            content.append({"image": url})
        return dashscope.MultiModalConversation.call(
            model=MM_MODEL,
            api_key=API_KEY,
            messages=[{"role": "user", "content": content}],
        )

    try:
        loop = asyncio.get_event_loop()
        resp = await loop.run_in_executor(None, functools.partial(_call_vl))
        if resp.status_code == HTTPStatus.OK and resp.output:
            return resp.output.choices[0].message.content[0]["text"]
    except Exception as e:
        print(f"[Multimodal refine] failed: {e}")
    return ""
