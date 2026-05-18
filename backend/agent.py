import json
import os
import asyncio
from datetime import datetime
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage, AIMessageChunk, SystemMessage

from .tools import get_current_weather, search_knowledge_base, set_rag_step_queue
from .database import SessionLocal
from .models import User, ChatSession, ChatMessage

load_dotenv()

API_KEY = os.getenv("API_KEY_ALI")
BASE_URL = os.getenv("BASE_URL_ALI")
LLM_MODEL = os.getenv("MODEL_ID_ALI")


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
            "你是一个乐于助人的小助手。"
            "当用户询问天气时，使用 get_current_weather 工具查询。"
            "当用户询问文档/知识相关问题时，使用 search_knowledge_base 工具搜索知识库。"
            "每轮对话最多调用一次知识库工具，拿到结果后直接给出最终答案。"
            "重要规则：如果检索结果中包含图片（以 ![描述](URL) 格式出现），"
            "你必须在回答末尾原样复制这些图片链接，以便用户可以查看图片。"
            "禁止说'无法展示图片'或'未附带图片'，图片URL已经提供给你了。"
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
