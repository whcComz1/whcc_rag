"""
================================================================================
rag_pipeline.py  —  RAG 决策流水线 (LangGraph)

工作流:
  retrieve_initial → grade_documents ─┬→ END (检索结果相关)
                                      └→ rewrite_question → retrieve_expanded → END

每个节点都可以通过 emit_rag_step() 向前端推送实时状态。
================================================================================
"""
from typing import Literal, TypedDict, List, Optional
import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langgraph.graph import StateGraph, END
from pydantic import BaseModel, Field

from .rag_utils import retrieve_documents
from .tools import emit_rag_step

load_dotenv()

API_KEY = os.getenv("API_KEY_ALI")
BASE_URL = os.getenv("BASE_URL_ALI")
MODEL = os.getenv("MODEL_ID_ALI")
# 评分模型用更轻量的，节省 token
GRADE_MODEL = os.getenv("GRADE_MODEL", MODEL)

# ---- 懒加载模型 ----
_grader_model = None
_router_model = None


def _get_grader_model():
    global _grader_model
    if _grader_model is None and API_KEY and GRADE_MODEL:
        _grader_model = init_chat_model(
            model=GRADE_MODEL,
            model_provider="openai",
            api_key=API_KEY,
            base_url=BASE_URL,
            temperature=0,
        )
    return _grader_model


def _get_router_model():
    global _router_model
    if _router_model is None and API_KEY and MODEL:
        _router_model = init_chat_model(
            model=MODEL,
            model_provider="openai",
            api_key=API_KEY,
            base_url=BASE_URL,
            temperature=0,
        )
    return _router_model


# ====================================================================
# 结构化输出模型 — 让 LLM 返回 JSON 而非自由文本
# ====================================================================

class GradeDocuments(BaseModel):
    """文档相关性评分 — 二元判断"""
    binary_score: str = Field(description="'yes' if relevant, 'no' if not relevant")


class RewriteStrategy(BaseModel):
    """查询重写策略选择"""
    strategy: Literal["step_back", "hyde", "complex"] = Field(
        description="step_back: 退一步泛化 / hyde: 编假想文档 / complex: 两者都用"
    )


# ====================================================================
# 状态定义 — 在节点间传递的数据
# ====================================================================

class RAGState(TypedDict):
    question: str            # 用户原始问题
    query: str               # 当前检索查询（初始 = question）
    context: str             # 检索到的文档文本拼接（给 LLM 读）
    docs: List[dict]         # 文档列表
    route: Optional[str]     # 下一个节点: "generate_answer" | "rewrite_question"
    rewrite_strategy: Optional[str]
    expanded_query: Optional[str]
    step_back_question: Optional[str]
    step_back_answer: Optional[str]
    hypothetical_doc: Optional[str]


# ====================================================================
# 节点函数
# ====================================================================

def _format_docs(docs: List[dict]) -> str:
    """把文档列表转为可读文本"""
    if not docs:
        return ""
    chunks = []
    for i, doc in enumerate(docs, 1):
        source = doc.get("filename", "Unknown")
        page = doc.get("page_number", "N/A")
        text = doc.get("text", "")
        chunks.append(f"[{i}] {source} (Page {page}):\n{text}")
    return "\n\n---\n\n".join(chunks)


# ---- 节点 1: 初次检索 ----
def retrieve_initial(state: RAGState) -> RAGState:
    """原始问题 → 检索 → 获得候选文档"""
    query = state["question"]
    emit_rag_step("\U0001f50d", "正在检索知识库...", f"查询: {query[:50]}")
    retrieved = retrieve_documents(query, top_k=5)
    docs = retrieved.get("docs", [])
    meta = retrieved.get("meta", {})
    context = _format_docs(docs)

    if meta.get("rerank_applied"):
        emit_rag_step("\u2728", "精排完成")
    if meta.get("auto_merge_applied"):
        emit_rag_step("\U0001f9e9", "叶子块合并完成",
                       f"替换 {meta.get('auto_merge_replaced_chunks', 0)} 块")
    emit_rag_step("\u2705", f"检索完成，{len(docs)} 个片段")
    return {
        "query": query,
        "docs": docs,
        "context": context,
    }


# ---- 节点 2: 相关性评分 ----
GRADE_PROMPT = (
    "You are a grader assessing relevance of a retrieved document to a user question.\n"
    "Here is the retrieved document:\n\n{context}\n\n"
    "Here is the user question: {question}\n"
    "If the document contains keywords or semantic meaning related to the question, grade it as relevant.\n"
    "Give a binary score 'yes' or 'no' to indicate whether the document is relevant."
)


def grade_documents_node(state: RAGState) -> RAGState:
    """
    让 LLM 判断检索结果是否与问题相关。
    yes → 直接进入生成答案
    no  → 进入查询重写
    """
    grader = _get_grader_model()
    emit_rag_step("\U0001f4ca", "正在评估文档相关性...")

    # 如果评分模型不可用，默认进入重写（宁可多搜一次也不错答）
    if not grader:
        emit_rag_step("\u26a0\ufe0f", "评分模型不可用，将重写查询")
        return {"route": "rewrite_question"}

    question = state["question"]
    context = state.get("context", "")
    prompt = GRADE_PROMPT.format(question=question, context=context)

    response = grader.with_structured_output(GradeDocuments).invoke(
        [{"role": "user", "content": prompt}]
    )
    score = (response.binary_score or "").strip().lower()
    route = "generate_answer" if score == "yes" else "rewrite_question"

    if route == "generate_answer":
        emit_rag_step("\u2705", "文档相关性通过", f"评分: {score}")
    else:
        emit_rag_step("\u26a0\ufe0f", "文档相关性不足，重写查询", f"评分: {score}")
    return {"route": route}


# ---- 节点 3: 查询重写 ----
def rewrite_question_node(state: RAGState) -> RAGState:
    """
    三种重写策略:
      step_back: 退一步，问更抽象/更宽泛的问题
        e.g. "合肥2024年GDP" → "安徽省各市经济数据"
      hyde: 让 LLM 编一段假设性文档，用这段"假文档"去检索
        e.g. "什么是Transformer" → 生成一段很像"Transformer解释"的伪文本
      complex: 两种都用
    """
    question = state["question"]
    emit_rag_step("\u270f\ufe0f", "正在重写查询...")

    # 选择重写策略
    router = _get_router_model()
    strategy = "step_back"  # 默认
    if router:
        prompt = (
            "根据用户问题选择最合适的查询扩展策略，仅输出策略名。\n"
            "- step_back：包含具体名称/数字/代码等细节，需要先理解通用概念。\n"
            "- hyde：模糊、概念性、需要解释或定义的问题。\n"
            "- complex：多步骤、需要综合多种信息的复杂问题。\n"
            f"用户问题：{question}"
        )
        try:
            decision = router.with_structured_output(RewriteStrategy).invoke(
                [{"role": "user", "content": prompt}]
            )
            strategy = decision.strategy  # Pydantic对象写法 换成字典写法 strategy = decision.model_dump()["strategy"] / strategy = dict(decision)["strategy"
        except Exception:
            pass

    expanded_query = question
    step_back_question = ""
    step_back_answer = ""
    hypothetical_doc = ""

    # Step-Back: 退一步泛化
    # 生成宽泛问题 + 生成答案 + 拼接检索
    if strategy in ("step_back", "complex"):
        emit_rag_step("\U0001f9e0", f"策略: {strategy}", "生成退步问题...")
        router2 = _get_router_model()
        if router2:
            # 生成退步问题
            try:
                sb_prompt = (
                    "请将用户的具体问题抽象成更高层次、更概括的'退步问题'，"
                    "用于探寻背后的通用原理。只输出一句话。\n"
                    f"用户问题：{question}"
                )
                step_back_question = (router2.invoke(sb_prompt).content or "").strip()
            except Exception:
                pass
            # 回答退步问题
            if step_back_question:
                try:
                    ans_prompt = (
                        f"请简要回答以下问题，控制在120字以内:\n{step_back_question}"
                    )
                    step_back_answer = (router2.invoke(ans_prompt).content or "").strip()
                except Exception:
                    pass
        expanded_query = f"{question}\n\n退步问题：{step_back_question}\n退步答案：{step_back_answer}"

    # HyDE: 编假设性文档
    # 与step-back方案比 只有 “仿真文档内容”，没有提问
    if strategy in ("hyde", "complex"):
        emit_rag_step("\U0001f4dd", "HyDE 假设性文档生成...")
        router3 = _get_router_model()
        if router3:
            try:
                hyde_prompt = (
                    "请基于用户问题生成一段'假设性文档片段'，内容像真实资料，"
                    "用于帮助检索相关信息。只输出正文，不要标题。\n"
                    f"用户问题：{question}"
                )
                hypothetical_doc = (router3.invoke(hyde_prompt).content or "").strip()
            except Exception:
                pass

    return {
        "rewrite_strategy": strategy,
        "expanded_query": expanded_query,
        "step_back_question": step_back_question,
        "step_back_answer": step_back_answer,
        "hypothetical_doc": hypothetical_doc,
    }


# ---- 节点 4: 扩展检索 ----
def retrieve_expanded(state: RAGState) -> RAGState:
    """用重写后的查询 / 假想文档再次检索，去重合并"""
    strategy = state.get("rewrite_strategy") or "step_back"
    emit_rag_step("\U0001f504", "使用扩展查询重新检索...", f"策略: {strategy}")

    all_docs: List[dict] = []

    # HyDE 检索
    if strategy in ("hyde", "complex"):
        hypo = state.get("hypothetical_doc", "")
        if hypo:
            emit_rag_step("\U0001f4dd", "HyDE 检索", f"假想文档: {hypo[:50]}...")
            hyde_result = retrieve_documents(hypo, top_k=5)
            all_docs.extend(hyde_result.get("docs", []))

    # Step-Back 检索
    if strategy in ("step_back", "complex"):
        eq = state.get("expanded_query") or state["question"]
        emit_rag_step("\U0001f9e0", "Step-Back 检索", f"扩展查询: {eq[:50]}...")
        sb_result = retrieve_documents(eq, top_k=5)
        all_docs.extend(sb_result.get("docs", []))

    # 去重：按 (filename, page_number, text) 去重
    deduped = []
    seen = set()
    for item in all_docs:
        key = (item.get("filename"), item.get("page_number"), item.get("text"))
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    # 重排名次：统一重新编号，避免出现 1,2,3,4,5,4,5 重复序号
    for idx, item in enumerate(deduped, 1):
        item["rrf_rank"] = idx

    context = _format_docs(deduped)
    emit_rag_step("\u2705", f"扩展检索完成，共 {len(deduped)} 个片段")
    return {"docs": deduped, "context": context}


# ====================================================================
# 构建 LangGraph 状态图
# ====================================================================

def build_rag_graph():
    graph = StateGraph(RAGState)

    # 添加节点
    graph.add_node("retrieve_initial", retrieve_initial)
    graph.add_node("grade_documents", grade_documents_node)
    graph.add_node("rewrite_question", rewrite_question_node)
    graph.add_node("retrieve_expanded", retrieve_expanded)

    # 边
    graph.set_entry_point("retrieve_initial")
    graph.add_edge("retrieve_initial", "grade_documents")

    # 条件边: grade_documents 根据 route 字段决定下一步
    graph.add_conditional_edges(
        "grade_documents",
        lambda state: state.get("route", "generate_answer"),    # 路由函数：看 state 里的 route
        {
            "generate_answer": END,           # 搜得准 → 直接用
            "rewrite_question": "rewrite_question",  # 不准 → 重写
        },
    )

    graph.add_edge("rewrite_question", "retrieve_expanded")
    graph.add_edge("retrieve_expanded", END)

    return graph.compile()


rag_graph = build_rag_graph()


# ====================================================================
# 主入口
# ====================================================================

def run_rag_graph(question: str) -> dict:
    """
    执行 RAG 决策流水线。

    返回:
      {
        "docs": [...],      # 最终文档列表
        "context": "...",   # 格式化文本
        "route": "...",     # 走的路线
        "rewrite_strategy": "...",
        ...
      }
    """
    return rag_graph.invoke({
        "question": question,
        "query": question,
        "context": "",
        "docs": [],
        "route": None,
        "rewrite_strategy": None,
        "expanded_query": None,
        "step_back_question": None,
        "step_back_answer": None,
        "hypothetical_doc": None,
    })
