# agents.py
# Multi-Agent 각 노드 구현
# Coordinator / Analyst / RAGSeeker / Supervisor / Verifier

import re
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_openai import ChatOpenAI
from langgraph.graph import END
from langgraph.types import Command

from config import CHAT_MODEL, OPENAI_API_KEY, OPENAI_BASE_URL, REACT_BUDGET, REASONING_EFFORT
from predictor import predict_single
from retrieval import hybrid_search
from state import DiagnosisState, IntentDecision, VerifierVerdict

# ── LLM 팩토리 ────────────────────────────────────────────────────────────────
_is_reasoning = any(t in CHAT_MODEL.lower() for t in ("gpt-5", "o1", "o3", "o4"))
_llm_kwargs = dict(model=CHAT_MODEL, api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL or None)
if _is_reasoning:
    _llm_kwargs["reasoning_effort"] = REASONING_EFFORT
else:
    _llm_kwargs["temperature"] = 0

_base_llm = ChatOpenAI(**_llm_kwargs)


def _get_llm() -> ChatOpenAI:
    return _base_llm


def _get_structured_llm(schema):
    return _base_llm.with_structured_output(schema)


def _last_human_text(state: DiagnosisState) -> str:
    for msg in reversed(state.get("messages", [])):
        if isinstance(msg, HumanMessage):
            return msg.content
    return ""


# ──────────────────────────────────────────────────────────────────────────────
# 1. Coordinator — 진입점, 규칙 기반 + LLM 폴백 분류 후 SubAgent 라우팅
# ──────────────────────────────────────────────────────────────────────────────
_SMART_KW  = ("smart", "고장", "위험", "failure", "불량", "드라이브", "ssd", "오류",
               "reallocated", "pending", "uncorrectable", "시리얼", "serial")
_MANUAL_KW = ("매뉴얼", "manual", "교체", "방법", "절차", "조치", "가이드", "스펙",
               "사양", "samsung", "seagate", "nvme", "nvm", "데이터시트")
_OUT_KW    = ("날씨", "주식", "야구", "축구", "뉴스", "음식", "영화")

_OUT_MSG = "이 챗봇은 SSD 고장 예측 및 제조사 매뉴얼 관련 질문에만 답변할 수 있어요."


def coordinator(
    state: DiagnosisState, config: RunnableConfig
) -> Command[Literal["analyst", "rag_seeker", "supervisor", "__end__"]]:
    """사용자 질의를 분류해 적절한 SubAgent로 라우팅한다."""
    text = _last_human_text(state).lower()

    if any(k in text for k in _OUT_KW) and not any(k in text for k in _SMART_KW + _MANUAL_KW):
        return Command(
            goto=END,
            update={
                "query_type":   "out_of_scope",
                "final_answer": _OUT_MSG,
                "messages":     [AIMessage(content=_OUT_MSG)],
                "trace":        ["coordinator: out_of_scope -> END"],
            },
        )

    has_smart  = any(k in text for k in _SMART_KW)
    has_manual = any(k in text for k in _MANUAL_KW)

    if has_smart and not has_manual:
        query_type, goto = "smart_analysis", "analyst"
    elif has_manual and not has_smart:
        query_type, goto = "manual_search", "rag_seeker"
    else:
        decision: IntentDecision = _get_structured_llm(IntentDecision).invoke(
            f"다음 사용자 질의를 smart_analysis/manual_search/general/out_of_scope 중 하나로 분류하세요.\n"
            f"질의: {_last_human_text(state)}"
        )
        query_type = decision.query_type
        goto = {"smart_analysis": "analyst", "manual_search": "rag_seeker",
                "general": "supervisor", "out_of_scope": END}.get(query_type, "supervisor")

    serial = None
    m = re.search(r"[A-Z0-9]{8,20}", _last_human_text(state), re.IGNORECASE)
    if m:
        serial = m.group(0).upper()

    return Command(
        goto=goto,
        update={
            "query_type":    query_type,
            "serial_number": serial,
            "react_budget":  REACT_BUDGET,
            "trace":         [f"coordinator: query_type={query_type} -> {goto}"],
        },
    )


# ──────────────────────────────────────────────────────────────────────────────
# 2. Analyst SubAgent — SMART 수치 분석 + XAI (SHAP/LIME) 해석
# ──────────────────────────────────────────────────────────────────────────────
_ANALYST_SYS = """당신은 SSD SMART 수치 전문 분석가입니다.
주어진 고장 확률, SHAP, LIME 결과를 바탕으로 엔지니어가 즉시 이해할 수 있도록 설명하세요.
- 고장 확률 50% 이상은 위험 드라이브로 간주합니다.
- 영향력 높은 SMART 지표 3개를 중심으로 구체적 수치와 함께 설명하세요.
- SMART 수치 분석에만 집중하고, 매뉴얼 조치 가이드는 RAGSeeker가 담당합니다."""


def analyst(
    state: DiagnosisState, config: RunnableConfig
) -> Command[Literal["supervisor"]]:
    """SMART 수치를 분석하고 XAI 결과를 기반으로 위험 해석 텍스트를 생성한다."""
    serial = state.get("serial_number") or "unknown"
    from feature_engineering import get_feature_cols
    dummy = {"serial_number": serial, **{col: 0 for col in get_feature_cols()}}

    try:
        result = predict_single(dummy)
    except FileNotFoundError:
        result = {"serial_number": serial, "failure_prob": 0.0, "is_at_risk": False,
                  "shap_values": {}, "lime_explanation": []}

    shap_top = sorted(
        [(k, v) for k, v in result["shap_values"].items() if k != "error"],
        key=lambda x: abs(x[1]), reverse=True,
    )[:3]

    shap_text = "\n".join(f"  - {k}: {v:.4f}" for k, v in shap_top) or "  (SHAP 계산 불가)"
    lime_text = (
        "\n".join(f"  - {e['feature']}: {e['weight']:.4f}"
                  for e in result["lime_explanation"][:3] if "feature" in e)
        or "  (LIME 계산 불가)"
    )

    context = (
        f"드라이브 시리얼: {serial}\n"
        f"고장 확률: {result['failure_prob']:.2%}\n"
        f"위험 여부: {'⚠️ 위험' if result['is_at_risk'] else '✅ 정상'}\n\n"
        f"[SHAP 주요 기여 피처]\n{shap_text}\n\n"
        f"[LIME 주요 기여 피처]\n{lime_text}"
    )

    response = _get_llm().invoke([
        SystemMessage(content=_ANALYST_SYS),
        HumanMessage(content=f"다음 분석 결과를 엔지니어에게 설명해주세요:\n\n{context}"),
    ])

    return Command(
        goto="supervisor",
        update={
            "smart_summary": result,
            "draft_answer":  response.content,
            "trace":         [f"analyst: prob={result['failure_prob']:.2%} -> supervisor"],
        },
    )


# ──────────────────────────────────────────────────────────────────────────────
# 3. RAGSeeker SubAgent — Vector DB에서 제조사 매뉴얼 검색
# ──────────────────────────────────────────────────────────────────────────────
def rag_seeker(
    state: DiagnosisState, config: RunnableConfig
) -> Command[Literal["supervisor"]]:
    """사용자 질의로 제조사 매뉴얼 Vector DB를 하이브리드 검색해 근거를 수집한다."""
    query  = _last_human_text(state)
    budget = state.get("react_budget", 1)

    evidence = []
    try:
        results  = hybrid_search(query)
        evidence = [{"text": r["text"], "source": r["source"],
                     "page": r["page"], "score": r["score"]} for r in results]
    except Exception as e:
        print(f"[rag_seeker] 검색 오류: {e}")

    return Command(
        goto="supervisor",
        update={
            "evidence":     evidence,
            "react_budget": budget - 1,
            "trace":        [f"rag_seeker: {len(evidence)}건 검색 -> supervisor"],
        },
    )


# ──────────────────────────────────────────────────────────────────────────────
# 4. Supervisor — 수집 결과 종합 + 1차 답변 초안 생성
# ──────────────────────────────────────────────────────────────────────────────
_SUPERVISOR_SYS = """당신은 SSD 고장 진단 전문 Supervisor AI입니다.

역할:
1. Analyst(SMART 분석)와 RAGSeeker(매뉴얼 검색) 결과를 종합합니다.
2. 엔지니어가 즉시 조치할 수 있도록 구체적인 답변 초안을 작성합니다.
3. 매뉴얼 출처(파일명, 페이지)를 반드시 인용하세요.

답변 형식:
- 상황 요약 (1~2줄)
- 원인 분석 (SMART 수치 기반, 있는 경우)
- 권장 조치 사항 (단계별)
- 참고 출처"""


def supervisor(
    state: DiagnosisState, config: RunnableConfig
) -> Command[Literal["verifier", "rag_seeker", "__end__"]]:
    """수집된 정보를 종합해 답변 초안을 생성하거나 추가 검색을 지시한다."""
    evidence = state.get("evidence", [])
    draft    = state.get("draft_answer", "")
    budget   = state.get("react_budget", 0)
    query    = _last_human_text(state)

    # 근거가 없고 예산이 남으면 재검색
    if not evidence and budget > 0 and state.get("query_type") != "smart_analysis":
        return Command(
            goto="rag_seeker",
            update={"trace": ["supervisor: 근거 없음, RAGSeeker 재검색"]},
        )

    evidence_text = ""
    for i, ev in enumerate(evidence[:5], 1):
        evidence_text += f"\n[근거 {i}] 출처: {ev['source']} p.{ev['page']}\n{ev['text'][:400]}\n"

    context = ""
    if draft:
        context += f"[SMART 분석 결과]\n{draft}\n\n"
    if evidence_text:
        context += f"[매뉴얼 검색 결과]{evidence_text}"

    response = _get_llm().invoke([
        SystemMessage(content=_SUPERVISOR_SYS),
        HumanMessage(content=f"질문: {query}\n\n{context}\n\n위 정보를 바탕으로 최종 답변 초안을 작성하세요."),
    ])

    return Command(
        goto="verifier",
        update={
            "draft_answer": response.content,
            "trace":        ["supervisor: 답변 초안 생성 -> verifier"],
        },
    )


# ──────────────────────────────────────────────────────────────────────────────
# 5. Verifier SubAgent — 답변 환각 검증 (sLLM 역할, 발표자료 표1 참고)
# ──────────────────────────────────────────────────────────────────────────────
_VERIFIER_SYS = """당신은 엄격한 사실 검증 AI입니다.

확인 기준:
1. 답변의 주요 사실/수치가 제공된 근거에 의해 뒷받침되는가?
2. 근거 없이 확정적으로 단언하는 표현이 있는가? (예: "반드시", "확실히")
3. 제조사 매뉴얼 수치와 모순되는 내용이 있는가?

근거에서 합리적으로 추론 가능한 내용은 통과시키세요."""


def verifier(
    state: DiagnosisState, config: RunnableConfig
) -> Command[Literal["__end__"]]:
    """Supervisor 답변 초안이 근거에 기반했는지 검증하고 최종 답변을 확정한다."""
    draft    = state.get("draft_answer", "")
    evidence = state.get("evidence", [])

    ev_summary = "\n".join(
        f"[근거 {i+1}] {ev['source']} p.{ev['page']}: {ev['text'][:200]}"
        for i, ev in enumerate(evidence[:5])
    ) or "(매뉴얼 검색 근거 없음)"

    prompt = (
        f"[검증할 답변]\n{draft}\n\n"
        f"[사용 가능한 근거]\n{ev_summary}\n\n"
        "위 답변이 근거에 기반하는지 판단하세요."
    )
    verdict: VerifierVerdict = _get_structured_llm(VerifierVerdict).invoke([
        SystemMessage(content=_VERIFIER_SYS),
        HumanMessage(content=prompt),
    ])

    final = draft if verdict.passed else draft + f"\n\n> ⚠️ 검증 주의: {verdict.reason}"

    return Command(
        goto=END,
        update={
            "verified":     verdict.passed,
            "final_answer": final,
            "messages":     [AIMessage(content=final)],
            "trace":        [f"verifier: passed={verdict.passed} -> END"],
        },
    )
