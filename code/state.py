# state.py
# Multi-Agent 그래프의 공유 상태 컨트랙트
#
# 아키텍처 (발표자료 [표1] 참고):
#   Coordinator → Analyst (SMART 수치 분석 + XAI)
#              → RAGSeeker (제조사 매뉴얼 Vector DB 검색)
#              → Supervisor (결과 종합 + 답변 초안)
#              → Verifier (환각 검증, sLLM 역할)
#              → END

import operator
from typing import Annotated, Literal, Optional, TypedDict

from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

QueryType = Literal["smart_analysis", "manual_search", "general", "out_of_scope"]


class DiagnosisState(TypedDict):
    """StateGraph 전체가 공유하는 상태."""
    messages:      Annotated[list, add_messages]  # 대화 이력 (누적 reducer)
    query_type:    QueryType                       # Coordinator 분류 결과
    serial_number: Optional[str]                   # 사용자가 언급한 드라이브 시리얼
    smart_summary: Optional[dict]                  # Analyst 출력 (predict_single 결과)
    evidence:      Annotated[list, operator.add]   # RAGSeeker 검색 근거 누적
    draft_answer:  Optional[str]                   # Supervisor 생성 답변 초안
    verified:      Optional[bool]                  # Verifier 검증 결과
    final_answer:  Optional[str]                   # 최종 사용자 답변
    trace:         Annotated[list, operator.add]   # 실행 경로 기록 (디버깅용)
    react_budget:  int                             # RAGSeeker 재검색 예산


# ── Coordinator 구조화 출력 ──────────────────────────────────────────────────────
class IntentDecision(BaseModel):
    query_type:    QueryType       = Field(description="사용자 질의 유형 분류")
    serial_number: Optional[str]   = Field(default=None, description="질의에 포함된 SSD 시리얼 번호")
    reason:        str             = Field(description="분류 근거 한 줄")


# ── Supervisor 라우팅 출력 ───────────────────────────────────────────────────────
class RouterDecision(BaseModel):
    next:   Literal["analyst", "rag_seeker", "verifier", "end"] = Field(description="다음 노드")
    reason: str = Field(description="라우팅 근거 한 줄")


# ── Verifier 판정 출력 ───────────────────────────────────────────────────────────
class VerifierVerdict(BaseModel):
    passed: bool = Field(description="근거에 기반한 답변인지 여부")
    reason: str  = Field(description="판단 근거")
