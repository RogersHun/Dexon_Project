import sys
from graph import get_graph, make_run_config
from langchain_core.messages import HumanMessage

graph = get_graph()
config = make_run_config("session-001")

msg = "시리얼 CRITICAL_SSD_999 드라이브의 SMART 5번(Reallocated Sectors) 수치가 급증했습니다. 현재 상태와 제조사 매뉴얼 기준 권장 조치 가이드를 알려주세요."
print(f"질문: {msg}\n")

result = graph.invoke({"messages": [HumanMessage(content=msg)]}, config=config)

print("=== [1] 에이전트 실행 경로 (Trace) ===")
for step in result.get("trace", []):
    print(f"  -> {step}")

print("\n=== [2] 최종 진단 및 조치 답변 (Verifier 검증 완료) ===")
print(result.get("final_answer"))
