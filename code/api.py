# api.py
# FastAPI 스트리밍 대시보드 백엔드
#
# 엔드포인트:
#   GET  /health              — 헬스 체크
#   POST /predict             — 단일 드라이브 고장 확률 + SHAP/LIME XAI
#   GET  /stream/simulate     — 3월 데이터 SSE 스트리밍 시뮬레이션
#   POST /chat                — Multi-Agent RAG 챗봇 답변
#   GET  /                    — 대시보드 HTML
#
# 실행: uvicorn api:app --host 0.0.0.0 --port 8000 --reload

import asyncio
import json
import time
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from config import API_HOST, API_PORT, SIM_INTERVAL_SECONDS
from feature_engineering import build_sim_data, get_feature_cols
from graph import get_graph, make_run_config
from predictor import predict_proba, predict_single

app = FastAPI(
    title="SSD 고장 예측 및 자동 진단 서비스",
    description="SMART 시계열 분석 + XAI + Multi-Agent RAG 챗봇",
    version="0.1.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 요청/응답 스키마 ─────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    record: dict  # {"serial_number": ..., "smart_5_raw": ..., ...}


class ChatRequest(BaseModel):
    message:   str
    thread_id: str | None = None  # None이면 새 세션 자동 생성


# ── 엔드포인트 ───────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok", "timestamp": time.time()}


@app.post("/predict")
def predict(req: PredictRequest):
    """단일 드라이브 레코드에 대한 고장 확률 + SHAP/LIME XAI 결과를 반환한다."""
    try:
        return predict_single(req.record)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stream/simulate")
async def stream_simulate():
    """3월 데이터를 날짜 순서대로 SSE로 스트리밍한다.
    프론트엔드는 EventSource로 구독해 실시간 차트를 갱신한다.
    """
    try:
        sim_df = build_sim_data()
    except FileNotFoundError as e:
        async def _err():
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        return StreamingResponse(_err(), media_type="text/event-stream")

    feature_cols = get_feature_cols()
    probas = predict_proba(sim_df)
    sim_df = sim_df.copy()
    sim_df["failure_prob"] = probas
    sim_df["is_at_risk"]   = sim_df["failure_prob"] >= 0.5

    async def event_generator():
        for _, row in sim_df.iterrows():
            payload = {
                "date":          str(row["date"].date()) if hasattr(row["date"], "date") else str(row["date"]),
                "serial_number": str(row["serial_number"]),
                "failure_prob":  float(row["failure_prob"]),
                "is_at_risk":    bool(row["is_at_risk"]),
                "smart":         {col: float(row.get(col, 0)) for col in feature_cols},
            }
            yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            await asyncio.sleep(SIM_INTERVAL_SECONDS)
        yield 'data: {"done": true}\n\n'

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/chat")
def chat(req: ChatRequest):
    """Multi-Agent RAG 챗봇. 질의를 받아 Coordinator → SubAgent 체인을 거쳐 답변을 반환한다."""
    thread_id = req.thread_id or str(uuid4())
    graph     = get_graph()
    config    = make_run_config(thread_id)
    try:
        result = graph.invoke(
            {"messages": [HumanMessage(content=req.message)]},
            config=config,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    final_answer = result.get("final_answer") or ""
    if not final_answer:
        msgs = result.get("messages", [])
        final_answer = msgs[-1].content if msgs else "(응답 없음)"

    return {
        "thread_id":    thread_id,
        "answer":       final_answer,
        "query_type":   result.get("query_type"),
        "trace":        result.get("trace", []),
        "evidence_cnt": len(result.get("evidence", [])),
    }


@app.get("/", response_class=HTMLResponse)
async def dashboard():
    """대시보드 HTML 반환 (프로토타입)."""
    html_path = Path(__file__).parent / "예시_대시보드.html"
    if html_path.exists():
        return HTMLResponse(content=html_path.read_text(encoding="utf-8"))
    return HTMLResponse(content="""
<!DOCTYPE html><html lang="ko"><head>
<meta charset="UTF-8"><title>SSD 고장 예측 대시보드</title>
<style>body{font-family:sans-serif;margin:40px;background:#0f1117;color:#e0e0e0}
h1{color:#4fc3f7}pre{background:#1e1e2e;padding:16px;border-radius:8px;overflow:auto}</style>
</head><body>
<h1>SSD 고장 예측 및 자동 진단 서비스</h1>
<p>대시보드 HTML을 준비 중입니다. API 엔드포인트를 직접 사용하세요.</p>
<pre>
POST /predict      — 고장 확률 + XAI
GET  /stream/simulate — SSE 스트리밍
POST /chat         — Multi-Agent 챗봇
GET  /docs         — Swagger UI
</pre>
</body></html>
""")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host=API_HOST, port=API_PORT, reload=True)
