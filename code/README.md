# dexon — SSD 고장 예측 및 자동 진단 서비스

**[이어드림스쿨 6기 중간발표 프로젝트]**

SMART 시계열 수치 분석 + XAI + Multi-Agent RAG 챗봇을 결합한 SSD 고장 예측 및 자동 진단 서비스입니다.

---

## 📁 파일 구조

```
dexon/code/
├── config.py              # 전역 설정 (경로, 모델명, 하이퍼파라미터)
├── feature_engineering.py # SMART 시계열 피처 엔지니어링
├── train_model.py         # XGBoost 학습 + 저장
├── predictor.py           # 추론 + SHAP/LIME XAI
├── ingest.py              # PDF → BGE-M3 임베딩 인덱스 생성
├── retrieval.py           # 하이브리드 검색 (벡터+BM25 → RRF → 리랭킹)
├── state.py               # Multi-Agent 공유 상태 스키마
├── agents.py              # Coordinator / Analyst / RAGSeeker / Supervisor / Verifier
├── graph.py               # LangGraph StateGraph 조립
├── api.py                 # FastAPI 백엔드 (SSE 스트리밍 + 챗봇)
└── requirements.txt       # 의존성 패키지
```

---

## 🚀 실행 순서

### 1. 환경 설정
```bash
pip install -r requirements.txt

# .env 파일 생성
cp .env.example .env
# OPENAI_API_KEY, CHAT_MODEL 등 설정
```

### 2. ML 모델 학습 (1~2월 데이터)
```bash
python train_model.py
# Optuna 튜닝 포함: python train_model.py --tune
```

### 3. PDF 임베딩 인덱스 생성
```bash
python ingest.py
# 시험 삼아 1개만: python ingest.py --limit 1
```

### 4. FastAPI 서버 실행
```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

---

## 🏗️ 아키텍처

```
실시간 데이터(3월) → ML 예측 → XAI(SHAP/LIME) 위험 알림
                                        ↓
                            Multi-Agent 대화형 챗봇
                   ┌─────────────────────────────────────┐
                   │  Coordinator (분류)                   │
                   │  ├─ Analyst (SMART 수치 분석 + XAI)  │
                   │  ├─ RAGSeeker (PDF 매뉴얼 검색)      │
                   │  ├─ Supervisor (결과 종합)            │
                   │  └─ Verifier (환각 검증, sLLM)       │
                   └─────────────────────────────────────┘
```

---

## 📊 데이터

- **학습 데이터**: `data/data/` — 1~2월 SMART CSV (Backblaze 형식)
- **시뮬레이션**: `data/data/` — 3월 데이터 (SSE 스트리밍)
- **RAG PDF**: `data/pdf/` — 제조사 매뉴얼 (NVMe, Samsung, Seagate 등)
