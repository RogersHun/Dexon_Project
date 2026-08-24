# Enterprise SSD 예지보전 & Multi-Agent 자동진단 서비스 프로세스 총정리

---

## 📌 1. 프로젝트 개요
* **프로젝트명**: SMART 시계열 분석 및 AI Multi-Agent를 활용한 Enterprise SSD 고장 예측 및 자동진단(예지보전) 서비스
* **핵심 목표**:
  1. 약 2,000만 행 규모의 SSD 텔레메트리 데이터를 활용한 **사전 고장 예측 (XGBoost)**
  2. 고장 위험 원인을 수학적으로 설명하는 **XAI (SHAP & LIME)**
  3. 1,122페이지 제조사 기술 문서를 기반으로 한 **하이브리드 RAG (BGE-M3 + BM25 + Cross-Encoder Reranker)**
  4. 5개 전문 서브에이전트가 협업하여 매뉴얼 출처를 인용하고 환각을 검증하는 **Multi-Agent Copilot (LangGraph + gpt-5.6-terra)**
  5. 3월 시계열 데이터 실시간 모니터링 및 XAI 기여도를 시각화하는 **FastAPI 웹 대시보드**

---

## 🏗️ 2. 전체 시스템 아키텍처

```
[1. 데이터 계층]
 ├── 📊 텔레메트리 시계열: Backblaze SSD 1~3월 데이터 (총 19,947,003행)
 └── 📚 RAG 기술 문서: Samsung, Seagate, NVMe 표준 규격서 (5개 문서, 1,122페이지)
                           │
                           ▼
[2. AI / ML 파이프라인]
 ├── 🧠 고장 예측: XGBoost Classifier (26개 SMART 피처 기반 고장 확률 산출)
 ├── 🎯 XAI 원인 설명: SHAP (TreeExplainer) + LIME (피처 기여도 실시간 분해)
 ├── 🔍 RAG 검색기: BGE-M3 (Dense) + Kiwi BM25 (Sparse) + BGE-Reranker-v2 (Cross-Encoder)
 └── 🤖 Multi-Agent 챗봇: gpt-5.6-terra 기반 5개 협업 에이전트 (LangGraph)
                           │
                           ▼
[3. 서비스 & 시각화 계층 (FastAPI + 웹 대시보드)]
 ├── 📊 실시간 SSD 불량 모니터링 대시보드 (SMART 시계열 + SHAP 기여도 바 차트)
 ├── 💾 개별 SSD 시리얼 정밀 XAI 진단 (시리얼 검색 & 원클릭 Copilot 질의)
 ├── ⚙️ 설정값 (모델 성능 지표 & 시스템 파이프라인 설정)
 └── 💬 SSD 진단 Copilot (매뉴얼 출처 인용 및 환각 검증 챗봇 패널)
```

---

## 📊 3. 사용된 데이터셋 상세

### A. 텔레메트리 시계열 데이터 (`dexon/data/data/*.csv`)
* **데이터 출처**: 글로벌 데이터센터 기업 Backblaze의 실제 Enterprise SSD 일별 텔레메트리 데이터 (90개 일별 CSV).
* **데이터 규모**: 1~2월 총 **19,947,003행 (약 2,000만 행)** 학습.
* **피처 엔지니어링 (총 26개 피처)**:
  * **원시 SMART 속성 13개**:
    * **핵심 고장 지표**: `smart_5_raw`(재할당 섹터 수), `smart_187_raw`(수정 불가 오류), `smart_197_raw`(대기 섹터 수), `smart_198_raw`(오프라인 수정 불가 섹터)
    * **수명 및 환경 지표**: `smart_9_raw`(가동 시간), `smart_194_raw`(온도 °C), `smart_12_raw`(전원 사이클), `smart_192_raw`(비정상 전원 종료), `smart_193_raw`(로드/언로드), `smart_188_raw`(타임아웃), `smart_199_raw`(CRC 에러), `smart_241_raw`(총 쓰기량 LBA), `smart_242_raw`(총 읽기량 LBA)
  * **7일 롤링 변화량(diff7d) 13개**: 이상 징후 급증 추세를 포착하기 위해 과거 7일간의 증가량을 파생 피처로 생성.
* **데이터 분할**:
  * **학습/검증 (Train)**: 1월 ~ 2월 데이터 (`TRAIN_MONTHS = [1, 2]`)
  * **실시간 시뮬레이션 (Inference)**: 3월 데이터 (`SIM_MONTH = 3`)

### B. RAG 도메인 기술 문서 (`dexon/data/pdf/`, 총 1,122페이지)
1. **`Samsung datasheet.pdf` (3페이지)**: 삼성 엔터프라이즈 PM9A3 NVMe SSD 스펙, 인터페이스 및 동작 환경.
2. **`Seagate_Nytro_5060_NVMe_2.5-inch_SSD_Product_Manual-208169400A.pdf` (71페이지)**: 시게이트 NVMe 제품 매뉴얼, 에러 코드 및 교체 절차.
3. **`SSD+SMART+Stats+Comparison+Table.pdf` (2페이지)**: 제조사별 SMART 속성 정의 및 임계값 비교표.
4. **`NVM-Express-Base-Specification-Revision-2.4-Ratified-2026.07.31.pdf` (870페이지)**: NVMe 국제 표준 베이스 규격서.
5. **`NVM-Express-NVM-Command-Set-Specification-Revision-1.3-Ratified-2026.07.31.pdf` (177페이지)**: NVMe 명령어 셋 표준 규격서.

---

## 🧠 4. 사용 모델 및 기술 스택 매핑

| 구분 | 사용 모델 / 기술 | 코드 파일 | 세부 역할 및 특징 |
| :--- | :--- | :--- | :--- |
| **고장 예측 ML** | **`XGBoost Classifier`**<br>(+ `RobustScaler`) | `train_model.py`<br>`predictor.py` | 26개 SMART 피처를 입력받아 **향후 7일 내 고장 위험 확률(0~100%)을 실시간 예측**.<br>• 5-Fold Stratified CV 교차 검증 `AUC-PR: 0.1284 ± 0.0162`<br>• 아티팩트: `output/failure_model.pkl` |
| **설명 가능한 AI<br>(XAI)** | **`SHAP`** (TreeExplainer)<br>+ **`LIME`** (TabularExplainer) | `predictor.py` | 고장 위험 판정 시 **어떤 SMART 지표가 고장 확률에 결정적으로 기여했는지 실시간 산출** (0.05초 싱글톤 캐시 최적화). |
| **RAG 문서 임베딩** | **`BAAI/bge-m3`**<br>(1024 Dense + Sparse Lexical) | `ingest.py`<br>`retrieval.py` | 1,122페이지 문서를 의미 단위로 분할하여 고차원 벡터로 변환 및 영구 저장 (`output/docstore.json`). |
| **RAG 형태소 검색** | **`Kiwi 형태소 분석기`**<br>+ **`BM25Okapi`** | `retrieval.py` | 한국어 및 전문 기술용어(예: `smart_5`, `Reallocated Sector`)를 정확히 매칭하는 키워드 기반 희소 검색. |
| **RAG 앙상블 융합** | **`QueryFusionRetriever`**<br>(RRF, Reciprocal Rank Fusion) | `retrieval.py` | BGE-M3 밀집 벡터 검색 결과와 Kiwi BM25 검색 결과를 상호 순위 융합. |
| **RAG 리랭커** | **`BAAI/bge-reranker-v2-m3`**<br>(Cross-Encoder) | `retrieval.py` | 상위 검색 후보들을 질의와의 문맥 유사도로 정밀 재순위화 (`AutoModelForSequenceClassification`). |
| **문서 OCR 비전** | **`gpt-5.6-terra`** (Vision) | `ingest.py` | PDF 내 표, 도표, 차트 이미지를 시각적으로 판독하여 마크다운 구조로 전사. |
| **Multi-Agent 챗봇** | **`gpt-5.6-terra`** (LLM)<br>+ **`LangGraph StateGraph`** | `agents.py`<br>`graph.py` | 5개 전문 서브에이전트가 협업하여 **SMART 수치 분석 + 매뉴얼 근거 검색 + 조치 가이드 작성 + 환각 검증** 수행. |
| **백엔드 서버** | **`FastAPI` + `Uvicorn`** | `api.py` | SSE 실시간 스트리밍 모니터링, 단일 드라이브 예측, 챗봇 대화 엔드포인트 제공. |

---

## 🤖 5. Multi-Agent 협업 워크플로우

사용자가 챗봇에 질문(예: *"CRITICAL_SSD_999 드라이브 SMART 5번 수치 급증 상태 진단 및 조치 방법 알려줘"*)을 보내면 5개의 서브에이전트가 순차 협업합니다:

```
[사용자 질문 입력]
        │
        ▼
1. 🧭 Coordinator (의도 분류 에이전트)
   └── 질문 의도(SMART 분석 / 매뉴얼 검색 / 일반) 파악 및 시리얼 번호 자동 추출
        │
        ▼
2. 📊 Analyst (SMART 수치 분석 에이전트)
   └── XGBoost 고장 확률 산출 + SHAP/LIME 피처 기여도 해석 ("smart_5_raw +650 급증으로 위험")
        │
        ▼
3. 🔍 RAGSeeker (매뉴얼 검색 에이전트)
   └── 1,122페이지 Vector DB에서 해당 오류의 제조사(Samsung/Seagate) 교체 매뉴얼 검색
        │
        ▼
4. 📋 Supervisor (종합 조치 가이드 작성 에이전트)
   └── SMART 원인 분석과 매뉴얼 검색 결과를 결합하여 정확한 출처(파일명, 페이지)를 명시한 단계별 조치 가이드 작성
        │
        ▼
5. 🛡️ Verifier (환각 검증 에이전트)
   └── 작성된 답변이 검색된 원본 문서에 근거하는지 사실 확인(Fact-checking) 후 최종 답변 승인
        │
        ▼
[최종 검증 완료 답변 + 에이전트 실행 Trace 출력]
```

---

## 🖥️ 6. 웹 대시보드 화면 구성 및 시각화 방식

브라우저(`http://localhost:8000/`) 접속 시 3개의 메인 탭과 우측 챗봇 패널로 구성됩니다.

### 1. 📊 실시간 SSD 불량 모니터링 대시보드 탭
* **KPI 카드 4종**: 모니터링 대상 SSD 대수, 실시간 종합 고장 확률(%), 위험 상태 SSD 대수, 최대 기여 지표.
* **📈 SMART 시계열 추이 라인 차트**:
  * 실시간 텔레메트리 데이터를 동적으로 플롯.
  * **지표 그룹 드롭다운**으로 26개 지표를 목적별로 전환:
    * `핵심 고장 지표` (5, 197, 187)
    * `온도 & 사용시간` (9, 194, 12)
    * `읽기/쓰기량 수명` (241, 242)
    * `7일 롤링 변화량` (5·197·187 diff7d)
* **🎯 SSD 별 고장 원인요인 (XAI SHAP Feature Importance) 수평 바 차트**:
  * 고장 위험이 감지되었을 때 **어떤 지표가 위험도를 몇 %p 끌어올렸는지(빨간색/주황색 바)** 실시간 시각화.
* **실시간 텔레메트리 로그 박스**: 날짜/시리얼별 텔레메트리 수신 로그 및 위험 SSD 발생 시 붉은색 경고 출력.

### 2. 💾 드라이브 탭 (개별 SSD 정밀 진단)
* **시리얼 검색창**: 특정 시리얼(예: `CRITICAL_SSD_999`) 입력 시 0.05초 만에 **고장 확률 및 SHAP 상위 5개 지표 기여도 순위 카드** 출력.
* **주요 SSD 상태 모니터링 테이블**: 현재 위험/정상 상태 드라이브 목록 및 **'Copilot 질의'** 원클릭 버튼.

### 3. ⚙️ 설정값 탭 (ML 모델 지표 & 시스템 설정 통합)
* **ML 학습 성과 지표**: 학습 데이터 규모(19,947,003행), 5-Fold CV AUC-PR(0.1284), 26개 피처 구성.
* **파이프라인 설정값**: LLM(`gpt-5.6-terra`), 임베딩(`bge-m3`), 리랭커(`bge-reranker-v2-m3`), 위험 판정 임계값(`≥ 50%`).

### 4. 🤖 우측 SSD 진단 Copilot (대화형 챗봇 패널)
* 위험 감지 시 사용자 질문 없이도 **자동으로 위험 알림 브리핑**.
* 질문 시 **5개 에이전트 협업 로딩 상태** ➔ **제조사 매뉴얼 출처(파일명, 페이지 번호)가 포함된 단계별 조치 가이드 답변** ➔ **에이전트 실행 경로(`Agent Trace`)** 시각화.

---

## 📁 7. 주요 파일 및 디렉토리 구조

```
dexon/
├── code/
│   ├── config.py                 # 전역 경로, 모델명(gpt-5.6-terra), 26개 SMART 컬럼 설정
│   ├── feature_engineering.py    # 1~2월 CSV 로드, 클리닝, diff7d 피처 엔지니어링
│   ├── train_model.py            # XGBoost 학습, 5-Fold CV, RobustScaler 저장
│   ├── predictor.py              # 고장 확률 및 SHAP/LIME XAI 추론 엔진 (0.05s 캐시)
│   ├── ingest.py                 # 5개 PDF (1,122p) BGE-M3 임베딩 인덱스 생성
│   ├── retrieval.py              # BGE-M3 + Kiwi BM25 + BGE Reranker 하이브리드 검색기
│   ├── state.py                  # LangGraph DiagnosisState 및 Pydantic 출력 스키마
│   ├── agents.py                 # Coordinator, Analyst, RAGSeeker, Supervisor, Verifier 노드
│   ├── graph.py                  # LangGraph StateGraph 및 MemorySaver 조립
│   ├── api.py                    # FastAPI SSE 스트리밍 + 챗봇 백엔드 서버
│   ├── 예시_대시보드.html          # 실시간 모니터링, XAI 바 차트, Copilot 연동 웹 UI
│   └── requirements.txt          # 전체 의존성 라이브러리 목록
├── data/
│   ├── data/                     # 90개 일별 SMART 텔레메트리 CSV 파일
│   └── pdf/                      # 5개 제조사 및 NVMe 표준 매뉴얼 PDF (1,122p)
└── output/
    ├── failure_model.pkl         # 학습 완료된 XGBoost 모델
    ├── scaler.pkl                # 학습 완료된 RobustScaler
    ├── docstore.json             # 1,122p PDF 텍스트 노드 스토어
    └── default__vector_store.json# BGE-M3 1024차원 벡터 스토어
```

---

## 🚀 8. 실행 방법

```bash
# 1. 가상환경 활성화
conda activate dexon

# 2. 코드 폴더 이동
cd "/Users/rogershun/Library/Mobile Documents/com~apple~CloudDocs/Desktop/RH/Projects/yeardream/dexon/code"

# 3. 서버 실행
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```
* **대시보드 접속**: [http://localhost:8000/](http://localhost:8000/)
* **Swagger API 문서**: [http://localhost:8000/docs](http://localhost:8000/docs)
