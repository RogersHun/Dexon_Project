# dexon 프로젝트 전역 설정
# SSD 고장 예측 + Multi-Agent RAG 챗봇에 필요한 모든 설정값을 한 곳에서 관리한다.

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────
# 경로 설정
# ──────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # dexon/
DATA_DIR     = PROJECT_ROOT / "data" / "data"          # CSV 데이터 폴더
PDF_DIR      = PROJECT_ROOT / "data" / "pdf"           # RAG용 제조사 매뉴얼 PDF 폴더
OUTPUT_DIR   = os.getenv("OUTPUT_DIR") or str(PROJECT_ROOT / "output")  # 임베딩 인덱스 저장 경로

# ──────────────────────────────────────────
# API 키 / 엔드포인트
# ──────────────────────────────────────────
OPENAI_API_KEY  = os.getenv("OPENAI_API_KEY")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")   # 프록시 게이트웨이 사용 시 설정, 없으면 None

# ──────────────────────────────────────────
# 모델 설정
# ──────────────────────────────────────────
VISION_MODEL     = os.getenv("VISION_MODEL", "gpt-4o-mini")       # PDF 페이지 OCR / 비전 해석 모델
CHAT_MODEL       = os.getenv("CHAT_MODEL", "gpt-4o-mini")         # Multi-Agent 대화 모델
EMBEDDING_MODEL  = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")    # 로컬 BGE-M3 임베딩 모델
RERANK_MODEL     = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-v2-m3")  # Cross-encoder 리랭커

# ──────────────────────────────────────────
# ML 모델 (고장 예측)
# ──────────────────────────────────────────
ML_MODEL_PATH    = os.getenv("ML_MODEL_PATH", str(PROJECT_ROOT / "output" / "failure_model.pkl"))
SCALER_PATH      = os.getenv("SCALER_PATH",   str(PROJECT_ROOT / "output" / "scaler.pkl"))

# 학습 데이터: 1~2월 / 시뮬레이션 데이터: 3월
TRAIN_MONTHS     = [1, 2]
SIM_MONTH        = 3
FAILURE_HORIZON_DAYS = 7   # "향후 N일 내 고장 가능성" 이진 분류 타깃 생성 기준

# ──────────────────────────────────────────
# SMART 특징 컬럼 (XGBoost 입력)
# 실제 Backblaze 데이터 컬럼 기반으로 설정됨 (197컬럼 확인 완료)
# ──────────────────────────────────────────
SMART_FEATURE_COLS = [
    "smart_5_raw",   # Reallocated Sectors Count     ★ 고장 예측 핵심
    "smart_9_raw",   # Power-On Hours                (드라이브 누적 사용 시간)
    "smart_12_raw",  # Power Cycle Count             (전원 on/off 횟수)
    "smart_187_raw", # Reported Uncorrectable Errors ★ 고장 예측 핵심
    "smart_188_raw", # Command Timeout               (명령 타임아웃 횟수)
    "smart_192_raw", # Power-Off Retract Count       (비정상 전원 종료 횟수)
    "smart_193_raw", # Load/Unload Cycle Count       (헤드 로드/언로드 횟수)
    "smart_194_raw", # Temperature                   (드라이브 온도 °C)
    "smart_197_raw", # Current Pending Sector Count  ★ 고장 예측 핵심
    "smart_198_raw", # Offline Uncorrectable         ★ 고장 예측 핵심
    "smart_199_raw", # UltraDMA CRC Error Count      (인터페이스 오류)
    "smart_241_raw", # Total LBAs Written            (총 쓰기량, 수명 소모)
    "smart_242_raw", # Total LBAs Read               (총 읽기량)
]
ROLLING_WINDOW_DAYS = 7   # 최근 N일 변화량 피처 생성에 사용

# ──────────────────────────────────────────
# RAG / 검색 설정
# ──────────────────────────────────────────
CHUNK_SIZE         = 700
CHUNK_OVERLAP      = 70
PDF_IMAGE_DPI      = 200
MIN_EXTRACTABLE_TEXT_LENGTH = 30
MIN_IMAGE_AREA_RATIO        = 0.05

CANDIDATE_TOP_K    = 20
RERANK_TOP_K       = 5
PERSIST_EVERY_N_PAGES = 1

# ──────────────────────────────────────────
# 장치 설정 (임베딩 / 리랭커)
# ──────────────────────────────────────────
_env_device = os.getenv("DEVICE")
if _env_device:
    DEVICE = _env_device
else:
    try:
        import torch
        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        DEVICE = "cpu"

# ──────────────────────────────────────────
# Multi-Agent 설정
# ──────────────────────────────────────────
AGENT_RECURSION_LIMIT = 10
REACT_BUDGET          = 5
REASONING_EFFORT      = "minimal"

# ──────────────────────────────────────────
# FastAPI / 대시보드 설정
# ──────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
SIM_INTERVAL_SECONDS = int(os.getenv("SIM_INTERVAL_SECONDS", "5"))
