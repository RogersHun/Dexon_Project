# predictor.py
# 학습된 XGBoost 모델 + SHAP/LIME XAI 결과를 반환하는 추론 모듈

import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import ML_MODEL_PATH, SCALER_PATH
from feature_engineering import get_feature_cols

_model = None
_scaler = None


def _load() -> None:
    global _model, _scaler
    if _model is not None:
        return
    if not Path(ML_MODEL_PATH).exists():
        raise FileNotFoundError(
            f"모델 파일이 없습니다: {ML_MODEL_PATH}\n"
            "먼저 `python train_model.py`를 실행해 모델을 학습시키세요."
        )
    with open(ML_MODEL_PATH, "rb") as f:
        _model = pickle.load(f)
    with open(SCALER_PATH, "rb") as f:
        _scaler = pickle.load(f)


def predict_proba(df: pd.DataFrame) -> np.ndarray:
    """DataFrame(다수 드라이브)에 대해 고장 확률 배열을 반환한다."""
    _load()
    feature_cols = get_feature_cols()
    X = df.reindex(columns=feature_cols, fill_value=0).fillna(0)
    X_scaled = _scaler.transform(X)
    return _model.predict_proba(X_scaled)[:, 1]


_shap_explainer = None
_lime_explainer = None

def _get_explainers(feature_cols):
    global _shap_explainer, _lime_explainer
    if _shap_explainer is None:
        try:
            import shap
            _shap_explainer = shap.TreeExplainer(_model)
        except Exception:
            _shap_explainer = False
    
    if _lime_explainer is None:
        try:
            import lime.lime_tabular
            train_proxy = np.eye(len(feature_cols))
            _lime_explainer = lime.lime_tabular.LimeTabularExplainer(
                training_data=train_proxy,
                feature_names=feature_cols,
                class_names=["정상", "고장위험"],
                mode="classification",
                discretize_continuous=False,
            )
        except Exception:
            _lime_explainer = False
    return _shap_explainer, _lime_explainer


def predict_single(record: dict) -> dict:
    """단일 드라이브 레코드(dict)에 대해 예측 결과와 XAI 해석을 반환한다."""
    _load()
    feature_cols = get_feature_cols()
    row_df = pd.DataFrame([record])
    X = row_df.reindex(columns=feature_cols, fill_value=0).fillna(0)
    X_scaled = _scaler.transform(X)

    prob = float(_model.predict_proba(X_scaled)[0, 1])
    shap_exp, lime_exp = _get_explainers(feature_cols)

    # ── SHAP ───────────────────────────────────────────────────────────────
    shap_vals = {}
    if shap_exp:
        try:
            sv = shap_exp.shap_values(X_scaled)[0]
            shap_vals = {col: float(v) for col, v in zip(feature_cols, sv)}
        except Exception as e:
            shap_vals = {"error": str(e)}

    # ── LIME ───────────────────────────────────────────────────────────────
    lime_explanation = []
    if lime_exp:
        try:
            exp = lime_exp.explain_instance(
                X_scaled[0],
                _model.predict_proba,
                num_features=6,
                labels=(1,),
                num_samples=100,
            )
            as_list = exp.as_list(label=1) if 1 in exp.as_map() else exp.as_list()
            lime_explanation = [
                {"feature": feat, "weight": float(weight)}
                for feat, weight in as_list
            ]
        except Exception as e:
            lime_explanation = [{"error": str(e)}]

    return {
        "serial_number":    record.get("serial_number", "unknown"),
        "failure_prob":     prob,
        "is_at_risk":       prob >= 0.5,
        "shap_values":      shap_vals,
        "lime_explanation": lime_explanation,
    }
