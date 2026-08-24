# train_model.py
# XGBoost 기반 SSD 고장 이진 분류 모델 학습 + 저장
#
# 사용법:
#   python train_model.py
#   python train_model.py --tune   # Optuna 하이퍼파라미터 튜닝 포함

import argparse
import pickle
from pathlib import Path

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from config import ML_MODEL_PATH, SCALER_PATH
from feature_engineering import build_train_data


def train(tune: bool = False) -> None:
    X, y = build_train_data()

    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    if tune:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def objective(trial):
            params = {
                "n_estimators":     trial.suggest_int("n_estimators", 100, 500),
                "max_depth":        trial.suggest_int("max_depth", 3, 8),
                "learning_rate":    trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
                "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "scale_pos_weight": (y == 0).sum() / max((y == 1).sum(), 1),
                "eval_metric": "aucpr",
                "use_label_encoder": False,
                "random_state": 42,
                "n_jobs": -1,
            }
            clf = XGBClassifier(**params)
            scores = cross_val_score(
                clf, X_scaled, y,
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                scoring="average_precision",
                n_jobs=-1,
            )
            return scores.mean()

        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=50, show_progress_bar=True)
        best_params = study.best_params
        print(f"[tune] 최적 파라미터: {best_params}")
    else:
        best_params = {
            "n_estimators": 300,
            "max_depth": 5,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "scale_pos_weight": (y == 0).sum() / max((y == 1).sum(), 1),
        }

    model = XGBClassifier(
        **best_params,
        eval_metric="aucpr",
        use_label_encoder=False,
        random_state=42,
        n_jobs=-1,
    )

    cv_scores = cross_val_score(
        model, X_scaled, y,
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        scoring="average_precision",
        n_jobs=-1,
    )
    print(f"[CV] Average Precision: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    model.fit(X_scaled, y)

    Path(ML_MODEL_PATH).parent.mkdir(parents=True, exist_ok=True)
    with open(ML_MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    print(f"[save] 모델 → {ML_MODEL_PATH}")
    print(f"[save] 스케일러 → {SCALER_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune", action="store_true", help="Optuna 하이퍼파라미터 튜닝")
    args = parser.parse_args()
    train(tune=args.tune)
