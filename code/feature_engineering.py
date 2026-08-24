# feature_engineering.py
# SMART 시계열 데이터 전처리 + 피처 엔지니어링
import glob
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

from config import (
    DATA_DIR, FAILURE_HORIZON_DAYS, ROLLING_WINDOW_DAYS,
    SMART_FEATURE_COLS, TRAIN_MONTHS, SIM_MONTH,
)


def _load_csvs(months: list) -> pd.DataFrame:
    frames = []
    for month in months:
        pattern = str(DATA_DIR / f"*-{month:02d}-*.csv")
        files = sorted(glob.glob(pattern))
        if not files:
            pattern = str(DATA_DIR / "**" / f"*-{month:02d}-*.csv")
            files = sorted(glob.glob(pattern, recursive=True))
        for f in files:
            frames.append(pd.read_csv(f, low_memory=False))
    if not frames:
        raise FileNotFoundError(f"month={months}에 해당하는 CSV가 없습니다: {DATA_DIR}")
    df = pd.concat(frames, ignore_index=True)
    print(f"[load] {len(df):,}행 로드 완료 (month={months})")
    return df


def _select_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    required = ["date", "serial_number", "failure"] + SMART_FEATURE_COLS
    for c in required:
        if c not in df.columns:
            df[c] = 0
    df = df[required].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["serial_number", "date"]).reset_index(drop=True)
    df[SMART_FEATURE_COLS] = df[SMART_FEATURE_COLS].fillna(0).clip(lower=0)
    return df


def _make_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    diff_cols = [f"{c}_diff{ROLLING_WINDOW_DAYS}d" for c in SMART_FEATURE_COLS]
    diffs = df.groupby("serial_number", sort=False)[SMART_FEATURE_COLS].diff(periods=ROLLING_WINDOW_DAYS).fillna(0)
    diffs.columns = diff_cols
    return pd.concat([df, diffs], axis=1)


def _make_failure_label(df: pd.DataFrame) -> pd.DataFrame:
    failed = df[df["failure"] == 1].groupby("serial_number")["date"].min().rename("failure_date")
    df = df.merge(failed, on="serial_number", how="left")
    horizon = pd.Timedelta(days=FAILURE_HORIZON_DAYS)
    df["label"] = (
        df["failure_date"].notna()
        & (df["failure_date"] - df["date"]).between(pd.Timedelta(0), horizon)
    ).astype(int)
    return df.drop(columns=["failure_date"])


def get_feature_cols() -> list:
    return SMART_FEATURE_COLS + [f"{c}_diff{ROLLING_WINDOW_DAYS}d" for c in SMART_FEATURE_COLS]


def build_train_data() -> Tuple:
    df = _load_csvs(TRAIN_MONTHS)
    df = _select_and_clean(df)
    df = _make_rolling_features(df)
    df = _make_failure_label(df)
    X = df[get_feature_cols()]
    y = df["label"]
    print(f"[feature] 학습 데이터: {X.shape}, 양성 비율={y.mean():.4f}")
    return X, y


def build_sim_data() -> pd.DataFrame:
    df = _load_csvs([SIM_MONTH])
    df = _select_and_clean(df)
    df = _make_rolling_features(df)
    return df
