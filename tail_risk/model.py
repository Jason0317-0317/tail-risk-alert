from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES

MARKET = "MARKET"  # 加權指數，預測與對沖的對象
MIN_EVENTS = 20


class Model(NamedTuple):
    make: Callable
    features: list[str]


def _logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=20, max_iter=1000))


def _boosting():
    # 很淺的樹加上大葉節點，避免過度擬合。關掉提早停止，因為它會隨機抽樣，
    # 換一個亂數種子，回測的夏普值就會差 0.1 以上。
    return HistGradientBoostingClassifier(
        max_depth=2, learning_rate=0.05, max_iter=80, min_samples_leaf=400,
        l2_regularization=50, early_stopping=False,
    )


# 大盤本身的尾部事件只有數十次，所以兩個模型都把 30 檔個股的歷史一起拿來訓練。
# 都不使用 class_weight，讓輸出維持真實機率的尺度。
CURRENT = Model(_logistic, FEATURES)


def new_model(market_columns) -> Model:
    return Model(_boosting, [*FEATURES, *market_columns])


def fit(rows: pd.DataFrame, model: Model = CURRENT):
    if rows["target"].sum() < MIN_EVENTS:
        raise ValueError(f"訓練資料中的尾部事件不足 {MIN_EVENTS} 次，無法訓練")
    return model.make().fit(rows[model.features], rows["target"])


def predict_week(panel: pd.DataFrame, week: pd.Timestamp, model: Model = CURRENT) -> pd.Series:
    """站在 week 週末、只用當時已知結果的資料訓練，預測大盤下一週。"""
    train = panel[panel["label_week"] <= week]
    row = panel[(panel["ticker"] == MARKET) & (panel["week"] == week)]
    result = row.iloc[0].copy()
    result["probability"] = fit(train, model).predict_proba(row[model.features])[0, 1]
    result["base_rate"] = train["target"].mean()
    return result


def walk_forward(
    panel: pd.DataFrame, model: Model = CURRENT, initial_weeks: int = 260, step_weeks: int = 26
) -> pd.DataFrame:
    """大盤的樣本外預測：逐步往前推，每次只用當時已經知道結果的資料訓練。"""
    labelled = panel.dropna(subset=["target"])
    market = labelled[labelled["ticker"] == MARKET]
    weeks = np.sort(labelled["week"].unique())
    results = []
    for start in range(initial_weeks, len(weeks), step_weeks):
        block = weeks[start : start + step_weeks]
        train = labelled[labelled["label_week"] <= block[0]]
        test = market[market["week"].isin(block)].copy()
        if test.empty or train["target"].sum() < MIN_EVENTS:
            continue
        test["probability"] = fit(train, model).predict_proba(test[model.features])[:, 1]
        test["base_rate"] = train["target"].mean()
        results.append(test)
    if not results:
        raise ValueError("歷史資料不足，無法進行樣本外驗證")
    return pd.concat(results, ignore_index=True)


def evaluate(oos: pd.DataFrame) -> dict[str, float]:
    y = oos["target"]
    both = y.nunique() == 2
    return {
        "observations": len(oos),
        "events": int(y.sum()),
        "auc": roc_auc_score(y, oos["probability"]) if both else np.nan,
        "auc_vol_only": roc_auc_score(y, oos["vol_vs_normal"]) if both else np.nan,
        "brier_skill": 1
        - brier_score_loss(y, oos["probability"]) / brier_score_loss(y, oos["base_rate"]),
    }
