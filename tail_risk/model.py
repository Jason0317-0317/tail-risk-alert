import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES

BASKET = "BASKET"
MIN_EVENTS = 20


def make_model():
    # 組合本身的尾部事件只有數十次，所以把 30 檔個股與大盤的歷史一起拿來訓練，
    # 並用強正則化的簡單模型避免過度擬合。隨機森林在樣本外沒有比較好。
    # 不使用 class_weight，讓輸出維持真實機率的尺度。
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=20, max_iter=1000))


def fit(rows: pd.DataFrame):
    if rows["target"].sum() < MIN_EVENTS:
        raise ValueError(f"訓練資料中的尾部事件不足 {MIN_EVENTS} 次，無法訓練")
    return make_model().fit(rows[FEATURES], rows["target"])


def predict_week(panel: pd.DataFrame, week: pd.Timestamp) -> pd.Series:
    """站在 week 週末、只用當時已知結果的資料訓練，預測組合下一週。"""
    train = panel[panel["label_week"] <= week]
    row = panel[(panel["ticker"] == BASKET) & (panel["week"] == week)]
    result = row.iloc[0].copy()
    result["probability"] = fit(train).predict_proba(row[FEATURES])[0, 1]
    result["base_rate"] = train["target"].mean()
    return result


def walk_forward(
    panel: pd.DataFrame, initial_weeks: int = 260, step_weeks: int = 26
) -> pd.DataFrame:
    """組合的樣本外預測：逐步往前推，每次只用當時已經知道結果的資料訓練。"""
    labelled = panel.dropna(subset=["target"])
    basket = labelled[labelled["ticker"] == BASKET]
    weeks = np.sort(labelled["week"].unique())
    results = []
    for start in range(initial_weeks, len(weeks), step_weeks):
        block = weeks[start : start + step_weeks]
        train = labelled[labelled["label_week"] <= block[0]]
        test = basket[basket["week"].isin(block)].copy()
        if test.empty or train["target"].sum() < MIN_EVENTS:
            continue
        test["probability"] = fit(train).predict_proba(test[FEATURES])[:, 1]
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
