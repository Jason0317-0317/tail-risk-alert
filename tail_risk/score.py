"""模型評分：只用樣本外預測，看模型分不分得出隔週會不會大跌。"""

import numpy as np
import pandas as pd

from .hedge import hedge_fraction

LEVELS = ("不對沖", "空單不到一半", "空單過半")


def ranking_score(target, prediction, samples: int = 2000) -> tuple[float, float, float]:
    """AUC 與約略的 95% 誤差範圍。

    AUC 是隨機挑一個大跌週和一個平常週，大跌週的預測比較高的機率：亂猜 0.5，完美 1。
    誤差範圍用重複抽樣估計，亂數種子固定，同樣的資料每次結果相同。
    """
    target, prediction = np.asarray(target, dtype=bool), np.asarray(prediction, dtype=float)
    fell, calm = prediction[target], prediction[~target]
    if not len(fell) or not len(calm):
        return np.nan, np.nan, np.nan
    wins = (fell[:, None] > calm) + 0.5 * (fell[:, None] == calm)
    random = np.random.default_rng(0)
    rows, columns = (random.multinomial(n, np.full(n, 1 / n), samples) / n for n in wins.shape)
    low, high = np.percentile(((rows @ wins) * columns).sum(axis=1), [2.5, 97.5])
    return wins.mean(), low, high


def evaluate(oos: pd.DataFrame, full_multiple: float) -> dict:
    """oos 是 model.walk_forward 的結果；levels 每列是一種建議空單，後面接著隔週的結果。"""
    fell = oos["target"].astype(bool)
    hedge = pd.Series(hedge_fraction(oos["probability"] / oos["base_rate"], full_multiple), oos.index)
    level = pd.cut(hedge, [-1, 0, 0.5, 1], labels=LEVELS)
    groups = pd.DataFrame({"fell": fell, "predicted": oos["probability"]}).groupby(level, observed=False)
    return {
        "observations": len(oos),
        "events": int(fell.sum()),
        "auc": ranking_score(fell, oos["probability"]),
        "auc_vol_only": ranking_score(fell, oos["vol_vs_normal"]),
        "caught": int((hedge[fell] > 0).sum()),  # 大跌前已經有空單的次數
        "hedge_fell": hedge[fell].mean(),
        "hedge_calm": hedge[~fell].mean(),
        "levels": groups.agg(
            weeks=("fell", "size"), falls=("fell", "sum"), actual=("fell", "mean"), predicted=("predicted", "mean")
        ),
    }
