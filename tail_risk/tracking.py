"""新舊模型的實際追蹤：每週先記下預測，隔週再補上大盤真正的結果。

預測一旦記下就不再更改，所以這份紀錄沒有回測「事後挑選」的問題。
"""

from pathlib import Path

import pandas as pd

from .hedge import hedge_pnl, index_moves

MODELS = ("current", "new")
COLUMNS = [
    "week",  # 做出預測的那一週（週五）
    "current_probability", "current_ratio", "new_probability", "new_ratio",
    "threshold",
    "none", "current", "new",  # 下一週大盤的實際報酬：不對沖、現行模型對沖、新模型對沖
]


def empty() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS).astype({"week": "datetime64[ns]"})


def load(path: str) -> pd.DataFrame:
    if not Path(path).exists():
        return empty()
    return pd.read_csv(path, parse_dates=["week"])


def save(log: pd.DataFrame, path: str) -> None:
    log.to_csv(path, index=False, lineterminator="\n", float_format="%.6g")


def record(log: pd.DataFrame, signal, now: pd.Timestamp) -> pd.DataFrame:
    """記下本週的預測。同一週只記第一次；下一週開盤後才產生的不算預測，不記。"""
    if (log["week"] == signal.week).any() or now >= signal.week + pd.Timedelta(days=3):
        return log
    row = {"week": signal.week, "threshold": signal.threshold}
    for name, forecast in signal.forecasts.items():
        row[f"{name}_probability"] = forecast.probability
        row[f"{name}_ratio"] = forecast.fraction
    added = pd.DataFrame([row]).reindex(columns=COLUMNS)
    return added if log.empty else pd.concat([log, added], ignore_index=True)


def settle(log: pd.DataFrame, index_prices: pd.DataFrame, last_week, cost_bps, carry) -> pd.DataFrame:
    """用真實行情補上已經結束的那一週。last_week 是最近一個完整的交易週。"""
    log = log.copy()
    moves = index_moves(index_prices)[:last_week]
    for i, row in log[log["none"].isna()].iterrows():
        later = moves.index[moves.index > row["week"]]  # 整週休市時順延到下一個交易週
        if later.empty:
            continue
        gap, intraweek = moves.loc[later[0], ["gap", "intraweek"]]
        actual = (1 + gap) * (1 + intraweek) - 1
        log.loc[i, "none"] = actual
        for name in MODELS:
            before = log[f"{name}_ratio"].shift(1).fillna(0)[i]
            log.loc[i, name] = actual + hedge_pnl(
                row[f"{name}_ratio"], before, gap, intraweek, cost_bps / 10_000, carry
            )
    return log
