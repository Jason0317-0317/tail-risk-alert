"""把尾部機率換成台指期空單比例，並模擬對沖效果。"""

import numpy as np
import pandas as pd

BETA_DAYS = 126


def hedge_fraction(multiple, full_multiple: float):
    """機率在平常水準以下為 0，線性增加，到 full_multiple 倍時為 1（完全對沖）。"""
    return np.clip((multiple - 1) / (full_multiple - 1), 0, 1)


def weekly_beta(basket: pd.Series, index: pd.Series) -> pd.Series:
    returns = pd.DataFrame({"b": basket.pct_change(), "m": index.pct_change()}).dropna()
    beta = returns["b"].rolling(BETA_DAYS).cov(returns["m"]) / returns["m"].rolling(BETA_DAYS).var()
    return beta.resample("W-FRI").last().dropna()


def contracts(value: float, ratio: float, index_level: float, multiplier: float) -> int:
    return round(value * ratio / (index_level * multiplier))


def hedge_pnl(ratio, previous, gap, intraweek, cost, carry):
    """訊號在週末產生、下週第一個開盤才成交，所以跳空由舊部位承擔。"""
    return (
        -previous * gap
        - ratio * intraweek * (1 + gap)
        - cost * abs(ratio - previous)
        - carry / 52 * ratio
    )


def index_moves(index_prices) -> pd.DataFrame:
    """大盤每週的跳空（上週收盤到本週第一個開盤）與開盤後的漲跌。"""
    close = index_prices["Close"].resample("W-FRI").last().dropna()
    opening = index_prices["Open"].resample("W-FRI").first().dropna()
    return pd.DataFrame({"gap": opening / close.shift(1) - 1, "intraweek": close / opening - 1})


def simulate(forecasts, basket, index_prices, full_multiple, cost_bps, carry) -> pd.DataFrame:
    """forecasts 是各模型的樣本外預測，第一個是現行模型。

    回傳每週報酬：不對沖、各模型對沖，以及對沖量和現行模型相同的兩個簡單基準。
    """
    forecasts = {name: oos.set_index("week") for name, oos in forecasts.items()}
    main, oos = next(iter(forecasts.items()))
    last_week = oos["label_week"].max()  # 之後的一週還沒結束
    moves = index_moves(index_prices)
    beta = weekly_beta(basket, index_prices["Close"])

    signals = pd.DataFrame(
        {
            name: hedge_fraction(rows["probability"] / rows["base_rate"], full_multiple)
            for name, rows in forecasts.items()
        }
    )
    rank = oos["vol_vs_normal"].expanding(52).rank(pct=True).fillna(0)
    signals["volatility"] = (rank >= 1 - signals[main].mean()).astype(float)
    signals["constant"] = 1.0
    ratios = signals.mul(beta.reindex(signals.index), axis=0)
    ratios = ratios.reindex(moves.loc[signals.index[0] : last_week].index).shift(1).iloc[1:].fillna(0)
    # 基準調整到與現行模型相同的平均對沖量，比較的才是時機而不是規模
    for name in ("volatility", "constant"):
        average = ratios[name].mean()
        ratios[name] *= ratios[main].mean() / average if average else 0

    weekly = basket.resample("W-FRI").last().dropna().pct_change()
    result = pd.DataFrame({"none": weekly.reindex(ratios.index)})
    moves = moves.reindex(ratios.index)
    for name in ratios:
        result[name] = result["none"] + hedge_pnl(
            ratios[name], ratios[name].shift(1).fillna(0), moves["gap"], moves["intraweek"],
            cost_bps / 10_000, carry,
        )
    return result.dropna()


def performance(returns: pd.DataFrame, quantile: float) -> pd.DataFrame:
    equity = (1 + returns).cumprod()
    return pd.DataFrame(
        {
            "sharpe": returns.mean() / returns.std() * np.sqrt(52),
            "annual_return": equity.iloc[-1] ** (52 / len(returns)) - 1,
            "tail_mean": returns.apply(lambda r: r[r <= r.quantile(quantile)].mean()),
            "worst_week": returns.min(),
            # 從期初淨值 1 開始計算高點
            "max_drawdown": (equity / equity.cummax().clip(lower=1) - 1).min(),
        }
    )
