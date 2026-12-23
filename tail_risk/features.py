import numpy as np
import pandas as pd

FEATURES = [
    "vol_vs_normal",   # 近一月波動 / 長期波動
    "vol_accel",       # 近一週波動 / 近一月波動
    "return_z",        # 本週報酬（以長期週波動標準化）
    "momentum_13w",    # 近一季報酬（標準化）
    "drawdown_52w",    # 距離一年高點的跌幅（標準化）
    "ma200_gap",       # 距離 200 日均線（標準化）
    "log_vix",
    "vix_change",      # VIX 週變化
]


# 新模型另外使用的國際市場資料，全部來自 Yahoo
MARKET_TICKERS = [
    "^VIX", "^VIX3M", "^VVIX", "^SKEW", "^MOVE", "HYG", "IEF", "LQD", "^TNX", "^IRX",
    "^SOX", "^GSPC", "TSM", "2330.TW", "^KS11", "EEM",
    "TWD=X", "KRW=X", "DX-Y.NYB", "JPY=X", "HG=F", "GLD",
]
MAX_MARKET_AGE = 14  # 天；韓股連假可能超過一週


def market_features(closes: dict[str, pd.Series], as_of: pd.Timestamp) -> pd.DataFrame:
    """每週一列的國際市場特徵：波動率與信用、半導體與亞股、匯率與商品。"""
    old = [t for t in MARKET_TICKERS if (as_of - closes[t].index[-1]).days > MAX_MARKET_AGE]
    if old:
        raise ValueError(f"國際市場資料過舊：{'、'.join(old)}")

    def weekly(series):
        return series.resample("W-FRI").last().ffill()

    level = {ticker: weekly(closes[ticker]) for ticker in MARKET_TICKERS}

    def change(ticker, weeks=1):
        return np.log(level[ticker]).diff(weeks)

    sox = closes["^SOX"]
    frame = pd.DataFrame(
        {
            "vix_term": np.log(level["^VIX3M"] / level["^VIX"]),
            "vvix": np.log(level["^VVIX"]),
            "skew": level["^SKEW"],
            "move": np.log(level["^MOVE"]),
            "move_1w": change("^MOVE"),
            "high_yield_4w": change("HYG", 4) - change("IEF", 4),
            "high_yield_1w": change("HYG") - change("IEF"),
            "corporate_4w": change("LQD", 4) - change("IEF", 4),
            "yield_curve": level["^TNX"] - level["^IRX"],
            "sox_1w": change("^SOX"),
            "sox_4w": change("^SOX", 4),
            "sox_vol": np.log(weekly(np.log(sox).diff().rolling(21).std())),
            "sox_ma40w": np.log(level["^SOX"] / level["^SOX"].rolling(40).mean()),
            "sp500_1w": change("^GSPC"),
            "tsm_adr_gap": change("TSM") - change("2330.TW"),
            "kospi_1w": change("^KS11"),
            "kospi_4w": change("^KS11", 4),
            "em_4w": change("EEM", 4),
            "twd_1w": change("TWD=X"),
            "twd_4w": change("TWD=X", 4),
            "krw_4w": change("KRW=X", 4),
            "dollar_4w": change("DX-Y.NYB", 4),
            "jpy_4w": change("JPY=X", 4),
            "copper_4w": change("HG=F", 4),
            "gold_4w": change("GLD", 4),
        }
    )
    return frame.replace([np.inf, -np.inf], np.nan)


def weekly_frame(
    close: pd.Series,
    vix: pd.Series,
    quantile: float,
    min_history: int,
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """把日收盤價整理成每週一列。

    第 t 列的特徵與門檻只使用到第 t 週為止的資料；target 是第 t+1 週
    的報酬是否跌破門檻，因此最新一週的 target 為空值，就是要預測的那一列。
    """
    daily = np.log(close).diff()
    long_vol = daily.expanding(252).std()
    weekly_vol = long_vol * np.sqrt(5)
    vol_5, vol_21 = daily.rolling(5).std(), daily.rolling(21).std()

    features = pd.DataFrame(
        {
            "close": close,
            "vol_vs_normal": np.log((vol_21 / long_vol).clip(lower=0.05)),
            "vol_accel": np.log((vol_5 / vol_21).clip(lower=0.05)),
            "momentum_13w": np.log(close / close.shift(63)) / (weekly_vol * np.sqrt(13)),
            "drawdown_52w": np.log(close / close.rolling(252).max()) / weekly_vol,
            "ma200_gap": np.log(close / close.rolling(200).mean()) / weekly_vol,
            "weekly_vol": weekly_vol,
        }
    )
    # 整週休市（例如農曆年）會是空的，直接略過該週
    week = features.resample("W-FRI").last().dropna(subset=["close"])
    # 尚未結束的一週不可使用
    week = week[week.index < as_of.normalize()]

    week["weekly_return"] = week["close"].pct_change()
    week["return_z"] = np.log1p(week["weekly_return"]) / week["weekly_vol"]

    vix_week = vix.resample("W-FRI").last().ffill()
    week["log_vix"] = np.log(vix_week).reindex(week.index)
    week["vix_change"] = np.log(vix_week).diff().reindex(week.index)

    week["threshold"] = week["weekly_return"].expanding(min_history).quantile(quantile)
    # 本週是否已發生尾部事件：用上週就知道的門檻判斷
    week["event_now"] = week["weekly_return"] <= week["threshold"].shift(1)

    week["next_return"] = week["weekly_return"].shift(-1)
    week["target"] = (week["next_return"] <= week["threshold"]).astype(float)
    week.loc[week["next_return"].isna(), "target"] = np.nan
    week["label_week"] = week.index.to_series().shift(-1)

    return week.dropna(subset=FEATURES + ["threshold"])


def build_panel(closes, vix, quantile, min_history, as_of) -> pd.DataFrame:
    """合併多個標的。歷史太短（例如剛上市）的個股不會有任何列，自然被排除。"""
    frames = [
        weekly_frame(close, vix, quantile, min_history, as_of).assign(ticker=ticker)
        for ticker, close in closes.items()
    ]
    panel = pd.concat([frame for frame in frames if not frame.empty])
    panel.index.name = "week"
    return panel.reset_index().sort_values(["week", "ticker"], ignore_index=True)
