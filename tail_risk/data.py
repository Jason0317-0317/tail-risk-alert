import time

import pandas as pd
import yfinance as yf


def download_prices(tickers: list[str], start: str, attempts: int = 4) -> dict[str, pd.DataFrame]:
    """下載每日行情，欄位見 clean。任何一檔抓不到就視為失敗，不默默略過。"""
    prices: dict[str, pd.DataFrame] = {}
    for attempt in range(attempts):
        for ticker in [t for t in tickers if t not in prices]:
            try:
                frame = yf.Ticker(ticker).history(start=start, auto_adjust=False)
            except Exception as error:  # yfinance 對限流與斷線會丟出多種例外
                print(f"{ticker} 下載失敗：{type(error).__name__}")
                continue
            if not frame.empty:
                prices[ticker] = clean(frame)
        if len(prices) == len(tickers):
            return prices
        if attempt < attempts - 1:
            time.sleep(20 * (attempt + 1))
    missing = [t for t in tickers if t not in prices]
    raise RuntimeError(f"無法取得行情：{', '.join(missing)}")


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Open、Close 是含息還原價，模型用；其餘是實際成交價等，模擬持股用。"""
    adjust = frame["Adj Close"] / frame["Close"]
    frame = pd.DataFrame(
        {
            "Open": frame["Open"] * adjust,
            "Close": frame["Adj Close"],
            "RawOpen": frame["Open"],
            "RawClose": frame["Close"],
            "Dividends": frame["Dividends"],
            "Splits": frame["Stock Splits"],
            "Volume": frame["Volume"],
        }
    )
    traded = ["Open", "Close"]
    frame = frame.dropna(subset=traded)
    frame = frame[(frame[traded] > 0).all(axis=1)]
    frame.index = pd.DatetimeIndex(frame.index.date)
    return frame[~frame.index.duplicated(keep="last")].sort_index()


def find_symbol(code: str) -> str:
    """查出股票在 Yahoo 的代號：上市是 .TW，上櫃是 .TWO。"""
    for suffix in (".TW", ".TWO"):
        try:
            if not yf.Ticker(code + suffix).history(period="1mo").empty:
                return code + suffix
        except Exception as error:  # 查不存在的代號時 yfinance 可能丟例外
            print(f"{code}{suffix} 查詢失敗：{type(error).__name__}")
    raise RuntimeError(f"找不到 {code} 的行情代號")
