import json
import time
import urllib.request

import pandas as pd
import yfinance as yf


def download_prices(tickers: list[str], start: str, attempts: int = 4) -> dict[str, pd.DataFrame]:
    """下載每日行情，欄位見 clean。任何一檔抓不到就視為失敗，不默默略過。"""
    prices: dict[str, pd.DataFrame] = {}
    for attempt in range(attempts):
        for ticker in [t for t in tickers if t not in prices]:
            try:
                frame = yf.Ticker(ticker).history(start=start, auto_adjust=True)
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
    traded = ["Open", "Close"]
    frame = frame[[*traded, "Volume"]].dropna(subset=traded)
    frame = frame[(frame[traded] > 0).all(axis=1)]
    frame.index = pd.DatetimeIndex(frame.index.date)
    return frame[~frame.index.duplicated(keep="last")].sort_index()


TWSE_INDEX = "https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_HIST?date={}&response=json"


def fill_index(index: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Yahoo 的加權指數偶爾漏掉一天，用證交所的官方指數補上。

    days 是個股有成交的日子。只檢查近兩個月，補不到時保留原樣並印出原因。
    """
    index = index.copy()
    recent = days[days > days[-1] - pd.Timedelta(days=60)]
    missing = recent.difference(index.index)
    for month in missing.to_period("M").unique():
        try:
            request = urllib.request.Request(
                TWSE_INDEX.format(month.strftime("%Y%m01")), headers={"User-Agent": "Mozilla/5.0"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                rows = json.load(response)["data"]
        except Exception as error:  # 斷線與改版的錯誤種類很多，缺一天不該讓週報停擺
            print(f"證交所指數讀取失敗：{type(error).__name__}: {error}")
            continue
        for day, opening, _, _, closing in rows:
            year, rest = day.split("/", 1)  # 民國年
            date = pd.Timestamp(f"{int(year) + 1911}/{rest}")
            if date in missing:
                prices = [float(value.replace(",", "")) for value in (opening, closing)]
                index.loc[date] = pd.Series(prices, index=["Open", "Close"]).reindex(index.columns)
                print(f"大盤 {date.date()} 的行情改用證交所資料")
    return index.sort_index()


def find_symbol(code: str) -> str:
    """查出股票在 Yahoo 的代號：上市是 .TW，上櫃是 .TWO。"""
    for suffix in (".TW", ".TWO"):
        try:
            if not yf.Ticker(code + suffix).history(period="1mo").empty:
                return code + suffix
        except Exception as error:  # 查不存在的代號時 yfinance 可能丟例外
            print(f"{code}{suffix} 查詢失敗：{type(error).__name__}")
    raise RuntimeError(f"找不到 {code} 的行情代號")
