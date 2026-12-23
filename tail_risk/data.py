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


TWSE = "https://www.twse.com.tw/rwd/zh/"
INDEX_PAGE = TWSE + "TAIEX/MI_5MINS_HIST?date={}&response=json"
STOCK_PAGE = TWSE + "afterTrading/STOCK_DAY?date={}&stockNo={}&response=json"


def _exchange_rows(page: str, missing: pd.DatetimeIndex, *args) -> dict[pd.Timestamp, list[str]]:
    """讀證交所的官方行情，涵蓋 missing 所在的每個月份。讀不到時印出原因，少那個月。"""
    rows = {}
    for month in missing.to_period("M").unique():
        url = page.format(month.strftime("%Y%m01"), *args)
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                data = json.load(response)["data"]
        except Exception as error:  # 斷線與改版的錯誤種類很多，缺一天不該讓週報停擺
            print(f"證交所資料讀取失敗：{type(error).__name__}: {error}")
            continue
        for day, *values in data:
            year, rest = day.split("/", 1)  # 民國年
            rows[pd.Timestamp(f"{int(year) + 1911}/{rest}")] = values
        time.sleep(2)  # 證交所會擋太密集的查詢
    return rows


def _number(text: str) -> float:
    return pd.to_numeric(text.replace(",", ""), errors="coerce")  # 沒有成交時是 --


def fill_index(index: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Yahoo 的加權指數偶爾漏掉一天，用證交所的官方指數補上。

    days 是個股有成交的日子。只檢查近兩個月，補不到時保留原樣。
    """
    index = index.copy()
    recent = days[days > days[-1] - pd.Timedelta(days=60)]
    missing = recent.difference(index.index)
    for day, (opening, _, _, closing) in _exchange_rows(INDEX_PAGE, missing).items():
        if day in missing:
            prices = pd.Series([_number(opening), _number(closing)], index=["Open", "Close"])
            index.loc[day] = prices.reindex(index.columns)
            print(f"大盤 {day.date()} 的行情改用證交所資料")
    return index.sort_index()


def fill_stock(ticker: str, frame: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Yahoo 漏掉的日子用證交所的官方股價補上，只支援上市（.TW）。

    Yahoo 的股價已還原股利，官方的沒有，所以乘上相鄰交易日兩者的比例；
    中間隔著除權息日（官方標示 X）的相鄰日不能用，兩側都不能用時就不補。
    """
    code, _, market = ticker.partition(".")
    missing = days[days > frame.index[0]].difference(frame.index)
    if market != "TW" or missing.empty:
        return frame
    rows = _exchange_rows(STOCK_PAGE, missing, code)
    official = pd.DataFrame(
        {day: [_number(v[2]), _number(v[5]), _number(v[0]), v[6].startswith("X")] for day, v in rows.items()},
        index=["Open", "Close", "Volume", "ex"],
    ).T.sort_index()
    both = official.index.intersection(frame.index)
    filled = frame.copy()
    for day in missing.intersection(official.index):
        neighbours = [*both[both > day][:1], *both[both < day][-1:]]
        for near in neighbours:
            between = official.loc[min(day, near) : max(day, near), "ex"].iloc[1:]
            factor = frame.at[near, "Close"] / official.at[near, "Close"]
            if not between.any() and pd.notna(factor * official.at[day, "Close"]):
                opening, closing, volume = official.loc[day, ["Open", "Close", "Volume"]]
                filled.loc[day, ["Open", "Close", "Volume"]] = [opening * factor, closing * factor, volume]
                print(f"{ticker} {day.date()} 的行情改用證交所資料")
                break
    return filled.sort_index()


def find_symbol(code: str) -> str:
    """查出股票在 Yahoo 的代號：上市是 .TW，上櫃是 .TWO。"""
    for suffix in (".TW", ".TWO"):
        try:
            if not yf.Ticker(code + suffix).history(period="1mo").empty:
                return code + suffix
        except Exception as error:  # 查不存在的代號時 yfinance 可能丟例外
            print(f"{code}{suffix} 查詢失敗：{type(error).__name__}")
    raise RuntimeError(f"找不到 {code} 的行情代號")
