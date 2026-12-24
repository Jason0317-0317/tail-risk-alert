"""台灣上市與上櫃股票的官方名單（取自每日行情），用來確認持股都是境內標的，並找出新掛牌的 ETF。"""

import csv
import gzip
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

TWSE = "https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY_ALL?response=open_data"
TPEX = "https://www.tpex.org.tw/www/zh-tw/afterTrading/dailyQuotes?response=json"
FEWEST = 500  # 上市與上櫃都超過 800 檔，少太多代表名單不完整


class Listing(NamedTuple):
    stocks: dict[str, str] | None  # 股票代號：上市或上櫃。任一份名單抓不到時為 None
    etfs: dict[str, str]  # 主動式 ETF 代號：名稱，不含債券型。只包含抓得到的名單


def _fetch(url: str, attempts: int = 4) -> str:
    """櫃買中心的連線不太穩定，所以要求壓縮並多試幾次。"""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept-Encoding": "gzip"})
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                content = response.read()
            return (gzip.decompress(content) if content[:2] == b"\x1f\x8b" else content).decode("utf-8-sig")
        except Exception as error:  # 逾時、中斷與壓縮檔不完整的錯誤種類不同，都重試
            print(f"上市櫃名單讀取失敗：{type(error).__name__}: {str(error)[:120]}")
            if attempt == attempts - 1:
                raise
            time.sleep(10)


def _twse(text: str) -> dict[str, str]:
    return {row["證券代號"].strip(): row["證券名稱"].strip() for row in csv.DictReader(text.splitlines())}


def _tpex(text: str) -> dict[str, str]:
    return {row[0].strip(): row[1].strip() for table in json.loads(text)["tables"] for row in table["data"]}


def _is_stock(code: str) -> bool:
    return len(code) == 4 and code.isdigit()


def _names(market: str, url: str, parse) -> dict[str, str] | None:
    """一個市場所有證券的 {代號: 名稱}；抓不到或不完整時為 None。"""
    try:
        names = parse(_fetch(url))
        if (count := sum(map(_is_stock, names))) < FEWEST:
            raise ValueError(f"只有 {count} 檔股票，不完整")
        return names
    except Exception as error:  # 斷線或網站改版的錯誤種類很多，抓不到就不核對
        print(f"沒有核對{market}名單：{type(error).__name__}: {str(error)[:120]}")
        return None


def load() -> Listing:
    sources = [("上市", TWSE, _twse), ("上櫃", TPEX, _tpex)]
    with ThreadPoolExecutor(len(sources)) as pool:
        found = list(pool.map(lambda source: _names(*source), sources))
    # 主動式債券 ETF 的代號以 D 結尾
    etfs = {c: n for names in found if names for c, n in names.items() if "主動" in n and not c.endswith("D")}
    if None in found:  # 少一份名單就不核對股票，避免把那個市場的股票誤認為境外
        return Listing(None, etfs)
    stocks = {c: market for (market, *_), names in zip(sources, found) for c in names if _is_stock(c)}
    return Listing(stocks, etfs)
