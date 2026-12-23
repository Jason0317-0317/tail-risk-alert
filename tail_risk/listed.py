"""台灣上市與上櫃股票的官方名單，用來確認持股都是境內標的。"""

import csv
import json
import time
import urllib.request

TWSE = "https://www.twse.com.tw/rwd/zh/afterTrading/STOCK_DAY_ALL?response=open_data"
TPEX = "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap03_O"
FEWEST = 500  # 上市與上櫃都超過 800 檔，少太多代表名單不完整


def _fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8-sig")


def parse(twse: str, tpex: str) -> dict[str, str]:
    """回傳 {股票代號: 上市或上櫃}。"""
    rows = csv.DictReader(twse.splitlines())
    markets = {
        "上市": [row["證券代號"] for row in rows],
        "上櫃": [row["SecuritiesCompanyCode"] for row in json.loads(tpex)],
    }
    result = {}
    for market, codes in markets.items():
        stocks = [code for code in codes if len(code) == 4 and code.isdigit()]
        if len(stocks) < FEWEST:
            raise ValueError(f"{market}名單只有 {len(stocks)} 檔，不完整")
        result |= dict.fromkeys(stocks, market)
    return result


def load(attempts: int = 2) -> dict[str, str] | None:
    """兩份名單都完整才回傳，否則為 None，避免把上櫃股票誤認為境外。"""
    for attempt in range(attempts):
        try:
            return parse(_fetch(TWSE), _fetch(TPEX))
        except Exception as error:  # 斷線或網站改版的錯誤種類很多，抓不到就不核對
            print(f"上市櫃名單讀取失敗：{type(error).__name__}: {str(error)[:120]}")
            if attempt < attempts - 1:
                time.sleep(5)
    return None
