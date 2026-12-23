"""自動抓取主動 ETF 的最新持股（籌碼小宇網站，整理自證交所、櫃買中心等公開資訊）。"""

import json
import urllib.request
from datetime import date, datetime

import pandas as pd


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (tail-risk-alert)"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8")


def parse(text: str, etfs: list[str]) -> tuple[pd.DataFrame, date]:
    """回傳 (持股明細, 資料日)。

    明細欄位為 etf、ticker（純代號）、name、value（億元）。任何一檔 ETF 缺漏
    或數字不合理就報錯，因為少一檔會讓整份排名失真。資料日取各檔中最舊的一天。
    """
    data, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    funds = {fund["code"]: fund for fund in data["etfs"]}
    missing = [code for code in etfs if not funds.get(code, {}).get("holdings")]
    if missing:
        raise ValueError(f"持股資料缺少 {'、'.join(missing)}")

    rows = []
    for code in etfs:
        fund = funds[code]
        held = [
            (code, item["code"], item["name"].rstrip("*"), float(item["value"] or 0))
            for item in fund["holdings"]
        ]
        # 持股市值應該占基金規模的大部分，差太多代表資料不完整或單位改變
        share = sum(row[3] for row in held) / fund["scale"]
        if not 0.5 < share < 1.1:
            raise ValueError(f"{code} 的持股市值是基金規模的 {share:.0%}，不合理")
        rows += held
    days = [datetime.strptime(funds[code]["date"], "%Y%m%d").date() for code in etfs]
    return pd.DataFrame(rows, columns=["etf", "ticker", "name", "value"]), min(days)
