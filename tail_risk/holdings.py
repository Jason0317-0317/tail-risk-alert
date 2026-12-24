"""彙整主動 ETF 的最新持股。

股數以各投信官網為準；籌碼小宇（整理自公開資訊的網站）用來核對，
並在某家官網抓不到或資料不完整時當備援。
"""

import json
import urllib.request
from datetime import date, datetime

import pandas as pd

from . import issuers
from .issuers import Fund

OFFICIAL, BACKUP = "投信官網", "籌碼小宇（備援）"


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read().decode("utf-8")


def parse(text: str, etfs) -> dict[str, Fund]:
    """讀籌碼小宇的資料，數字不合理的 ETF 不採用。持股欄位多一欄 value（億元）。"""
    data, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    funds = {}
    for fund in data["etfs"]:
        if fund["code"] not in etfs:
            continue
        rows = pd.DataFrame(
            [
                (item["code"], item["name"].rstrip("*"), item["lots"] * 1000, float(item["value"]))
                for item in fund["holdings"]
                if not item["clear"]  # 已出清；很小的部位市值會顯示成 0，所以不能用市值判斷
            ],
            columns=["ticker", "name", "shares", "value"],
        )
        # 持股市值應該占基金規模的大部分，差太多代表資料不完整或單位改變
        share = rows["value"].sum() / fund["scale"]
        if 0.5 < share < 1.1:
            funds[fund["code"]] = Fund(datetime.strptime(fund["date"], "%Y%m%d").date(), rows)
        else:
            print(f"{fund['code']} 在籌碼小宇的持股市值是基金規模的 {share:.0%}，不合理，不採用")
    return funds


def fund_types(text: str) -> dict[str, str]:
    """籌碼小宇標示的官方基金類型，例如「主動式國內股票型」。"""
    data, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    return {fund["code"]: fund["info"]["etype"] for fund in data["etfs"]}


def listing_days(text: str) -> dict[str, date]:
    """籌碼小宇標示的掛牌日。"""
    data, _ = json.JSONDecoder().raw_decode(text[text.index("{"):])
    return {fund["code"]: datetime.strptime(fund["info"]["listed"], "%Y%m%d").date() for fund in data["etfs"]}


def new_etfs(url: str, listed: dict[str, str], known) -> list[str]:
    """名單中還沒決定要不要納入的主動式 ETF。確定投資海外的不列。"""
    codes = sorted(set(listed) - set(known))
    if not codes:
        return []
    try:
        types = fund_types(fetch(url))
    except Exception as error:  # 查不到類型仍然要提醒，只是註明待確認
        print(f"查不到新 ETF 的類型：{type(error).__name__}: {str(error)[:120]}")
        types = {}
    return [
        f"{code} {listed[code]}" + ("" if "國內" in types.get(code, "") else "（投資地區待確認）")
        for code in codes
        if "國外" not in types.get(code, "")
    ]


def add_values(funds: dict[str, Fund]) -> dict[str, Fund]:
    """幫官網的持股算市值（億元）＝股數 × 收盤價。

    收盤價由官網公布的「金額 ÷ 股數」回推，取最多家共同的資料日。沒有任何一家公布
    金額的個股，改用權重乘上該 ETF 的淨值；淨值由同一檔 ETF 其他持股的市值與權重回推。
    """
    if not funds:
        return {}
    day = pd.Series([fund.day for fund in funds.values()]).mode().max()
    priced = pd.concat([fund.rows for fund in funds.values() if fund.day == day])
    priced = priced[priced["amount"] > 0]
    price = (priced["amount"] / priced["shares"]).groupby(priced["ticker"]).median()
    result = {}
    for code, fund in funds.items():
        value = fund.rows["shares"] * fund.rows["ticker"].map(price) / 1e8
        known = value.notna()
        if fund.rows["weight"][known].sum() < 30:
            print(f"{code} 的官網資料不足以計算市值，不採用")
            continue
        per_point = value[known].sum() / fund.rows["weight"][known].sum()
        result[code] = fund._replace(
            rows=fund.rows.assign(value=value.fillna(fund.rows["weight"] * per_point))
        )
    return result


def compare(official: Fund, backup: Fund | None) -> str:
    """同一天的股數逐檔核對，差不到 1 張視為一致。"""
    if backup is None:
        return "無法核對"
    if official.day != backup.day:
        return "資料日不同"
    ours, theirs = (fund.rows.set_index("ticker")["shares"] for fund in (official, backup))
    different = (ours.sub(theirs, fill_value=0).abs() >= 1000).sum()
    return "一致" if different == 0 else f"{different} 檔不同"


def choose(code: str, ours: Fund | None, theirs: Fund | None) -> tuple[Fund, str, str] | None:
    """決定一檔 ETF 用哪個來源，回傳 (持股, 來源, 核對結果)；兩邊都沒有時為 None。"""
    if ours is not None:
        check = compare(ours, theirs)
        # 同一天的市值少了 5% 以上，代表官網頁面沒有讀完整
        short = check.endswith("不同") and theirs is not None and ours.day == theirs.day
        if not short or ours.rows["value"].sum() >= 0.95 * theirs.rows["value"].sum():
            return ours, OFFICIAL, check
        print(f"{code} 的官網資料不完整，改用備援")
    return None if theirs is None else (theirs, BACKUP, "—")


def combine(official: dict[str, Fund], backup: dict[str, Fund], etfs):
    """回傳 (持股明細, 各 ETF 的資料來源)。少任何一檔都報錯，因為會讓整份排名失真。"""
    positions, sources = [], []
    for code in etfs:
        theirs = backup.get(code)
        chosen = choose(code, official.get(code), theirs)
        if chosen is None:
            raise ValueError(f"{code} 的官網與備援都沒有資料")
        fund, origin, check = chosen
        rows = fund.rows[["ticker", "name", "value"]]
        if theirs is not None:  # 各家寫法不同，統一用備援網站的簡稱
            names = theirs.rows.set_index("ticker")["name"]
            rows = rows.assign(name=rows["ticker"].map(names).fillna(rows["name"]))
        positions.append(rows.assign(etf=code))
        sources.append((code, fund.day, origin, len(rows), rows["value"].sum(), check))
    table = pd.DataFrame(sources, columns=["etf", "day", "source", "count", "value", "check"])
    return pd.concat(positions, ignore_index=True), table


def domestic(positions: pd.DataFrame, sources: pd.DataFrame, markets: dict[str, str] | None):
    """只留台灣上市櫃股票，並在來源表記下每檔 ETF 的上市、上櫃與排除檔數。

    markets 是官方名單；抓不到時不排除任何股票，檔數留空，週報會註明沒有核對。
    """
    if markets is None:
        return positions, sources.assign(twse=pd.NA, tpex=pd.NA, foreign=pd.NA)
    market = positions["ticker"].map(markets)
    for row in positions[market.isna()].itertuples():
        print(f"{row.etf} 的 {row.ticker} 不在台灣上市櫃名單，已排除")

    def count(rows) -> pd.Series:
        return sources["etf"].map(positions[rows]["etf"].value_counts()).fillna(0).astype(int)

    sources = sources.assign(
        twse=count(market == "上市"), tpex=count(market == "上櫃"), foreign=count(market.isna())
    )
    return positions[market.notna()].reset_index(drop=True), sources


def read_backup(url: str, etfs) -> dict[str, Fund]:
    try:
        return parse(fetch(url), etfs)
    except Exception as error:  # 備援網站的錯誤種類很多，抓不到時只用官網
        print(f"籌碼小宇讀取失敗：{type(error).__name__}: {error}")
        return {}


def latest(url: str, etfs, stocks: dict[str, str] | None = None):
    backup = read_backup(url, etfs)
    positions, sources = combine(add_values(issuers.read_all(etfs)), backup, etfs)
    return domestic(positions, sources, stocks)
