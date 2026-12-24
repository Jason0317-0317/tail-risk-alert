"""重建模擬持股開始之前的 30 檔投資組合。

用每日持股資料庫裡「當時」公布的持股，套用同一套規則（前 30 大、金額加權、每週第一個交易日
調整）從頭走一遍，所以不會用到事後才知道的名單。結果存成 history.csv，格式和 simulation.csv
相同，之後不再改寫：
    python -m tail_risk.past
"""

from collections.abc import Iterator

import pandas as pd

from . import database, holdings, listed, simulation
from .basket import select
from .config import load_config
from .data import download_prices, find_symbol
from .issuers import Fund

MIN_FUNDS = 3  # 至少有幾檔 ETF 才開始，太少稱不上共識
MAX_AGE = 10  # 某檔 ETF 那一天沒有資料時，最多沿用幾天前的


def baskets(data: pd.DataFrame, top_n: int, before: pd.Timestamp) -> Iterator[pd.DataFrame]:
    """每週最後一個資料日算出的組合。ticker 還沒有加上市場別。"""
    data = data[(data["source"] == database.OFFICIAL) & (data["day"] < before)]
    days = pd.DatetimeIndex(sorted(data["day"].unique()))
    for day in days[~days.to_period("W").duplicated(keep="last")]:
        recent = data[(data["day"] <= day) & (data["day"] > day - pd.Timedelta(days=MAX_AGE))]
        newest = recent[recent["day"] == recent.groupby("etf")["day"].transform("max")]
        funds = holdings.add_values(
            {code: Fund(rows["day"].iloc[0].date(), rows.reset_index(drop=True)) for code, rows in newest.groupby("etf")}
        )
        if len(funds) >= MIN_FUNDS:
            yield select(pd.concat([fund.rows for fund in funds.values()]), top_n, day.date())


def rebuild(chosen: list[pd.DataFrame], prices, config, before: pd.Timestamp) -> pd.DataFrame:
    log = simulation.empty()
    for basket in chosen:
        log = simulation.update(log, basket, prices, config, before - pd.Timedelta(days=1))
    # 沒有行情的個股會被當成 0，報酬率就錯了
    late = {row.ticker for row in log.itertuples() if prices[row.ticker].index[0] > row.date}
    if late:
        raise RuntimeError(f"買進時還沒有行情，無法重建：{'、'.join(sorted(late))}")
    return log


def main() -> None:
    config = load_config()
    before = simulation.load(config.simulation_file)["date"].min()  # 實際記錄從這天開始
    data = database.load(config.database_folder)
    names = pd.read_csv(f"{config.database_folder}/stocks.csv", dtype=str).set_index("ticker")["name"]
    chosen = list(baskets(data.assign(name=data["ticker"].map(names)), config.top_n, before))
    codes = sorted({code for basket in chosen for code in basket["ticker"]})
    markets = listed.load().stocks or {}
    suffix = {"上市": ".TW", "上櫃": ".TWO"}
    symbols = {code: code + suffix[markets[code]] if code in markets else find_symbol(code) for code in codes}
    chosen = [basket.assign(ticker=basket["ticker"].map(symbols)) for basket in chosen]
    start = chosen[0]["as_of"].iloc[0] - pd.Timedelta(days=30)
    prices = download_prices([*symbols.values(), config.index_ticker], str(start.date()))
    log = rebuild(chosen, prices, config, before)
    simulation.save(log, config.history_file)
    print(f"重建 {log['date'].min().date()}～{log['date'].max().date()}，調整 {log['date'].nunique()} 次，用過 {len(codes)} 檔股票")


if __name__ == "__main__":
    main()
