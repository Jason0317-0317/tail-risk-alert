"""模擬持股：照簡報的配置規則投入一筆虛擬資金，之後每月調整，用真實價格計算目前狀態。

股數＝目標金額 ÷ 股價，無條件捨去。每月第一個交易日賣出跌出名單者、買入新進者，
續留股偏離目標超過設定的幅度才調整。每次都用交易日「之前」就公布的持股，
並以當天開盤價成交，所以沒有事後挑選的問題。交易紀錄只會往後加，不會改寫。
"""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

COLUMNS = ["date", "ticker", "name", "shares", "price", "cost"]  # 賣出時 shares 為負


class Status(NamedTuple):
    capital: float
    start: pd.Timestamp
    last_trade: pd.Timestamp
    day: pd.Timestamp  # 現價的日期
    cash: float
    holdings: pd.DataFrame  # ticker, name, shares, cost, price, value, profit, weight, target, step（以現價試算下次買賣股數）
    costs: float  # 累計手續費與交易稅
    dividends: float
    benchmarks: dict[str, float]  # 同期間的含息報酬

    @property
    def total(self) -> float:
        return self.cash + self.holdings["value"].sum()

    @property
    def profit(self) -> float:
        return self.total / self.capital - 1


def empty() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS).astype({"date": "datetime64[ns]"})


def load(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"]) if Path(path).exists() else empty()


def save(trades: pd.DataFrame, path: str) -> None:
    trades.to_csv(path, index=False, lineterminator="\n", float_format="%.10g")


def _growth(prices, ticker, after, until) -> float:
    """這段期間股票分割與配股讓股數變成幾倍。"""
    splits = prices[ticker]["Splits"]
    return splits[(splits.index > after) & (splits.index <= until) & (splits > 0)].prod()


def _positions(trades, prices, until) -> pd.Series:
    """截至 until 當天的股數。"""
    done = trades[trades["date"] <= until]
    shares = [row.shares * _growth(prices, row.ticker, row.date, until) for row in done.itertuples()]
    held = pd.Series(shares, index=done["ticker"], dtype=float).groupby(level=0).sum()
    return held[held > 1e-6]


def _dividends(trades, prices, until) -> float:
    """除息日前一天持有的股數 × 每股股利。Yahoo 的股利已依後來的分割調整，所以股數也要一致。"""
    total = 0.0
    for row in trades.itertuples():
        paid = prices[row.ticker]["Dividends"]
        paid = paid[(paid.index > row.date) & (paid.index <= until)]
        total += row.shares * _growth(prices, row.ticker, row.date, prices[row.ticker].index[-1]) * paid.sum()
    return total


def _cash(trades, prices, until, capital) -> float:
    done = trades[trades["date"] <= until]
    spent = (done["shares"] * done["price"]).sum() + done["cost"].sum()
    return capital - spent + _dividends(done, prices, until)


def trading_days(basket, prices) -> pd.DatetimeIndex:
    """過半數個股有成交的日子。

    不用大盤的日期，因為 Yahoo 的大盤資料偶爾會漏掉一天；颱風停市日則會有成交量 0 的假行情。
    """
    traded = pd.DataFrame({t: prices[t]["Volume"] for t in basket["ticker"]}) > 0
    return traded.index[traded.mean(axis=1) > 0.5]


def held_tickers(trades: pd.DataFrame) -> set[str]:
    net = trades.groupby("ticker")["shares"].sum()
    return set(net[net > 0].index)


def trade_day(trades: pd.DataFrame, basket: pd.DataFrame, days: pd.DatetimeIndex):
    """這個月該調整的日子：第一次是持股公布後的下一個交易日，之後是每月第一個交易日。"""
    later = days[days > basket["as_of"].max()]
    if not trades.empty:
        later = later[later.to_period("M") > trades["date"].max().to_period("M")]
    return later[0] if len(later) else None


def _adjustment(shares, price, target, total, band) -> pd.Series:
    """每檔該買賣幾股：新進與剔除一定調整，續留股偏離目標超過 band 才調整。"""
    off = (shares * price / total - target).abs() > band
    change = np.floor(total * target / price + 1e-9) - shares
    return change.where(off | (shares == 0) | (target == 0), 0)


def rebalance(trades, basket, prices, day, config) -> pd.DataFrame:
    """在 day 開盤時依 basket 調整，回傳加上新交易的紀錄。"""
    held = _positions(trades, prices, day)
    cash = _cash(trades, prices, day, config.simulated_capital)
    weights = basket.set_index("ticker")["weight"]
    names = trades.set_index("ticker")["name"].to_dict() | basket.set_index("ticker")["name"].to_dict()
    # Yahoo 的歷史價格會依後來的分割往回調，乘回去才是當天真正的價格
    price = pd.Series(
        {
            t: prices[t]["RawOpen"].asof(day) * _growth(prices, t, day, prices[t].index[-1])
            for t in weights.index.union(held.index)
        }
    )
    shares, target = held.reindex(price.index).fillna(0), weights.reindex(price.index).fillna(0)
    total = cash + (shares * price).sum()
    change = _adjustment(shares, price, target, total, config.rebalance_band)

    fee, tax = config.trade_fee, config.trade_tax
    sells = change.clip(upper=0)
    cash -= (sells * price).sum() * (1 - fee - tax)
    buys = change.clip(lower=0)
    need = (buys * price).sum() * (1 + fee)
    if need > cash:  # 續留股沒調整或手續費讓現金不夠時，買進的股數按比例減少
        buys = np.floor(buys * cash / need)
    change = sells + buys
    change = change[change != 0]
    amount = (change * price[change.index]).abs()
    added = pd.DataFrame(
        {
            "date": day,
            "ticker": change.index,
            "name": [names[t] for t in change.index],
            "shares": change.to_numpy(),
            "price": price[change.index].to_numpy(),
            "cost": (amount * np.where(change > 0, fee, fee + tax)).to_numpy(),
        }
    ).sort_values("shares", key=lambda c: -(c * price[change.index].to_numpy()).abs())
    return added if trades.empty else pd.concat([trades, added], ignore_index=True)


def update(trades, basket, prices, config, until: pd.Timestamp) -> pd.DataFrame:
    """到了調整日就調整。basket 是上次執行時存下、交易日之前就公布的組合。"""
    days = trading_days(basket, prices)
    day = trade_day(trades, basket, days[days <= until])
    return trades if day is None else rebalance(trades, basket, prices, day, config)


def status(trades, latest: pd.DataFrame, prices, config, until: pd.Timestamp) -> Status:
    """用最近收盤價計算目前狀態。latest 是最新投信持股算出的組合，作為目標權重。"""
    days = trading_days(latest, prices)
    day = days[days <= until][-1]
    held = _positions(trades, prices, day)
    price = pd.Series({t: prices[t]["RawClose"].asof(day) for t in held.index}, dtype=float)
    bought = trades[trades["shares"] > 0]
    # 平均成本：買進金額 ÷ 買進股數，股數先換算成目前的單位
    units = pd.Series(
        [r.shares * _growth(prices, r.ticker, r.date, day) for r in bought.itertuples()], index=bought["ticker"]
    ).groupby(level=0).sum()
    spent = (bought["shares"] * bought["price"]).groupby(bought["ticker"]).sum()
    names = trades.drop_duplicates("ticker", keep="last").set_index("ticker")["name"]
    table = pd.DataFrame(
        {"name": names[held.index], "shares": held, "cost": (spent / units)[held.index], "price": price}
    )
    table["value"] = table["shares"] * table["price"]
    table["profit"] = table["price"] / table["cost"] - 1
    cash = _cash(trades, prices, day, config.simulated_capital)
    total = cash + table["value"].sum()
    table["weight"] = table["value"] / total
    table["target"] = latest.set_index("ticker")["weight"].reindex(table.index).fillna(0)
    table["step"] = _adjustment(table["shares"], table["price"], table["target"], total, config.rebalance_band)
    start = trades["date"].min()
    return Status(
        capital=config.simulated_capital,
        start=start,
        last_trade=trades["date"].max(),
        day=day,
        cash=cash,
        holdings=table.rename_axis("ticker").reset_index().sort_values("value", ascending=False, ignore_index=True),
        costs=trades["cost"].sum(),
        dividends=_dividends(trades, prices, day),
        benchmarks={
            name: prices[ticker]["Close"].asof(day) / prices[ticker]["Open"].asof(start) - 1
            for name, ticker in config.benchmarks.items()
        },
    )
