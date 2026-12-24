"""模擬持股：照簡報的規則配置，只記比例，用真實行情計算目前狀態。

每週第一個交易日賣出跌出名單者、買入新進者，續留股偏離目標超過設定的幅度才調整。
每次都用交易日「之前」就公布的持股，並以當天開盤價計算，所以沒有事後挑選的問題。
紀錄是每次調整後的比例，只會往後加，不會改寫。
"""

from pathlib import Path
from typing import NamedTuple

import pandas as pd

# value 是調整後的淨值（起點為 1），cost 是該次調整花掉的比例
COLUMNS = ["date", "value", "cost", "ticker", "name", "weight"]


class Status(NamedTuple):
    start: pd.Timestamp
    last_trade: pd.Timestamp
    day: pd.Timestamp  # 收盤價的日期
    value: float  # 目前淨值，起點為 1，含息並已扣成本
    cost: float  # 累計交易成本，占淨值的比例
    first_cost: float  # 其中第一次買進的成本，也是買進不動的成本
    holdings: pd.DataFrame  # ticker, name, weight, target, change（上次調整後漲跌）, step（下次調整）
    history: pd.DataFrame | None  # 每日淨值，起點為 1，每欄一種做法；缺行情時為 None
    recorded: pd.Timestamp  # 從這天起是每週實際記錄，之前是用當時的持股重建


SIMULATED, HOLD = "每週調整", "買進不動"


def empty() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS).astype({"date": "datetime64[ns]"})


def load(path: str) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"]) if Path(path).exists() else empty()


def save(log: pd.DataFrame, path: str) -> None:
    log.to_csv(path, index=False, lineterminator="\n", float_format="%.8g")


def latest(log: pd.DataFrame) -> pd.DataFrame:
    """最近一次調整後的比例。"""
    return log[log["date"] == log["date"].max()]


def trading_days(basket, prices) -> pd.DatetimeIndex:
    """過半數個股有成交的日子。

    不用大盤的日期，因為 Yahoo 的大盤資料偶爾會漏掉一天；颱風停市日則會有成交量 0 的假行情。
    """
    traded = pd.DataFrame({t: prices[t]["Volume"] for t in basket["ticker"]}) > 0
    return traded.index[traded.mean(axis=1) > 0.5]


def trade_day(log: pd.DataFrame, basket: pd.DataFrame, days: pd.DatetimeIndex):
    """該調整的日子：第一次是持股公布後的下一個交易日，之後是每週第一個交易日。

    只看持股公布之後的日子；週中才公布的持股，要等到下一週才會用到。
    """
    if not log.empty:
        days = days[~days.to_period("W").duplicated()]
        days = days[days.to_period("W") > log["date"].max().to_period("W")]
    later = days[days > basket["as_of"].max()]
    return later[0] if len(later) else None


def _drift(log, prices, day, field: str) -> tuple[float, pd.Series, pd.Series]:
    """log 最後一次調整的比例隨股價漲跌到 day 的樣子，回傳 (淨值, 目前比例, 各股漲跌)。"""
    last = latest(log)
    start = last["date"].iloc[0]
    growth = pd.Series(
        {t: prices[t][field].asof(day) / prices[t]["Open"].asof(start) for t in last["ticker"]}
    )
    value = last.set_index("ticker")["weight"] * growth
    return last["value"].iloc[0] * value.sum(), value / value.sum(), growth - 1


def _adjusts(now: pd.Series, target: pd.Series, band: float) -> pd.Series:
    """新進與剔除一定調整，續留股偏離目標超過 band 才調整。"""
    return ((now - target).abs() > band) | (now == 0) | (target == 0)


def _cost(moved: pd.Series, config) -> float:
    """買進只收手續費，賣出另加證交稅。moved 是每檔比例的變動。"""
    cost = moved.clip(lower=0).sum() * config.trade_fee
    return cost - moved.clip(upper=0).sum() * (config.trade_fee + config.trade_tax)


def rebalance(log, basket, prices, day, config) -> pd.DataFrame:
    """在 day 開盤時依 basket 調整，回傳加上新比例的紀錄。"""
    value, now = 1.0, pd.Series(dtype=float)
    if not log.empty:
        value, now, _ = _drift(log, prices, day, "Open")
    target = basket.set_index("ticker")["weight"]
    tickers = target.index.union(now.index, sort=False)
    target, now = target.reindex(tickers, fill_value=0.0), now.reindex(tickers, fill_value=0.0)
    after = target.where(_adjusts(now, target, config.rebalance_band), now)
    after /= after.sum()  # 沒調整的個股會讓合計不等於 1，全部按比例微調
    cost = _cost(after - now, config)
    after = after[after > 0].sort_values(ascending=False)
    added = pd.DataFrame(
        {
            "date": day,
            "value": value * (1 - cost),
            "cost": cost,
            "ticker": after.index,
            "name": after.index.map(basket.set_index("ticker")["name"]),
            "weight": after.to_numpy(),
        }
    )
    return added if log.empty else pd.concat([log, added], ignore_index=True)


def update(log, basket, prices, config, until: pd.Timestamp) -> pd.DataFrame:
    """到了調整日就調整。basket 是上次執行時存下、交易日之前就公布的組合。"""
    days = trading_days(basket, prices)
    day = trade_day(log, basket, days[days <= until])
    return log if day is None else rebalance(log, basket, prices, day, config)


def join(past: pd.DataFrame, log: pd.DataFrame, prices, config) -> pd.DataFrame:
    """把 past.py 重建的部分接在實際記錄之前，淨值連續計算。

    實際記錄的第一天原本是全部買進，接起來之後改成從重建的比例換過去，成本也重算。
    """
    start = log["date"].min()
    value, now, _ = _drift(past, prices, start, "Open")
    first = log[log["date"] == start].set_index("ticker")
    cost = _cost(first["weight"].sub(now, fill_value=0), config)
    scale = value * (1 - cost) / first["value"].iloc[0]
    joined = log.assign(value=log["value"] * scale, cost=log["cost"].mask(log["date"] == start, cost))
    return pd.concat([past, joined], ignore_index=True)


def history(log, prices, days, benchmarks: dict[str, str]) -> pd.DataFrame:
    """每日收盤淨值。買進不動是第一天買進後完全不調整，買進成本相同。"""
    start = log["date"].min()
    first, days = log[log["date"] == start], days[days >= start]

    def follow(rows_on):
        return [_drift(rows_on(day), prices, day, "Close")[0] for day in days]

    table = pd.DataFrame(
        {SIMULATED: follow(lambda day: log[log["date"] <= day]), HOLD: follow(lambda day: first)}, index=days
    )
    for name, ticker in benchmarks.items():
        table[name] = prices[ticker]["Close"].reindex(days) / prices[ticker]["Open"].asof(start)
    return table


def history_summary(table: pd.DataFrame) -> pd.DataFrame:
    """每種做法的報酬、最大回檔與最差單日，都從起點 1 開始算。缺行情的日子不算單日漲跌。"""
    path = pd.concat([pd.DataFrame(1.0, index=[table.index[0] - pd.Timedelta(days=1)], columns=table.columns), table])
    return pd.DataFrame(
        {
            "total": path.ffill().iloc[-1] - 1,
            "drawdown": (path / path.cummax() - 1).min(),
            "worst_day": path.pct_change(fill_method=None).min(),
        }
    )


def period_returns(net: pd.Series, period: str) -> pd.Series:
    """每日（D）或每週（W）報酬，第一期從起點 1 算起；索引是該期最後一個交易日。"""
    last = net[~net.index.to_period(period).duplicated(keep="last")]
    return last / last.shift(fill_value=1.0) - 1


def status(log, newest: pd.DataFrame, prices, config, until: pd.Timestamp, recorded=None) -> Status:
    """用最近收盤價計算目前狀態。newest 是最新投信持股算出的組合，作為目標比例。

    log 前面接了重建的部分時（見 join），recorded 是實際記錄開始的日子。
    """
    days = trading_days(newest, prices)
    day = days[days <= until][-1]
    value, now, change = _drift(log, prices, day, "Close")
    target = newest.set_index("ticker")["weight"]
    names = pd.concat([latest(log), newest]).drop_duplicates("ticker").set_index("ticker")["name"]
    table = pd.DataFrame({"name": names})
    table["weight"] = now.reindex(table.index).fillna(0)
    table["target"] = target.reindex(table.index).fillna(0)
    table["change"] = change.reindex(table.index)
    moves = _adjusts(table["weight"], table["target"], config.rebalance_band)
    table["step"] = (table["target"] - table["weight"]).where(moves, 0)
    return Status(
        start=log["date"].min(),
        last_trade=log["date"].max(),
        day=day,
        value=value,
        cost=log.drop_duplicates("date")["cost"].sum(),
        first_cost=log["cost"].iloc[0],
        holdings=table.rename_axis("ticker").reset_index().sort_values(
            ["weight", "target"], ascending=False, ignore_index=True
        ),
        history=history(log, prices, days[days <= day], config.benchmarks)
        if set(log["ticker"]) <= set(prices)
        else None,
        recorded=recorded or log["date"].min(),
    )
