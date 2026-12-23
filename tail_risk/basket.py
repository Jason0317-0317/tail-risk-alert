"""選股：把主動 ETF 持股彙整成前 N 大、金額加權的組合。"""

from datetime import date

import pandas as pd

from . import holdings
from .data import find_symbol

COLUMNS = ["ticker", "name", "weight", "etf_count", "as_of"]


def load_basket(path: str) -> pd.DataFrame:
    basket = pd.read_csv(path, parse_dates=["as_of"])
    if basket["ticker"].duplicated().any() or (basket["weight"] <= 0).any():
        raise ValueError(f"{path} 有重複代號或不合理的權重")
    basket["weight"] /= basket["weight"].sum()
    return basket


def select(positions: pd.DataFrame, top_n: int, as_of: date) -> pd.DataFrame:
    """個股權重＝該股在各 ETF 的持股市值加總 ÷ 前 N 檔的持股市值加總。"""
    held = positions[positions["value"] > 0]
    total = held.groupby("ticker").agg(
        name=("name", "first"), value=("value", "sum"), etf_count=("etf", "nunique")
    )
    top = total.sort_values("value", ascending=False).head(top_n).reset_index()
    if len(top) < top_n:
        raise ValueError(f"只有 {len(top)} 檔持股，不足前 {top_n} 大")
    top["weight"] = (top["value"] / top["value"].sum()).round(6)
    top["as_of"] = pd.Timestamp(as_of)
    return top[COLUMNS]


def latest_basket(config, saved: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """抓最新持股重算組合，回傳 (組合, 各 ETF 的資料來源)。

    抓不到或資料異常時沿用上次的組合，來源為 None，週報會標示資料日。
    """
    try:
        positions, sources = holdings.latest(config.holdings_url, config.etfs, config.watch_etfs)
        as_of = sources.loc[sources["kind"] == holdings.SELECTED, "day"].min()
        basket = select(positions[positions["etf"].isin(config.etfs)], config.top_n, as_of)
        inside = positions[positions["ticker"].isin(basket["ticker"])].groupby("etf")["value"].sum()
        sources["overlap"] = sources["etf"].map(inside).fillna(0) / sources["value"]
        if as_of < saved["as_of"].max().date():
            raise ValueError(f"網站的資料日 {as_of} 比上次還舊")
        symbols = {symbol.split(".")[0]: symbol for symbol in saved["ticker"]}
        basket["ticker"] = [symbols.get(t) or find_symbol(t) for t in basket["ticker"]]
        return basket, sources
    except Exception as error:  # 網站改版或斷線的錯誤種類很多，都不該讓週報停擺
        print(f"抓取最新持股失敗，沿用上次的組合：{type(error).__name__}: {error}")
        return saved, None


def changes(old: pd.DataFrame, new: pd.DataFrame, band: float) -> pd.DataFrame:
    """和上次相比需要調整的個股：新進、剔除，以及權重變動超過 band 的續留股。"""
    merged = old[["ticker", "name", "weight"]].merge(
        new[["ticker", "name", "weight"]], on="ticker", how="outer", suffixes=("_old", "_new")
    )
    before, after = merged["weight_old"].fillna(0), merged["weight_new"].fillna(0)
    moved = after - before
    kind = pd.Series("加重", index=merged.index).where(moved > 0, "減輕")
    kind = kind.mask(before == 0, "新進").mask(after == 0, "剔除")
    table = pd.DataFrame(
        {
            "name": merged["name_new"].fillna(merged["name_old"]),
            "ticker": merged["ticker"],
            "kind": kind,
            "before": before,
            "after": after,
        }
    )
    table = table[kind.isin(["新進", "剔除"]) | (moved.abs() > band)]
    order = {"新進": 0, "剔除": 1, "加重": 2, "減輕": 3}
    return table.sort_values(
        ["kind", "after"], key=lambda c: c.map(order) if c.name == "kind" else -c, ignore_index=True
    )
