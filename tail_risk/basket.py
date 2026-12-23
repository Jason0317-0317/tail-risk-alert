"""選股：把主動 ETF 持股彙整成前 N 大、金額加權的組合。"""

import argparse
from datetime import date

import pandas as pd

from .config import load_config

COLUMNS = ["ticker", "name", "weight", "etf_count", "as_of"]


def load_basket(path: str) -> pd.DataFrame:
    basket = pd.read_csv(path, parse_dates=["as_of"])
    if basket["ticker"].duplicated().any() or (basket["weight"] <= 0).any():
        raise ValueError(f"{path} 有重複代號或不合理的權重")
    basket["weight"] /= basket["weight"].sum()
    return basket


def select(holdings: pd.DataFrame, etfs, top_n: int, as_of: date) -> pd.DataFrame:
    """holdings 欄位：etf, ticker, name, value（同一種金額單位即可）。"""
    missing = sorted(set(etfs) - set(holdings["etf"]))
    if missing:
        raise ValueError(f"持股檔缺少這些 ETF：{', '.join(missing)}")
    kept = holdings[holdings["etf"].isin(etfs) & (holdings["value"] > 0)]
    total = kept.groupby("ticker").agg(
        name=("name", "first"), value=("value", "sum"), etf_count=("etf", "nunique")
    )
    top = total.sort_values("value", ascending=False).head(top_n).reset_index()
    top["weight"] = top["value"] / top["value"].sum()
    top["as_of"] = as_of
    return top[COLUMNS]


def rebalance(old: pd.DataFrame, new: pd.DataFrame, band: float) -> pd.DataFrame:
    """進出名單照新名單；續留者偏離未超過 band 就維持舊權重。"""
    previous = new["ticker"].map(old.set_index("ticker")["weight"])
    keep = (new["weight"] - previous).abs() <= band
    weight = new["weight"].where(~keep, previous)
    return new.assign(weight=(weight / weight.sum()).round(6))


def basket_close(closes, basket: pd.DataFrame, trading_days, min_stocks: int = 10) -> pd.Series:
    """以固定權重合成組合淨值；尚未上市的個股先排除，權重按比例分給其他股票。"""
    weights = basket.set_index("ticker")["weight"]
    returns = pd.DataFrame({t: closes[t].pct_change() for t in weights.index})
    returns = returns.where(returns.notna().cumsum() > 60)  # 略過上市初期沒有漲跌幅限制的階段
    returns = returns[returns.index.isin(trading_days)]
    available = returns.notna()
    daily = (returns.fillna(0) * weights).sum(axis=1) / (available * weights).sum(axis=1)
    daily = daily[available.sum(axis=1) >= min(min_stocks, len(weights))]
    return 100 * (1 + daily).cumprod()


def main():
    parser = argparse.ArgumentParser(
        prog="tail_risk.basket", description="用新的 ETF 持股明細重算 basket.csv"
    )
    parser.add_argument("holdings", help="CSV，欄位：etf,ticker,name,value")
    parser.add_argument("--as-of", type=date.fromisoformat, required=True, help="持股資料日")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    config = load_config(args.config)
    old = load_basket(config.basket_file)
    holdings = pd.read_csv(args.holdings, dtype={"etf": str, "ticker": str})
    new = rebalance(
        old, select(holdings, config.etfs, config.top_n, args.as_of), config.rebalance_band
    )
    new.to_csv(config.basket_file, index=False, lineterminator="\n")
    print("新進：", "、".join(new.loc[~new["ticker"].isin(old["ticker"]), "name"]) or "無")
    print("剔除：", "、".join(old.loc[~old["ticker"].isin(new["ticker"]), "name"]) or "無")


if __name__ == "__main__":
    main()
