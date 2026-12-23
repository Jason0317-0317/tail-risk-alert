import argparse
import os
from dataclasses import replace

import pandas as pd

from . import github_issue, mailer, report
from .basket import basket_close, load_basket
from .config import Config, load_config
from .data import download_prices
from .features import build_panel
from .hedge import contracts, hedge_fraction, performance, simulate, weekly_beta
from .model import BASKET, evaluate, predict_week, walk_forward


def analyse(config: Config, basket: pd.DataFrame, prices, now: pd.Timestamp):
    closes = {ticker: frame["Close"] for ticker, frame in prices.items()}
    index = prices[config.index_ticker]
    value = basket_close(closes, basket, index.index)
    universe = {BASKET: value, config.index_ticker: index["Close"]}
    universe |= {ticker: closes[ticker] for ticker in basket["ticker"]}
    panel = build_panel(
        universe, closes[config.vix_ticker], config.tail_quantile, config.min_history_weeks, now
    )

    weeks = panel.loc[panel["ticker"] == BASKET, "week"].to_list()
    current, previous = predict_week(panel, weeks[-1]), predict_week(panel, weeks[-2])

    def fraction(row):
        return float(
            hedge_fraction(row["probability"] / row["base_rate"], config.full_hedge_multiple)
        )

    stocks = panel[(panel["week"] == weeks[-1]) & panel["ticker"].isin(basket["ticker"])]
    weakest = stocks.nsmallest(5, "weekly_return").merge(basket[["ticker", "name"]], on="ticker")
    signal = report.Signal(
        week=weeks[-1],
        probability=current["probability"],
        base_rate=current["base_rate"],
        weekly_return=current["weekly_return"],
        threshold=current["threshold"],
        event_now=bool(current["event_now"]),
        beta=float(weekly_beta(value, index["Close"])[weeks[-1]]),
        fraction=fraction(current),
        previous_fraction=fraction(previous),
        basket_as_of=basket["as_of"].max(),
        basket_stale=(now - basket["as_of"].max()).days > config.basket_max_age_days,
        weakest=weakest[["ticker", "name", "weekly_return", "event_now"]],
        quantile=config.tail_quantile,
    )
    oos = walk_forward(panel)
    returns = simulate(
        oos, value, index, config.full_hedge_multiple, config.hedge_cost_bps,
        config.hedge_carry_annual,
    )
    period = f"{returns.index[0].date()}～{returns.index[-1].date()}"
    index_level = float(index["Close"][: weeks[-1]].iloc[-1])
    return signal, performance(returns, config.tail_quantile), evaluate(oos), period, index_level


def main():
    parser = argparse.ArgumentParser(prog="tail_risk", description="每週尾部風險與對沖提醒")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="只印出結果，不寄信")
    args = parser.parse_args()

    config = load_config(args.config)
    basket = load_basket(config.basket_file)
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    prices = download_prices(
        [*basket["ticker"], config.index_ticker, config.vix_ticker], config.history_start
    )
    signal, table, stats, period, index_level = analyse(config, basket, prices, now)
    # 農曆年台股可能連休超過一週，超過兩週才視為資料異常
    if (now - signal.week).days > 14:
        raise RuntimeError(f"行情過舊，最新只到 {signal.week.date()}")

    title = report.subject(signal)
    print(f"# {title}\n\n{report.render_text(signal, table, stats, period)}")
    if args.dry_run:
        print("dry-run：未寄信")
        return
    if not report.should_send(signal, config.send_when):
        print("本週不需對沖，未寄信")
        return

    # 三項信箱設定都沒填時改用 GitHub Issue；只填一部分則視為設定錯誤，由 mailer 報錯
    if len(mailer.missing_settings()) == len(mailer.REQUIRED) and github_issue.available():
        url = github_issue.send(title, report.render_text(signal, table, stats, period))
        print(f"已建立 Issue，由 GitHub 寄出通知：{url}")
        return

    # 口數會透露組合規模，所以在印出紀錄之後才算，只出現在信裡
    portfolio_value = os.environ.get("PORTFOLIO_VALUE")
    if portfolio_value:
        count = contracts(
            float(portfolio_value.replace(",", "")), signal.ratio, index_level,
            config.contract_multiplier,
        )
        signal = replace(signal, contracts=count)
    mailer.send(
        title,
        report.render_text(signal, table, stats, period),
        report.render_html(signal, table, stats, period),
    )
    print("已寄出通知信")


if __name__ == "__main__":
    main()
