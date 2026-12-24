import argparse
import os
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from . import github_issue, holdings, listed, mailer, pdf, report, simulation, tracking
from .basket import changes, latest_basket, load_basket
from .config import Config, load_config
from .data import download_prices, fill_index, fill_stock
from .features import MARKET_TICKERS, build_panel, market_features
from .hedge import contracts, hedge_fraction, performance, simulate
from .model import CURRENT, MARKET, new_model, predict_week, walk_forward
from .score import evaluate


class Analysis(NamedTuple):
    signal: report.Signal
    performance: pd.DataFrame
    stats: dict[str, dict]  # 每個模型的樣本外表現
    period: str
    index_level: float
    holdings: pd.DataFrame  # ticker, name, weight, weekly_return, event_now
    risk_history: pd.DataFrame  # 每個模型一欄，機率是平常的幾倍
    weekly: pd.DataFrame  # 大盤每週報酬：none、current、new 等
    log: pd.DataFrame  # tracking.py 的實際追蹤紀錄
    sources: pd.DataFrame | None = None  # 各 ETF 的持股來源；沿用上次組合時為 None
    simulated: simulation.Status | None = None  # 模擬持股；缺行情時為 None


def weekly_holdings(basket, closes, panel, week) -> pd.DataFrame:
    """組合每檔的權重與本週漲跌；整週沒有交易的個股報酬為空值。"""
    returns = {
        ticker: closes[ticker].resample("W-FRI").last().dropna().pct_change().get(week)
        for ticker in basket["ticker"]
    }
    events = panel[panel["week"] == week].set_index("ticker")["event_now"]
    return basket[["ticker", "name", "weight"]].assign(
        weekly_return=basket["ticker"].map(returns).astype(float),
        event_now=basket["ticker"].map(events).eq(True),
    )


def load_market(config: Config, prices, now: pd.Timestamp) -> pd.DataFrame | None:
    """新模型用的國際市場資料。抓不到時只少了新模型，現行模型照常執行。"""
    try:
        missing = [ticker for ticker in MARKET_TICKERS if ticker not in prices]
        market = prices | download_prices(missing, config.history_start)
        return market_features({t: market[t]["Close"] for t in MARKET_TICKERS}, now)
    except (RuntimeError, ValueError) as error:
        print(f"新模型本週沒有預測：{error}")
        return None


def update_simulation(config: Config, saved, basket, prices, now: pd.Timestamp):
    """回傳 (調整紀錄, 目前狀態)。缺行情時狀態為 None，調整留到下次執行再補。"""
    log = simulation.load(config.simulation_file)
    needed = {*simulation.latest(log)["ticker"], *saved["ticker"], *config.benchmarks.values()}
    try:
        prices = prices | download_prices(sorted(needed - set(prices)), config.history_start, attempts=2)
    except RuntimeError as error:
        print(f"模擬持股本週沒有更新：{error}")
        return log, None
    try:  # 走勢圖還要用到已經賣掉的個股；下市後可能抓不到，不該影響其他部分
        prices |= download_prices(sorted({*log["ticker"]} - set(prices)), config.history_start, attempts=2)
    except RuntimeError as error:
        print(f"模擬績效本週沒有走勢圖：{error}")
    until = (now - pd.Timedelta(hours=6)).normalize()  # 台股 13:30 收盤，之後才有當天的收盤價
    days = simulation.trading_days(saved, prices)
    days = days[(days >= log["date"].min()) & (days <= until)]
    prices = {ticker: fill_stock(ticker, frame, days) for ticker, frame in prices.items()}
    # 用上次存下的組合調整，它在交易日之前就已公布
    log = simulation.update(log, saved, prices, config, until)
    if log.empty:
        return log, None
    whole = log
    past = simulation.load(config.history_file)
    if not past.empty:
        begin = str((past["date"].min() - pd.Timedelta(days=10)).date())
        try:  # 接上重建的部分，要用到當時持有過的個股
            prices |= download_prices(sorted({*past["ticker"]} - set(prices)), begin, attempts=2)
            whole = simulation.join(past, log, prices, config)
        except RuntimeError as error:
            print(f"投資組合本週只顯示實際記錄的部分：{error}")
    return log, simulation.status(whole, basket, prices, config, until, log["date"].min())


def build_files(config: Config, analysis: Analysis) -> dict[str, bytes]:
    """單純持有與 ML 對沖兩份 PDF，以及每一頁的圖片。"""
    files = {}
    for document in report.DOCUMENTS:
        content, pages = pdf.build(document, analysis, config.full_hedge_multiple)
        files[f"{document.slug}-{analysis.signal.week.date()}.pdf"] = content
        files |= {f"{document.slug}-{i}.png": page for i, page in enumerate(pages, 1)}
    return files


def analyse(
    config: Config, basket: pd.DataFrame, prices, now: pd.Timestamp,
    market: pd.DataFrame | None = None, log: pd.DataFrame | None = None,
) -> Analysis:
    closes = {ticker: frame["Close"] for ticker, frame in prices.items()}
    index = prices[config.index_ticker]
    universe = {MARKET: index["Close"]} | {ticker: closes[ticker] for ticker in basket["ticker"]}
    panel = build_panel(
        universe, closes[config.vix_ticker], config.tail_quantile, config.min_history_weeks, now
    )
    models = {"current": CURRENT}
    if market is not None:
        panel = panel.join(market, on="week")
        models["new"] = new_model(market.columns)

    weeks = panel.loc[panel["ticker"] == MARKET, "week"].to_list()
    forecasts, risk = {}, {}
    oos = {name: walk_forward(panel, model) for name, model in models.items()}
    for name, model in models.items():
        current, previous = (predict_week(panel, week, model) for week in (weeks[-1], weeks[-2]))
        fraction, previous_fraction = (
            float(hedge_fraction(row["probability"] / row["base_rate"], config.full_hedge_multiple))
            for row in (current, previous)
        )
        forecasts[name] = report.Forecast(
            current["probability"], current["base_rate"], fraction, previous_fraction
        )
        risk[name] = oos[name].set_index("week").eval("probability / base_rate")
        risk[name][weeks[-1]] = forecasts[name].multiple

    holdings = weekly_holdings(basket, closes, panel, weeks[-1])
    signal = report.Signal(
        week=weeks[-1],
        forecasts=forecasts,
        weekly_return=current["weekly_return"],
        threshold=current["threshold"],
        event_now=bool(current["event_now"]),
        basket_as_of=basket["as_of"].max(),
        basket_stale=(now - basket["as_of"].max()).days > config.basket_max_age_days,
        weakest=holdings.nsmallest(5, "weekly_return"),
        quantile=config.tail_quantile,
    )
    returns = simulate(
        oos, index, config.full_hedge_multiple, config.hedge_cost_bps, config.hedge_carry_annual
    )
    log = tracking.settle(
        tracking.empty() if log is None else log, index, weeks[-1],
        config.hedge_cost_bps, config.hedge_carry_annual,
    )
    return Analysis(
        signal=signal,
        performance=performance(returns, config.tail_quantile),
        stats={name: evaluate(rows, config.full_hedge_multiple) for name, rows in oos.items()},
        period=f"{returns.index[0].date()}～{returns.index[-1].date()}",
        index_level=float(index["Close"][: weeks[-1]].iloc[-1]),
        holdings=holdings,
        risk_history=pd.DataFrame(risk),
        weekly=returns,
        log=tracking.record(log, signal, now),
    )


def main():
    parser = argparse.ArgumentParser(prog="tail_risk", description="每週尾部風險與對沖提醒")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--dry-run", action="store_true", help="只印出結果，不寄信")
    parser.add_argument("--save", type=Path, metavar="資料夾", help="把 PDF 週報與圖片另存到資料夾")
    args = parser.parse_args()

    config = load_config(args.config)
    saved = load_basket(config.basket_file)
    listing = listed.load()
    basket, sources = latest_basket(config, saved, listing.stocks)
    unseen = holdings.new_etfs(config.holdings_url, listing.etfs, {*config.etfs, *config.skipped_etfs})
    now = pd.Timestamp.now(tz="UTC").tz_localize(None)
    prices = download_prices(
        [*basket["ticker"], config.index_ticker, config.vix_ticker], config.history_start
    )
    prices[config.index_ticker] = fill_index(
        prices[config.index_ticker], simulation.trading_days(basket, prices)
    )
    log = tracking.load(config.tracking_file)
    analysis = analyse(config, basket, prices, now, load_market(config, prices, now), log)
    adjustments, simulated = update_simulation(config, saved, basket, prices, now)
    analysis = analysis._replace(
        sources=sources,
        simulated=simulated,
        signal=replace(
            analysis.signal,
            changes=changes(saved, basket, config.rebalance_band),
            previous_as_of=saved["as_of"].max(),
            # 名單不完整又沒有發現時，不能說「沒有新 ETF」
            new_etfs=None if listing.stocks is None and not unseen else unseen,
        ),
    )
    signal = analysis.signal
    # 農曆年台股可能連休超過一週，超過兩週才視為資料異常
    if (now - signal.week).days > 14:
        raise RuntimeError(f"行情過舊，最新只到 {signal.week.date()}")

    title = report.subject(signal)
    print(f"# {title}\n\n{report.render_text(analysis)}\n{report.render_holdings(sources, simulated)}")
    files = build_files(config, analysis)
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            (args.save / name).write_bytes(content)
    if args.dry_run:
        print("dry-run：未寄信")
        return
    # 存起來給下次比較異動，抓不到新資料時也能沿用
    if basket is not saved:
        basket.to_csv(config.basket_file, index=False, lineterminator="\n")
    tracking.save(analysis.log, config.tracking_file)
    simulation.save(adjustments, config.simulation_file)
    if not report.should_send(signal, config.send_when):
        print("本週不需對沖，未寄信")
        return

    # 三項信箱設定都沒填時改用 GitHub Issue；只填一部分則視為設定錯誤，由 mailer 報錯
    if len(mailer.missing_settings()) == len(mailer.REQUIRED) and github_issue.available():
        folder = str(signal.week.date())
        links = github_issue.upload(files, folder)
        url = github_issue.send(title, report.render_markdown(analysis, links, github_issue.publish_page(folder)))
        print(f"已建立 Issue，由 GitHub 寄出通知：{url}")
        return

    # 口數會透露部位大小，所以在印出紀錄之後才算，只出現在信裡
    portfolio_value = os.environ.get("PORTFOLIO_VALUE")
    if portfolio_value:
        value = float(portfolio_value.replace(",", ""))
        counts = {
            name: contracts(value, signal.forecasts[name].fraction, analysis.index_level, config.contract_multiplier)
            for name in signal.forecasts
        }
        analysis = analysis._replace(signal=replace(signal, contracts=counts))
        files = build_files(config, analysis)
    mailer.send(
        title,
        report.render_text(analysis),
        report.render_html(analysis, {name: f"cid:{name}" for name in files}),
        files,
    )
    print("已寄出通知信")


if __name__ == "__main__":
    main()
