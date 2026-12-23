import io
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from tail_risk import github_issue, mailer, model, report
from tail_risk.__main__ import analyse
from tail_risk.basket import basket_close, load_basket, rebalance, select
from tail_risk.config import load_config
from tail_risk.features import FEATURES, weekly_frame
from tail_risk.hedge import contracts, hedge_fraction, performance, simulate, weekly_beta

NOW = pd.Timestamp("2024-06-01 00:17")  # 週六
CONFIG = load_config()


@pytest.fixture(scope="module")
def market():
    """波動會群聚的假行情：12 檔股票跟著大盤走，高波動期較容易出現尾部事件。"""
    rng = np.random.default_rng(7)
    days = pd.bdate_range(end="2024-05-31", periods=252 * 16)
    log_vol = np.zeros(len(days))
    for i in range(1, len(days)):
        log_vol[i] = 0.98 * log_vol[i - 1] + 0.12 * rng.normal()
    vol = 0.01 * np.exp(log_vol)
    index_return = vol * rng.normal(size=len(days))

    def frame(returns):
        close = pd.Series(100 * np.exp(np.cumsum(returns)), index=days)
        return pd.DataFrame({"Open": close.shift(1).fillna(100.0), "Close": close})

    prices = {f"S{i}": frame(1.2 * index_return + vol * rng.normal(size=len(days))) for i in range(12)}
    prices[CONFIG.index_ticker] = frame(index_return)
    prices[CONFIG.vix_ticker] = pd.DataFrame({"Open": 1600 * vol, "Close": 1600 * vol}, index=days)
    basket = pd.DataFrame(
        {"ticker": [f"S{i}" for i in range(12)], "name": [f"股{i}" for i in range(12)],
         "weight": 1 / 12, "etf_count": 14, "as_of": pd.Timestamp("2024-05-20")}
    )
    return prices, basket


@pytest.fixture(scope="module")
def result(market):
    prices, basket = market
    return analyse(CONFIG, basket, prices, NOW)


# ---- 選股 ----

def holdings():
    return pd.DataFrame(
        [("E1", "1111.TW", "甲", 60), ("E2", "1111.TW", "甲", 40), ("E1", "2222.TW", "乙", 50),
         ("E2", "3333.TW", "丙", 10), ("X", "3333.TW", "丙", 999)],
        columns=["etf", "ticker", "name", "value"],
    )


def test_select_sums_chosen_etfs_and_keeps_top_n():
    chosen = select(holdings(), ["E1", "E2"], 2, date(2026, 12, 7))
    assert chosen["ticker"].tolist() == ["1111.TW", "2222.TW"]
    assert chosen["weight"].tolist() == pytest.approx([100 / 150, 50 / 150])
    assert chosen["etf_count"].tolist() == [2, 1]


def test_select_rejects_missing_etf():
    with pytest.raises(ValueError, match="E3"):
        select(holdings(), ["E1", "E3"], 2, date(2026, 12, 7))


def test_rebalance_keeps_small_deviations():
    old = pd.DataFrame({"ticker": ["A", "B", "OUT"], "weight": [0.505, 0.30, 0.195]})
    new = pd.DataFrame({"ticker": ["A", "B", "IN"], "weight": [0.50, 0.35, 0.15]})
    assert rebalance(old, new, 0.01)["weight"].tolist() == pytest.approx(
        np.array([0.505, 0.35, 0.15]) / 1.005, abs=1e-6
    )


def test_basket_matches_presentation():
    basket = load_basket(CONFIG.basket_file).set_index("ticker")
    assert len(basket) == CONFIG.top_n and len(CONFIG.etfs) == 14
    assert basket.loc["2330.TW", "weight"] == pytest.approx(0.1790, abs=5e-5)
    assert basket["weight"].head(5).sum() == pytest.approx(0.4932, abs=1e-4)


def test_unlisted_stock_weight_is_redistributed():
    days = pd.bdate_range("2020-01-01", periods=200)
    a = pd.Series(1.01 ** np.arange(200), index=days)
    late = pd.Series(1.0, index=days[150:])  # 只有 50 天資料，還不能納入
    basket = pd.DataFrame({"ticker": ["A", "B"], "weight": [0.5, 0.5]})
    value = basket_close({"A": a, "B": late}, basket, days, min_stocks=1)
    assert value.pct_change().dropna().to_numpy() == pytest.approx(0.01)


# ---- 沒有偷看未來 ----

def test_past_rows_do_not_change_when_future_arrives(market):
    prices, _ = market
    close, vix = prices["S1"]["Close"], prices[CONFIG.vix_ticker]["Close"]
    cut = pd.Timestamp("2020-01-04")
    full = weekly_frame(close, vix, 0.05, 156, NOW)
    early = weekly_frame(close[:cut], vix[:cut], 0.05, 156, cut)
    columns = FEATURES + ["threshold", "event_now"]
    pd.testing.assert_frame_equal(full.loc[early.index, columns], early[columns], check_freq=False)


def test_target_is_next_week_below_threshold_and_open_week_is_excluded(market):
    prices, _ = market
    close, vix = prices["S1"]["Close"], prices[CONFIG.vix_ticker]["Close"]
    frame = weekly_frame(close, vix, 0.05, 156, NOW)
    expected = frame["weekly_return"].shift(-1)[:-1] <= frame["threshold"][:-1]
    assert (frame["target"][:-1] == expected).all() and np.isnan(frame["target"].iloc[-1])
    friday_noon = weekly_frame(close, vix, 0.05, 156, pd.Timestamp("2024-05-31 12:00"))
    assert friday_noon.index[-1] == pd.Timestamp("2024-05-24")


def test_training_only_uses_known_labels(market, monkeypatch):
    prices, basket = market
    trained, original = [], model.fit
    monkeypatch.setattr(
        model, "fit", lambda rows: trained.append(rows["label_week"].max()) or original(rows)
    )
    signal, *_ = analyse(CONFIG, basket, prices, NOW)
    assert trained[0] == signal.week  # 最新一週
    assert trained[1] < signal.week  # 重現上週的建議時，看不到本週
    assert trained[2:] == sorted(trained[2:])


# ---- 對沖 ----

def test_hedge_fraction_and_contracts():
    assert hedge_fraction(np.array([0.5, 1, 2, 3, 9]), 3).tolist() == [0, 0, 0.5, 1, 1]
    assert contracts(1_000_000, 1.2, 40_000, 10) == 3


def test_simulation_trades_at_next_open():
    """週五收盤 100，週一跳空到 90 才成交，之後跌到 81：空單只賺到 10%，賺不到跳空。"""
    days = pd.bdate_range("2020-01-06", periods=260)
    wiggle = 1 + 0.001 * (-1.0) ** np.arange(260)
    close = pd.Series(100 * wiggle, index=days)
    opening = close.shift(1).fillna(100.0)
    crash = days[250]
    assert crash.day_name() == "Monday"
    opening[crash:], close[crash:] = 90.0, 81.0
    index = pd.DataFrame({"Open": opening, "Close": close})
    signal_week = crash - pd.Timedelta(days=3)
    weeks = pd.date_range(end=signal_week, periods=10, freq="W-FRI")
    oos = pd.DataFrame(
        {"week": weeks, "label_week": weeks + pd.Timedelta(days=7), "base_rate": 0.05,
         "probability": [0.05] * 9 + [0.5], "vol_vs_normal": 0.0}
    )
    returns = simulate(oos, close, index, 3, cost_bps=0, carry=0)
    last = returns.iloc[-1]
    assert returns.index[-1] == signal_week + pd.Timedelta(days=7)
    assert last["none"] == pytest.approx(-0.19, abs=2e-3)
    assert last["ml"] - last["none"] == pytest.approx(0.09, abs=2e-3)


def test_full_analysis(result):
    signal, table, stats, _, _ = result
    assert signal.week == pd.Timestamp("2024-05-31")
    assert 0 < signal.probability < 1 and 0 <= signal.fraction <= 1
    assert signal.beta == pytest.approx(1.2, abs=0.25)
    assert not signal.basket_stale
    assert stats["events"] > 10 and stats["auc"] > 0.55
    assert table.loc["ml", "tail_mean"] > table.loc["none", "tail_mean"]


def test_drawdown_counts_loss_from_the_first_week():
    table = performance(pd.DataFrame({"none": [-0.2, 0.1]}), 0.05)
    assert table.loc["none", "max_drawdown"] == pytest.approx(-0.2)


# ---- 報告與寄信 ----

def test_report_covers_opening_and_closing_a_hedge(result):
    from dataclasses import replace

    signal, *rest = result
    quiet = replace(signal, fraction=0.0, previous_fraction=0.0, event_now=False)
    close_out = replace(quiet, previous_fraction=0.5)
    opened = replace(quiet, fraction=0.5)
    assert not report.should_send(quiet, "alert") and report.should_send(quiet, "always")
    assert report.should_send(close_out, "alert") and "可平掉" in report.subject(close_out)
    assert report.should_send(opened, "alert") and "建立對沖" in report.subject(opened)
    assert "口" not in report.render_text(opened, *rest[:3])
    assert "放空 3 口" in report.render_text(replace(opened, contracts=3), *rest[:3])
    assert "請更新 basket.csv" in report.render_html(replace(opened, basket_stale=True), *rest[:3])


def test_mail_is_sent_with_login(monkeypatch):
    calls = []

    class FakeSMTP:
        def __init__(self, host, port, timeout):
            calls.append((host, port))

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def login(self, user, password):
            calls.append((user, password))

        def send_message(self, message):
            calls.append(message)

    monkeypatch.setattr(mailer.smtplib, "SMTP_SSL", FakeSMTP)
    for key, value in {"SMTP_USER": "a@example.com", "SMTP_PASSWORD": "pw",
                       "MAIL_TO": "b@example.com", "SMTP_HOST": "", "SMTP_PORT": ""}.items():
        monkeypatch.setenv(key, value)
    mailer.send("主旨", "內文", "<p>內文</p>")
    assert calls[:2] == [("smtp.gmail.com", 465), ("a@example.com", "pw")]
    assert calls[2]["To"] == "b@example.com" and calls[2]["Subject"] == "主旨"


def test_missing_mail_settings_fail_loudly(monkeypatch):
    for key in mailer.REQUIRED:
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(RuntimeError, match="SMTP_PASSWORD"):
        mailer.send("s", "t", "h")


def test_issue_is_assigned_to_owner(monkeypatch):
    sent = []

    def fake_urlopen(request, timeout):
        sent.append(request)
        return io.BytesIO(b'{"html_url": "https://example.com/1"}')

    monkeypatch.setattr(github_issue.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    assert github_issue.available()
    assert github_issue.send("主旨", "內文") == "https://example.com/1"
    body = json.loads(sent[0].data)
    assert sent[0].full_url.endswith("/repos/owner/repo/issues")
    assert body["title"] == "主旨" and body["assignees"] == ["owner"] and "內文" in body["body"]
