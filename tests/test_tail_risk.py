import io
import json
import urllib.error
from datetime import date

import numpy as np
import pandas as pd
import pytest

from tail_risk import github_issue, mailer, model, report
from tail_risk.__main__ import analyse, build_files
from tail_risk import basket as basket_module
from tail_risk import holdings, pdf
from tail_risk.basket import basket_close, changes, latest_basket, load_basket, select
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
         "weight": 1 / 12, "etf_count": 14, "as_of": pd.Timestamp("2024-05-30")}
    )
    return prices, basket


@pytest.fixture(scope="module")
def result(market):
    prices, basket = market
    return analyse(CONFIG, basket, prices, NOW)


# ---- 選股 ----

def site_data(**overrides):
    """仿照資料來源網站的格式。"""
    def fund(code, day, holdings):
        items = [{"code": c, "name": n, "value": v, "clear": v == 0} for c, n, v in holdings]
        return {"code": code, "date": day, "scale": 110, "holdings": items}

    funds = {
        "E1": fund("E1", "20261222", [("1111", "甲*", 60), ("2222", "乙", 50)]),
        "E2": fund("E2", "20261221", [("1111", "甲", 40), ("3333", "丙", 30), ("2222", "乙", 0)]),
        "X": fund("X", "20261222", [("3333", "丙", 100)]),
    } | overrides
    return "window.DATA = " + json.dumps({"etfs": list(funds.values())}) + ";\nwindow.OTHER = 1;"


def test_selection_follows_the_presentation_formula():
    positions, as_of = holdings.parse(site_data(), ["E1", "E2"])
    assert as_of == date(2026, 12, 21)  # 以最舊的一檔為準
    chosen = select(positions, 2, as_of)
    assert chosen["ticker"].tolist() == ["1111", "2222"]  # 不計入名單外的 X
    assert chosen["name"].tolist() == ["甲", "乙"]
    assert chosen["weight"].tolist() == pytest.approx([100 / 150, 50 / 150], abs=1e-6)
    assert chosen["etf_count"].tolist() == [2, 1]  # 已出清的不算


def test_incomplete_or_odd_holdings_are_rejected():
    with pytest.raises(ValueError, match="E9"):
        holdings.parse(site_data(), ["E1", "E9"])
    broken = {"code": "E2", "date": "20261222", "scale": 110,
              "holdings": [{"code": "1111", "name": "甲", "value": 0.4}]}
    with pytest.raises(ValueError, match="不合理"):
        holdings.parse(site_data(E2=broken), ["E1", "E2"])


def saved_basket(as_of="2026-12-07"):
    return pd.DataFrame(
        {"ticker": ["1111.TW", "4444.TWO"], "name": ["甲", "丁"], "weight": [0.6, 0.4],
         "etf_count": 2, "as_of": pd.Timestamp(as_of)}
    )


def test_latest_basket_uses_new_holdings_or_keeps_the_saved_one(monkeypatch):
    from dataclasses import replace

    config = replace(CONFIG, etfs=["E1", "E2"], top_n=2)
    monkeypatch.setattr(basket_module, "find_symbol", lambda code: f"{code}.TWO")
    monkeypatch.setattr(holdings, "fetch", lambda url: site_data())
    assert latest_basket(config, saved_basket())["ticker"].tolist() == ["1111.TW", "2222.TWO"]

    newer = saved_basket("2026-12-31")
    assert latest_basket(config, newer) is newer  # 網站倒退回舊資料
    monkeypatch.setattr(holdings, "fetch", lambda url: "<html>維護中</html>")
    old = saved_basket()
    assert latest_basket(config, old) is old


def test_changes_list_only_what_needs_action():
    old = pd.DataFrame({"ticker": list("ABCD"), "name": list("ABCD"), "weight": [0.40, 0.30, 0.20, 0.10]})
    new = pd.DataFrame({"ticker": list("ABCE"), "name": list("ABCE"), "weight": [0.45, 0.305, 0.17, 0.075]})
    table = changes(old, new, 0.01)
    assert list(zip(table["ticker"], table["kind"])) == [
        ("E", "新進"), ("D", "剔除"), ("A", "加重"), ("C", "減輕")
    ]
    assert changes(old, old, 0.01).empty


def test_saved_basket_is_complete():
    basket = load_basket(CONFIG.basket_file)
    assert len(basket) == CONFIG.top_n and len(CONFIG.etfs) == 14
    assert basket["weight"].sum() == pytest.approx(1)
    assert basket["ticker"].str.fullmatch(r"\d{4}\.TWO?").all()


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
    signal, table, stats = result[:3]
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
    assert any("持股資料停在" in note for note in report.notes(replace(opened, basket_stale=True)))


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
    mailer.send("主旨", "內文", '<img src="cid:risk.png">', {"risk.png": b"png", "w.pdf": b"%PDF"})
    assert calls[:2] == [("smtp.gmail.com", 465), ("a@example.com", "pw")]
    assert calls[2]["To"] == "b@example.com" and calls[2]["Subject"] == "主旨"
    image = next(part for part in calls[2].walk() if part.get_content_type() == "image/png")
    assert image["Content-ID"] == "<risk.png>" and image.get_content() == b"png"
    attachment, = calls[2].iter_attachments()
    assert attachment.get_filename() == "w.pdf" and attachment.get_content() == b"%PDF"
    assert calls[2].get_body(("plain",)).get_content().strip() == "內文"


def test_missing_mail_settings_fail_loudly(monkeypatch):
    for key in mailer.REQUIRED:
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(RuntimeError, match="SMTP_PASSWORD"):
        mailer.send("s", "t", "h", {})


class FakeGitHub:
    """記錄呼叫，並模擬 charts 分支是否已存在。"""

    def __init__(self, branch_exists):
        self.branch_exists, self.calls = branch_exists, []

    def __call__(self, request, timeout):
        path = request.full_url.split("/repos/owner/repo/")[1]
        payload = json.loads(request.data) if request.data else None
        self.calls.append((request.method, path, payload))
        if path.startswith("git/ref/") and not self.branch_exists:
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, None)
        reply = {"sha": path.split("/")[-1], "object": {"sha": "parent"}, "tree": {"sha": "old"},
                 "html_url": "https://example.com/1"}
        return io.BytesIO(json.dumps(reply).encode())


@pytest.fixture
def github(monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")

    def install(branch_exists=True):
        fake = FakeGitHub(branch_exists)
        monkeypatch.setattr(github_issue.urllib.request, "urlopen", fake)
        return fake

    return install


def test_issue_is_assigned_to_owner(github):
    fake = github()
    assert github_issue.available()
    assert github_issue.send("主旨", "內文") == "https://example.com/1"
    method, path, body = fake.calls[0]
    assert (method, path) == ("POST", "issues")
    assert body["title"] == "主旨" and body["assignees"] == ["owner"] and "內文" in body["body"]


@pytest.mark.parametrize("exists", [True, False])
def test_files_go_to_their_own_branch(github, exists):
    fake = github(exists)
    links = github_issue.upload({"w.pdf": b"%PDF"}, "2026-12-18")
    assert links == {
        "w.pdf": "https://raw.githubusercontent.com/owner/repo/commits/2026-12-18/w.pdf"
    }
    commit = next(p for _, path, p in fake.calls if path == "git/commits")
    tree = next(p for _, path, p in fake.calls if path == "git/trees")
    assert commit["parents"] == (["parent"] if exists else [])
    assert tree.get("base_tree") == ("old" if exists else None)  # 保留先前的週報
    method, path, _ = fake.calls[-1]
    assert (method, path) == (("PATCH", "git/refs/heads/charts") if exists else ("POST", "git/refs"))
    assert not any("main" in path for _, path, _ in fake.calls)


@pytest.mark.parametrize(
    "branch, statuses, expected",
    [
        ("charts", ["building", "built"], "https://owner.github.io/repo/2026-12-18/w.pdf"),
        ("charts", ["errored"], None),
        ("main", [], None),  # Pages 用在別的分支，不要動它
        (None, [], None),  # 沒有開啟 Pages
    ],
)
def test_pdf_opens_online_only_when_pages_is_ready(monkeypatch, branch, statuses, expected):
    calls, remaining = [], list(statuses)

    def fake_call(method, path, payload=None):
        calls.append((method, path))
        if path == "pages":
            if branch is None:
                raise urllib.error.HTTPError("", 404, "Not Found", {}, None)
            return {"html_url": "https://owner.github.io/repo/", "source": {"branch": branch}}
        return {"status": remaining.pop(0)} if path.endswith("latest") else {}

    monkeypatch.setattr(github_issue, "_call", fake_call)
    monkeypatch.setattr(github_issue.time, "sleep", lambda seconds: None)
    assert github_issue.publish_page("2026-12-18/w.pdf") == expected
    assert (("POST", "pages/builds") in calls) == (branch == "charts")


# ---- 圖表 ----

def test_holdings_list_every_stock_even_without_trades(market):
    prices, basket = market
    halted = prices | {"S3": prices["S3"][:"2024-05-20"]}
    holdings = analyse(CONFIG, basket, halted, NOW).holdings.set_index("ticker")
    assert len(holdings) == 12
    assert np.isnan(holdings.loc["S3", "weekly_return"]) and not holdings.loc["S3", "event_now"]
    close = prices["S1"]["Close"]
    assert holdings.loc["S1", "weekly_return"] == pytest.approx(
        close["2024-05-31"] / close["2024-05-24"] - 1
    )


def test_report_files_render_in_every_state(result):
    from dataclasses import replace

    halted = result.holdings.assign(weekly_return=np.nan, event_now=False)
    quiet = replace(result.signal, fraction=0.0, previous_fraction=0.0)
    calm = result.risk_history * 0.1
    for case in (result, result._replace(signal=quiet, holdings=halted, risk_history=calm)):
        files = build_files(CONFIG, case)
        document, *pages = files.values()
        assert list(files) == ["tail-risk-2024-05-31.pdf", "page-1.png", "page-2.png", "page-3.png"]
        assert document.startswith(b"%PDF")
        assert all(page.startswith(b"\x89PNG") for page in pages)


def test_risk_history_ends_with_this_weeks_signal(result):
    signal = result.signal
    assert result.risk_history.index[-1] == signal.week
    assert result.risk_history.iloc[-1] == pytest.approx(signal.probability / signal.base_rate)
    assert result.risk_history.index.is_monotonic_increasing


def test_mail_shows_every_page_without_opening_links(result):
    pages = [f"https://e.com/{i}.png" for i in (1, 2, 3)]
    body = report.render_markdown(result.signal, pages, None, "https://e.com/d.pdf")
    assert all(f"]({url})" in body for url in pages) and "[下載 PDF 存檔](https://e.com/d.pdf)" in body
    body = report.render_markdown(result.signal, pages, "https://e.com/w.pdf", "https://e.com/d.pdf")
    assert "[開啟 PDF 週報](https://e.com/w.pdf)" in body and "d.pdf" not in body
    assert "| --- |" not in body  # 表格都在頁面圖片裡
    html = report.render_html(result.signal, ["cid:page-1.png"])
    assert 'src="cid:page-1.png"' in html


def test_wrap_keeps_text_and_never_starts_with_punctuation():
    text = "回測用目前的三十檔往回推，" * 12
    lines = pdf._wrap(text, 24)
    assert "".join(lines) == text and len(lines) > 5
    assert not any(line.startswith("，") for line in lines)


def test_changes_appear_in_the_report(result):
    from dataclasses import replace

    old = result.holdings.assign(weight=1 / 11).iloc[1:]
    moved = replace(result.signal, changes=changes(old, result.holdings, 0.001),
                    previous_as_of=pd.Timestamp("2024-05-13"))
    rows = report.change_rows(moved)
    assert rows[0][:3] == ("股0 S0", "新進", "—")
    assert len(rows) == 9 and rows[-1][0] == "另有 4 檔"
    assert "持股異動" in report.render_text(moved, *result[1:4])
    assert build_files(CONFIG, result._replace(signal=moved))
