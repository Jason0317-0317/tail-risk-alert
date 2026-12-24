import io
import json
import urllib.error
from datetime import date

import numpy as np
import pandas as pd
import pytest

from tail_risk import github_issue, mailer, model, report, tracking
from tail_risk import __main__ as program
from tail_risk.__main__ import analyse, build_files
from tail_risk import basket as basket_module
from tail_risk import database, holdings, issuers, listed, past, pdf, simulation
from tail_risk.basket import changes, latest_basket, load_basket, select
from tail_risk.config import load_config
from tail_risk.data import clean, fill_index, fill_stock
from tail_risk.features import FEATURES, MARKET_TICKERS, market_features, weekly_frame
from tail_risk.hedge import contracts, hedge_fraction, performance, simulate
from tail_risk.score import evaluate, ranking_score

NOW = pd.Timestamp("2024-06-01 00:17")  # 週六
CONFIG = load_config()
FILES = [
    "holding-2024-05-31.pdf", *(f"holding-{i}.png" for i in range(1, 5)),
    "ml-hedge-2024-05-31.pdf", *(f"ml-hedge-{i}.png" for i in range(1, 4)),
]
LINKS = {name: f"https://e.com/{name}" for name in FILES}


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
def world():
    """國際市場的假行情，只用來確認流程。"""
    rng = np.random.default_rng(3)
    days = pd.bdate_range(end="2024-05-31", periods=252 * 16)
    return {
        ticker: pd.Series(50 * np.exp(np.cumsum(rng.normal(0, 0.01, len(days)))), index=days)
        for ticker in MARKET_TICKERS
    }


@pytest.fixture(scope="module")
def result(market, world):
    prices, basket = market
    return analyse(CONFIG, basket, prices, NOW, market_features(world, NOW))


@pytest.fixture(scope="module")
def without_new(market):
    prices, basket = market
    return analyse(CONFIG, basket, prices, NOW)


# ---- 選股 ----

def site_data(**overrides):
    """仿照資料來源網站的格式。"""
    def fund(code, day, holdings):
        items = [{"code": c, "name": n, "value": v, "lots": v * 10, "clear": v == 0} for c, n, v in holdings]
        return {"code": code, "date": day, "scale": 110, "holdings": items}

    funds = {
        "E1": fund("E1", "20261222", [("1111", "甲*", 60), ("2222", "乙", 50)]),
        "E2": fund("E2", "20261221", [("1111", "甲", 40), ("3333", "丙", 30), ("2222", "乙", 0)]),
        "X": fund("X", "20261222", [("3333", "丙", 100)]),
    } | overrides
    return "window.DATA = " + json.dumps({"etfs": list(funds.values())}) + ";\nwindow.OTHER = 1;"


def official(day, *rows):
    """仿照 issuers.read 的結果。rows 是（代號, 名稱, 股數, 金額, 權重）。"""
    return issuers.Fund(day, pd.DataFrame(rows, columns=["ticker", "name", "shares", "amount", "weight"]))


def test_selection_follows_the_presentation_formula():
    positions, sources = holdings.combine({}, holdings.parse(site_data(), ["E1", "E2"]), ["E1", "E2"])
    assert sources["day"].min() == date(2026, 12, 21)
    chosen = select(positions, 2, date(2026, 12, 21))
    assert chosen["ticker"].tolist() == ["1111", "2222"]  # 不計入名單外的 X
    assert chosen["name"].tolist() == ["甲", "乙"]
    assert chosen["weight"].tolist() == pytest.approx([100 / 150, 50 / 150], abs=1e-6)
    assert chosen["etf_count"].tolist() == [2, 1]  # 已出清的不算


def test_incomplete_or_odd_holdings_are_rejected(capsys):
    with pytest.raises(ValueError, match="E9"):
        holdings.combine({}, holdings.parse(site_data(), ["E1", "E9"]), ["E1", "E9"])
    broken = {"code": "E2", "date": "20261222", "scale": 110,
              "holdings": [{"code": "1111", "name": "甲", "value": 0.4, "lots": 1, "clear": False}]}
    assert list(holdings.parse(site_data(E2=broken), ["E1", "E2"])) == ["E1"]
    assert "不合理" in capsys.readouterr().out


def test_official_shares_come_first_and_are_checked(capsys):
    day = date(2026, 12, 22)
    backup = holdings.parse(site_data(E2=json.loads(site_data()[14:].split(";")[0])["etfs"][0] | {"code": "E2"}), ["E1", "E2"])
    # 甲每股 10,000 元；乙沒有公布金額，用權重回推
    full = official(day, ("1111", "甲公司", 600_000, 6e9, 54.0), ("2222", "乙公司", 500_000, None, 45.0))
    partial = official(day, ("1111", "甲公司", 600_000, 6e9, 54.0))
    funds = holdings.add_values({"E1": full, "E2": partial})
    assert funds["E1"].rows["value"].tolist() == pytest.approx([60, 50])
    positions, sources = holdings.combine(funds, backup, ["E1", "E2"])
    assert sources["source"].tolist() == [holdings.OFFICIAL, holdings.BACKUP]  # 不完整的改用備援
    assert sources["check"].tolist() == ["一致", "—"]
    assert set(positions["name"]) == {"甲", "乙"}  # 統一用簡稱
    assert "E2 的官網資料不完整" in capsys.readouterr().out

    moved = full._replace(rows=full.rows.assign(shares=[600_999, 510_000]))
    assert holdings.compare(moved, backup["E1"]) == "1 檔不同"
    assert holdings.compare(full._replace(day=date(2026, 12, 23)), backup["E1"]) == "資料日不同"
    alone, sources = holdings.combine(funds, {}, ["E1", "E2"])  # 備援網站停擺時只用官網
    assert sources["check"].tolist() == ["無法核對"] * 2 and len(alone) == 3


# ---- 每日持股資料庫 ----

def stored(day, etf, source=database.OFFICIAL, **shares):
    return pd.DataFrame(
        [(pd.Timestamp(day), etf, t, n, 10.0 * n, 50.0, source) for t, n in shares.items()], columns=database.COLUMNS
    )


def test_database_keeps_what_was_recorded(tmp_path):
    assert database.load(tmp_path).empty
    first = pd.concat([stored("2026-11-30", "E1", A=5, B=9), stored("2026-12-01", "E1", A=6),
                       stored("2026-12-01", "E2", database.BACKUP, C=1)])
    assert database.add(first, tmp_path) == 3
    assert sorted(f.name for f in tmp_path.glob("*.csv")) == ["2026-11.csv", "2026-12.csv"]
    before = (tmp_path / "2026-12.csv").read_text()
    # 已經記下的不改寫；備援資料會換成官網資料，反過來不行
    assert database.add(stored("2026-12-01", "E1", A=999), tmp_path) == 0
    assert database.add(stored("2026-12-01", "E1", database.BACKUP, A=999), tmp_path) == 0
    assert (tmp_path / "2026-12.csv").read_text() == before
    assert database.add(stored("2026-12-01", "E2", C=2, D=3), tmp_path) == 1
    data = database.load(tmp_path)
    assert data[data["etf"] == "E2"][["ticker", "shares"]].values.tolist() == [["D", 3], ["C", 2]]
    assert len(data) == 5 and data["day"].is_monotonic_increasing

    database.add_names({"A": "甲", "B": "乙"}, tmp_path)
    database.add_names({"A": "甲公司", "C": "丙"}, tmp_path)
    database.build_sqlite(tmp_path, tmp_path / "h.db")
    database.build_sqlite(tmp_path, tmp_path / "h.db")  # 重做一次也不會重複
    import sqlite3

    query = "SELECT 日期, 股票名稱, 股數 FROM 持股明細 WHERE ETF = 'E1' ORDER BY 日期, 股數"
    connection = sqlite3.connect(tmp_path / "h.db")
    assert connection.execute(query).fetchall() == [("2026-11-30", "甲", 5), ("2026-11-30", "乙", 9), ("2026-12-01", "甲", 6)]
    connection.close()


def test_backfill_asks_week_ends_first_and_skips_what_is_known():
    days = pd.bdate_range("2026-12-07", "2026-12-16")  # 週一到隔週三
    have = pd.concat([stored("2026-12-10", "00980A", A=1), stored("2026-12-09", "00980A", database.BACKUP, A=1)])
    empty = pd.DataFrame({"day": ["2026-12-08"], "etf": ["00980A"]})
    start = {"00980A": date(2026, 12, 8), "00982A": date(2026, 12, 11), "00405A": date(2026, 12, 8)}
    groups = database.wanted(CONFIG.etfs, start, days, have, empty)
    assert set(groups) == {"野村", "群益"}  # 富邦的官網查不到以前的持股
    # 週五優先，其餘從新到舊；最後一天由每天的抓取負責；備援的那天要重查
    assert [day.day for _, day, _ in groups["野村"]] == [11, 15, 14, 9]
    assert all(day == asked for _, day, asked in groups["野村"])
    # 群益用下一個交易日查詢，週五的持股要用週一查
    assert groups["群益"][0] == ("00982A", date(2026, 12, 11), date(2026, 12, 14))


def test_backfill_tells_missing_data_from_a_broken_site(monkeypatch):
    monkeypatch.setattr(database.time, "sleep", lambda seconds: None)
    fund = official(date(2026, 12, 9), ("1111", "甲", 1000, None, 90.0))
    answers = {7: ValueError("沒有持股檔案"), 8: ConnectionResetError(), 9: fund, 10: fund, 11: ValueError("x")}

    def read(code, asked, site):
        if isinstance(answers[asked.day], Exception):
            raise answers[asked.day]
        return answers[asked.day]

    monkeypatch.setattr(issuers, "read", read)
    items = [("E1", date(2026, 12, d), date(2026, 12, d)) for d in (7, 8, 9, 10, 11)]
    found, empty = database.fetch_past(items)
    assert [rows["day"].iloc[0].day for rows in found] == [9]
    # 7 日之後網站仍正常，確定沒有資料；8 日是斷線，10、11 日之後沒有再成功過，都留到下次再試
    assert empty == [("2026-12-07", "E1")]
    calls = []
    monkeypatch.setattr(issuers, "read", lambda *args: calls.append(args) or 1 / 0)
    assert database.fetch_past(items * 3) == ([], []) and len(calls) == database.GIVE_UP


def test_daily_capture_survives_a_missing_etf(monkeypatch, capsys):
    monkeypatch.setattr(holdings, "fetch", lambda url: site_data())
    monkeypatch.setattr(issuers, "read_all", lambda codes: {
        "E1": official(date(2026, 12, 22), ("1111", "甲公司", 600_000, 6e9, 54.0), ("2222", "乙公司", 500_000, None, 45.0))
    })
    rows = database.collect("", ["E1", "X", "E9"])
    assert "E9 今天沒有抓到" in capsys.readouterr().out
    assert rows.groupby("etf")["source"].first().to_dict() == {"E1": database.OFFICIAL, "X": database.BACKUP}
    assert rows["name"].tolist()[:2] == ["甲", "乙"]
    monkeypatch.setattr(issuers, "read_all", lambda codes: {})
    monkeypatch.setattr(holdings, "fetch", lambda url: "維護中")
    with pytest.raises(RuntimeError):
        database.collect("", ["E1"])


def test_past_holdings_formats(monkeypatch):
    rows = "".join(f"<tr><td>{c}</td><td>股</td><td>1,000</td><td>9.5%</td></tr>" for c in range(1101, 1111))
    details = [{"DetailCode": str(c), "DetailName": "股", "Share": 1000, "Amount": 5000.0, "NavRate": 9.5,
                "TranDate": "/Date(1757606400000)/"} for c in range(1101, 1111)]  # 台灣時間 9/12 零時
    asked = []

    def answer(content):
        def read(self, url, payload=None, headers=None):
            asked.append((url, payload))
            return content.encode()
        monkeypatch.setattr(issuers.Site, "read", read)

    for stamp in ("/Date(1757606400000)/", "2025-09-12T00:00:00"):
        answer(json.dumps({"asset": [{"AssetCode": "GD", "Details": None},
                                     {"AssetCode": "ST", "Details": [d | {"TranDate": stamp} for d in details]}]}))
        assert issuers.read("00981A", date(2025, 9, 15)).day == date(2025, 9, 12)
    assert asked[-1][1]["date"] == "114/09/15"
    answer("2026-12-24<p>2026/3/13</p><p>每基數實際申購總價金(元)</p>" + rows)
    fund = issuers.read("00987A", date(2026, 3, 16))
    assert fund.day == date(2026, 3, 13) and len(fund.rows) == 10 and asked[-1][0].endswith("DataDate=2026-03-16")


def test_post_is_resent_when_the_site_asks_for_it():
    site, calls = issuers.Site(), []

    def fake(request, timeout):
        calls.append(request.data)
        if len(calls) < 3:
            raise urllib.error.HTTPError(request.full_url, 307, "", {"Location": "https://e.com/a"}, None)
        return io.BytesIO(b"{}")

    site.opener.open = fake
    assert site.json("https://e.com/a", {"x": 1}) == {} and calls == [b'{"x": 1}'] * 3
    calls.clear()
    with pytest.raises(urllib.error.HTTPError):  # 轉到別的網址就不跟
        site.json("https://e.com/b", {"x": 1})


def test_every_etf_is_selected_and_has_a_source(monkeypatch):
    from dataclasses import replace

    assert set(CONFIG.etfs) == set(issuers.SOURCES) and len(CONFIG.etfs) == 27
    # 非市值型的持股一樣加總，不分類型
    monkeypatch.setattr(basket_module, "find_symbol", lambda code: f"{code}.TWO")
    monkeypatch.setattr(issuers, "read_all", lambda codes: {})
    monkeypatch.setattr(holdings, "fetch", lambda url: site_data())
    config = replace(CONFIG, etfs={"E1": "市值型", "E2": "市值型", "X": "高息"}, top_n=2)
    basket, sources = latest_basket(config, saved_basket())
    assert basket["name"].tolist() == ["丙", "甲"]
    assert basket["weight"].tolist() == pytest.approx([130 / 230, 100 / 230], abs=1e-6)
    assert [row[0] for row in report.source_rows(sources)] == ["E1 ・市值型", "X ・高息", "E2 ・市值型", "合計"]
    # 任何一檔兩邊都沒有資料時，沿用上次的組合
    old = saved_basket()
    assert latest_basket(replace(config, etfs=config.etfs | {"E9": "科技"}), old) == (old, None)


def test_issuer_formats(monkeypatch):
    """各家官網的格式各取一小段，確認日期、股數與權重讀得對。"""
    table = "".join(
        f"<tr><td>{c}{{0}}</td><td>股&amp;{c}</td><td>1,000</td>{{1}}<td>9.5%</td></tr>" for c in range(1101, 1111)
    )
    lines = [[str(i), str(1100 + i), f"股{i}", "1,000", "9.5%"] for i in range(1, 11)]
    names = ["序號", "股票代號", "股票名稱", "股數", "權重(%)"]
    shared = {"Entries": {"Data": {"FundAsset": {"NavDate": "2026/12/22"}, "Table": [
        {"Columns": [{"Name": None}], "Rows": [["股票"]]},
        {"Columns": [{"Name": n} for n in names], "Rows": lines},
    ]}}, "token": "t"}
    items = [{"DetailCode": r[1], "DetailName": r[2], "Share": 1000.0, "Amount": 5000.0, "NavRate": 9.5,
              "TranDate": "2026-12-22T00:00:00"} for r in lines]
    answers = {
        "00981A": 'x"AssetCode":"ST","AssetName":"股票","Details":' + json.dumps(items) + "}",
        "00982A": json.dumps({"data": {"pcf": {"date1": "2026-12-23", "date2": "2026-12-22"}, "stocks": [
            {"stocNo": r[1], "stocName": r[2], "share": 1000.0, "weight": 9.5} for r in lines]}}),
        "00980A": json.dumps(shared),
        "00993A": json.dumps(shared),
        "00413A": json.dumps(shared),
        "00410A": "2026/12/24 預收 <b>資料日期：</b> 2026/12/22" + table.format("", ""),
        "00401A": json.dumps({"fundData": {"holdings": {"pcfEquityHoldings": {"effectiveDate": "2026-12-22", "data": [
            {"securityTicker": r[1], "securityDescription": r[2], "shares": 1000, "marketValue": 5000.0,
             "marketValuePercent": 9.5} for r in lines]}}}}),
        "00407A": "2026/01/01 持股比重 (2026/12/22)" + table.format("", ""),
        "00405A": "公告 2026/12/31 資料日期：2026/12/22" + table.format("", "<td>5,000</td>"),
        "00987A": "2026/12/23 持股 2026/12/22" + table.format(" TT", ""),
        "00404A": json.dumps({"domesticHoldings": [{"asOfDate": "12/22/2026", "holdingCategory": "holdings-section-equity",
            "holdings": [{"holdingCode": r[1], "holding": r[2], "holdingShares": 1000.0, "holdingValue": 5000.0,
                          "holdingPerc": "9.5000"} for r in lines]}]}),
        "00994A": json.dumps({"d": json.dumps([
            {"sdate": "2026-12-22", "group": "1", "A": r[1], "B": r[2], "C": "9.5", "D": "1,000"} for r in lines])}),
        "00995A": json.dumps({"Data": {"token": "t", "Funds": [{"ETF_ID": "00995A", "FID": "E1", "NAV_DT": "2026/12/22"}],
            "FundAssets": [{"資料日期": "2026/12/22"}], "FundAssetsDetail": [{"Code": "STOCK", "Data": [
                {"code_": r[1], "name_": r[2], "qty_": "1,000.00", "amount_": "5,000.00", "weights_": "9.5"} for r in lines]}]}}),
    }
    excel = io.BytesIO()
    rows = [["日期: 2026/12/22", *[None] * 4], *[[*r[1:4], "5,000", "9.5%"] for r in lines], ["WTX2", "期貨", "1", "5", "2%"]]
    pd.DataFrame(rows).to_excel(excel, header=False, index=False)
    answers["00991A"] = excel.getvalue()
    for code, answer in answers.items():
        content = answer if isinstance(answer, bytes) else answer.encode()
        monkeypatch.setattr(issuers.Site, "read", lambda self, *args, **kwargs: content)
        fund = issuers.read(code)
        assert fund.day == date(2026, 12, 22), code
        assert fund.rows["ticker"].tolist() == [str(c) for c in range(1101, 1111)], code
        assert (fund.rows["shares"] == 1000).all() and (fund.rows["weight"] == 9.5).all(), code


def test_only_taiwan_listed_stocks_are_kept(monkeypatch, capsys):
    from dataclasses import replace

    monkeypatch.setattr(basket_module, "find_symbol", lambda code: f"{code}.TWO")
    monkeypatch.setattr(issuers, "read_all", lambda codes: {})
    monkeypatch.setattr(holdings, "fetch", lambda url: site_data())
    config = replace(CONFIG, etfs={"E1": "市值型", "E2": "市值型"}, top_n=1)
    _, sources = latest_basket(config, saved_basket())
    assert "沒有核對" in report.origin_note(sources)  # 抓不到名單時不排除，但要註明
    everything = holdings.latest("", config.etfs)[0]["ticker"]
    _, sources = latest_basket(config, saved_basket(), dict.fromkeys(everything, "上市"))
    assert "沒有海外標的" in report.origin_note(sources)
    basket, sources = latest_basket(config, saved_basket(), dict.fromkeys(set(everything) - {"1111"}, "上櫃"))
    assert basket["ticker"].tolist() != ["1111.TW"] and sources["foreign"].sum() > 0
    assert "已經排除" in report.origin_note(sources) and "的 1111 不在台灣上市櫃名單" in capsys.readouterr().out


def test_official_lists_are_read_and_checked(monkeypatch):
    twse = '日期,證券代號,證券名稱\n"1","00428A","主動新台股"\n"1","00980D","主動債"\n"1","0050","元大"\n"1","1111","甲"\n'
    tpex = json.dumps({"tables": [{"data": [["2222", "乙"], ["00411A", "主動海外"], ["006201", "基金"]]}]})
    answers = {listed.TWSE: twse, listed.TPEX: tpex}
    monkeypatch.setattr(listed, "_fetch", answers.get)
    monkeypatch.setattr(listed, "FEWEST", 1)
    listing = listed.load()
    assert listing.stocks == {"0050": "上市", "1111": "上市", "2222": "上櫃"}
    assert listing.etfs == {"00428A": "主動新台股", "00411A": "主動海外"}  # 不含債券型
    answers[listed.TPEX] = '{"tables": []}'  # 少一份名單就不核對股票，但仍會找新 ETF
    assert listed.load() == (None, {"00428A": "主動新台股"})


def test_new_taiwan_etf_is_announced(result, monkeypatch):
    from dataclasses import replace

    site = {"etfs": [{"code": c, "info": {"etype": t}} for c, t in (("N1", "主動式國內股票型"), ("N2", "主動式國外股票型"))]}
    monkeypatch.setattr(holdings, "fetch", lambda url: "x=" + json.dumps(site))
    seen = {"00981A": "主動統一", "N1": "主動甲", "N2": "主動乙", "N3": "主動丙"}
    found = holdings.new_etfs("", seen, CONFIG.etfs)
    assert found == ["N1 主動甲", "N3 主動丙（投資地區待確認）"]  # 海外型不提醒
    assert holdings.new_etfs("", {"00981A": "主動統一", "00988A": "x"}, {*CONFIG.etfs, *CONFIG.skipped_etfs}) == []
    monkeypatch.setattr(holdings, "fetch", lambda url: "維護中")
    assert len(holdings.new_etfs("", seen, CONFIG.etfs)) == 3
    assert not set(CONFIG.etfs) & set(CONFIG.skipped_etfs)

    signal = replace(result.signal, new_etfs=found)
    found_new = result._replace(signal=signal)
    for text in (
        report.render_html(found_new, LINKS), report.render_markdown(found_new, LINKS, None),
        report.render_text(found_new), "".join(report.source_notes(signal, None)),
    ):
        assert "N1 主動甲、N3 主動丙" in text
    assert "新掛牌" not in report.render_html(result, LINKS)
    assert "沒有檢查" in report.new_etf_note(result.signal)
    assert "本週沒有新掛牌" in report.new_etf_note(replace(signal, new_etfs=[]))


def test_official_list_survives_a_broken_connection(monkeypatch):
    import gzip

    answers = [TimeoutError("timed out"), gzip.compress("名單".encode())[:-6], gzip.compress("名單".encode())]

    def fake(request, timeout):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return io.BytesIO(answer)

    monkeypatch.setattr(listed.urllib.request, "urlopen", fake)
    monkeypatch.setattr(listed.time, "sleep", lambda seconds: None)
    assert listed._fetch("https://e.com") == "名單" and not answers


def test_broken_issuer_page_is_skipped(monkeypatch, capsys):
    monkeypatch.setattr(issuers.Site, "read", lambda self, *args, **kwargs: "<html>維護中</html>".encode())
    monkeypatch.setattr(issuers.time, "sleep", lambda seconds: None)
    assert issuers.read_all(["00405A", "00987A"]) == {}
    assert capsys.readouterr().out.count("投信官網讀取失敗") == 4


def saved_basket(as_of="2026-12-07"):
    return pd.DataFrame(
        {"ticker": ["1111.TW", "4444.TWO"], "name": ["甲", "丁"], "weight": [0.6, 0.4],
         "etf_count": 2, "as_of": pd.Timestamp(as_of)}
    )


def test_latest_basket_uses_new_holdings_or_keeps_the_saved_one(monkeypatch):
    from dataclasses import replace

    config = replace(CONFIG, etfs={"E1": "市值型", "E2": "市值型"}, top_n=2)
    monkeypatch.setattr(basket_module, "find_symbol", lambda code: f"{code}.TWO")
    monkeypatch.setattr(issuers, "read_all", lambda codes: {})
    monkeypatch.setattr(holdings, "fetch", lambda url: site_data())
    basket, sources = latest_basket(config, saved_basket())
    assert len(sources) == 2 and basket["ticker"].tolist() == ["1111.TW", "2222.TWO"]

    newer = saved_basket("2026-12-31")
    assert latest_basket(config, newer) == (newer, None)  # 網站倒退回舊資料
    monkeypatch.setattr(holdings, "fetch", lambda url: "<html>維護中</html>")
    old = saved_basket()
    assert latest_basket(config, old) == (old, None)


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
    assert len(basket) == CONFIG.top_n
    assert basket["weight"].sum() == pytest.approx(1)
    assert basket["ticker"].str.fullmatch(r"\d{4}\.TWO?").all()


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
        model, "fit",
        lambda rows, *spec: trained.append(rows["label_week"].max()) or original(rows, *spec),
    )
    signal, *_ = analyse(CONFIG, basket, prices, NOW)
    *history, latest, before = trained
    assert latest == signal.week  # 最新一週
    assert before < signal.week  # 重現上週的建議時，看不到本週
    assert history == sorted(history)


def test_market_features_do_not_change_when_future_arrives(world):
    cut = pd.Timestamp("2020-01-04")
    full = market_features(world, NOW)
    early = market_features({t: close[:cut] for t, close in world.items()}, cut)
    assert not early.iloc[-1].isna().any()
    pd.testing.assert_frame_equal(full.loc[early.index], early, check_freq=False)


def test_current_model_still_runs_without_market_data(world, without_new, monkeypatch, capsys):
    stale = world | {"^SOX": world["^SOX"][:"2024-05-01"]}
    with pytest.raises(ValueError, match="SOX"):
        market_features(stale, NOW)

    def broken(*args, **kwargs):
        raise RuntimeError("無法取得行情：^SOX")

    monkeypatch.setattr(program, "download_prices", broken)
    assert program.load_market(CONFIG, {}, NOW) is None
    assert "新模型本週沒有預測" in capsys.readouterr().out
    signal = without_new.signal
    assert list(signal.forecasts) == ["current"] and "新模型" not in report.subject(signal)
    assert report.NO_NEW in report.render_text(without_new)
    assert list(build_files(CONFIG, without_new)) == FILES


def test_new_data_does_not_change_the_current_model(result, without_new):
    assert result.signal.forecasts["current"] == without_new.signal.forecasts["current"]
    columns = ["none", "current", "volatility", "constant"]
    pd.testing.assert_frame_equal(result.weekly[columns], without_new.weekly[columns])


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
    returns = simulate({"current": oos}, index, 3, cost_bps=0, carry=0)
    last = returns.iloc[-1]
    assert returns.index[-1] == signal_week + pd.Timedelta(days=7)
    assert last["none"] == pytest.approx(-0.19, abs=2e-3)
    assert last["current"] - last["none"] == pytest.approx(0.09, abs=2e-3)


def test_full_analysis(result, market):
    signal, table, stats = result[:3]
    # 預測與對沖的對象是大盤，不是組合
    close = market[0][CONFIG.index_ticker]["Close"].resample("W-FRI").last()
    assert signal.weekly_return == pytest.approx(close.iloc[-1] / close.iloc[-2] - 1)
    assert result.weekly["none"].iloc[-1] == pytest.approx(signal.weekly_return)
    assert signal.week == pd.Timestamp("2024-05-31")
    assert list(signal.forecasts) == ["current", "new"]
    for forecast in signal.forecasts.values():
        assert 0 < forecast.probability < 1 and 0 <= forecast.fraction <= 1
    assert not signal.basket_stale
    assert stats["current"]["events"] > 10 and stats["current"]["auc"][0] > 0.55
    assert table.loc["current", "tail_mean"] > table.loc["none", "tail_mean"]


def test_drawdown_counts_loss_from_the_first_week():
    table = performance(pd.DataFrame({"none": [-0.2, 0.1]}), 0.05)
    assert table.loc["none", "max_drawdown"] == pytest.approx(-0.2)


# ---- 報告與寄信 ----

def test_report_covers_opening_and_closing_a_hedge(result):
    from dataclasses import replace

    signal = result.signal
    flat = report.Forecast(0.05, 0.05, 0.0, 0.0)
    quiet = replace(signal, forecasts={"current": flat, "new": flat}, event_now=False)
    close_out = replace(quiet, forecasts={"current": flat, "new": replace(flat, previous_fraction=0.5)})
    opened = replace(quiet, forecasts={"current": replace(flat, fraction=0.5), "new": flat})
    assert not report.should_send(quiet, "alert") and report.should_send(quiet, "always")
    assert report.should_send(close_out, "alert") and report.action(close_out.forecasts["new"]) == "可平掉對沖部位"
    assert report.should_send(opened, "alert") and "現行模型 50%・新模型 0%" in report.subject(opened)
    text = report.render_html(result._replace(signal=replace(opened, contracts={"current": 3, "new": 0})), LINKS)
    assert "現行模型 3 口" in text
    # 口數會透露部位大小，沒有設定時不能出現
    assert "口" not in report.render_text(result._replace(signal=opened))
    assert "口" not in report.render_html(result._replace(signal=opened), LINKS)
    stale = result._replace(signal=replace(opened, basket_stale=True))
    assert "持股資料停在" in report.render_html(stale, LINKS) and "持股資料停在" in report.render_text(stale)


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
    flat = report.Forecast(0.05, 0.05, 0.0, 0.0)
    quiet = replace(result.signal, forecasts={"current": flat, "new": flat})
    calm = result.risk_history * 0.1
    for case in (result, result._replace(signal=quiet, holdings=halted, risk_history=calm)):
        files = build_files(CONFIG, case)
        assert list(files) == FILES
        for name, content in files.items():
            assert content.startswith(b"%PDF" if name.endswith(".pdf") else b"\x89PNG")


def test_risk_history_ends_with_this_weeks_signal(result):
    signal = result.signal
    assert result.risk_history.index[-1] == signal.week
    for name, forecast in signal.forecasts.items():
        assert result.risk_history[name].iloc[-1] == pytest.approx(forecast.multiple)
    assert result.risk_history.index.is_monotonic_increasing


def test_mail_shows_every_page_without_opening_links(result):
    pictures = [url for name, url in LINKS.items() if name.endswith(".png")]
    documents = [name for name in LINKS if name.endswith(".pdf")]
    body = report.render_markdown(result, LINKS, None)
    assert all(f"]({url})" in body for url in pictures)
    assert all(f"[下載 PDF](https://e.com/{name})" in body for name in documents)
    body = report.render_markdown(result, LINKS, "https://pages.example/2024-05-31")
    assert all(f"[開啟 PDF](https://pages.example/2024-05-31/{name})" in body for name in documents)
    assert "下載" not in body and "| --- |" not in body  # 表格都在頁面圖片裡
    html = report.render_html(result, {name: f"cid:{name}" for name in FILES})
    assert all(f'src="cid:{name}"' in html for name in FILES if name.endswith(".png"))
    # 兩份各自成段，先單純持有、再 ML 模型對沖，而且都寫出評分與附件檔名
    assert html.index("<h2>單純持有（不對沖）") < html.index("holding-4.png") < html.index("<h2>ML 模型對沖") < html.index("ml-hedge-1.png")
    assert "模型評分：現行模型" in html and all(f"附件 {name}" in html for name in documents)


def test_each_document_keeps_to_its_own_subject():
    assert list(pdf.DRAW) == list(report.DOCUMENTS)
    for document, pages in pdf.DRAW.items():
        assert len(pages) == len(document.pages)


# ---- 模型評分 ----

def predictions(probability, target):
    return pd.DataFrame({
        "probability": probability, "target": np.asarray(target, dtype=float),
        "base_rate": 0.05, "vol_vs_normal": 1.0,
    })


def test_score_matches_sklearn_and_is_repeatable():
    from sklearn.metrics import roc_auc_score

    random = np.random.default_rng(1)
    target = random.random(600) < 0.06
    prediction = (random.random(600) + 0.4 * target).round(2)  # 四捨五入造成同分
    value, low, high = ranking_score(target, prediction)
    assert value == pytest.approx(roc_auc_score(target, prediction))
    assert low < value < high and (value, low, high) == ranking_score(target, prediction)
    assert ranking_score(target, np.ones(600)) == pytest.approx((0.5, 0.5, 0.5))
    assert np.isnan(ranking_score(np.zeros(5), np.arange(5.0))).all()  # 沒有大跌就無法評分


def test_score_groups_weeks_by_the_advised_hedge():
    # 平常機率 5%、三倍時完全對沖：5% 不對沖，8% 空單 30%，15% 空單 100%
    oos = predictions([0.05] * 6 + [0.08] * 2 + [0.15] * 2, [0, 0, 0, 0, 0, 1, 0, 1, 1, 0])
    stats = evaluate(oos, 3)
    assert stats["levels"]["weeks"].tolist() == [6, 2, 2] and stats["levels"]["falls"].tolist() == [1, 1, 1]
    assert (stats["observations"], stats["events"], stats["caught"]) == (10, 3, 2)
    assert stats["hedge_fell"] == pytest.approx(1.3 / 3) and stats["hedge_calm"] == pytest.approx(1.3 / 7)
    rows = {row[0]: row[1] for row in report.score_table({"current": stats})[1]}
    assert rows["大跌前已經有空單"] == "3 次中 2 次"
    assert rows["空單過半時，模型預測的大跌機率"] == "15%" and rows["空單過半時，實際的大跌機率"] == "50%"

    calm = evaluate(predictions([0.05] * 9 + [0.06], [0] * 9 + [1]), 3)  # 從來沒有空單過半
    assert report.score_table({"current": calm})[1][-1][1] == "沒有發生過"


def test_score_notes_are_candid(result):
    unsure = {name: value | {"auc": (score, 0.6, 0.8)} for (name, value), score in zip(result.stats.items(), (0.7, 0.75))}
    assert report.score_headline(unsure) == "模型評分：現行模型 70 分、新模型 75 分"
    assert "還不能確定哪一個比較好" in "".join(report.score_notes(unsure))
    clear = unsure | {"new": unsure["new"] | {"auc": (0.9, 0.85, 0.95)}}
    assert "還不能確定" not in "".join(report.score_notes(clear))
    levels = pd.DataFrame({"weeks": [500, 100, 40], "falls": [10, 5, 2], "actual": [0.02, 0.05, 0.05], "predicted": [0.02, 0.05, 0.14]})
    loud = {"current": unsure["current"] | {"levels": levels}}
    assert "現行模型容易高估風險：空單過半時預測 14% 會大跌，實際只有 5%" in "".join(report.score_notes(loud))


def test_wrap_keeps_text_and_never_starts_with_punctuation():
    text = "回測用目前的三十檔往回推，" * 12
    lines = pdf._wrap(text, 24)
    assert "".join(lines) == text and len(lines) > 5
    assert not any(line.startswith("，") for line in lines)
    assert all("0.73" in line or "0" not in line for line in pdf._wrap("只看波動率 0.73，" * 9, 25))


def test_changes_appear_in_the_report(result):
    from dataclasses import replace

    old = result.holdings.assign(weight=1 / 11).iloc[1:]
    moved = replace(result.signal, changes=changes(old, result.holdings, 0.001),
                    previous_as_of=pd.Timestamp("2024-05-13"))
    rows = report.change_rows(moved)
    assert rows[0][:3] == ("股0 S0", "新進", "—")
    assert len(rows) == 9 and rows[-1][0] == "另有 4 檔"
    assert "持股異動" in report.render_text(result._replace(signal=moved))
    note = "".join(report.change_note(moved))
    assert "和 2024-05-13 相比" in note and "新進 股0；" in note and "11 檔權重有變" in note
    assert report.change_note(replace(moved, changes=None)) == report.change_note(replace(moved, changes=moved.changes.iloc[:0])) == []
    assert build_files(CONFIG, result._replace(signal=moved))


# ---- 實際追蹤 ----

def tracked(week, current, new, none=np.nan):
    return {"week": pd.Timestamp(week), "current_ratio": current, "new_ratio": new, "threshold": -0.05, "none": none}


def test_prediction_is_recorded_once_and_only_before_the_next_open(result):
    signal = result.signal
    log = result.log
    assert log["week"].tolist() == [signal.week] and np.isnan(log["none"].iloc[0])
    assert log["new_ratio"].iloc[0] == pytest.approx(signal.forecasts["new"].fraction)
    assert tracking.record(log, signal, NOW) is log
    late = pd.Timestamp("2024-06-03 01:00")  # 週一台股開盤後才執行，不算事先預測
    assert tracking.record(tracking.empty(), signal, late).empty


def test_settlement_uses_real_market_prices(tmp_path):
    days = pd.bdate_range("2024-05-20", "2024-06-14")
    fell = pd.Series(100.0, index=days).where(days < "2024-06-03", 90.0)
    index = pd.DataFrame({"Open": fell, "Close": fell})  # 週一跳空下跌 10%
    log = pd.DataFrame([tracked("2024-05-24", 1.0, 0.0, 0.01), tracked("2024-05-31", 0.5, 1.0)])
    log = log.reindex(columns=tracking.COLUMNS)

    waiting = tracking.settle(log, index, pd.Timestamp("2024-05-31"), 0, 0)
    assert np.isnan(waiting["none"].iloc[1])  # 隔週還沒結束
    settled = tracking.settle(log, index, pd.Timestamp("2024-06-07"), 0, 0)
    done = settled.iloc[1]
    assert done["none"] == pytest.approx(-0.10)
    assert done["current"] == pytest.approx(0)  # 跳空由上週的 100% 部位承擔
    assert done["new"] == pytest.approx(-0.10)  # 開盤才建立部位，賺不到跳空
    assert settled["none"].iloc[0] == 0.01  # 已結算的不再更改

    tracking.save(log, tmp_path / "t.csv")
    pd.testing.assert_frame_equal(tracking.load(tmp_path / "t.csv"), log, check_dtype=False)
    assert tracking.load(tmp_path / "none.csv").empty


def test_tracking_table_fits_and_reports_totals(result):
    rows = [tracked(week, 1.0, 0.5, -0.06) | {"current": 0.01, "new": -0.02}
            for week in pd.date_range("2023-01-06", periods=30, freq="W-FRI")]
    log = pd.DataFrame([*rows, tracked("2023-08-04", 1.0, np.nan)]).reindex(columns=tracking.COLUMNS)
    shown = report.tracking_rows(log)
    assert len(shown) == 8 and shown[0][2:4] == ("無資料", "等待結果") and shown[1][3] == "-6.0% 大跌"
    assert "已結算 30 週，其中大跌 30 次" in report.tracking_summary(log, result.stats)
    assert list(build_files(CONFIG, result._replace(log=log))) == FILES


# ---- 模擬持股 ----

def simulated_prices():
    """價格不動的假行情，由各測試修改。"""
    days = pd.bdate_range("2024-05-20", "2024-07-31")
    frame = pd.DataFrame({"Open": 100.0, "Close": 100.0, "Volume": 1000}, index=days)
    return {t: frame.copy() for t in ("A", "B", "C", CONFIG.index_ticker, *CONFIG.benchmarks.values())}


def weights(as_of, **weight):
    return pd.DataFrame({"ticker": list(weight), "name": list(weight), "weight": list(weight.values()),
                         "etf_count": 1, "as_of": pd.Timestamp(as_of)})


def test_simulation_follows_the_weekly_rules(tmp_path):
    from dataclasses import replace

    config = replace(CONFIG, trade_fee=0.01, trade_tax=0.02)
    prices = simulated_prices()
    index = prices[CONFIG.index_ticker]
    prices[CONFIG.index_ticker] = index.drop(pd.Timestamp("2024-05-27"))  # 大盤漏一天不影響交易日
    first = weights("2024-05-24", A=0.5, B=0.5)
    log = simulation.update(simulation.empty(), first, prices, config, pd.Timestamp("2024-05-31"))
    assert log["date"].unique().tolist() == [pd.Timestamp("2024-05-27")]  # 公布後的下一個交易日
    assert log["value"].iloc[0] == pytest.approx(0.99)  # 買進手續費

    second = weights("2024-05-31", A=0.505, C=0.495)
    for ticker in "ABC":  # 6/3 颱風停市，順延到 6/4
        prices[ticker].loc["2024-06-03", "Volume"] = 0
    assert simulation.update(log, second, prices, config, pd.Timestamp("2024-06-03")) is log
    # 同一週不重複調整；週中才公布的持股，要等到下一週
    assert simulation.update(log, first, prices, config, pd.Timestamp("2024-05-31")) is log
    midweek = second.assign(as_of=pd.Timestamp("2024-06-05"))
    assert simulation.update(log, midweek, prices, config, pd.Timestamp("2024-06-08")) is log
    waited = simulation.update(log, midweek, prices, config, pd.Timestamp("2024-06-14"))
    assert waited["date"].max() == pd.Timestamp("2024-06-10")
    later = simulation.update(log, second, prices, config, pd.Timestamp("2024-06-08"))
    assert later.iloc[:2].equals(log)  # 舊紀錄不改寫
    added = later.iloc[2:].set_index("ticker")
    assert (added["date"] == pd.Timestamp("2024-06-04")).all() and added["weight"].sum() == pytest.approx(1)
    # 剔除 B、買進 C；A 只偏離 0.5 個百分點，不主動調整，只跟著補足到 100%
    assert added["weight"].to_dict() == pytest.approx({"A": 0.5 / 0.995, "C": 0.495 / 0.995})
    cost = (0.5 / 0.995 - 0.5 + 0.495 / 0.995) * 0.01 + 0.5 * 0.03
    assert added["cost"].iloc[0] == pytest.approx(cost)
    assert added["value"].iloc[0] == pytest.approx(0.99 * (1 - cost))

    simulation.save(later, tmp_path / "s.csv")
    pd.testing.assert_frame_equal(simulation.load(tmp_path / "s.csv"), later, check_dtype=False)
    assert simulation.load(tmp_path / "none.csv").empty


def test_simulation_status_shows_drift_and_next_step():
    prices = simulated_prices()
    for column in ("Open", "Close"):
        prices["A"].loc["2024-05-29":, column] = 200.0  # A 漲一倍
    log = simulation.update(
        simulation.empty(), weights("2024-05-24", A=0.4, B=0.6), prices, CONFIG, pd.Timestamp("2024-05-31")
    )
    now = simulation.status(
        log, weights("2024-05-31", A=0.575, C=0.425), prices, CONFIG, pd.Timestamp("2024-05-31")
    )
    assert now.value == pytest.approx(1.4 * (1 - CONFIG.trade_fee)) and now.day == pd.Timestamp("2024-05-31")
    held = now.holdings.set_index("ticker")
    assert held["weight"].to_dict() == pytest.approx({"A": 0.8 / 1.4, "B": 0.6 / 1.4, "C": 0})
    assert held.loc["A", "change"] == pytest.approx(1) and np.isnan(held.loc["C", "change"])
    steps = {row.ticker: report.next_step(row) for row in now.holdings.itertuples()}
    assert steps == {"A": "不動", "B": "賣出", "C": "買進 42.5%"}


def test_rolling_portfolio_is_compared_with_the_index(result):
    from dataclasses import replace

    prices = simulated_prices()
    for column in ("Open", "Close"):
        prices["B"].loc["2024-06-04":, column] = 50.0  # B 在 6/3 賣出之後才腰斬
        prices[CONFIG.index_ticker].loc["2024-05-31":, column] = 110.0
    config = replace(CONFIG, trade_fee=0.01, trade_tax=0.0)
    friday, end = pd.Timestamp("2024-05-31"), pd.Timestamp("2024-06-07")
    log = simulation.update(simulation.empty(), weights("2024-05-24", A=0.5, B=0.5), prices, config, friday)
    target = weights("2024-05-31", A=0.5, C=0.5)
    before = simulation.status(log, target, prices, config, friday)
    assert before.history["滾動調整"].tolist() == pytest.approx([0.99] * 5) and before.adjusted == 0
    assert "調整過 0 次" in report.portfolio_notes(before)[0]

    log = simulation.update(log, target, prices, config, end)
    status = simulation.status(log, target, prices, config, end)
    last = status.history.iloc[-1]
    assert last["滾動調整"] == pytest.approx(status.value) == pytest.approx(0.99 * 0.99)
    assert last["加權指數"] == pytest.approx(1.1)
    summary = simulation.history_summary(status.history)
    assert summary.loc["滾動調整", "drawdown"] == pytest.approx(0.99 * 0.99 - 1)
    assert list(status.history) == ["滾動調整", "加權指數"]  # 只和加權指數比
    assert report.history_title(status) == "累計報酬率：比加權指數少賺 12.0 個百分點"
    assert [row[0] for row in report.history_rows(status)] == ["30 檔滾動調整", "加權指數"]
    assert status.adjusted == 1 and "調整過 1 次" in report.portfolio_notes(status)[0]

    # 每個數字旁邊都有加權指數的同一項
    assert report.portfolio_figures(status) == [
        ("累計報酬率", "-2.0%", "加權指數 +10.0%"), ("本週報酬率", "-1.0%", "加權指數 +0.0%"),
        ("最大回檔", "-2.0%", "加權指數 0.0%"), ("最差單日", "-1.0%", "加權指數 +0.0%"),
    ]
    assert simulation.period_returns(status.history["滾動調整"], "W").tolist() == pytest.approx([-0.01, -0.01])
    html = report.render_html(result._replace(simulated=status), LINKS)
    assert "30 檔投資組合：累計報酬率 -2.0%，本週報酬率 -1.0%" in html

    # 已賣出的 B 下市、抓不到行情時，只少了走勢圖
    del prices["B"]
    without = simulation.status(log, target, prices, config, end)
    assert without.history is None and without.value == pytest.approx(status.value)
    assert report.NO_HISTORY in report.render_holdings(None, without)
    assert report.portfolio_figures(without) == [("累計報酬率", "-2.0%", "")]
    assert list(build_files(CONFIG, result._replace(simulated=without))) == FILES


def test_past_portfolio_only_uses_what_was_published_then():
    def held(day, etf, **amounts):  # 每股 1 元；權重合計 100
        return pd.DataFrame(
            [(pd.Timestamp(day), etf, t, t, a, a, 100 * a / sum(amounts.values()), database.OFFICIAL) for t, a in amounts.items()],
            columns=["day", "etf", "ticker", "name", "shares", "amount", "weight", "source"],
        )

    data = pd.concat([
        held("2024-05-24", "E1", A=9e8, B=1e8), held("2024-05-24", "E2", A=2e8, C=1e8),  # 只有兩檔 ETF，還不開始
        held("2024-05-29", "E1", A=9e8, B=1e8), held("2024-05-31", "E1", A=1e8, B=5e8),  # 同一週用最後一天
        held("2024-05-30", "E2", A=1e8, C=2e8), held("2024-05-31", "E3", A=2e8),  # E2 用 5/30 的
        held("2024-06-07", "E1", C=9e8, B=1e8), held("2024-06-07", "E2", C=2e8), held("2024-06-07", "E3", B=3e8),
        held("2024-06-07", "E4", A=99e8).assign(source=database.BACKUP),  # 重建只用官網資料
        held("2024-06-14", "E1", A=9e8), held("2024-06-14", "E2", A=9e8), held("2024-06-14", "E3", A=9e8, B=1),
    ])
    chosen = list(past.baskets(data, 2, pd.Timestamp("2024-06-14")))
    assert [basket["as_of"].iloc[0].date() for basket in chosen] == [date(2024, 5, 31), date(2024, 6, 7)]
    assert chosen[0].set_index("ticker")["weight"].to_dict() == pytest.approx({"B": 5 / 9, "A": 4 / 9}, abs=1e-6)
    assert chosen[1].set_index("ticker")["weight"].to_dict() == pytest.approx({"C": 11 / 15, "B": 4 / 15}, abs=1e-6)

    prices = simulated_prices()
    log = past.rebuild(chosen, prices, CONFIG, pd.Timestamp("2024-06-17"))
    # 週五公布的持股，下週一才換；6/14 之後沒有新的組合就不再調整
    assert log["date"].unique().tolist() == [pd.Timestamp("2024-06-03"), pd.Timestamp("2024-06-10")]
    prices["A"] = prices["A"].loc["2024-06-20":]
    with pytest.raises(RuntimeError, match="還沒有行情"):
        past.rebuild([weights("2024-05-31", A=0.4, B=0.3, C=0.3)], prices, CONFIG, pd.Timestamp("2024-06-17"))


def test_rebuilt_past_joins_the_recorded_simulation(result):
    from dataclasses import replace

    prices = simulated_prices()
    for column in ("Open", "Close"):
        prices["A"].loc["2024-06-04":, column] = 120.0  # 重建期間漲 20%
        prices["B"].loc["2024-06-18":, column] = 150.0  # 實際記錄期間漲 50%
    config = replace(CONFIG, trade_fee=0.01, trade_tax=0.0)
    before = past.rebuild([weights("2024-05-31", A=1.0)], prices, config, pd.Timestamp("2024-06-17"))
    log = simulation.update(simulation.empty(), weights("2024-06-14", A=0.5, B=0.5), prices, config, pd.Timestamp("2024-06-17"))
    whole = simulation.join(before, log, prices, config)
    status = simulation.status(whole, weights("2024-06-14", A=0.5, B=0.5), prices, config, pd.Timestamp("2024-06-21"), log["date"].min())
    # 6/17 只換一半：賣 50%、買 50%，成本 1%，不是重新買進全部
    assert status.value == pytest.approx(0.99 * 1.2 * 0.99 * 1.25)
    assert (status.start, status.recorded) == (pd.Timestamp("2024-06-03"), pd.Timestamp("2024-06-17"))
    assert log["value"].iloc[0] == pytest.approx(0.99)  # 原本的紀錄不變
    text = "".join(report.portfolio_notes(status))
    assert "2024-06-17 起是每週實際記錄" in text and "更早只有官網查得到的" in text

    # 跨年時改列今年以來；橫跨一年多時下圖改畫每月
    days = pd.bdate_range("2023-06-01", "2024-06-21")
    long = pd.DataFrame({name: np.linspace(1, 1.5, len(days)) for name in status.history}, index=days)
    grown = status._replace(history=long, start=days[0])
    assert [name for name, *_ in report.portfolio_figures(grown)] == ["累計報酬率", "今年以來", "本週報酬率", "最大回檔", "最差單日"]
    assert "今年以來" in report.portfolio_headline(grown) and "回檔" not in report.portfolio_headline(grown)
    assert list(build_files(CONFIG, result._replace(simulated=grown))) == FILES


def test_missing_prices_postpone_the_simulation(monkeypatch, capsys):
    def broken(*args, **kwargs):
        raise RuntimeError("無法取得行情：0050.TW")

    monkeypatch.setattr(program, "download_prices", broken)
    saved = weights("2024-05-24", A=1.0)
    log, status = program.update_simulation(CONFIG, saved, saved, {}, NOW)
    assert status is None and log.equals(simulation.load(CONFIG.simulation_file))
    assert "模擬持股本週沒有更新" in capsys.readouterr().out
    assert report.NO_SIMULATION in report.render_holdings(None, None)


def test_simulation_and_sources_appear_in_the_report(result):
    basket, prices = weights("2024-05-24", A=0.5, B=0.4, C=0.1), simulated_prices()
    day = pd.Timestamp("2024-05-31")
    log = simulation.update(simulation.empty(), basket, prices, CONFIG, day)
    status = simulation.status(log, weights("2024-05-31", A=0.3, B=0.7), prices, CONFIG, day)
    sources = pd.DataFrame(
        [
            (code, date(2024, 5, 31), holdings.OFFICIAL, 50, 100.0, "一致", 40, 10, 0, kind) for code, kind in CONFIG.etfs.items()
        ],
        columns=["etf", "day", "source", "count", "value", "check", "twse", "tpex", "foreign", "kind"],
    )
    assert "27 檔主動 ETF（27 檔直接讀官網）" in report.source_title(sources)
    text = report.render_holdings(sources, status)
    assert "A A：目前 50.0%｜目標 30.0%｜-20.0%" in text and "C C：目前 10.0%｜目標 0.0%｜賣出" in text
    long = pd.DataFrame({"甲": np.linspace(1, 1.3, 60), "乙": 1.0}, index=pd.bdate_range("2024-01-01", periods=60))
    long.iloc[5, 1] = np.nan  # 滿 40 天改畫每週；對照缺一天也要畫得出來
    pdf.charts.draw_return(pdf.plt.figure(), 8.6, long, report.portfolio_figures(status), "", "")
    pdf.plt.close("all")
    assert "50.0%" in text and "40／10" in text
    assert "萬" not in text and "股數" not in text  # 只用比例表示
    assert list(build_files(CONFIG, result._replace(sources=sources, simulated=status))) == FILES


# ---- 行情 ----

def test_clean_drops_bad_rows():
    days = pd.DatetimeIndex(["2024-05-30", "2024-05-31"], tz="Asia/Taipei")
    frame = clean(pd.DataFrame({"Open": [0.0, 98.0], "Close": [102.0, 99.0], "Volume": 1, "High": 1}, index=days))
    assert frame.index.tolist() == [pd.Timestamp("2024-05-31")] and list(frame) == ["Open", "Close", "Volume"]


def test_missing_index_day_is_filled_from_the_exchange(monkeypatch, capsys):
    from tail_risk import data

    days = pd.DatetimeIndex(["2026-12-21", "2026-12-22", "2026-12-23"])
    index = pd.DataFrame({"Open": 1.0, "Close": 2.0, "Volume": 3.0}, index=days[[0, 2]])
    answer = {"data": [["115/12/21", "9", "9", "9", "9"], ["115/12/22", "39,224.14", "0", "0", "38,667.49"]]}
    urls = []

    def fake(request, timeout):
        urls.append(request.full_url)
        return io.BytesIO(json.dumps(answer).encode())

    monkeypatch.setattr(data.urllib.request, "urlopen", fake)
    monkeypatch.setattr(data.time, "sleep", lambda seconds: None)
    filled = fill_index(index, days)
    assert filled.index.equals(days) and len(index) == 2 and "date=20261201&" in urls[0]
    assert filled.loc["2026-12-22", ["Open", "Close"]].tolist() == [39224.14, 38667.49]
    assert filled.loc["2026-12-21", "Close"] == 2  # 已有的不改
    assert fill_index(filled, days).equals(filled) and len(urls) == 1

    def broken(request, timeout):
        raise OSError("斷線")

    monkeypatch.setattr(data.urllib.request, "urlopen", broken)
    assert fill_index(index, days).equals(index) and "證交所資料讀取失敗" in capsys.readouterr().out


def test_missing_stock_days_are_filled_and_adjusted_for_dividends(monkeypatch):
    from tail_risk import data

    def row(day, opening, closing, mark="+"):
        return [f"115/12/{day}", "1,000", "0", str(opening), "0", "0", str(closing), f"{mark}1.00", "9", ""]

    # 官方股價；12/16 除息，之前的 Yahoo 還原價是官方的 0.9 倍
    rows = [row(14, 100, 100), row(15, 101, 102), row(16, 90, 92, "X"), row(17, 93, 94), row(18, "--", "--")]
    monkeypatch.setattr(data.urllib.request, "urlopen", lambda request, timeout: io.BytesIO(json.dumps({"data": rows}).encode()))
    monkeypatch.setattr(data.time, "sleep", lambda seconds: None)
    days = pd.DatetimeIndex([f"2026-12-{d}" for d in (14, 15, 16, 17, 18)])
    yahoo = pd.DataFrame({"Open": [90.0, 93.0], "Close": [90.0, 94.0], "Volume": 1000.0}, index=days[[0, 3]])
    filled = fill_stock("0050.TW", yahoo, days)
    assert filled.index.equals(days[:4])  # 12/18 沒有成交，不補
    assert filled["Close"].tolist() == pytest.approx([90, 102 * 0.9, 92, 94])
    assert filled.loc["2026-12-15", "Open"] == pytest.approx(101 * 0.9)
    assert fill_stock("6223.TWO", yahoo, days) is yahoo  # 上櫃不在證交所
    assert fill_stock("0050.TW", filled, days[:4]) is filled


def test_unfilled_gap_is_not_counted_as_a_single_day_move():
    days = pd.bdate_range("2024-05-27", periods=4)
    summary = simulation.history_summary(pd.DataFrame({"0050": [1.0, 0.99, np.nan, 0.88]}, index=days))
    assert summary.loc["0050", "worst_day"] == pytest.approx(-0.01)
    assert summary.loc["0050", "total"] == pytest.approx(-0.12)
