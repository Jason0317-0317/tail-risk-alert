"""直接從各投信官網抓主動 ETF 每天公布的持股股數。

每家網站格式不同，各寫一個讀取函式，統一回傳 (資料日, 持股列)，
每列是 (代號, 名稱, 股數, 金額或 None, 權重%)。
部分官網可以查以前的日期，這些函式多一個 day 參數，見 PAST。
"""

import html
import http.cookiejar
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from typing import NamedTuple

import pandas as pd

TIMEOUT = 90  # 第一金的網站常要等半分鐘以上
TAIWAN = timezone(timedelta(hours=8))


class Fund(NamedTuple):
    day: date
    rows: pd.DataFrame  # ticker, name, shares, amount, weight


class Site:
    """一次連線。有些網站第一次會先給 cookie 再轉址，所以要保留 cookie。"""

    def __init__(self):
        self.cookies = urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar())
        self.opener = urllib.request.build_opener(self.cookies)
        self.kept = {}  # 同一次連線可以重複使用的資料，避免查很多天時一直重問

    def read(self, url: str, payload: dict | None = None, headers: dict | None = None) -> bytes:
        request = urllib.request.Request(
            url,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json; charset=utf-8"}
            | (headers or {}),
        )
        for attempt in range(10):
            try:
                with self.opener.open(request, timeout=TIMEOUT) as response:
                    return response.read()
            except urllib.error.HTTPError as error:
                # 307 是請瀏覽器帶著新的 cookie 原封不動重送，urllib 對 POST 不會自動照做
                if error.code != 307 or error.headers.get("Location") != url or attempt == 9:
                    raise

    def text(self, *args, **kwargs) -> str:
        return self.read(*args, **kwargs).decode("utf-8", errors="replace")

    def json(self, *args, **kwargs):
        return json.loads(self.text(*args, **kwargs))


def _day(text: str) -> date:
    year, month, day = map(int, re.findall(r"\d+", text)[:3])
    return date(year, month, day)


def _number(text) -> float:
    return float(str(text).replace(",", "").replace("%", ""))


def _table_rows(page: str) -> list[list[str]]:
    """網頁中所有表格列的文字，只留第一格是股票代號的列。"""
    rows = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", page, flags=re.S):
        cells = [
            " ".join(html.unescape(re.sub(r"<[^>]+>", " ", cell)).split())
            for cell in re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)
        ]
        if len(cells) >= 4 and re.fullmatch(r"\d{4}( TT)?", cells[0]):
            rows.append([cells[0][:4], *cells[1:]])
    return rows


def _uni(site, fund_id, day=None):
    if day:
        answer = site.json(
            "https://www.ezmoney.com.tw/ETF/Transaction/GetPCF",
            {"fundCode": fund_id, "date": f"{day.year - 1911}/{day:%m/%d}", "specificDate": True},
        )
        items = next(group["Details"] for group in answer["asset"] if group["AssetCode"] == "ST")
        stamp = re.fullmatch(r"/Date\((\d+)\)/", items[0]["TranDate"])  # 毫秒
        shown = datetime.fromtimestamp(int(stamp[1]) / 1000, TAIWAN).date() if stamp else _day(items[0]["TranDate"])
        return shown, _uni_rows(items)
    page = html.unescape(site.text(f"https://www.ezmoney.com.tw/ETF/Fund/Info?fundCode={fund_id}"))
    groups = re.findall(r'"AssetCode":"ST","AssetName".*?"Details":(\[.*?\])', page)
    items = json.loads(groups[0])
    return _day(items[0]["TranDate"]), _uni_rows(items)


def _uni_rows(items):
    return [(i["DetailCode"], i["DetailName"], i["Share"], i["Amount"], i["NavRate"]) for i in items]


def _fuhhwa(site, fund_id, day=None):
    """網頁只列前 10 大，完整持股在 Excel。假日沒有檔案，所以從今天往回找最近一天。"""
    today = datetime.now(TAIWAN).date()
    for day in [day] if day else [today - timedelta(days=back) for back in range(15)]:
        if day.weekday() >= 5:
            continue
        content = site.read(f"https://www.fhtrust.com.tw/api/assetsExcel/{fund_id}/{day:%Y%m%d}")
        if content.startswith(b"PK"):  # xlsx 檔的開頭
            rows = pd.read_excel(io.BytesIO(content), header=None, dtype=str).dropna(how="all")
            label = next(text for text in rows[0].dropna() if text.startswith("日期"))
            stocks = rows[rows[0].str.fullmatch(r"\d{4}", na=False) & rows[4].notna()]
            return _day(label), stocks.values.tolist()
        time.sleep(1)
    raise ValueError("沒有持股檔案")


def _fubon(site, code):
    page = site.text(f"https://websys.fsit.com.tw/FubonETF/Fund/Assets.aspx?stkId={code}")
    return _day(re.search(r"資料日期：\s*(20\d\d/\d\d/\d\d)", page)[1]), _table_rows(page)


def _taishin(site, code, day=None):
    if day:
        page = site.text(f"https://www.tsit.com.tw/ETF/Home/Pcf/{code}?FundType=ALL&DataDate={day}")
        text = re.sub(r"<[^>]+>|\s", "", html.unescape(page))
        shown = re.search(r"(20\d\d/\d+/\d+)每基數實際申購總價金", text)
        return _day(shown[1]), [(c, n, s, None, w) for c, n, s, w, *_ in _table_rows(page)]
    page = site.text(f"https://www.tsit.com.tw/ETF/Home/ETFSeriesDetail/{code}")
    rows = _table_rows(page)
    before = page[: page.index(f"{rows[0][0]} TT")]
    return _day(re.findall(r"20\d\d/\d\d/\d\d", before)[-1]), [(c, n, s, None, w) for c, n, s, w in rows]


def _kgi(site, fund_id):
    page = site.text(f"https://www.kgifund.com.tw/Fund/Detail?fundID={fund_id}")
    day = re.search(r"持股比重\D{0,80}(20\d\d/\d\d/\d\d)", re.sub(r"<[^>]+>|\s", "", html.unescape(page)))
    return _day(day[1]), [(c, n, s, None, w) for c, n, s, w, *_ in _table_rows(page)]


def _capital(site, fund_id, day=None):
    asked = {"fundId": fund_id, "date": f"{day:%Y/%m/%d}" if day else None}
    data = site.json("https://www.capitalfund.com.tw/CFWeb/api/etf/buyback", asked)["data"]
    return _day(data["pcf"]["date2"]), [
        (i["stocNo"], i["stocName"], i["share"], None, i["weight"]) for i in data["stocks"]
    ]


def _shared_format(answer):
    """野村、安聯與玉山用同一種格式，欄位位置以標題為準。"""
    data = answer["Entries"]["Data"]
    for table in data["Table"]:
        names = [column["Name"] for column in table["Columns"]]
        if "股票代號" in names:
            pick = [names.index(name) for name in ("股票代號", "股票名稱", "股數", "權重(%)")]
            rows = [[row[i] for i in pick] for row in table["Rows"]]
            return _day(data["FundAsset"]["NavDate"]), [(c, n, s, None, w) for c, n, s, w in rows]
    raise ValueError("找不到股票表格")


def _nomura(site, code, day=None):
    url = "https://www.nomurafunds.com.tw/API/ETFAPI/api/Fund/GetFundAssets"
    return _shared_format(site.json(url, {"FundID": code, "SearchDate": day and str(day)}))


def _allianz(site, fund_id):
    api = "https://etf.allianzgi.com.tw/webapi/api"
    token = site.json(f"{api}/AntiForgery/GetAntiForgeryToken")["token"]
    return _shared_format(
        site.json(f"{api}/Fund/GetFundAssets", {"FundID": fund_id}, {"X-XSRF-TOKEN": token})
    )


def _esun(site, fund_id):
    return _shared_format(site.json("https://www.esunam.com/ETFAPI/GetFundAssets", {"FundID": fund_id}))


def _sinopac(site, code):
    page = site.text(f"https://sitc.sinopac.com/SinopacEtfs/Etfs/SinglePcf/{code}")
    day = re.search(r"資料日期：\s*(20\d\d/\d\d/\d\d)", re.sub(r"<[^>]+>", "", html.unescape(page)))
    return _day(day[1]), [(c, n, s, None, w) for c, n, s, w, *_ in _table_rows(page)]


def _jpmorgan(site, isin):
    query = urllib.parse.urlencode({"cusip": isin, "country": "tw", "role": "twetf", "language": "zh"})
    data = site.json(f"https://am.jpmorgan.com/FundsMarketingHandler/product-data?{query}")
    stocks = data["fundData"]["holdings"]["pcfEquityHoldings"]
    return _day(stocks["effectiveDate"]), [
        (i["securityTicker"], i["securityDescription"], i["shares"], i["marketValue"], i["marketValuePercent"])
        for i in stocks["data"]
    ]


def _ctbc(site, code, day=None):
    def call(name, **fields):
        token = site.kept.get("token", "www.ctbcinvestments.com")
        url = f"https://www.ctbcinvestments.com.tw/API/{name}?{urllib.parse.urlencode({'token': token})}"
        return site.json(url, fields | {"token": token})["Data"]

    if "funds" not in site.kept:
        site.kept["token"] = call("home/AuthToken")["token"]
        listed = json.dumps(call("etf/ETFList", IsWithETF="Y"), ensure_ascii=False)
        site.kept["funds"] = {
            item["ETF_ID"]: item for item in map(json.loads, re.findall(r"\{[^{}]*\}", listed)) if "ETF_ID" in item
        }
    fund = site.kept["funds"][code]
    data = call("etf/ETFHoldingWeight", FID=fund["FID"], StartDate=f"{day:%Y/%m/%d}" if day else fund["NAV_DT"])
    stocks = next(group for group in data["FundAssetsDetail"] if group["Code"] == "STOCK")["Data"]
    return _day(data["FundAssets"][0]["資料日期"]), [
        (i["code_"], i["name_"], i["qty_"], i["amount_"], i["weights_"]) for i in stocks
    ]


def _ab(site, isin):
    url = f"https://webapi.alliancebernstein.com/v2/funds/tw/zh-tw/investor/{isin}/holdings"
    groups = site.json(url)["domesticHoldings"]
    stocks = next(g for g in groups if g["holdingCategory"] == "holdings-section-equity")
    return datetime.strptime(stocks["asOfDate"], "%m/%d/%Y").date(), [
        (i["holdingCode"], i["holding"], i["holdingShares"], i["holdingValue"], i["holdingPerc"])
        for i in stocks["holdings"]
    ]


def _first(site, fund_id, day=None):
    url = "https://www.fsitc.com.tw/WebAPI.aspx/Get_hd"
    items = json.loads(site.json(url, {"pStrFundID": fund_id, "pStrDate": f"{day:%Y/%m/%d}" if day else ""})["d"])
    stocks = [i for i in items if i["group"] == "1"]
    return _day(stocks[0]["sdate"]), [(i["A"], i["B"], i["D"], None, i["C"]) for i in stocks]


# ETF 代號：（投信, 讀取函式, 該網站使用的基金編號）。沒有讀取函式的直接用籌碼小宇：
# 國泰與兆豐的官網拒絕程式讀取，施羅德的官網頁面沒有附持股
SOURCES = {
    "00981A": ("統一", _uni, "49YTW"),
    "00403A": ("統一", _uni, "63YTW"),
    "00991A": ("復華", _fuhhwa, "ETF23"),
    "00982A": ("群益", _capital, "399"),
    "00415A": ("群益", _capital, "504"),
    "00985A": ("野村", _nomura, "00985A"),
    "00980A": ("野村", _nomura, "00980A"),
    "00407A": ("凱基", _kgi, "J024"),
    "00405A": ("富邦", _fubon, "00405A"),
    "00993A": ("安聯", _allianz, "E0002"),
    "00995A": ("中信", _ctbc, "00995A"),
    "00404A": ("聯博", _ab, "TW00000404A5"),
    "00994A": ("第一金", _first, "182"),
    "00987A": ("台新", _taishin, "00987A"),
    "00406A": ("中信", _ctbc, "00406A"),
    "00992A": ("群益", _capital, "500"),
    "00999A": ("野村", _nomura, "00999A"),
    "00984A": ("安聯", _allianz, "E0001"),
    "00418A": ("復華", _fuhhwa, "ETF27"),
    "00416A": ("台新", _taishin, "00416A"),
    "00408A": ("第一金", _first, "183"),
    "00400A": ("國泰", None, None),
    "00401A": ("摩根", _jpmorgan, "TW00000401A1"),
    "00996A": ("兆豐", None, None),
    "00410A": ("永豐", _sinopac, "00410A"),
    "00413A": ("玉山", _esun, "54"),
    "00419A": ("施羅德", None, None),
}


# 官網可以查以前日期的投信。值是要用幾個交易日後的日期去查：
# 1 代表網站以「申購買回清單」的公告日查詢，內容是前一個交易日的持股
PAST = {"統一": 1, "群益": 1, "第一金": 1, "台新": 1, "野村": 0, "中信": 0, "復華": 0}


def read(code: str, asked: date | None = None, site: Site | None = None) -> Fund:
    """讀最新持股；有 asked 時查那一天，只有 PAST 裡的投信支援。"""
    _, reader, fund_id = SOURCES[code]
    day, rows = reader(site or Site(), fund_id, *([asked] if asked else []))
    frame = pd.DataFrame(
        [
            (str(c).strip(), str(n).rstrip("*"), _number(s), None if a is None else _number(a), _number(w))
            for c, n, s, a, w in rows
        ],
        columns=["ticker", "name", "shares", "amount", "weight"],
    ).astype({"amount": float})
    # 有些頁面會把同一份表格放兩次（例如手機版）
    frame = frame[frame["ticker"].str.fullmatch(r"\d{4}") & (frame["shares"] > 0)]
    frame = frame.drop_duplicates("ticker", ignore_index=True)
    total = frame["weight"].sum()
    if len(frame) < 10 or not 50 < total < 110:
        raise ValueError(f"只有 {len(frame)} 檔、權重合計 {total:.0f}%，不合理")
    return Fund(day, frame)


def _try(code: str, attempts: int = 2) -> Fund | None:
    for attempt in range(attempts):
        try:
            return read(code)
        except Exception as error:  # 各網站改版、斷線或擋連線的錯誤種類很多，由呼叫端改用備援
            print(f"{code} 投信官網讀取失敗：{type(error).__name__}: {str(error)[:120]}")
            if attempt < attempts - 1:
                time.sleep(5)
    return None


def read_all(codes: list[str]) -> dict[str, Fund]:
    """抓得到的才放進結果。同一家投信依序抓，不同投信同時抓。"""
    houses: dict[str, list[str]] = {}
    for code in codes:
        if code in SOURCES and SOURCES[code][1]:
            houses.setdefault(SOURCES[code][0], []).append(code)
    with ThreadPoolExecutor(len(houses) or 1) as pool:
        groups = pool.map(lambda group: [(code, _try(code)) for code in group], houses.values())
        return {code: fund for group in groups for code, fund in group if fund is not None}
