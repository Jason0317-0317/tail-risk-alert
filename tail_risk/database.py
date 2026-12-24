"""每日持股資料庫：每個交易日存下主動 ETF 公布的持股，並往回補以前的資料。

原始資料是 database/ 底下每月一個 CSV，另外可以產生一份 SQLite 供查詢：
    python -m tail_risk.database --backfill 60 --sqlite holdings.db
"""

import argparse
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

from . import holdings, issuers
from .config import load_config
from .data import download_prices

COLUMNS = ["day", "etf", "ticker", "shares", "amount", "weight", "source"]
OFFICIAL = "官網"
BACKUP = "籌碼小宇"
PAUSE = 3  # 往回補時，同一個網站每次查詢間隔的秒數
GIVE_UP = 5  # 連續失敗幾次就停止，下次再補
MINUTES = 40  # 每家投信最多補多久


# ---- 存放 ----

def load(folder: str | Path) -> pd.DataFrame:
    files = sorted(Path(folder).glob("20*.csv"))
    if not files:
        return pd.DataFrame(columns=COLUMNS).astype({"day": "datetime64[ns]"})
    frames = [pd.read_csv(file, dtype={"ticker": str}, parse_dates=["day"]) for file in files]
    return pd.concat(frames, ignore_index=True)


def add(rows: pd.DataFrame, folder: str | Path) -> int:
    """存進每月的 CSV，回傳新增幾個（ETF、日期）。已經有的不改寫，只有備援資料會換成官網資料。"""
    Path(folder).mkdir(exist_ok=True)
    added = 0
    for month, new in rows.groupby(rows["day"].dt.strftime("%Y-%m")):
        file = Path(folder) / f"{month}.csv"
        old = pd.read_csv(file, dtype={"ticker": str}, parse_dates=["day"]) if file.exists() else new.iloc[:0]
        kept = old[old["source"] == OFFICIAL] if len(old) else old
        new = new[~_keys(new).isin(_keys(kept))]
        new = new[(new["source"] == OFFICIAL) | ~_keys(new).isin(_keys(old))]
        if new.empty:
            continue
        added += _keys(new).nunique()
        table = pd.concat([old[~_keys(old).isin(_keys(new))], new]) if len(old) else new
        table = table.sort_values(["day", "etf", "shares", "ticker"], ascending=[True, True, False, True])
        table = table.astype({"shares": "int64"}).assign(amount=table["amount"].round().astype("Int64"))
        table[COLUMNS].to_csv(file, index=False, lineterminator="\n", date_format="%Y-%m-%d", float_format="%.6g")
    return added


def _keys(rows: pd.DataFrame) -> pd.Index:
    return pd.Index(rows["day"].dt.strftime("%Y-%m-%d") + rows["etf"])


def _read_list(file: Path, columns: list[str]) -> pd.DataFrame:
    return pd.read_csv(file, dtype=str) if file.exists() else pd.DataFrame(columns=columns)


def add_names(names: dict[str, str], folder: str | Path) -> None:
    """股票名稱只記第一次看到的，各家寫法不同。"""
    file = Path(folder) / "stocks.csv"
    known = _read_list(file, ["ticker", "name"]).set_index("ticker")["name"].to_dict()
    table = pd.Series(names | known, name="name", dtype=str).rename_axis("ticker").sort_index()
    table.to_csv(file, lineterminator="\n")


def build_sqlite(folder: str | Path, path: str | Path) -> None:
    """產生可以直接查詢的 SQLite。「持股明細」是合併好名稱的檢視表。"""
    Path(path).unlink(missing_ok=True)
    etfs = pd.DataFrame(
        [(code, issuer, load_config().etfs.get(code)) for code, (issuer, *_) in issuers.SOURCES.items()],
        columns=["etf", "issuer", "kind"],
    )
    rows = load(folder)
    connection = sqlite3.connect(path)
    with connection:
        rows.assign(day=rows["day"].dt.strftime("%Y-%m-%d")).to_sql("holdings", connection, index=False)
        _read_list(Path(folder) / "stocks.csv", ["ticker", "name"]).to_sql("stocks", connection, index=False)
        etfs.to_sql("etfs", connection, index=False)
        connection.execute("CREATE UNIQUE INDEX one_row ON holdings (day, etf, ticker)")
        connection.execute("CREATE INDEX by_ticker ON holdings (ticker, day)")
        connection.execute(
            "CREATE VIEW 持股明細 AS SELECT h.day AS 日期, h.etf AS ETF, e.issuer AS 投信, e.kind AS 類型,"
            " h.ticker AS 股票代號, s.name AS 股票名稱, h.shares AS 股數, h.amount AS 金額,"
            " h.weight AS 權重, h.source AS 來源"
            " FROM holdings h LEFT JOIN etfs e USING (etf) LEFT JOIN stocks s USING (ticker)"
        )
    connection.close()


# ---- 抓取 ----

def _rows(code: str, fund: issuers.Fund, source: str) -> pd.DataFrame:
    return fund.rows.reindex(columns=["ticker", "name", "shares", "amount", "weight"]).assign(
        day=pd.Timestamp(fund.day), etf=code, source=source
    )


def collect(url: str, etfs) -> pd.DataFrame:
    """各檔 ETF 目前公布的最新持股。兩邊都抓不到的那一檔會略過，下次再補。"""
    official, backup = holdings.add_values(issuers.read_all(etfs)), holdings.read_backup(url, etfs)
    found = []
    for code in etfs:
        chosen = holdings.choose(code, official.get(code), backup.get(code))
        if chosen is None:
            print(f"{code} 今天沒有抓到")
            continue
        fund, origin, _ = chosen
        if origin == holdings.OFFICIAL:
            found.append(_rows(code, fund, OFFICIAL))
        else:  # 備援只有市值（億元），沒有權重
            rows = fund.rows.assign(amount=fund.rows["value"] * 1e8)
            found.append(_rows(code, fund._replace(rows=rows), BACKUP))
        if code in backup:  # 各家寫法不同，統一用備援網站的簡稱
            names = backup[code].rows.set_index("ticker")["name"]
            found[-1]["name"] = found[-1]["ticker"].map(names).fillna(found[-1]["name"])
    if not found:
        raise RuntimeError("所有 ETF 都抓不到持股")
    return pd.concat(found, ignore_index=True)


def wanted(etfs, listed: dict[str, date], days: pd.DatetimeIndex, have: pd.DataFrame, empty: pd.DataFrame):
    """還沒有官網資料、而且官網查得到的（ETF、資料日、查詢日），依投信分組。

    每週最後一個交易日排前面，因為重建投資組合會先用到；其餘從新到舊。
    最後一個交易日不列，它由每天的抓取負責。
    """
    done = {*_keys(have[have["source"] == OFFICIAL]), *(empty["day"] + empty["etf"])}
    week_end = ~days.to_period("W").duplicated(keep="last")
    order = sorted(range(len(days) - 1), key=lambda i: (not week_end[i], -i))
    groups: dict[str, list] = {}
    for code in etfs:
        issuer = issuers.SOURCES[code][0]
        if issuer in issuers.PAST and code in listed:
            groups.setdefault(issuer, []).extend(
                (rank, code, days[i].date(), days[i + issuers.PAST[issuer]].date())
                for rank, i in enumerate(order)
                if days[i].date() >= listed[code] and f"{days[i]:%Y-%m-%d}{code}" not in done
            )
    return {issuer: [item[1:] for item in sorted(items)] for issuer, items in groups.items()}


def fetch_past(items: list[tuple[str, date, date]]):
    """依序查一家投信的歷史持股，回傳 (持股, 確定沒有資料的)。"""
    site, found, empty, failed = issuers.Site(), [], [], []
    stop = time.monotonic() + 60 * MINUTES
    for code, day, asked in items:
        if len(failed) >= GIVE_UP or time.monotonic() > stop:
            break
        try:
            fund = issuers.read(code, asked, site)
            if fund.day != day:
                raise ValueError(f"網站回傳的是 {fund.day}")
        except OSError as error:  # 斷線不代表沒有資料，下次再試
            print(f"{code} {day} 連線失敗：{type(error).__name__}: {str(error)[:80]}")
            site = issuers.Site()
            failed.append(None)
        except Exception as error:  # 沒有資料時，各家的錯誤種類不同
            print(f"{code} {day} 沒有資料：{type(error).__name__}: {str(error)[:80]}")
            failed.append((str(day), code))
        else:
            found.append(_rows(code, fund, OFFICIAL))
            # 失敗之後又查得到，表示網站正常，剛才那幾天是真的沒有資料
            empty += [item for item in failed if item]
            failed = []
        time.sleep(PAUSE)
    return found, empty


def backfill(config, folder: Path, limit: int) -> None:
    """每家投信最多查 limit 次。不同投信同時進行，同一家依序查。"""
    listed = holdings.listing_days(holdings.fetch(config.holdings_url))
    start = min(listed[code] for code in config.etfs if code in listed)
    prices = download_prices(["0050.TW", "2330.TW"], str(start))
    days = pd.DatetimeIndex(sorted(set().union(*(frame.index[frame["Volume"] > 0] for frame in prices.values()))))
    empty_file = folder / "unavailable.csv"
    empty = _read_list(empty_file, ["day", "etf"])
    groups = wanted(config.etfs, listed, days, load(folder), empty)
    with ThreadPoolExecutor(len(groups) or 1) as pool:
        results = list(pool.map(lambda items: fetch_past(items[:limit]), groups.values()))
    for (issuer, items), (found, missing) in zip(groups.items(), results):
        print(f"{issuer}：補了 {len(found)} 天次，還有 {len(items) - len(found) - len(missing)} 天次")
    if found := [rows for rows, _ in results for rows in rows]:
        table = pd.concat(found, ignore_index=True)
        add(table, folder)
        add_names(table.drop_duplicates("ticker").set_index("ticker")["name"].to_dict(), folder)
    missing = [item for _, items in results for item in items]
    pd.concat([empty, pd.DataFrame(missing, columns=["day", "etf"])]).sort_values(["day", "etf"]).to_csv(
        empty_file, index=False, lineterminator="\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="tail_risk.database", description="每日持股資料庫")
    parser.add_argument("--backfill", type=int, default=0, metavar="次數", help="每家投信往回補幾次查詢")
    parser.add_argument("--sqlite", metavar="檔案", help="另外產生 SQLite")
    args = parser.parse_args()
    config = load_config()
    folder = Path(config.database_folder)

    rows = collect(config.holdings_url, config.etfs)
    count = add(rows, folder)
    add_names(rows.drop_duplicates("ticker").set_index("ticker")["name"].to_dict(), folder)
    print(f"今天抓到 {rows['etf'].nunique()} 檔 ETF，新增 {count} 檔（資料日 {rows['day'].max().date()}）")
    if args.backfill:
        try:
            backfill(config, folder, args.backfill)
        except Exception as error:  # 補舊資料失敗不該影響今天的資料
            print(f"往回補沒有完成：{type(error).__name__}: {str(error)[:160]}")
    data = load(folder)
    print(f"資料庫共 {len(data):,} 筆，{data['day'].nunique()} 個交易日，{data['day'].min().date()}～{data['day'].max().date()}")
    if args.sqlite:
        build_sqlite(folder, args.sqlite)


if __name__ == "__main__":
    main()
