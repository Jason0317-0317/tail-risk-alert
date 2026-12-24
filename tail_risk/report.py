from dataclasses import dataclass
from html import escape
from typing import NamedTuple

import pandas as pd

from .holdings import OFFICIAL
from .issuers import SOURCES
from .simulation import SIMULATED, history_summary, period_returns

LABELS = {
    "none": "不對沖",
    "current": "現行模型對沖",
    "new": "新模型對沖",
    "volatility": "只看波動率（同現行對沖量）",
    "constant": "固定對沖（同現行對沖量）",
}
MODELS = {"current": "現行模型", "new": "新模型"}


class Document(NamedTuple):
    slug: str  # 檔名開頭
    title: str
    pages: tuple[str, ...]


HOLDING = Document(
    "holding", "單純持有（不對沖）",
    ("報酬率與績效比較", "投資組合", "模擬持股", "投信資料"),
)
HEDGE = Document("ml-hedge", "ML 模型對沖", ("對沖建議", "模型評分", "追蹤與回測"))
DOCUMENTS = (HOLDING, HEDGE)

OBSERVING = "兩個模型並列觀察中，還沒決定採用哪一個。"
NO_NEW = "本週抓不到完整的國際市場資料，新模型沒有預測。"
STALE = "持股資料停在 {}，可能是連續假期或自動抓取失敗。"


@dataclass(frozen=True)
class Forecast:
    probability: float
    base_rate: float
    fraction: float
    previous_fraction: float

    @property
    def multiple(self) -> float:
        return self.probability / self.base_rate


@dataclass(frozen=True)
class Signal:
    week: pd.Timestamp
    forecasts: dict[str, Forecast]  # current，以及國際市場資料抓得到時的 new
    weekly_return: float
    threshold: float
    event_now: bool
    basket_as_of: pd.Timestamp
    basket_stale: bool
    weakest: pd.DataFrame  # ticker, name, weekly_return, event_now
    quantile: float
    changes: pd.DataFrame | None = None  # basket.changes 的結果
    previous_as_of: pd.Timestamp | None = None
    new_etfs: list[str] | None = None  # 新掛牌、還沒決定要不要納入的 ETF；沒查到名單時為 None
    contracts: dict[str, int] | None = None  # 只放進信件，不印到公開的執行紀錄


def should_send(signal: Signal, send_when: str) -> bool:
    return (
        send_when == "always"
        # 包含上週有部位、這週需要通知平倉的情況
        or any(f.fraction > 0 or f.previous_fraction > 0 for f in signal.forecasts.values())
        or signal.event_now
    )


def action(forecast: Forecast) -> str:
    now, before = forecast.fraction, forecast.previous_fraction
    if now == 0:
        return "不需對沖" if before == 0 else "可平掉對沖部位"
    if before == 0:
        return "建立對沖"
    if abs(now - before) < 0.05:
        return "維持對沖"
    return "增加對沖" if now > before else "減少對沖"


def subject(signal: Signal) -> str:
    levels = "・".join(f"{MODELS[name]} {f.fraction:.0%}" for name, f in signal.forecasts.items())
    return f"[尾部風險] 對沖比例 {levels}（{signal.week.date()}）"


def summary_rows(signal: Signal) -> list[tuple[str, ...]]:
    """每列是（項目, 現行模型, 新模型）；新模型沒有資料時只有兩欄。"""
    forecasts = signal.forecasts
    rows = [
        ("本週建議", *(action(f) for f in forecasts.values())),
        ("台指期空單", *(f"大盤部位的 {f.fraction:.0%}（上週 {f.previous_fraction:.0%}）" for f in forecasts.values())),
        ("下週尾部機率", *(f"{f.probability:.1%}（平常的 {f.multiple:.1f} 倍）" for f in forecasts.values())),
    ]
    if signal.contracts is not None:
        rows.append(("約當口數", *(f"放空 {signal.contracts[name]} 口" for name in forecasts)))
    return rows


def week_summary(signal: Signal) -> str:
    event = f"，已屬歷史最差 {signal.quantile:.0%}" if signal.event_now else ""
    return (
        f"加權指數本週報酬 {signal.weekly_return:+.2%}{event}（尾部門檻 {signal.threshold:.2%}）"
    )


def notes(signal: Signal) -> list[str]:
    items = [
        "預測與對沖的對象是整個大盤（加權指數）。空單比例以持有整個大盤為準，不是為模擬持股的 30 檔設計。"
        + ("口數依設定的部位金額與契約乘數四捨五入。" if signal.contracts is not None else ""),
        "訊號在週末產生，模擬假設下週第一個開盤成交，放空成本依真實台指期價格校準。",
        "回測的大盤報酬是加權指數，不含股利，所以各種做法的報酬都略為偏低。",
        "期貨有保證金與追繳風險，對沖也可能虧損。本報告僅供研究參考，不構成投資建議。",
    ]
    if "new" not in signal.forecasts:
        items.insert(0, NO_NEW)
    return items


def _weakest(signal: Signal) -> list[str]:
    return [
        f"{row.name_} ({row.ticker}) {row.weekly_return:+.2%}"
        + (f"，屬該股歷史最差 {signal.quantile:.0%}" if row.event_now else "")
        for row in signal.weakest.rename(columns={"name": "name_"}).itertuples()
    ]


def change_rows(signal: Signal, limit: int = 9) -> list[tuple[str, ...]]:
    if signal.changes is None:
        return []
    rows = [
        (
            f"{row.name_} {row.ticker.split('.')[0]}",
            row.kind,
            f"{row.before:.1%}" if row.before else "—",
            f"{row.after:.1%}" if row.after else "—",
        )
        for row in signal.changes.rename(columns={"name": "name_"}).itertuples()
    ]
    if len(rows) > limit:
        rest = len(rows) - limit + 1
        rows = [*rows[: limit - 1], (f"另有 {rest} 檔", "", "", "")]
    return rows


SOURCE_HEADERS = ("ETF", "資料日", "來源", "上市／上櫃", "持股市值", "占合計", "和籌碼小宇核對")


def source_title(sources: pd.DataFrame | None) -> str:
    if sources is None:
        return "投信公布的持股：本週沒有抓到"
    official = (sources["source"] == OFFICIAL).sum()
    return f"投信公布的持股：{len(sources)} 檔主動 ETF（{official} 檔直接讀官網）"


def source_rows(sources: pd.DataFrame | None) -> list[tuple[str, ...]]:
    if sources is None:
        return []
    total = sources["value"].sum()
    rows = [
        (
            f"{row.etf} {SOURCES[row.etf][0] if row.etf in SOURCES else ''}・{row.kind}",
            f"{row.day:%m/%d}", row.source,
            f"{row.count_}" if pd.isna(row.twse) else f"{row.twse}／{row.tpex}",
            f"{row.value:,.0f} 億",
            f"{row.value / total:.1%}", row.check,
        )
        for row in sources.sort_values("value", ascending=False).rename(columns={"count": "count_"}).itertuples()
    ]
    return [*rows, ("合計", "", "", "", f"{total:,.0f} 億", "100%", "")]


def origin_note(sources: pd.DataFrame) -> str:
    """持股是不是都是台灣上市櫃股票。"""
    if sources["foreign"].isna().any():
        return "本週抓不到證交所或櫃買中心的名單，沒有核對持股是否都是台股。"
    checked = "全部持股都和證交所、櫃買中心的官方名單逐檔核對過"
    if excluded := sources["foreign"].sum():
        return f"{checked}，其中 {excluded} 筆不是台灣上市櫃股票，已經排除。"
    return f"{checked}，都是台灣上市或上櫃的股票，沒有海外標的。"


def new_etf_note(signal: Signal) -> str:
    if signal.new_etfs is None:
        return "本週抓不到完整的上市櫃名單，沒有檢查是否有新掛牌的 ETF。"
    if not signal.new_etfs:
        return "本週沒有新掛牌、還沒納入的台股主動式 ETF。"
    return (
        f"發現還沒納入選股的主動式 ETF：{'、'.join(signal.new_etfs)}。"
        "要加入就把代號寫進 config.yaml 的 etfs，不加入就寫進 skipped_etfs，之後不再提醒。"
    )


def source_notes(signal: Signal, sources: pd.DataFrame | None) -> list[str]:
    if sources is None:
        stale = [STALE.format(signal.basket_as_of.date())] if signal.basket_stale else []
        return [f"本週抓不到完整的最新持股，沿用 {signal.basket_as_of.date()} 的組合。", *stale, new_etf_note(signal)]
    return [
        new_etf_note(signal),
        origin_note(sources),
        "同一支股票在各檔 ETF 的市值加總後取前 30 大，按金額比例算出權重，就是模擬持股的目標比例。",
        "市值用官網公布的金額回推收盤價計算。籌碼小宇是第三方網站，用來核對與備援，"
        f"也用來提供官網讀不到持股的{'、'.join(house for house, reader, _ in SOURCES.values() if reader is None)}。",
    ]


NO_SIMULATION = "本週缺少部分行情，模擬持股沒有更新，下次執行會補上。"
NO_HISTORY = "本週缺少已賣出個股的行情，沒有畫模擬績效的走勢。"


def next_step(row) -> str:
    """模擬持股下次調整的文字；row 是 simulation.Status.holdings 的一列。"""
    if row.step == 0:
        return "不動"
    if row.target == 0:
        return "賣出"
    return f"買進 {row.step:.1%}" if row.weight == 0 else f"{row.step:+.1%}"


def portfolio_figures(status) -> list[tuple[str, str, str]]:
    """每項是（名稱, 30 檔的數字, 對照的同一項）。沒有每日走勢時只有累計報酬。"""
    if status.history is None:
        return [("累計報酬率", f"{status.value - 1:+.1%}", "")]
    net = status.history.ffill()
    summary = history_summary(status.history)
    rows = {"累計報酬率": summary["total"]}
    if status.start.year < status.day.year:
        rows["今年以來"] = net.apply(lambda column: period_returns(column, "Y").iloc[-1])
    rows["本週報酬率"] = net.apply(lambda column: period_returns(column, "W").iloc[-1])
    rows |= {"最大回檔": summary["drawdown"], "最差單日": summary["worst_day"]}
    against = net.columns[1]
    return [
        (name, *(f"{prefix}{row[column]:{'.1%' if name == '最大回檔' else '+.1%'}}" for prefix, column in (("", SIMULATED), (f"{against} ", against))))
        for name, row in rows.items()
    ]


def portfolio_period(status) -> str:
    return f"{status.start.date()} 開盤買進，到 {status.day.date()} 收盤"


def portfolio_notes(status) -> list[str]:
    notes = [
        f"每週第一個交易日跟著投信持股滾動調整，到目前調整過 {status.adjusted} 次，累計交易成本 {status.cost:.2%}，報酬已扣除。",
        "30 檔的報酬含股利，加權指數不含，所以這樣比較對 30 檔稍微有利。兩者都不含期貨對沖。",
    ]
    scope = "2026-12-08 起是 14 檔市值型 ETF，12-23 起擴大為 27 檔主動 ETF"
    if status.recorded == status.start:
        return [*notes, f"模擬從 {status.start.date()} 開始。選股範圍 {scope}。"]
    return [
        *notes,
        f"{status.recorded.date()} 起是每週實際記錄。之前用當時投信已公布的持股重建，沒有用現在的名單倒推。",
        f"選股範圍 {scope}，更早只有官網查得到的。",
        f"台股主動式 ETF 在 2025 年 5 月才出現，滿 3 檔後從 {status.start.date()} 算起，更早沒有持股可用。",
    ]


HISTORY_HEADERS = ("項目", "報酬", "最大回檔", "最差單日", "累計交易成本")


def history_label(name: str) -> str:
    return f"30 檔{name}" if name == SIMULATED else name


def history_rows(status) -> list[tuple[str, ...]]:
    return [
        (history_label(name), f"{row.total:+.1%}", f"{row.drawdown:.1%}", f"{row.worst_day:.1%}", f"{status.cost:.2%}" if name == SIMULATED else "未計")
        for name, row in history_summary(status.history).iterrows()
    ]


def history_title(status) -> str:
    total = history_summary(status.history)["total"]
    against = total.index[1]
    gap = 100 * (total[SIMULATED] - total[against])
    return f"累計報酬率：比{against}{'多賺' if gap >= 0 else '少賺'} {abs(gap):.1f} 個百分點"


def change_note(signal: Signal) -> list[str]:
    """和上次相比的持股異動，寫成一句話；沒有異動時是空的。"""
    if signal.changes is None or signal.changes.empty:
        return []
    names = signal.changes.groupby("kind", sort=False)["name"].agg(list)
    parts = [f"{kind} {'、'.join(names[kind])}" for kind in ("新進", "剔除") if kind in names]
    if rest := sum(len(names[kind]) for kind in names.index if kind not in ("新進", "剔除")):
        parts.append(f"{rest} 檔權重有變")
    return [f"投信持股異動（和 {signal.previous_as_of.date()} 相比）：{'；'.join(parts)}。"]


def simulation_notes(status) -> list[str]:
    return [
        f"每週第一個交易日依投信持股調整，偏離不到 1 個百分點就不動（上次 {status.last_trade.date()}）。",
    ]


HEADERS = ("做法", "夏普值", "最差尾部週平均", "最差單週", "最大回檔", "年化報酬")


def performance_rows(performance: pd.DataFrame) -> list[tuple[str, ...]]:
    return [
        (LABELS[name], f"{row.sharpe:.2f}", f"{row.tail_mean:.1%}", f"{row.worst_week:.1%}", f"{row.max_drawdown:.1%}", f"{row.annual_return:.1%}")
        for name, row in performance.iterrows()
    ]


def score_headline(stats) -> str:
    scores = "、".join(f"{MODELS[name]} {_points(value['auc'][0])}" for name, value in stats.items())
    return f"模型評分：{scores}"


def _points(value: float) -> str:
    return "無法評分" if pd.isna(value) else f"{100 * value:.0f} 分"


def score_period(stats, period: str) -> str:
    first = stats["current"]
    return f"滿分 100，亂猜是 50 分　|　{period} 共 {first['observations']} 週、{first['events']} 次大跌"


def score_table(stats) -> tuple[tuple[str, ...], list[tuple[str, ...]]]:
    def row(label, text):
        return (label, *(text(value) for value in stats.values()))

    def strong(field):  # 空單過半的那些週
        return lambda s: "沒有發生過" if not s["levels"]["weeks"].iloc[-1] else f"{s['levels'][field].iloc[-1]:.0%}"

    return ("項目", *(MODELS[name] for name in stats)), [
        row("大跌前已經有空單", lambda s: f"{s['events']} 次中 {s['caught']} 次"),
        row("大跌那週的平均空單", lambda s: f"{s['hedge_fell']:.0%}"),
        row("平常週的平均空單", lambda s: f"{s['hedge_calm']:.0%}"),
        row("空單過半時，模型預測的大跌機率", strong("predicted")),
        row("空單過半時，實際的大跌機率", strong("actual")),
    ]


def score_notes(stats) -> list[str]:
    items = [
        "評分是隨機挑一個大跌週和一個平常週，模型把大跌週評得比較危險的機率。"
        "60 多分偏弱、70 多分中等、80 分以上良好。",
        "大跌指加權指數的週報酬落在當時歷史最差的 5%。每次預測都只用當時已知的資料。",
    ]
    if len(stats) > 1:
        ranges = [value["auc"] for value in stats.values()]
        if max(low for _, low, _ in ranges) <= min(high for *_, high in ranges):
            items.append("兩個模型的誤差範圍重疊，還不能確定哪一個比較好。大跌次數很少，所以誤差很大。")
        items.append("新模型的設定是看過歷史資料後挑選的，分數可能偏高，要以下一頁的實際追蹤為準。")
    for name, value in stats.items():
        strong = value["levels"].iloc[-1]
        if strong["weeks"] >= 20 and strong["predicted"] > 1.5 * strong["actual"]:
            items.append(
                f"{MODELS[name]}容易高估風險：空單過半時預測 {strong['predicted']:.0%} 會大跌，"
                f"實際只有 {strong['actual']:.0%}。"
            )
    return items


def backtest_notes(period: str) -> list[str]:
    return [
        f"回測期間 {period}。新模型是從四種做法中選出最好的，所以回測偏樂觀，要以實際追蹤為準。",
    ]


TRACK_HEADERS = ("預測週", "現行空單", "新模型空單", "隔週實際", "現行對沖後", "新模型對沖後")


def tracking_rows(log: pd.DataFrame, limit: int = 8) -> list[tuple[str, ...]]:
    def percent(value, digits=1):
        return "—" if pd.isna(value) else f"{value:+.{digits}%}"

    rows = []
    for _, row in log.iloc[::-1].head(limit).iterrows():
        waiting = pd.isna(row["none"])
        fell = not waiting and row["none"] <= row["threshold"]
        rows.append(
            (
                str(row["week"].date()),
                *("無資料" if pd.isna(row[f"{m}_ratio"]) else f"{row[f'{m}_ratio']:.0%}" for m in MODELS),
                "等待結果" if waiting else percent(row["none"]) + (" 大跌" if fell else ""),
                *(percent(row[m]) for m in MODELS),
            )
        )
    return rows


def tracking_summary(log: pd.DataFrame, stats) -> str:
    """只比較兩個模型都有結果的週，才公平。"""
    done = log.dropna(subset=["none", *MODELS])
    yearly = stats["current"]["events"] / stats["current"]["observations"] * 52
    patience = f"歷史上平均每年只有 {yearly:.0f} 次大跌，要累積幾次才看得出高下。"
    if done.empty:
        return f"還沒有已結算的週。每週先記下預測，隔週補上真實結果，記下後不再更改。{patience}"
    total = (1 + done[["none", *MODELS]]).prod() - 1
    falls = (done["none"] <= done["threshold"]).sum()
    return (
        f"已結算 {len(done)} 週，其中大跌 {falls} 次。累計報酬：不對沖 {total['none']:+.1%}、"
        f"現行模型 {total['current']:+.1%}、新模型 {total['new']:+.1%}。{patience}"
    )


def _lines(header, rows) -> list[str]:
    return [f"- {label}：" + "｜".join(f"{h} {v}" for h, v in zip(header[1:], values)) for label, *values in rows]


def render_text(analysis) -> str:
    signal, stats = analysis.signal, analysis.stats
    lines = [OBSERVING, ""] if "new" in signal.forecasts else [NO_NEW, ""]
    if signal.basket_stale:
        lines += [STALE.format(signal.basket_as_of.date()), ""]
    if signal.new_etfs:
        lines += [new_etf_note(signal), ""]
    lines += _lines(("項目", *(MODELS[name] for name in signal.forecasts)), summary_rows(signal))
    lines += ["", week_summary(signal)]
    lines += ["", score_headline(stats), score_period(stats, analysis.period), *_lines(*score_table(stats))]
    lines += ["", "本週最弱個股", *[f"- {item}" for item in _weakest(signal)]]
    if rows := change_rows(signal):
        lines += ["", "持股異動", *["- " + " ".join(row) for row in rows]]
    lines += ["", "實際追蹤", tracking_summary(analysis.log, stats), *_lines(TRACK_HEADERS, tracking_rows(analysis.log))]
    lines += ["", "回測比較", *_lines(HEADERS, performance_rows(analysis.performance))]
    lines += ["", *[f"* {note}" for note in notes(signal)]]
    return "\n".join(lines) + "\n"


def render_holdings(sources, simulated) -> str:
    """執行紀錄用的文字版：投信資料來源與模擬持股。"""
    lines = [source_title(sources), *("- " + " ".join(row) for row in source_rows(sources)), ""]
    if simulated is None:
        return "\n".join([*lines, NO_SIMULATION]) + "\n"
    performance = [NO_HISTORY] if simulated.history is None else _lines(HISTORY_HEADERS, history_rows(simulated))
    lines += [portfolio_headline(simulated), "", "績效比較", *performance, "", "模擬持股"]
    lines += [
        f"- {row.name_} {row.ticker}：目前 {row.weight:.1%}｜目標 {row.target:.1%}｜{next_step(row)}"
        for row in simulated.holdings.rename(columns={"name": "name_"}).itertuples()
    ]
    return "\n".join(lines) + "\n"


def _headline(signal: Signal) -> str:
    text = "；".join(
        f"{MODELS[name]}：{action(f)}，空單 {f.fraction:.0%}（尾部機率 {f.probability:.1%}，平常的 {f.multiple:.1f} 倍）"
        for name, f in signal.forecasts.items()
    )
    return text + "。" + (OBSERVING if "new" in signal.forecasts else NO_NEW)


def portfolio_headline(status) -> str:
    figures = "，".join(f"{n} {v}" for n, v, _ in portfolio_figures(status) if n not in ("最大回檔", "最差單日"))
    return f"30 檔投資組合：{figures}（{portfolio_period(status)}）。"


def _leads(analysis) -> dict[str, list[str]]:
    """每份 PDF 的重點文字。"""
    signal, simulated = analysis.signal, analysis.simulated
    holding = [NO_SIMULATION if simulated is None else portfolio_headline(simulated)]
    if signal.basket_stale:
        holding.append(STALE.format(signal.basket_as_of.date()))
    if signal.new_etfs:
        holding.append(new_etf_note(signal))
    hedge = [_headline(signal), f"{score_headline(analysis.stats)}（滿分 100，亂猜是 50 分）。"]
    if signal.contracts is not None:
        hedge.append("約當放空：" + "、".join(f"{MODELS[m]} {n} 口" for m, n in signal.contracts.items()) + "。")
    return {HOLDING.slug: holding, HEDGE.slug: hedge}


def _pdf(document: Document, links: dict[str, str]) -> str:
    return next(name for name in links if name.startswith(document.slug) and name.endswith(".pdf"))


def _images(document: Document, links: dict[str, str]) -> list[tuple[str, str]]:
    return [(name, links[f"{document.slug}-{i}.png"]) for i, name in enumerate(document.pages, 1)]


def render_markdown(analysis, links: dict[str, str], online: str | None) -> str:
    """GitHub Issue 的內文：兩份 PDF 的重點與連結在最上面，接著直接顯示每一頁。

    links 是每個檔案的下載網址；online 是可以直接開啟 PDF 的資料夾網址，沒有時改用下載連結。
    """
    top, pages = [], []
    for document in DOCUMENTS:
        name = _pdf(document, links)
        link = f"[開啟 PDF]({online}/{name})" if online else f"[下載 PDF]({links[name]})"
        top.append(f"### {document.title}　{link}")
        top += _leads(analysis)[document.slug]
        pages.append(f"## {document.title}")
        pages += [f"![{document.title}：{page}]({url})" for page, url in _images(document, links)]
    return "\n\n".join([*top, *pages]) + "\n"


def render_html(analysis, links: dict[str, str]) -> str:
    """自有信箱寄出的內文，兩份 PDF 另外以附件夾帶。links 是每個檔案的 cid 網址。"""
    top, pages = [], []
    for document in DOCUMENTS:
        top.append(f"<h3>{document.title}<br><small>附件 {_pdf(document, links)}</small></h3>")
        top += [f"<p>{escape(text)}</p>" for text in _leads(analysis)[document.slug]]
        pages.append(f"<h2>{document.title}</h2>")
        pages += [
            f'<p><img src="{escape(url)}" alt="{page}" width="720" style="max-width:100%;height:auto"></p>'
            for page, url in _images(document, links)
        ]
    return f'<div style="font-family:sans-serif;font-size:14px;line-height:1.5">{"".join([*top, *pages])}</div>'
