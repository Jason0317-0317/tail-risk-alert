from dataclasses import dataclass
from html import escape

import pandas as pd

from .holdings import OFFICIAL
from .issuers import SOURCES
from .simulation import HOLD, SIMULATED, history_summary, period_returns

LABELS = {
    "none": "不對沖",
    "current": "現行模型對沖",
    "new": "新模型對沖",
    "volatility": "只看波動率（同現行對沖量）",
    "constant": "固定對沖（同現行對沖量）",
}
MODELS = {"current": "現行模型", "new": "新模型"}
OBSERVING = "兩個模型並列觀察中，還沒決定採用哪一個。"
SPLIT = 2022  # 新模型的資料與設定只用這一年以前挑選，之後才拿來驗證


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
    if signal.basket_stale:
        items.insert(0, STALE.format(signal.basket_as_of.date()))
    return items


def _weakest(signal: Signal) -> list[str]:
    return [
        f"{row.name_} ({row.ticker}) {row.weekly_return:+.2%}"
        + (f"，屬該股歷史最差 {signal.quantile:.0%}" if row.event_now else "")
        for row in signal.weakest.rename(columns={"name": "name_"}).itertuples()
    ]


CHANGE_HEADERS = ("個股", "異動", "上次權重", "本次權重")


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
        return [f"本週抓不到完整的最新持股，沿用 {signal.basket_as_of.date()} 的組合。", new_etf_note(signal)]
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


def portfolio_figures(status) -> list[tuple[str, str]]:
    """投資組合自己的報酬率，每項是（名稱, 數字）。沒有每日走勢時只有累計報酬。"""
    figures = [("累計報酬率", f"{status.value - 1:+.1%}")]
    if status.history is not None:
        net = status.history[[SIMULATED]]
        row = history_summary(net).loc[SIMULATED]
        figures += [
            ("本週報酬率", f"{period_returns(net[SIMULATED], 'W').iloc[-1]:+.1%}"),
            ("最大回檔", f"{row.drawdown:.1%}"),
            ("最差單日", f"{row.worst_day:.1%}"),
        ]
    return figures


def portfolio_period(status) -> str:
    return f"{status.start.date()} 開盤買進，到 {status.day.date()} 收盤"


def portfolio_notes(status) -> list[str]:
    return [
        "這一頁只有模擬持股的 30 檔本身，不含大盤、其他 ETF 或期貨對沖。和其他做法的比較在第 4 頁。",
        "報酬率含股利，已扣手續費與交易稅，並依照每週調整後的實際比例計算。",
        f"模擬從 {status.start.date()} 開始。不往前回推，因為用現在的名單去算過去，會變成事後挑選贏家。",
    ]


HISTORY_HEADERS = ("做法", "報酬", "最大回檔", "最差單日", "累計交易成本")


def history_label(name: str) -> str:
    return f"30 檔{name}" if name in (SIMULATED, HOLD) else name


def history_rows(status) -> list[tuple[str, ...]]:
    costs = {SIMULATED: f"{status.cost:.2%}", HOLD: f"{status.first_cost:.2%}"}
    return [
        (history_label(name), f"{row.total:+.1%}", f"{row.drawdown:.1%}", f"{row.worst_day:.1%}", costs.get(name, "未計"))
        for name, row in history_summary(status.history).iterrows()
    ]


def history_title(status) -> str:
    total = history_summary(status.history)["total"]
    if status.last_trade == status.start:
        return f"30 檔持股 {total[SIMULATED]:+.1%}，還沒開始調整"
    gap = 100 * (total[SIMULATED] - total[HOLD])
    if abs(gap) < 0.05:
        return "每週調整和單純持有的報酬相同"
    return f"每週調整比單純持有{'多賺' if gap > 0 else '少賺'} {abs(gap):.1f} 個百分點"


def history_notes(status) -> list[str]:
    notes = [
        f"兩種做法都在 {status.start.date()} 開盤買進同樣的 30 檔。每週調整會跟著投信換股，單純持有則買進後完全不動。",
        "起始的 30 檔來自當時的 14 檔市值型 ETF；2026-12-23 起選股範圍擴大為 27 檔主動 ETF。",
        f"價格到 {status.day.date()} 收盤，報酬含息。30 檔已扣手續費與交易稅，都不含期貨對沖。",
    ]
    if status.last_trade == status.start:
        notes.insert(1, "目前還沒有做過任何調整，所以兩條線完全重疊，第一次調整後才會分開。")
    return notes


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


def split_rows(weekly: pd.DataFrame) -> tuple[tuple[str, ...], list[tuple[str, ...]]]:
    """分段夏普值。新模型在 SPLIT 以前沒有優勢，只看全期會誤導。"""
    names = [name for name in ("none", *MODELS) if name in weekly]
    periods = {f"{SPLIT - 1} 年以前": weekly[: str(SPLIT - 1)], f"{SPLIT} 年以後": weekly[str(SPLIT) :]}
    rows = [
        (label, *(f"{part[name].mean() / part[name].std() * 52**0.5:.2f}" for name in names))
        for label, part in periods.items()
        if len(part) > 52
    ]
    return ("夏普值分段", *(LABELS[name] for name in names)), rows


def quality(stats, period) -> str:
    aucs = "、".join(f"{MODELS[name]} {value['auc']:.2f}" for name, value in stats.items())
    first = stats["current"]
    return (
        f"樣本外期間 {period}，尾部事件 {first['events']} 次。"
        f"AUC：{aucs}、只看波動率 {first['auc_vol_only']:.2f}（亂猜為 0.5）。"
    )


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


def render_text(signal: Signal, performance, stats, period, log) -> str:
    lines = [OBSERVING, ""] if "new" in signal.forecasts else [NO_NEW, ""]
    if signal.new_etfs:
        lines += [new_etf_note(signal), ""]
    lines += _lines(("項目", *(MODELS[name] for name in signal.forecasts)), summary_rows(signal))
    lines += ["", week_summary(signal)]
    lines += ["", "本週最弱個股", *[f"- {item}" for item in _weakest(signal)]]
    if rows := change_rows(signal):
        lines += ["", "持股異動", *["- " + " ".join(row) for row in rows]]
    lines += ["", "實際追蹤", tracking_summary(log, stats), *_lines(TRACK_HEADERS, tracking_rows(log))]
    lines += ["", "回測比較", quality(stats, period), *_lines(HEADERS, performance_rows(performance))]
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
    text += "。" + (OBSERVING if "new" in signal.forecasts else NO_NEW)
    if signal.basket_stale:
        text += STALE.format(signal.basket_as_of.date())
    return text


def portfolio_headline(status) -> str:
    figures = "，".join(f"{name} {value}" for name, value in portfolio_figures(status)[:2])
    return f"30 檔投資組合：{figures}（{portfolio_period(status)}）。"


PAGES = ("摘要", "投資組合報酬率", "投資組合", "績效比較", "模擬持股", "投信資料", "細節", "模型比較")


def render_markdown(signal: Signal, images: list[str], online: str | None, download: str, simulated=None) -> str:
    """GitHub Issue 的內文：PDF 連結在最上面，接著直接顯示週報每一頁。"""
    pages = "\n\n".join(f"![週報第 {i} 頁：{name}]({url})" for i, (name, url) in enumerate(zip(PAGES, images), 1))
    link = f"### [開啟 PDF 週報]({online})" if online else f"[下載 PDF 存檔]({download})"
    returns = "" if simulated is None else f"**{portfolio_headline(simulated)}**\n\n"
    found = f"**{new_etf_note(signal)}**\n\n" if signal.new_etfs else ""
    return f"**{_headline(signal)}**\n\n{returns}{found}{link}\n\n{pages}\n"


def render_html(signal: Signal, images: list[str], simulated=None) -> str:
    """自有信箱寄出的內文，PDF 另外以附件夾帶。"""
    contracts = (
        ""
        if signal.contracts is None
        else "<p>約當放空：" + "、".join(f"{MODELS[m]} {n} 口" for m, n in signal.contracts.items()) + "。</p>"
    )
    returns = "" if simulated is None else f"<p><b>{escape(portfolio_headline(simulated))}</b></p>"
    found = f"<p><b>{escape(new_etf_note(signal))}</b></p>" if signal.new_etfs else ""
    pages = "".join(
        f'<p><img src="{escape(url)}" alt="週報：{name}" width="720" style="max-width:100%;height:auto"></p>'
        for name, url in zip(PAGES, images)
    )
    return (
        '<div style="font-family:sans-serif;font-size:14px;line-height:1.5">'
        f"<p><b>{escape(_headline(signal))}</b></p>{contracts}{returns}{found}{pages}</div>"
    )
