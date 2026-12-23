from dataclasses import dataclass
from html import escape

import pandas as pd

LABELS = {
    "none": "不對沖",
    "ml": "ML 對沖",
    "volatility": "只看波動率（同對沖量）",
    "constant": "固定對沖（同對沖量）",
}


STALE = "持股資料停在 {}，可能是連續假期或自動抓取失敗。"


@dataclass(frozen=True)
class Signal:
    week: pd.Timestamp
    probability: float
    base_rate: float
    weekly_return: float
    threshold: float
    event_now: bool
    beta: float
    fraction: float
    previous_fraction: float
    basket_as_of: pd.Timestamp
    basket_stale: bool
    weakest: pd.DataFrame  # ticker, name, weekly_return, event_now
    quantile: float
    changes: pd.DataFrame | None = None  # basket.changes 的結果
    previous_as_of: pd.Timestamp | None = None
    contracts: int | None = None  # 只放進信件，不印到公開的執行紀錄

    @property
    def ratio(self) -> float:
        return self.fraction * self.beta


def should_send(signal: Signal, send_when: str) -> bool:
    return (
        send_when == "always"
        or signal.fraction > 0
        or signal.previous_fraction > 0  # 需要通知平倉
        or signal.event_now
    )


def action(signal: Signal) -> str:
    now, before = signal.fraction, signal.previous_fraction
    if now == 0:
        return "不需對沖" if before == 0 else "可平掉對沖部位"
    if before == 0:
        return "建立對沖"
    if abs(now - before) < 0.05:
        return "維持對沖"
    return "增加對沖" if now > before else "減少對沖"


def subject(signal: Signal) -> str:
    level = f" {signal.ratio:.0%}" if signal.fraction > 0 else ""
    return f"[尾部風險] {action(signal)}{level}（{signal.week.date()}）"


def summary_rows(signal: Signal) -> list[tuple[str, str]]:
    multiple = signal.probability / signal.base_rate
    rows = [
        ("本週建議", action(signal)),
        ("台指期空單", f"組合市值的 {signal.ratio:.0%}（beta {signal.beta:.2f} × 對沖程度 {signal.fraction:.0%}，上週 {signal.previous_fraction:.0%}）"),
        ("下週尾部機率", f"{signal.probability:.1%}（平常的 {multiple:.1f} 倍）"),
        ("組合本週報酬", f"{signal.weekly_return:+.2%}" + (f"，已屬歷史最差 {signal.quantile:.0%}" if signal.event_now else "")),
        ("尾部門檻", f"{signal.threshold:.2%}"),
    ]
    if signal.contracts is not None:
        rows.insert(2, ("約當口數", f"放空 {signal.contracts} 口（依設定的組合市值與契約乘數四捨五入）"))
    return rows


def notes(signal: Signal) -> list[str]:
    items = [
        "訊號在週末產生，模擬假設下週第一個開盤成交。",
        "回測用目前的 30 檔往回推，報酬含後見之明偏誤，只適合比較各種對沖方式的差異，不能當作預期報酬。",
        "期貨有保證金與追繳風險，對沖也可能虧損。本報告僅供研究參考，不構成投資建議。",
    ]
    if signal.basket_stale:
        items.insert(0, STALE.format(signal.basket_as_of.date()))
    items.append(
        f"持股資料日 {signal.basket_as_of.date()}，取自籌碼小宇（整理自證交所、櫃買中心等公開資訊），未逐檔與投信官網核對。"
    )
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


def performance_rows(performance: pd.DataFrame) -> list[tuple[str, ...]]:
    return [
        (LABELS[name], f"{row.tail_mean:.1%}", f"{row.worst_week:.1%}", f"{row.max_drawdown:.1%}", f"{row.annual_return:.1%}")
        for name, row in performance.iterrows()
    ]


def quality(stats, period) -> str:
    return (
        f"樣本外期間 {period}，尾部事件 {stats['events']} 次。"
        f"AUC：ML {stats['auc']:.2f}、只看波動率 {stats['auc_vol_only']:.2f}（亂猜為 0.5）。"
    )


HEADERS = ("做法", "最差尾部週平均", "最差單週", "最大回檔", "年化報酬")


def render_text(signal: Signal, performance, stats, period) -> str:
    lines = [f"{key}：{value}" for key, value in summary_rows(signal)]
    lines += ["", "本週最弱個股", *[f"- {item}" for item in _weakest(signal)]]
    if rows := change_rows(signal):
        lines += ["", "持股異動", *["- " + " ".join(row) for row in rows]]
    lines += ["", "對沖效果回測", quality(stats, period)]
    for label, *values in performance_rows(performance):
        lines.append(f"- {label}：" + "｜".join(f"{h} {v}" for h, v in zip(HEADERS[1:], values)))
    lines += ["", *[f"* {note}" for note in notes(signal)]]
    return "\n".join(lines) + "\n"


def _headline(signal: Signal) -> str:
    text = f"下週尾部機率 {signal.probability:.1%}，是平常的 {signal.probability / signal.base_rate:.1f} 倍。"
    if signal.basket_stale:
        text += STALE.format(signal.basket_as_of.date())
    return text


PAGES = ("摘要", "投資組合", "細節")


def render_markdown(signal: Signal, images: list[str], online: str | None, download: str) -> str:
    """GitHub Issue 的內文：PDF 連結在最上面，接著直接顯示週報每一頁。"""
    pages = "\n\n".join(f"![週報第 {i} 頁：{name}]({url})" for i, (name, url) in enumerate(zip(PAGES, images), 1))
    link = f"### [開啟 PDF 週報]({online})" if online else f"[下載 PDF 存檔]({download})"
    return f"**{_headline(signal)}**\n\n{link}\n\n{pages}\n"


def render_html(signal: Signal, images: list[str]) -> str:
    """自有信箱寄出的內文，PDF 另外以附件夾帶。"""
    contracts = (
        "" if signal.contracts is None else f"<p>約當放空 {signal.contracts} 口。</p>"
    )
    pages = "".join(
        f'<p><img src="{escape(url)}" alt="週報：{name}" width="720" style="max-width:100%;height:auto"></p>'
        for name, url in zip(PAGES, images)
    )
    return (
        '<div style="font-family:sans-serif;font-size:14px;line-height:1.5">'
        f"<p><b>{escape(_headline(signal))}</b></p>{contracts}{pages}</div>"
    )
