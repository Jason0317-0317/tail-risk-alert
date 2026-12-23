from dataclasses import dataclass
from html import escape

import pandas as pd

LABELS = {
    "none": "不對沖",
    "ml": "ML 對沖",
    "volatility": "只看波動率（同對沖量）",
    "constant": "固定對沖（同對沖量）",
}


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


def _summary(signal: Signal) -> list[tuple[str, str]]:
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


def _notes(signal: Signal) -> list[str]:
    notes = [
        "訊號在週末產生，模擬假設下週第一個開盤成交。",
        "回測用目前的 30 檔往回推，報酬含後見之明偏誤，只適合比較各種對沖方式的差異，不能當作預期報酬。",
        "期貨有保證金與追繳風險，對沖也可能虧損。本信僅供研究參考，不構成投資建議。",
    ]
    if signal.basket_stale:
        notes.insert(0, f"持股清單資料日是 {signal.basket_as_of.date()}，已超過一個月，請更新 basket.csv。")
    return notes


def _weakest(signal: Signal) -> list[str]:
    return [
        f"{row.name_} ({row.ticker}) {row.weekly_return:+.2%}"
        + (f"，屬該股歷史最差 {signal.quantile:.0%}" if row.event_now else "")
        for row in signal.weakest.rename(columns={"name": "name_"}).itertuples()
    ]


def _performance_rows(performance: pd.DataFrame) -> list[tuple[str, ...]]:
    return [
        (LABELS[name], f"{row.tail_mean:.1%}", f"{row.worst_week:.1%}", f"{row.max_drawdown:.1%}", f"{row.annual_return:.1%}")
        for name, row in performance.iterrows()
    ]


def _quality(stats, period) -> str:
    return (
        f"樣本外期間 {period}，尾部事件 {stats['events']} 次。"
        f"AUC：ML {stats['auc']:.2f}、只看波動率 {stats['auc_vol_only']:.2f}（亂猜為 0.5）。"
    )


HEADERS = ("做法", "最差尾部週平均", "最差單週", "最大回檔", "年化報酬")


def render_text(signal: Signal, performance, stats, period) -> str:
    lines = [f"{key}：{value}" for key, value in _summary(signal)]
    lines += ["", "本週最弱個股", *[f"- {item}" for item in _weakest(signal)]]
    lines += ["", "對沖效果回測", _quality(stats, period)]
    for label, *values in _performance_rows(performance):
        lines.append(f"- {label}：" + "｜".join(f"{h} {v}" for h, v in zip(HEADERS[1:], values)))
    lines += ["", *[f"* {note}" for note in _notes(signal)]]
    return "\n".join(lines) + "\n"


def _alt(signal: Signal) -> dict[str, str]:
    """圖片載入失敗或被信箱擋下時顯示的文字。"""
    return {
        "risk": f"{action(signal)}，下週尾部機率 {signal.probability:.1%}，對沖程度 {signal.fraction:.0%}",
        "portfolio": f"投資組合權重與本週漲跌，組合本週 {signal.weekly_return:+.2%}",
        "performance": "近一年組合、對沖後與加權指數的走勢",
    }


def render_markdown(signal: Signal, performance, stats, period, images: dict[str, str]) -> str:
    """GitHub Issue 的內文：圖表在前，細節表格在後。"""

    def table(rows, header):
        lines = [header, ["---"] * len(header), *rows]
        return "\n".join("| " + " | ".join(line) + " |" for line in lines)

    alt = _alt(signal)
    parts = [f"![{alt[name]}]({url})" for name, url in images.items()]
    parts += [
        "### 對沖細節",
        table(_summary(signal), ("項目", "數值")),
        "### 對沖效果回測",
        _quality(stats, period),
        table(_performance_rows(performance), HEADERS),
        "\n".join(f"- {note}" for note in _notes(signal)),
    ]
    return "\n\n".join(parts) + "\n"


def render_html(signal: Signal, performance, stats, period, images: dict[str, str]) -> str:
    cell = "padding:6px 12px;border-bottom:1px solid #ddd;text-align:left"
    table = '<table style="border-collapse:collapse">'

    def row(values, tag="td"):
        return "<tr>" + "".join(f'<{tag} style="{cell}">{escape(v)}</{tag}>' for v in values) + "</tr>"

    def bullets(items):
        return "<ul>" + "".join(f"<li>{escape(item)}</li>" for item in items) + "</ul>"

    alt = _alt(signal)
    pictures = "".join(
        f'<p><img src="{escape(url)}" alt="{escape(alt[name])}" width="720" style="max-width:100%;height:auto"></p>'
        for name, url in images.items()
    )
    return (
        '<div style="font-family:sans-serif;font-size:14px;line-height:1.5">'
        f"{pictures}<h3>對沖細節</h3>"
        f"{table}{''.join(row(item) for item in _summary(signal)[1:])}</table>"
        f"<h3>對沖效果回測</h3><p>{escape(_quality(stats, period))}</p>"
        f"{table}{row(HEADERS, 'th')}{''.join(row(item) for item in _performance_rows(performance))}</table>"
        f"{bullets(_notes(signal))}</div>"
    )
