"""把週報排成兩份 A4 PDF，每個主題一頁，頁名見 report.DOCUMENTS。"""

import io
import re
import unicodedata

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from . import charts, report

A4 = (8.27, 11.69)
MARGIN = 0.28
FOOTER = "僅供研究參考，不構成投資建議"


def _page(document, week, number: int):
    figure = plt.figure(figsize=A4)
    figure.text(0.07, 0.965, f"{document.title}　{week}", fontsize=10.5, color=charts.MUTED, va="center")
    figure.text(0.07, 0.03, FOOTER, fontsize=9, color=charts.MUTED, va="center")
    figure.text(0.93, 0.03, f"{number} / {len(document.pages)}", fontsize=9, color=charts.MUTED, va="center", ha="right")
    return figure


def _block(figure, top: float, height: float):
    """在頁面上切出一塊區域，top 與 height 是英吋。"""
    width, page = A4
    # 子區塊的位置只看格子比例，不看邊界設定，所以四周的留白也做成格子
    grid = figure.add_gridspec(
        3, 3, wspace=0, hspace=0,
        height_ratios=[top, height, page - top - height],
        width_ratios=[MARGIN, width - 2 * MARGIN, MARGIN],
    )
    return figure.add_subfigure(grid[1, 1])


def _table(figure, top: float, title: str, header, rows, widths, step=0.295, size=10.5, right=()) -> float:
    """畫一張只有橫線的表格，回傳表格底部位置（英吋）。right 是靠右對齊的欄位編號。"""
    page = A4[1]
    figure.text(0.07, 1 - top / page, title, fontsize=14, fontweight="bold", va="center")
    lefts = [0.07 + 0.86 * sum(widths[:i]) for i in range(len(widths))]
    y = top + 0.45
    for line, row in enumerate([header, *rows]):
        for i, (x, text) in enumerate(zip(lefts, row)):
            figure.text(
                x + 0.86 * widths[i] - 0.012 if i in right else x, 1 - y / page, text,
                fontsize=size, va="center", ha="right" if i in right else "left",
                color=charts.MUTED if line == 0 else charts.INK,
            )
        rule = 1 - (y + step / 2) / page
        figure.add_artist(
            plt.Line2D([0.07, 0.93], [rule, rule], lw=0.8, color=charts.AXIS if line == 0 else charts.GRID)
        )
        y += step
    return y


def _wrap(text: str, limit: int = 96) -> list[str]:
    """中文沒有空格可以斷行，依寬度切（全形算 2、半形算 1），標點不落在行首，數字與英文不拆開。"""
    lines, line, width = [], "", 0
    for char in re.findall(r"[!-~]+|.", text):
        size = sum(2 if unicodedata.east_asian_width(c) in "WFA" else 1 for c in char)
        if width + size > limit and char not in "，。、；：）":
            lines.append(line)
            line, width = "", 0
        line += char
        width += size
    return [*lines, line]


def _notes(page, y: float, notes: list[str]) -> float:
    """逐條寫出說明文字，回傳結束位置（英吋）。"""
    for note in notes:
        for i, line in enumerate(_wrap(note)):
            prefix = "•  " if i == 0 else "    "
            page.text(0.07, 1 - y / A4[1], prefix + line, fontsize=10, color=charts.MUTED, va="center")
            y += 0.24
        y += 0.08
    return y


def _title(page, text: str) -> None:
    page.text(0.07, 1 - 1.1 / A4[1], text, fontsize=14, fontweight="bold", va="center")


def _missing_simulation(page, status, need_history=True) -> bool:
    """缺少行情時只寫說明，回傳這一頁是否不用再畫。"""
    if status is None:
        _notes(page, 1.1, [report.NO_SIMULATION])
    elif need_history and status.history is None:
        _notes(page, 1.1, [report.NO_HISTORY])
    else:
        return False
    return True


# ---- 單純持有 ----

def _return(page, analysis, _):
    status = analysis.simulated
    if _missing_simulation(page, status):
        return
    charts.draw_return(
        _block(page, 0.75, 8.6), 8.6, status.history[report.SIMULATED],
        report.portfolio_figures(status), report.portfolio_period(status),
    )
    _notes(page, 9.7, report.portfolio_notes(status))


def _comparison(page, analysis, _):
    status = analysis.simulated
    if _missing_simulation(page, status):
        return
    labels = {name: report.history_label(name) for name in status.history}
    charts.draw_history(_block(page, 0.75, 4.1), 4.1, status.history, report.history_title(status), labels)
    bottom = _table(
        page, 5.1, "績效比較", report.HISTORY_HEADERS, report.history_rows(status),
        (0.28, 0.17, 0.18, 0.17, 0.20), right=(1, 2, 3, 4),
    )
    bottom = _notes(page, bottom + 0.05, report.history_notes(status))
    signal = analysis.signal
    if rows := report.change_rows(signal, limit=6):
        title = f"持股異動（和 {signal.previous_as_of.date()} 相比）"
        _table(page, bottom + 0.2, title, report.CHANGE_HEADERS, rows, (0.34, 0.20, 0.23, 0.23))


def _portfolio(page, analysis, _):
    signal = analysis.signal
    charts.draw_portfolio(
        _block(page, 0.75, 10.3), 10.3, analysis.holdings, signal.basket_as_of,
        signal.week, signal.quantile,
    )


def _simulated_holdings(page, analysis, _):
    status = analysis.simulated
    if _missing_simulation(page, status, need_history=False):
        return
    page.text(0.07, 1 - 0.9 / A4[1], "模擬持股：目前比例與下次調整", fontsize=15, fontweight="bold", va="center")
    steps = [report.next_step(row) for row in status.holdings.itertuples()]
    charts.draw_simulation(_block(page, 1.2, 9.0), 9.0, status.holdings, steps)
    _notes(page, 10.4, report.simulation_notes(status))


def _sources(page, analysis, _):
    sources, bottom = analysis.sources, 1.4
    widths, right = (0.225, 0.075, 0.18, 0.12, 0.12, 0.11, 0.17), (3, 4, 5, 6)
    if rows := report.source_rows(sources):
        bottom = _table(page, 1.0, report.source_title(sources), report.SOURCE_HEADERS, rows, widths, 0.275, 10, right)
    else:
        _title(page, report.source_title(sources))
    _notes(page, bottom + 0.05, report.source_notes(analysis.signal, sources))


# ---- ML 模型對沖 ----

def _advice(page, analysis, full_multiple):
    signal = analysis.signal
    headlines = {
        name: (label, report.action(signal.forecasts[name]) if name in signal.forecasts else "")
        for name, label in report.MODELS.items()
    }
    charts.draw_risk(
        _block(page, 0.75, 5.5), signal, headlines, report.week_summary(signal),
        analysis.risk_history, full_multiple,
    )
    charts.draw_performance(_block(page, 6.4, 4.6), 4.6, analysis.weekly, report.LABELS)


def _score(page, analysis, _):
    stats = analysis.stats
    labels = {name: report.MODELS[name] for name in stats}
    charts.draw_scores(
        _block(page, 0.75, 2.75), 2.75, report.score_headline(stats),
        report.score_period(stats, analysis.period),
        {name: (labels[name], value["auc"]) for name, value in stats.items()}
        | {"none": ("只看波動率", stats["current"]["auc_vol_only"])},
    )
    charts.draw_levels(_block(page, 3.55, 3.0), 3.0, {name: value["levels"] for name, value in stats.items()}, labels)
    header, rows = report.score_table(stats)
    bottom = _table(page, 6.85, "評分細項", header, rows, (0.46, 0.27, 0.27), right=(1, 2))
    _notes(page, bottom + 0.05, report.score_notes(stats))


def _track_record(page, analysis, _):
    log, bottom, title = analysis.log, 1.1, "實際追蹤：先記預測，隔週補上真實結果"
    if rows := report.tracking_rows(log):
        bottom = _table(page, bottom, title, report.TRACK_HEADERS, rows, (0.17, 0.14, 0.16, 0.20, 0.16, 0.17))
    else:
        _title(page, title)
        bottom += 0.3
    bottom = _notes(page, bottom + 0.1, [report.tracking_summary(log, analysis.stats)])
    bottom = _table(
        page, bottom + 0.3, "回測比較", report.HEADERS,
        report.performance_rows(analysis.performance), (0.33, 0.10, 0.18, 0.13, 0.13, 0.13),
    )
    _notes(page, bottom + 0.1, [*report.backtest_notes(analysis.period), *report.notes(analysis.signal)])


DRAW = {  # 順序和 report.DOCUMENTS 的頁名相同
    report.HOLDING: (_return, _comparison, _portfolio, _simulated_holdings, _sources),
    report.HEDGE: (_advice, _score, _track_record),
}


def build(document, analysis, full_multiple: float) -> tuple[bytes, list[bytes]]:
    """回傳一份 PDF 與每一頁的 PNG；很多手機打不開 GitHub 上的 PDF，信中直接顯示圖片。"""
    week = analysis.signal.week.date()
    buffer, images = io.BytesIO(), []
    with plt.rc_context(charts.STYLE), PdfPages(buffer) as output:
        for number, draw in enumerate(DRAW[document], 1):
            page = _page(document, week, number)
            draw(page, analysis, full_multiple)
            output.savefig(page)
            image = io.BytesIO()
            page.savefig(image, format="png", dpi=150, facecolor="white")
            plt.close(page)
            images.append(image.getvalue())
        output.infodict()["Title"] = f"{document.title} {week}"
    return buffer.getvalue(), images
