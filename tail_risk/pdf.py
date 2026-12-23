"""把整份週報排成 A4 PDF：摘要、投資組合、細節各一頁。"""

import io
import unicodedata

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from . import charts, report

A4 = (8.27, 11.69)
MARGIN = 0.28
FOOTER = "僅供研究參考，不構成投資建議"


def _page(week, number: int):
    figure = plt.figure(figsize=A4)
    figure.text(0.07, 0.965, f"尾部風險週報　{week}", fontsize=10.5, color=charts.MUTED, va="center")
    figure.text(0.07, 0.03, FOOTER, fontsize=9, color=charts.MUTED, va="center")
    figure.text(0.93, 0.03, f"{number} / 3", fontsize=9, color=charts.MUTED, va="center", ha="right")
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


def _table(figure, top: float, title: str, header, rows, widths) -> float:
    """畫一張只有橫線的表格，回傳表格底部位置（英吋）。"""
    page, step = A4[1], 0.295
    figure.text(0.07, 1 - top / page, title, fontsize=14, fontweight="bold", va="center")
    lefts = [0.07 + 0.86 * sum(widths[:i]) for i in range(len(widths))]
    y = top + 0.45
    for line, row in enumerate([header, *rows]):
        for x, text in zip(lefts, row):
            figure.text(
                x, 1 - y / page, text, fontsize=10.5, va="center",
                color=charts.MUTED if line == 0 else charts.INK,
            )
        rule = 1 - (y + step / 2) / page
        figure.add_artist(
            plt.Line2D([0.07, 0.93], [rule, rule], lw=0.8, color=charts.AXIS if line == 0 else charts.GRID)
        )
        y += step
    return y


def _wrap(text: str, limit: int = 96) -> list[str]:
    """中文沒有空格可以斷行，依寬度切（全形算 2、半形算 1），標點不落在行首。"""
    lines, line, width = [], "", 0
    for char in text:
        size = 2 if unicodedata.east_asian_width(char) in "WFA" else 1
        if width + size > limit and char not in "，。、；：）":
            lines.append(line)
            line, width = "", 0
        line += char
        width += size
    return [*lines, line]


def _save(document, page) -> bytes:
    """把一頁寫進 PDF，並回傳同一頁的 PNG。"""
    document.savefig(page)
    image = io.BytesIO()
    page.savefig(image, format="png", dpi=150, facecolor="white")
    plt.close(page)
    return image.getvalue()


def build(analysis, full_multiple: float) -> tuple[bytes, list[bytes]]:
    """回傳 PDF 與每一頁的 PNG；很多手機打不開 GitHub 上的 PDF，信中直接顯示圖片。"""
    signal = analysis.signal
    week = signal.week.date()
    buffer, images = io.BytesIO(), []
    with plt.rc_context(charts.STYLE), PdfPages(buffer) as document:
        page = _page(week, 1)
        charts.draw_risk(
            _block(page, 0.75, 5.5), signal, report.action(signal), analysis.risk_history, full_multiple
        )
        charts.draw_performance(_block(page, 6.4, 4.6), 4.6, analysis.weekly)
        images.append(_save(document, page))

        page = _page(week, 2)
        charts.draw_portfolio(
            _block(page, 0.75, 10.3), 10.3, analysis.holdings, signal.basket_as_of, signal.quantile
        )
        images.append(_save(document, page))

        page = _page(week, 3)
        bottom = _table(
            page, 1.1, "對沖細節", ("項目", "數值"), report.summary_rows(signal), (0.22, 0.78)
        )
        if rows := report.change_rows(signal):
            title = f"持股異動（和 {signal.previous_as_of.date()} 相比）"
            bottom = _table(page, bottom + 0.3, title, report.CHANGE_HEADERS, rows, (0.34, 0.20, 0.23, 0.23))
        bottom = _table(
            page, bottom + 0.3, "對沖效果回測", report.HEADERS,
            report.performance_rows(analysis.performance), (0.34, 0.20, 0.15, 0.15, 0.16),
        )
        y = bottom + 0.1
        notes = [report.quality(analysis.stats, analysis.period), *report.notes(signal)]
        for note in notes:
            for i, line in enumerate(_wrap(note)):
                prefix = "•  " if i == 0 else "    "
                page.text(0.07, 1 - y / A4[1], prefix + line, fontsize=10, color=charts.MUTED, va="center")
                y += 0.24
            y += 0.08
        images.append(_save(document, page))
        document.infodict()["Title"] = f"尾部風險週報 {week}"
    return buffer.getvalue(), images
