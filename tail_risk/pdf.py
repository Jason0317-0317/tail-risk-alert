"""把整份週報排成 A4 PDF，每個主題一頁，頁名見 report.PAGES。"""

import io
import re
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
    figure.text(0.93, 0.03, f"{number} / {len(report.PAGES)}", fontsize=9, color=charts.MUTED, va="center", ha="right")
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
        headlines = {
            name: (label, report.action(signal.forecasts[name]) if name in signal.forecasts else "")
            for name, label in report.MODELS.items()
        }
        charts.draw_risk(
            _block(page, 0.75, 5.5), signal, headlines, report.week_summary(signal),
            analysis.risk_history, full_multiple,
        )
        charts.draw_performance(_block(page, 6.4, 4.6), 4.6, analysis.weekly, report.LABELS)
        images.append(_save(document, page))

        simulated = analysis.simulated
        page = _page(week, 2)
        if simulated is None or simulated.history is None:
            _notes(page, 1.1, [report.NO_SIMULATION if simulated is None else report.NO_HISTORY])
        else:
            charts.draw_return(
                _block(page, 0.75, 8.6), 8.6, simulated.history[report.SIMULATED],
                report.portfolio_figures(simulated), report.portfolio_period(simulated),
            )
            _notes(page, 9.7, report.portfolio_notes(simulated))
        images.append(_save(document, page))

        page = _page(week, 3)
        charts.draw_portfolio(
            _block(page, 0.75, 10.3), 10.3, analysis.holdings, signal.basket_as_of, signal.quantile
        )
        images.append(_save(document, page))

        page = _page(week, 4)
        if simulated is None or simulated.history is None:
            _notes(page, 1.1, [report.NO_SIMULATION if simulated is None else report.NO_HISTORY])
        else:
            labels = {name: report.history_label(name) for name in simulated.history}
            charts.draw_history(_block(page, 0.75, 5.2), 5.2, simulated.history, report.history_title(simulated), labels)
            bottom = _table(
                page, 6.6, "績效比較", report.HISTORY_HEADERS, report.history_rows(simulated),
                (0.28, 0.17, 0.18, 0.17, 0.20), right=(1, 2, 3, 4),
            )
            _notes(page, bottom + 0.1, report.history_notes(simulated))
        images.append(_save(document, page))

        page = _page(week, 5)
        if simulated is None:
            _notes(page, 1.1, [report.NO_SIMULATION])
        else:
            page.text(0.07, 1 - 0.9 / A4[1], "模擬持股：目前比例與下次調整", fontsize=15, fontweight="bold", va="center")
            steps = [report.next_step(row) for row in simulated.holdings.itertuples()]
            charts.draw_simulation(_block(page, 1.2, 9.0), 9.0, simulated.holdings, steps)
            _notes(page, 10.4, report.simulation_notes(simulated))
        images.append(_save(document, page))

        page = _page(week, 6)
        sources, bottom = analysis.sources, 1.4
        widths, right = (0.225, 0.075, 0.18, 0.12, 0.12, 0.11, 0.17), (3, 4, 5, 6)
        if rows := report.source_rows(sources):
            bottom = _table(page, 1.0, report.source_title(sources), report.SOURCE_HEADERS, rows, widths, 0.275, 10, right)
        else:
            page.text(0.07, 1 - 1.1 / A4[1], report.source_title(sources), fontsize=14, fontweight="bold", va="center")
        _notes(page, bottom + 0.05, report.source_notes(signal, sources))
        images.append(_save(document, page))

        page = _page(week, 7)
        header = ("項目", *(report.MODELS[name] for name in signal.forecasts))
        bottom = _table(page, 1.1, "對沖細節", header, report.summary_rows(signal), (0.22, 0.39, 0.39))
        if rows := report.change_rows(signal):
            title = f"持股異動（和 {signal.previous_as_of.date()} 相比）"
            bottom = _table(page, bottom + 0.3, title, report.CHANGE_HEADERS, rows, (0.34, 0.20, 0.23, 0.23))
        _notes(page, bottom + 0.1, report.notes(signal))
        images.append(_save(document, page))

        page = _page(week, 8)
        log = analysis.log
        bottom = 1.1
        if rows := report.tracking_rows(log):
            bottom = _table(
                page, bottom, "實際追蹤：先記預測，隔週補上真實結果", report.TRACK_HEADERS, rows,
                (0.17, 0.14, 0.16, 0.20, 0.16, 0.17),
            )
        else:
            page.text(0.07, 1 - bottom / A4[1], "實際追蹤：先記預測，隔週補上真實結果", fontsize=14, fontweight="bold", va="center")
            bottom += 0.3
        bottom = _notes(page, bottom + 0.1, [report.tracking_summary(log, analysis.stats)])
        bottom = _table(
            page, bottom + 0.3, "回測比較", report.HEADERS,
            report.performance_rows(analysis.performance), (0.33, 0.10, 0.18, 0.13, 0.13, 0.13),
        )
        header, rows = report.split_rows(analysis.weekly)
        if rows:
            bottom = _table(page, bottom + 0.3, "分段比較", header, rows, (0.25, 0.25, 0.25, 0.25))
        _notes(
            page, bottom + 0.1,
            [
                report.quality(analysis.stats, analysis.period),
                "新模型的資料與設定，是先前以 30 檔組合為對象，從四種做法中選出最好的，"
                "所以回測會偏樂觀，要以上方的實際追蹤為準。",
            ],
        )
        images.append(_save(document, page))
        document.infodict()["Title"] = f"尾部風險週報 {week}"
    return buffer.getvalue(), images
