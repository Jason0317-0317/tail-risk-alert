"""信中的圖表。輸出 PNG，因為信箱不支援互動圖表。"""

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FONT = "Noto Sans CJK TC"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
UP, DOWN = "#dc3c3d", "#00a888"  # 台股慣例：紅漲綠跌（已通過色盲辨識檢查）
WIDTH = 7.2

STYLE = {
    "font.family": [FONT, "DejaVu Sans"],
    "font.size": 11,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "lines.linewidth": 2,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
    "axes.unicode_minus": False,
}


def _png(figure) -> bytes:
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=200, facecolor="white")
    plt.close(figure)
    return buffer.getvalue()


def _title(figure, title: str, subtitle: str, top: float) -> None:
    """top 是標題距離圖片上緣的英吋數。"""
    height = figure.get_figheight()
    figure.text(0.04, 1 - top / height, title, fontsize=15, fontweight="bold", va="top")
    figure.text(0.04, 1 - (top + 0.34) / height, subtitle, fontsize=10.5, color=MUTED, va="top")


def _month_axis(ax) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y/%m"))


def _end_dot(ax, x, y, color) -> None:
    ax.plot([x], [y], "o", ms=9, mfc=color, mec="white", mew=2, zorder=5, clip_on=False)


def risk_chart(signal, action: str, history: pd.Series, full_multiple: float) -> bytes:
    """本週建議與關鍵數字，加上近一年的風險走勢。history 是機率相對平常的倍數。"""
    history = history.tail(52)
    with plt.rc_context(STYLE):
        figure = plt.figure(figsize=(WIDTH, 5.4))
        figure.text(0.04, 0.955, "本週建議（台指期空單占組合市值的比例）", fontsize=11, color=MUTED, va="top")
        hero = f"{action} {signal.ratio:.0%}" if signal.fraction > 0 else action
        figure.text(0.04, 0.905, hero, fontsize=32, fontweight="bold", va="top")
        tiles = [
            ("下週尾部機率", f"{signal.probability:.1%}", f"平常 {signal.base_rate:.1%}"),
            ("對沖程度", f"{signal.fraction:.0%}", f"上週 {signal.previous_fraction:.0%}"),
            ("組合本週報酬", f"{signal.weekly_return:+.2%}", f"尾部門檻 {signal.threshold:.2%}"),
        ]
        for x, (label, value, note) in zip((0.04, 0.36, 0.68), tiles):
            figure.text(x, 0.735, label, fontsize=10.5, color=MUTED, va="top")
            figure.text(x, 0.690, value, fontsize=20, fontweight="bold", va="top")
            figure.text(x, 0.605, note, fontsize=10, color=MUTED, va="top")

        figure.text(0.04, 0.515, "近一年風險：尾部機率是平常的幾倍", fontsize=12, fontweight="bold", va="top")
        ax = figure.add_axes((0.08, 0.075, 0.70, 0.385))
        ax.grid(axis="y")
        ax.fill_between(history.index, 0, history, color=BLUE, alpha=0.10, linewidth=0)
        ax.plot(history.index, history, color=BLUE)
        _end_dot(ax, history.index[-1], history.iloc[-1], BLUE)
        top = max(history.max() * 1.1, full_multiple * 1.35)
        ax.set_ylim(0, top)
        ax.set_xlim(history.index[0], history.index[-1])
        right = ax.get_yaxis_transform()
        for level, text in ((1, "開始對沖"), (full_multiple, "完全對沖")):
            ax.axhline(level, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
            ax.text(1.04, level, f"{text} {level:g} 倍", transform=right, va="center", fontsize=10, color=MUTED)
        # 目前數值的標籤避開兩條參考線的標籤
        last, gap = history.iloc[-1], top * 0.11
        position = last
        for level in (1, full_multiple):
            if abs(position - level) < gap:
                position = level + (gap if last >= level else -gap)
        ax.text(1.04, max(position, 0), f"本週 {last:.1f} 倍", transform=right, va="center", fontsize=11, fontweight="bold")
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
        _month_axis(ax)
        return _png(figure)


def portfolio_chart(holdings: pd.DataFrame, as_of, quantile: float) -> bytes:
    """每檔一列：左邊是權重，右邊是本週漲跌。"""
    rows = holdings.sort_values("weight", ascending=False, ignore_index=True)
    count = len(rows)
    y = np.arange(count)
    height = 1.4 + 0.29 * count
    with plt.rc_context(STYLE):
        figure = plt.figure(figsize=(WIDTH, height))
        traded = rows["weekly_return"].dropna()
        _title(
            figure,
            f"投資組合：本週 {(traded > 0).sum()} 檔上漲、{(traded < 0).sum()} 檔下跌",
            f"前 {count} 大共識組合，權重資料日 {pd.Timestamp(as_of).date()}　|　紅漲綠跌　|　"
            f"▲ 本週屬該股歷史最差 {quantile:.0%}",
            0.22,
        )
        bottom, plot = 0.12 / height, 0.29 * count / height
        weight_ax = figure.add_axes((0.25, bottom, 0.25, plot))
        return_ax = figure.add_axes((0.60, bottom, 0.34, plot))
        for ax, name in ((weight_ax, "權重"), (return_ax, "本週漲跌")):
            ax.set_ylim(count - 0.5, -0.5)
            ax.set_xticks([])
            ax.spines["bottom"].set_visible(False)
            ax.set_title(name, fontsize=11, color=MUTED, loc="left", pad=8)

        weight_ax.barh(y, rows["weight"], height=0.58, color=BLUE)
        weight_ax.set_xlim(0, rows["weight"].max() * 1.35)
        weight_ax.set_yticks(y, [f"{r['name']}  {r['ticker'].split('.')[0]}" for _, r in rows.iterrows()], color=INK, fontsize=10.5)
        for i, weight in enumerate(rows["weight"]):
            weight_ax.annotate(f"{weight:.1%}", (weight, i), (4, 0), textcoords="offset points", va="center", fontsize=9.5)

        returns = rows["weekly_return"]
        drawn = returns.fillna(0)
        return_ax.barh(y, drawn, height=0.58, color=np.where(returns >= 0, UP, DOWN))
        span = max(drawn.abs().max(), 0.01)
        low, high = min(drawn.min(), 0), max(drawn.max(), 0)
        return_ax.set_xlim(low - span * 0.45, high + span * 0.35)
        return_ax.axvline(0, color=AXIS, lw=1)
        return_ax.set_yticks([])
        for i, (value, event) in enumerate(zip(returns, rows["event_now"])):
            text = "無交易" if pd.isna(value) else f"{value:+.1%}"
            side = 1 if pd.isna(value) or value >= 0 else -1
            return_ax.annotate(
                f"▲ {text}" if event else text, (0 if pd.isna(value) else value, i), (4 * side, 0),
                textcoords="offset points", va="center", ha="left" if side > 0 else "right",
                fontsize=9.5, fontweight="bold" if event else "normal",
            )
        return _png(figure)


def performance_chart(weekly: pd.DataFrame) -> bytes:
    """weekly 是每週報酬，欄位 none、ml、index。畫近一年、起點為 100 的走勢。"""
    recent = weekly[["none", "ml", "index"]].tail(52)
    start = recent.index[0] - pd.Timedelta(days=7)
    base = pd.DataFrame(100.0, index=[start], columns=recent.columns)
    value = pd.concat([base, 100 * (1 + recent).cumprod()])
    drawdown = (value / value.cummax() - 1).min()
    names = {"none": "組合不對沖", "ml": "組合＋ML 對沖", "index": "加權指數"}
    colors = {"none": BLUE, "ml": ORANGE, "index": GRAY}
    with plt.rc_context(STYLE):
        figure = plt.figure(figsize=(WIDTH, 4.5))
        _title(
            figure,
            f"對沖後最大回檔 {drawdown['none']:.0%} → {drawdown['ml']:.0%}，"
            f"終值 {value['none'].iloc[-1]:.0f} → {value['ml'].iloc[-1]:.0f} 元",
            "近一年模擬，起點 100 元。用目前的 30 檔往回推，報酬偏高，只適合比較差異",
            0.2,
        )
        ax = figure.add_axes((0.08, 0.09, 0.67, 0.68))
        ax.grid(axis="y")
        ax.set_xlim(value.index[0], value.index[-1])
        for name in ("index", "ml", "none"):
            ax.plot(value.index, value[name], color=colors[name])
            _end_dot(ax, value.index[-1], value[name].iloc[-1], colors[name])
        low, high = ax.get_ylim()
        # 終點太近時把標籤上下錯開，並用細線連回終點
        ends = value.iloc[-1].sort_values()
        positions, gap = [], (high - low) * 0.17
        for end in ends:
            positions.append(max(end, positions[-1] + gap) if positions else end)
        shift = (sum(positions) - ends.sum()) / len(ends)
        right = ax.get_yaxis_transform()
        for (name, end), position in zip(ends.items(), positions):
            position -= shift
            ax.plot([1.015, 1.05], [end, position], transform=right, color=colors[name], lw=1, clip_on=False)
            ax.text(1.06, position, f"{names[name]}\n{end:.0f} 元", transform=right, va="center", fontsize=10.5, linespacing=1.35)
        ax.set_ylim(low, high)
        _month_axis(ax)
        return _png(figure)
