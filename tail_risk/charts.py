"""圖表。每個函式畫在呼叫端給的區塊裡，由 pdf.py 排進週報。"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.lines
import matplotlib.ticker
import numpy as np
import pandas as pd

from .simulation import period_returns

FONT = "Noto Sans CJK TC"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
COLORS = {"none": GRAY, "current": BLUE, "new": ORANGE}
UP, DOWN = "#dc3c3d", "#00a888"  # 台股慣例：紅漲綠跌（已通過色盲辨識檢查）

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


def _title(figure, height: float, title: str, subtitle: str, top: float) -> None:
    """height 是區塊高度、top 是標題距離上緣，單位都是英吋。"""
    figure.text(0.04, 1 - top / height, title, fontsize=15, fontweight="bold", va="top")
    figure.text(0.04, 1 - (top + 0.34) / height, subtitle, fontsize=10.5, color=MUTED, va="top")


def _month_axis(ax) -> None:
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y/%m"))


def _end_dot(ax, x, y, color) -> None:
    ax.plot([x], [y], "o", ms=9, mfc=color, mec="white", mew=2, zorder=5, clip_on=False)


def _spread(values: list[float], gap: float, low: float, high: float) -> list[float]:
    """把標籤的位置錯開到至少相隔 gap，並留在 low 與 high 之間。"""
    order = np.argsort(values)
    placed = np.sort(np.asarray(values, dtype=float))
    for _ in range(200):
        for i in range(len(placed) - 1):
            overlap = gap - (placed[i + 1] - placed[i])
            if overlap > 1e-9:
                placed[i] -= overlap / 2
                placed[i + 1] += overlap / 2
        placed += max(low - placed[0], 0) - max(placed[-1] - high, 0)
    result = np.empty(len(placed))
    result[order] = placed
    return result.tolist()


def _end_labels(ax, labels, gap: float) -> None:
    """在圖右側標示每條線的終點。labels 是 (數值, 文字, 顏色, 是否粗體)。"""
    low, high = ax.get_ylim()
    right = ax.get_yaxis_transform()
    positions = _spread([value for value, *_ in labels], (high - low) * gap, low, high)
    for (value, text, color, bold), position in zip(labels, positions):
        ax.plot([1.015, 1.05], [value, position], transform=right, color=color, lw=1, clip_on=False)
        ax.text(
            1.06, position, text, transform=right, va="center", fontsize=10.5, linespacing=1.35,
            color=INK if bold else MUTED, fontweight="bold" if bold else "normal",
        )


def draw_risk(figure, signal, headlines, summary: str, history: pd.DataFrame, full_multiple: float) -> None:
    """兩個模型的本週建議並列，加上近一年的風險走勢。

    headlines 是每個模型的（名稱, 建議）；history 每欄是一個模型的機率相對平常的倍數。
    """
    history = history.tail(52)
    figure.text(0.04, 0.965, "本週建議：假設持有整個大盤，台指期要放空多少", fontsize=11, color=MUTED, va="top")
    for x, name in zip((0.04, 0.53), headlines):
        label, advice = headlines[name]
        figure.add_artist(matplotlib.lines.Line2D([x, x], [0.665, 0.90], color=COLORS[name], lw=4))
        figure.text(x + 0.025, 0.905, label, fontsize=11.5, fontweight="bold", va="top")
        if name not in signal.forecasts:
            figure.text(x + 0.025, 0.850, "本週無資料", fontsize=24, fontweight="bold", va="top", color=MUTED)
            continue
        forecast = signal.forecasts[name]
        figure.text(x + 0.025, 0.850, f"{advice} {forecast.fraction:.0%}", fontsize=24, fontweight="bold", va="top")
        figure.text(
            x + 0.025, 0.755,
            f"下週尾部機率 {forecast.probability:.1%}，平常的 {forecast.multiple:.1f} 倍\n"
            f"上週空單 {forecast.previous_fraction:.0%}"
            + (f"，本週約當 {signal.contracts[name]} 口" if signal.contracts else ""),
            fontsize=10.5, color=MUTED, va="top", linespacing=1.5,
        )
    figure.text(0.04, 0.610, summary, fontsize=10.5, color=INK, va="top")

    figure.text(0.04, 0.525, "近一年風險：尾部機率是平常的幾倍", fontsize=12, fontweight="bold", va="top")
    ax = figure.add_axes((0.08, 0.075, 0.68, 0.385))
    ax.grid(axis="y")
    top = max(history.max().max() * 1.1, full_multiple * 1.35)
    ax.set_ylim(0, top)
    ax.set_xlim(history.index[0], history.index[-1])
    labels = []
    for level, text in ((1, "開始對沖"), (full_multiple, "完全對沖")):
        ax.axhline(level, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
        labels.append((level, f"{text} {level:g} 倍", MUTED, False))
    for name, line in history.items():
        ax.plot(line.index, line, color=COLORS[name])
        _end_dot(ax, line.index[-1], line.iloc[-1], COLORS[name])
        labels.append((line.iloc[-1], f"{headlines[name][0]} {line.iloc[-1]:.1f} 倍", COLORS[name], True))
    _end_labels(ax, labels, 0.11)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, integer=True))
    _month_axis(ax)


def draw_portfolio(figure, height: float, holdings: pd.DataFrame, as_of, week, quantile: float) -> None:
    """每檔一列：左邊是權重，右邊是 week（週五）那一週的漲跌。"""
    rows = holdings.sort_values("weight", ascending=False, ignore_index=True)
    count = len(rows)
    y = np.arange(count)
    traded = rows["weekly_return"].dropna()
    _title(
        figure, height,
        f"投資組合：{week:%m/%d} 當週 {(traded > 0).sum()} 檔上漲、{(traded < 0).sum()} 檔下跌",
        f"前 {count} 大共識組合，權重資料日 {pd.Timestamp(as_of).date()}　|　紅漲綠跌　|　"
        f"▲ 屬該股歷史最差 {quantile:.0%}",
        0.22,
    )
    bottom, plot = 0.12 / height, 1 - 1.4 / height
    weight_ax = figure.add_axes((0.25, bottom, 0.25, plot))
    return_ax = figure.add_axes((0.60, bottom, 0.34, plot))
    for ax, name in ((weight_ax, "權重"), (return_ax, f"{week:%m/%d} 當週漲跌")):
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


def draw_simulation(figure, height: float, holdings: pd.DataFrame, steps: list[str]) -> None:
    """每檔一列：長條是目前比例，直線是目標比例，右邊是漲跌與下次調整。"""
    count = len(holdings)
    y = np.arange(count)
    left, width = 0.25, 0.28
    ax = figure.add_axes((left, 0.01, width, 1 - 0.42 / height))
    ax.set_ylim(count - 0.5, -0.5)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_yticks(y, [f"{r.name_}  {r.ticker.split('.')[0]}" for r in holdings.rename(columns={"name": "name_"}).itertuples()], color=INK, fontsize=10)
    ax.barh(y, holdings["weight"], height=0.56, color=BLUE)
    ax.vlines(holdings["target"], y - 0.42, y + 0.42, color=INK, lw=1.8)
    top = max(holdings["weight"].max(), holdings["target"].max())
    ax.set_xlim(0, top * 1.05)

    columns = {  # 每欄右緣在區塊中的位置
        0.63: ("目前比例", [f"{w:.1%}" if w else "—" for w in holdings["weight"]]),
        0.73: ("目標比例", [f"{t:.1%}" if t else "—" for t in holdings["target"]]),
        0.86: ("上次調整後漲跌", ["—" if pd.isna(c) else f"{c:+.1%}" for c in holdings["change"]]),
        0.96: ("下次調整", steps),
    }
    ax.annotate("■ 目前比例　| 目標比例", (0, 1), (0, 8), xycoords="axes fraction", textcoords="offset points", fontsize=9.5, color=MUTED)
    for x, (header, texts) in columns.items():
        x = (x - left) / width
        ax.annotate(header, (x, 1), (0, 8), xycoords="axes fraction", textcoords="offset points", fontsize=9.5, color=MUTED, ha="right")
        for i, text in enumerate(texts):
            color = INK
            if header == "上次調整後漲跌" and text != "—":
                color = DOWN if text.startswith("-") else UP
            quiet = header == "下次調整" and text == "不動"
            ax.annotate(
                text, (x, i), xycoords=ax.get_yaxis_transform(), va="center", ha="right", fontsize=9.5,
                color=MUTED if quiet else color, annotation_clip=False,
                fontweight="bold" if header == "下次調整" and not quiet else "normal",
            )


def draw_return(figure, height: float, net: pd.Series, figures: list[tuple[str, str]], period: str) -> None:
    """只畫投資組合自己：上面是累計報酬率，下面是每日報酬率（滿 40 天改成每週，滿 120 天改成每月）。

    net 是每日收盤淨值，起點為 1。橫軸用交易日的順序，兩張圖的日期上下對齊。
    """
    _title(figure, height, "30 檔投資組合的報酬率", period, 0.2)
    for x, (name, value) in zip((0.04, 0.36, 0.58, 0.78), figures):
        first = x == 0.04
        figure.text(x, 1 - 1.05 / height, name, fontsize=11, color=MUTED, va="top")
        figure.text(x, 1 - (1.3 if first else 1.42) / height, value, fontsize=34 if first else 22, fontweight="bold", va="top")

    days = np.arange(len(net) + 1)  # 0 是買進的時候
    total = np.r_[0.0, net.to_numpy() - 1]
    grain, unit = ("M", "月") if len(net) > 120 else ("W", "週") if len(net) > 40 else ("D", "日")
    moves = period_returns(net, grain)
    ticks = np.arange(len(net), 0, -int(np.ceil(len(net) / 7)))[::-1]  # 等距，最後一天一定有
    dates = [f"{net.index[i - 1]:{'%Y/%m' if grain == 'M' else '%m/%d'}}" for i in ticks]

    def panel(bottom, tall, title, values):
        figure.text(0.04, 1 - (bottom - tall - 0.38) / height, title, fontsize=12, fontweight="bold", va="center")
        ax = figure.add_axes((0.09, 1 - bottom / height, 0.80, tall / height))
        ax.grid(axis="y")
        ax.set_xlim(-0.3, len(net) + 0.5)
        low, high = min(values.min(), 0), max(values.max(), 0)
        room = max(high - low, 0.01) * 0.14
        ax.set_ylim(low - room, high + room)
        ax.axhline(0, color=MUTED, lw=1.2, zorder=1)
        ax.spines["bottom"].set_visible(False)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:.3g}%"))
        ax.set_xticks(ticks, dates)
        return ax

    ax = panel(5.35, 2.65, "累計報酬率", total)
    ax.fill_between(days, total, 0, color=BLUE, alpha=0.12, lw=0)
    ax.plot(days, total, color=BLUE, lw=2.5)
    _end_dot(ax, days[-1], total[-1], BLUE)
    ax.annotate(
        f"{total[-1]:+.1%}", (days[-1], total[-1]), (10, 0), textcoords="offset points",
        va="center", fontsize=12, fontweight="bold", annotation_clip=False,
    )

    ax = panel(8.3, 1.95, f"每{unit}報酬率（紅漲綠跌）", moves)
    spans = pd.Series(np.arange(1, len(net) + 1)).groupby(net.index.to_period(grain))  # 每期占的位置
    x, widths = spans.mean().to_numpy(), 0.62 * spans.size().to_numpy()
    ax.bar(x, moves, width=widths, color=np.where(moves >= 0, UP, DOWN))
    # 根數少時每根都標；多了只標最好與最差
    digits = 1 if len(x) <= 15 else 0
    for i in range(len(x)) if len(x) <= 24 else {int(np.argmax(moves)), int(np.argmin(moves))}:
        side = 1 if moves.iloc[i] >= 0 else -1
        ax.annotate(
            f"{moves.iloc[i]:+.{digits}%}", (x[i], moves.iloc[i]), (0, 4 * side), textcoords="offset points",
            ha="center", va="bottom" if side > 0 else "top", fontsize=9.5 if digits else 8,
        )


def draw_history(figure, height: float, history: pd.DataFrame, title: str, labels: dict[str, str]) -> None:
    """模擬績效的每日走勢，起點為 100。前兩欄是 30 檔的兩種做法，其餘是對照。"""
    colors = dict(zip(history.columns, (BLUE, ORANGE, GRAY, MUTED)))
    start = history.index[0] - pd.Timedelta(days=1)
    value = 100 * pd.concat([pd.DataFrame(1.0, index=[start], columns=history.columns), history])
    _title(figure, height, title, "起點 100 元，每日收盤", 0.2)
    ax = figure.add_axes((0.08, 0.09, 0.67, 0.72))
    ax.grid(axis="y")
    ax.set_xlim(value.index[0], value.index[-1])
    # 對照先畫；兩種做法重疊時，買進不動畫粗一點墊在下面，兩條線才都看得到
    same = np.allclose(history.iloc[:, 0], history.iloc[:, 1])
    for name in reversed(history.columns):
        line = value[name].dropna()
        ax.plot(line.index, line, color=colors[name], lw=5 if same and colors[name] == ORANGE else 2)
    ends = value.ffill().iloc[-1]
    for name in reversed(history.columns):
        _end_dot(ax, value.index[-1], ends[name], colors[name])
    _end_labels(
        ax,
        [(ends[n], f"{labels[n]}\n{ends[n] - 100:+.1f}%", colors[n], colors[n] in (BLUE, ORANGE)) for n in history],
        0.165,
    )
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d" if len(value) < 200 else "%Y/%m"))


def draw_performance(figure, height: float, weekly: pd.DataFrame, labels: dict[str, str]) -> None:
    """weekly 是每週報酬。畫近一年、起點為 100 的走勢。"""
    names = [name for name in COLORS if name in weekly]
    recent = weekly[names].tail(52)
    start = recent.index[0] - pd.Timedelta(days=7)
    base = pd.DataFrame(100.0, index=[start], columns=names)
    value = pd.concat([base, 100 * (1 + recent).cumprod()])
    drawdown = (value / value.cummax() - 1).min()
    _title(
        figure, height,
        "近一年最大回檔：" + "、".join(f"{labels[name].removesuffix('對沖') if name != 'none' else labels[name]} {drawdown[name]:.0%}" for name in names),
        "回測模擬：持有加權指數（不含股利），起點 100 元",
        0.2,
    )
    ax = figure.add_axes((0.08, 0.09, 0.67, 0.68))
    ax.grid(axis="y")
    ax.set_xlim(value.index[0], value.index[-1])
    for name in names:
        ax.plot(value.index, value[name], color=COLORS[name])
        _end_dot(ax, value.index[-1], value[name].iloc[-1], COLORS[name])
    _end_labels(
        ax,
        [(value[n].iloc[-1], f"{labels[n]}\n{value[n].iloc[-1]:.0f} 元", COLORS[n], True) for n in names],
        0.17,
    )
    _month_axis(ax)


def draw_scores(figure, height: float, title: str, subtitle: str, scores: dict[str, tuple]) -> None:
    """每個模型一列：圓點是評分，橫條是誤差範圍。scores 的值是（名稱, (分數, 下限, 上限)）。"""
    _title(figure, height, title, subtitle, 0.2)
    ax = figure.add_axes((0.17, 0.13, 0.60, 0.50))
    ax.grid(axis="x")
    ax.set_xlim(40, 100)
    ax.set_ylim(len(scores) - 0.5, -0.5)
    ax.set_xticks(range(40, 101, 10))
    ax.set_yticks(range(len(scores)), [label for label, _ in scores.values()], color=INK, fontsize=11)
    ax.axvline(50, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.annotate("亂猜 50 分", (50, 1), (0, 5), xycoords=("data", "axes fraction"), textcoords="offset points",
                ha="center", fontsize=9.5, color=MUTED)
    for y, (name, (_, values)) in enumerate(scores.items()):
        if pd.isna(values[0]):
            continue
        score, low, high = (100 * value for value in values)
        ax.plot([max(low, 40), high], [y, y], color=COLORS[name], lw=7, alpha=0.28)
        _end_dot(ax, score, y, COLORS[name])
        ax.text(1.03, y, f"{score:.0f} 分", transform=ax.get_yaxis_transform(), va="center", fontsize=13, fontweight="bold")
        ax.text(1.17, y, f"（{low:.0f}～{high:.0f}）", transform=ax.get_yaxis_transform(), va="center", fontsize=10, color=MUTED)


def draw_levels(figure, height: float, levels: dict[str, pd.DataFrame], labels: dict[str, str]) -> None:
    """依模型建議的空單大小分組，畫出隔週實際大跌的比例。levels 是 score.evaluate 的 levels。"""
    first = next(iter(levels.values()))
    average = first["falls"].sum() / first["weeks"].sum()
    _title(figure, height, "模型建議的空單越大，隔週真的越常大跌嗎？", "隔週實際大跌的比例，依模型當時建議的空單分組", 0.1)
    ax = figure.add_axes((0.08, 0.10, 0.80, 0.58))
    ax.grid(axis="y")
    top = max(table["actual"].max() for table in levels.values())
    ax.set_ylim(0, max(top, average, 0.01) * 1.35)
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{100 * v:.3g}%"))
    ax.set_xlim(-0.6, len(first) - 0.4)
    ax.set_xticks(range(len(first)), first.index, color=INK, fontsize=11)
    ax.axhline(average, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.annotate(f"平均 {average:.1%}", (1, average), (6, 0), xycoords=ax.get_yaxis_transform(),
                textcoords="offset points", va="center", fontsize=9.5, color=MUTED, annotation_clip=False)
    width = 0.36
    for i, (name, table) in enumerate(levels.items()):
        x = np.arange(len(table)) + (i - (len(levels) - 1) / 2) * (width + 0.02)
        ax.bar(x, table["actual"].fillna(0), width=width, color=COLORS[name], label=labels[name])
        for left, row in zip(x, table.itertuples()):
            text = f"{row.actual:.1%}\n{row.falls} / {row.weeks} 週" if row.weeks else "沒有發生過"
            ax.annotate(text, (left, 0 if not row.weeks else row.actual), (0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9.5, linespacing=1.3,
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.5})
    ax.legend(loc="upper left", bbox_to_anchor=(-0.01, 1.22), frameon=False, ncols=2, fontsize=10.5, handlelength=0.9, handleheight=0.9)
