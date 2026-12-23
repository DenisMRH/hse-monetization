"""Графики и таблицы LaTeX из файлов results/*.csv."""
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .experiments import RESULTS, SELECTED
from .model import SHARES

INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

plt.rcParams.update({
    "font.family": ["PT Sans", "DejaVu Sans"], "font.size": 10, "text.color": INK,
    "axes.labelcolor": MUTED, "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "pdf.fonttype": 42, "svg.hashsalt": "seats",
})
SHARE_LABEL = "Доля поездок Москва — Тверь среди коротких, s"


def read(name):
    with open(RESULTS / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def series(name, **match):
    """Строки с заданными полями в порядке SHARES."""
    rows = [r for r in read(name) if all(r[k] == str(v) for k, v in match.items())]
    assert [float(r["s"]) for r in rows] == list(SHARES), (name, match)
    return rows


def ru(x, digits=0):
    """Число по-русски: неразрывный пробел между тысячами, запятая, знак минус."""
    return f"{x:,.{digits}f}".replace(",", "\u00a0").replace(".", ",").replace("-", "−")


def axes(ylabel, slide, height=3.0):
    """Для слайда холст меньше, поэтому подписи после масштабирования крупнее."""
    size = (4.4, height - 0.35) if slide else (6.6, height)
    fig, ax = plt.subplots(figsize=size, layout="constrained")
    ax.set_xlabel("Доля s: Москва — Тверь среди коротких" if slide else SHARE_LABEL)
    ax.set_ylabel(ylabel)
    ax.set_xticks(SHARES, [ru(s, 1) for s in SHARES])
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(lambda y, _: ru(y, 0 if float(y).is_integer() else 1))
    ax.tick_params(length=0)
    return fig, ax


def write(fig, name, slide):
    if slide:
        fig.savefig(RESULTS / f"{name}_slide.pdf", metadata={"CreationDate": None})
    else:
        fig.savefig(RESULTS / f"{name}.pdf", metadata={"CreationDate": None})
        fig.savefig(RESULTS / f"{name}.png", dpi=200)
    plt.close(fig)


def intervals(ax, rows, color, marker, label=None, dx=0.0):
    """Линия средних разниц в тысячах рублей с 95%-ми интервалами."""
    x = [float(r["s"]) + dx for r in rows]
    y, low, high = ([float(r[key]) / 1000 for r in rows] for key in ("gain", "low", "high"))
    err = [[v - lo for v, lo in zip(y, low)], [hi - v for v, hi in zip(y, high)]]
    ax.errorbar(x, y, yerr=err, color=color, marker=marker, markersize=7, linewidth=2,
                elinewidth=1.4, capsize=3, markeredgecolor="white", markeredgewidth=1, label=label)


def fig_quota(slide):
    fig, ax = axes("Мест в сквозной квоте", slide)
    band, best = [], []
    for s in SHARES:
        rows = [r for r in read("train_quota.csv") if float(r["s"]) == s]
        top = max(float(r["revenue"]) for r in rows)
        near = [int(r["quota"]) for r in rows if float(r["revenue"]) >= 0.999 * top]
        band.append((min(near), max(near)))
        best.append(next(int(r["quota"]) for r in rows if float(r["revenue"]) == top))
    ax.fill_between(SHARES, *zip(*band), color=BLUE, alpha=0.18, linewidth=0,
                    label="выручка в пределах 0,1\u00a0% от лучшей")
    ax.plot(SHARES, best, color=BLUE, marker="o", markersize=7, linewidth=2,
            markeredgecolor="white", markeredgewidth=1, label="лучшая квота")
    for s, k in zip(SHARES, best):
        ax.annotate(str(k), (s, k), xytext=(0, 9), textcoords="offset points", ha="center")
    ax.set_ylim(40, 85)
    ax.legend(loc="lower left")
    write(fig, "fig_quota", slide)


def fig_gain(slide):
    fig, ax = axes("Прибавка, тыс. руб. на рейс", slide)
    rows = series("test_gains.csv", a="recalc", b="static")
    intervals(ax, rows, BLUE, "o")
    for r in rows:
        ax.annotate(ru(float(r["gain"]) / 1000, 1), (float(r["s"]), float(r["high"]) / 1000),
                    xytext=(0, 5), textcoords="offset points", ha="center")
    ax.set_ylim(0, 4.7)
    ax.set_yticks(range(5))
    write(fig, "fig_gain", slide)


def fig_ablation(slide):
    fig, ax = axes("Отставание от оптимума, тыс. руб.", slide, 3.4)
    for effect, color, marker, dx, label in (
        ("gap_static_mean", MUTED, "s", -0.009, "постоянная, прогноз по среднему"),
        ("gap_static_distribution", ORANGE, "^", -0.003, "постоянная, прогноз по распределению"),
        ("gap_recalc_mean", AQUA, "D", 0.003, "пересчёт, прогноз по среднему"),
        ("gap_recalc_distribution", BLUE, "o", 0.009, "пересчёт, прогноз по распределению"),
    ):
        intervals(ax, series("test_ablation.csv", effect=effect), color, marker, label, dx)
    ax.set_ylim(bottom=0)
    fig.legend(loc="outside upper center", ncols=1 if slide else 2)
    write(fig, "fig_ablation", slide)


def fig_shift(slide):
    fig, ax = axes("Потеря выручки, тыс. руб. на рейс", slide)
    for effect, color, marker, dx, label in (
        ("static_loss", ORANGE, "^", -0.004, "постоянная квота"),
        ("recalc_loss", BLUE, "o", 0.004, "пересчёт"),
    ):
        intervals(ax, series("test_shift.csv", effect=effect), color, marker, label, dx)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.legend(loc="upper center")
    write(fig, "fig_shift", slide)


def table(name, header, rows, spec):
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule", header + r" \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    text = "\n".join(lines).replace("\u00a0", r"\,").replace("−", "$-$")
    (RESULTS / f"{name}.tex").write_text(text + "\n", encoding="utf-8")


def ci(r):
    return f"{ru(float(r['gain']))} [{ru(float(r['low']))}; {ru(float(r['high']))}]"


def tables():
    selected = json.loads(SELECTED.read_text(encoding="utf-8"))
    rules = {r: series("test_main.csv", rule=r)
             for r in ("first_come", "static", "recalc", "optimal", "hindsight")}

    rows = []
    for i, s in enumerate(SHARES):
        c = selected[str(s)]["distribution"]
        rows.append([ru(s, 1), str(c["quota"]), str(c["every"])]
                    + [ru(float(rules[r][i]["revenue"]) / 1000, 1) for r in rules])
    table("tab_revenue", r"$s$ & $k$ & $\Delta$ & По очереди & Постоянная & Пересчёт & Оптимум & Известно будущее",
          rows, "@{}rrrrrrrr@{}")

    rows = []
    for i, s in enumerate(SHARES):
        row = [ru(s, 1)]
        for r in ("first_come", "static", "recalc"):
            row += [ru(100 * float(rules[r][i][load]), 1) for load in ("load_1", "load_2")]
        over = max(float(rules[r][i]["overbooked"]) for r in ("first_come", "static", "recalc"))
        rows.append(row + [ru(100 * over)])
    table("tab_load", r"& \multicolumn{2}{c}{По очереди} & \multicolumn{2}{c}{Постоянная} & "
          r"\multicolumn{2}{c}{Пересчёт} & Превышение \\ $s$ & уч. 1 & уч. 2 & уч. 1 & уч. 2 & уч. 1 & уч. 2 & \% рейсов",
          rows, "@{}rrrrrrrr@{}")

    gain = series("test_gains.csv", a="recalc", b="static")
    gap = series("test_gains.csv", a="optimal", b="recalc")
    rows = [[ru(s, 1), ci(gain[i]), ru(100 * float(gain[i]["gain"]) / float(rules["static"][i]["revenue"]), 2),
             ru(100 * float(gain[i]["share_a_better"])), ru(100 * float(gain[i]["share_b_better"])), ci(gap[i])]
            for i, s in enumerate(SHARES)]
    table("tab_gain", r"$s$ & Прибавка пересчёта, руб. & \% & Лучше, \% & Хуже, \% & До оптимума, руб.",
          rows, "@{}rrrrrr@{}")

    by = {e: series("test_interval.csv", every=e) for e in (1, 3, 5)}
    table("tab_interval", r"$s$ & $\Delta=1$ & $\Delta=3$ & $\Delta=5$",
          [[ru(s, 1)] + [ci(by[e][i]) for e in (1, 3, 5)] for i, s in enumerate(SHARES)], "@{}rrrr@{}")

    names = ("recalc_with_mean", "recalc_with_distribution", "distribution_in_static", "distribution_in_recalc")
    ab = {n: series("test_ablation.csv", effect=n) for n in names}
    table("tab_ablation", r"& \multicolumn{2}{c}{Что даёт пересчёт} & \multicolumn{2}{c}{Что даёт распределение} \\ "
          r"$s$ & среднее & распределение & без пересчёта & с пересчётом",
          [[ru(s, 1)] + [ci(ab[n][i]) for n in names] for i, s in enumerate(SHARES)], "@{}rrrrr@{}")

    rows = []
    for s in SHARES:
        val = {(r["rule"], r["every"]): r for r in read("validation.csv")
               if float(r["s"]) == s and r["forecast"] in ("", "distribution")}
        rows.append([ru(s, 1)] + [ru(float(val[key]["revenue"]) / 1000, 1) for key in
                                  (("first_come", ""), ("static", ""), ("recalc", "1"), ("recalc", "3"), ("recalc", "5"))])
    table("tab_validation", r"$s$ & По очереди & Постоянная & $\Delta=1$ & $\Delta=3$ & $\Delta=5$",
          rows, "@{}rrrrrr@{}")


def build():
    for figure in (fig_quota, fig_gain, fig_ablation, fig_shift):
        figure(slide=False)
        figure(slide=True)
    tables()
