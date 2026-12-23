"""Опыты: настройка на train/validation и итоговая оценка на test."""
import csv
import json
from pathlib import Path

from . import policies as pol
from .metrics import paired_gain, revenue, summary
from .model import CAPACITY, SHARES, requests, run

RESULTS = Path(__file__).resolve().parent.parent / "results"
SELECTED = RESULTS / "selected.json"

INTERVALS = (1, 3, 5)
FORECASTS = ("distribution", "mean")
SHIFT_ASSUMED = 0.5  # какую долю s предполагает продавец в проверке устойчивости


def save(name, rows):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in row.items()})


def quota_curve(s, train):
    """Средняя выручка постоянной квоты на train для каждого k."""
    first, second, through = pol.Forecast(train).table[0]
    k = pol.LIMITS
    value = (first[CAPACITY - k] + second[CAPACITY - k] + through[k]) / len(train)
    return [{"split": "train", "s": s, "quota": int(q), "revenue": float(v)} for q, v in zip(k, value)]


def tune():
    """Прогноз и квоты по train, выбор интервала пересчёта по validation."""
    selected, rows, curve = {}, [], []
    for s in SHARES:
        train, val = requests("train", s), requests("validation", s)
        rows.append({"split": "validation", "s": s, "rule": "first_come", "forecast": "",
                     "every": "", **summary(run(val, pol.FirstCome()))})
        curve += quota_curve(s, train)
        chosen = {}
        for kind in FORECASTS:
            fc = pol.Forecast(train, kind)
            rows.append({"split": "validation", "s": s, "rule": "static", "forecast": kind,
                         "every": "", **summary(run(val, pol.Quota(fc)))})
            mean = {}
            for every in INTERVALS:
                m = summary(run(val, pol.Quota(fc, every)))
                mean[every] = m["revenue"]
                rows.append({"split": "validation", "s": s, "rule": "recalc", "forecast": kind,
                             "every": every, **m})
            # При равной выручке — более редкий пересчёт.
            chosen[kind] = {"quota": pol.initial_quota(fc),
                            "every": max(INTERVALS, key=lambda e: (mean[e], e))}
        selected[str(s)] = chosen
    save("train_quota.csv", curve)
    save("validation.csv", rows)
    SELECTED.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    return selected


def evaluate():
    """Итоговая оценка на test с настройками из selected.json."""
    selected = json.loads(SELECTED.read_text(encoding="utf-8"))
    main, gains, delta, ablation, shift = [], [], [], [], []
    shift_fc = pol.Forecast(requests("train", SHIFT_ASSUMED))
    shift_every = selected[str(SHIFT_ASSUMED)]["distribution"]["every"]

    for s in SHARES:
        test = requests("test", s)
        every = {kind: selected[str(s)][kind]["every"] for kind in FORECASTS}
        fc = {kind: pol.Forecast(requests("train", s), kind) for kind in FORECASTS}
        for kind in FORECASTS:
            assert pol.initial_quota(fc[kind]) == selected[str(s)][kind]["quota"]

        sold = {
            "first_come": run(test, pol.FirstCome()),
            "static": run(test, pol.Quota(fc["distribution"])),
            "recalc": run(test, pol.Quota(fc["distribution"], every["distribution"])),
            "optimal": run(test, pol.Optimal(s)),
            "hindsight": pol.hindsight(test),
        }
        for rule, x in sold.items():
            main.append({"split": "test", "s": s, "rule": rule, **summary(x)})
        for a, b in (("recalc", "static"), ("static", "first_come"), ("recalc", "first_come"),
                     ("optimal", "recalc"), ("optimal", "static"), ("hindsight", "recalc")):
            d = revenue(sold[a]) - revenue(sold[b])
            gains.append({"split": "test", "s": s, "a": a, "b": b, **paired_gain(sold[a], sold[b]),
                          "share_a_better": (d > 0).mean(), "share_b_better": (d < 0).mean()})

        # Чувствительность к интервалу: все варианты, выбор по validation не меняется.
        for e in INTERVALS:
            delta.append({"split": "test", "s": s, "every": e,
                          **paired_gain(run(test, pol.Quota(fc["distribution"], e)), sold["static"])})

        # Абляция 2×2: прогноз (распределение или среднее) и пересчёт (нет или есть).
        mean_static = run(test, pol.Quota(fc["mean"]))
        mean_recalc = run(test, pol.Quota(fc["mean"], every["mean"]))
        for name, a, b in (
            ("recalc_with_distribution", sold["recalc"], sold["static"]),
            ("recalc_with_mean", mean_recalc, mean_static),
            ("distribution_in_static", sold["static"], mean_static),
            ("distribution_in_recalc", sold["recalc"], mean_recalc),
            ("gap_static_distribution", sold["optimal"], sold["static"]),
            ("gap_static_mean", sold["optimal"], mean_static),
            ("gap_recalc_distribution", sold["optimal"], sold["recalc"]),
            ("gap_recalc_mean", sold["optimal"], mean_recalc),
        ):
            ablation.append({"split": "test", "s": s, "effect": name, **paired_gain(a, b)})

        # Устойчивость: квоты и прогноз построены при s = 0,5, поток приходит с другим s.
        wrong_static = run(test, pol.Quota(shift_fc))
        wrong_recalc = run(test, pol.Quota(shift_fc, shift_every))
        for name, a, b in (
            ("static_loss", sold["static"], wrong_static),
            ("recalc_loss", sold["recalc"], wrong_recalc),
            ("recalc_gain_wrong", wrong_recalc, wrong_static),
            ("wrong_recalc_vs_right_static", wrong_recalc, sold["static"]),
            ("wrong_recalc_vs_first_come", wrong_recalc, sold["first_come"]),
        ):
            shift.append({"split": "test", "s": s, "effect": name, **paired_gain(a, b)})

    save("test_main.csv", main)
    save("test_gains.csv", gains)
    save("test_interval.csv", delta)
    save("test_ablation.csv", ablation)
    save("test_shift.csv", shift)
