"""Метрики по продажам и парный бутстреп."""
import numpy as np

from .model import CAPACITY, FARES, USES

BOOTSTRAP_SEED = 20261207
BOOTSTRAP_DRAWS = 10_000


def revenue(sold):
    return sold @ FARES


def summary(sold):
    """Средние по рейсам. Загрузка считается по продажам, а не по счётчику правила."""
    seats = sold @ USES
    r = revenue(sold)
    return {
        "revenue": r.mean(),
        "revenue_sd": r.std(ddof=1),
        "load_1": seats[:, 0].mean() / CAPACITY,
        "load_2": seats[:, 1].mean() / CAPACITY,
        "sold_1": sold[:, 0].mean(),
        "sold_2": sold[:, 1].mean(),
        "sold_through": sold[:, 2].mean(),
        "overbooked": (seats > CAPACITY).any(axis=1).mean(),
        "flights": len(sold),
    }


def paired_gain(sold_a, sold_b):
    """Средняя разница выручки a - b и 95%-й интервал: рейсы выбираются парами."""
    diff = (revenue(sold_a) - revenue(sold_b)).astype(float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    idx = rng.integers(0, len(diff), size=(BOOTSTRAP_DRAWS, len(diff)))
    low, high = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    return {"gain": diff.mean(), "low": low, "high": high}
