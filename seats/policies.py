"""Правила продажи, прогноз по train и два эталона.

Правило — объект с методом accept(t, route, left): номер шага, маршруты текущих
заявок и остатки мест по участкам. Будущие заявки оно не получает.
На каждый прогон создаётся новый объект, поэтому состояние не переходит между рейсами.
"""
import numpy as np

from .model import CAPACITY, DAYS, FARES, PER_DAY, STEPS, USES, demand, route_probabilities

LIMITS = np.arange(CAPACITY + 1)


class Forecast:
    """Прогнозная выручка при лимите b, если до отправления осталось DAYS - day дней.

    kind="distribution": тариф * среднее min(b, D) по рейсам train.
    kind="mean":         тариф * min(b, среднее D), то есть без учёта разброса.
    Значения умножены на число рейсов train: в целых числах равенство
    вариантов проверяется точно.
    """

    def __init__(self, train_req, kind="distribution"):
        n = len(train_req)
        self.table = np.zeros((DAYS, 3, CAPACITY + 1), dtype=np.int64)
        for day in range(DAYS):
            d = demand(train_req, day)
            for i in range(3):
                if kind == "distribution":
                    sold = np.minimum(d[:, i, None], LIMITS).sum(axis=0)
                elif kind == "mean":
                    sold = np.minimum(d[:, i].sum(), n * LIMITS)
                else:
                    raise ValueError(kind)
                self.table[day, i] = FARES[i] * sold

    def best_quota(self, day, left):
        """Лучшая сквозная квота для остатков left (рейсы, 2). При равенстве — меньшая."""
        first, second, through = self.table[day]
        k = LIMITS[None, :]
        room = left.min(axis=1)[:, None]
        value = (first[np.maximum(left[:, [0]] - k, 0)]
                 + second[np.maximum(left[:, [1]] - k, 0)]
                 + through[k])
        return np.where(k <= room, value, -1).argmax(axis=1)


def initial_quota(forecast):
    """Сквозная квота пустого поезда."""
    return int(forecast.best_quota(0, np.full((1, 2), CAPACITY))[0])


class FirstCome:
    """По очереди: продаём, пока на каждом участке маршрута есть место."""

    def accept(self, t, route, left):
        return (left >= USES[route]).all(axis=1)


class Quota:
    """Квоты. every=None — постоянная, иначе пересчёт каждые every дней."""

    def __init__(self, forecast, every=None):
        self.forecast, self.every = forecast, every
        self.limits = None

    def accept(self, t, route, left):
        day, step = divmod(t, PER_DAY)
        if t == 0 or (self.every and step == 0 and day % self.every == 0):
            k = self.forecast.best_quota(day, left)
            self.limits = np.column_stack([left[:, 0] - k, left[:, 1] - k, k])
        rows = np.arange(len(route))
        ok = self.limits[rows, route] > 0
        self.limits[rows, route] -= ok
        return ok


def dynamic_program(s):
    """V[t, c1, c2] — максимальная ожидаемая выручка с шага t при остатках c1, c2."""
    p = route_probabilities(s)
    v = np.zeros((STEPS + 1, CAPACITY + 1, CAPACITY + 1))
    for t in range(STEPS - 1, -1, -1):
        nxt = v[t + 1]
        v[t] = nxt
        for i, (a, b) in enumerate(USES):
            gain = FARES[i] + nxt[:CAPACITY + 1 - a, :CAPACITY + 1 - b] - nxt[a:, b:]
            v[t, a:, b:] += p[i] * np.maximum(gain, 0)
    return v


class Optimal:
    """Эталон: оптимальная онлайн-политика, которой известна истинная доля s."""

    def __init__(self, s):
        self.v = dynamic_program(s)

    def accept(self, t, route, left):
        after = left - USES[route]
        fits = (after >= 0).all(axis=1)
        a = np.maximum(after, 0)
        nxt = self.v[t + 1]
        return fits & (FARES[route] + nxt[a[:, 0], a[:, 1]] >= nxt[left[:, 0], left[:, 1]])


def hindsight(req):
    """Эталон: лучший набор продаж (рейсы, 3), когда все заявки известны заранее."""
    d = demand(req)
    k = LIMITS[None, :]
    value = (FARES[0] * np.minimum(d[:, [0]], CAPACITY - k)
             + FARES[1] * np.minimum(d[:, [1]], CAPACITY - k)
             + FARES[2] * np.minimum(d[:, [2]], k))
    best = value.argmax(axis=1)
    return np.minimum(d, np.column_stack([CAPACITY - best, CAPACITY - best, best]))
