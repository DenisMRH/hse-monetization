"""Модель рейса: тарифы, вместимость, поток заявок и сплит."""
import numpy as np

CAPACITY = 100
DAYS = 30
PER_DAY = 6
STEPS = DAYS * PER_DAY
P_THROUGH = 0.4

# Маршруты: 0 — Москва–Тверь, 1 — Тверь–Петербург, 2 — Москва–Петербург.
FARES = np.array([1200, 3400, 4000], dtype=np.int64)
# USES[i, l] = 1, если маршрут i занимает участок l.
USES = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.int64)

# s — доля первого участка среди коротких поездок: 0,5…0,9 и зеркальные значения.
SHARES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

# Номер рейса — начальное значение генератора. Наборы не пересекаются.
SPLITS = {
    "train": range(1, 1001),
    "validation": range(1001, 1301),
    "test": range(1301, 1801),
}


def route_probabilities(s):
    """Вероятности маршрутов одной заявки."""
    return np.array([(1 - P_THROUGH) * s, (1 - P_THROUGH) * (1 - s), P_THROUGH])


def requests(split, s):
    """Маршруты заявок, массив (рейсы, STEPS).

    Равномерные числа рейса не зависят от s, поэтому сквозные заявки
    во всех сценариях приходят на одних и тех же шагах.
    """
    flights = SPLITS[split]
    out = np.empty((len(flights), STEPS), dtype=np.int64)
    for row, flight in enumerate(flights):
        u = np.random.default_rng(flight).random((STEPS, 2))
        short = np.where(u[:, 1] < s, 0, 1)
        out[row] = np.where(u[:, 0] < P_THROUGH, 2, short)
    return out


def demand(req, first_day=0):
    """Число заявок по маршрутам с дня first_day до отправления, (рейсы, 3)."""
    tail = req[:, first_day * PER_DAY:]
    return np.stack([(tail == i).sum(axis=1) for i in range(3)], axis=1)


def simulate(req, rule):
    """Прогоняет заявки по порядку и возвращает журнал решений (рейсы, шаги).

    Симулятор не исправляет решения правила: превышение вместимости
    попадёт в продажи и будет видно в метриках.
    """
    left = np.full((len(req), 2), CAPACITY, dtype=np.int64)
    accepted = np.zeros(req.shape, dtype=bool)
    for t in range(req.shape[1]):
        route = req[:, t]
        accepted[:, t] = rule.accept(t, route, left.copy())
        left -= USES[route] * accepted[:, [t]]
    return accepted


def run(req, rule):
    """Продажи по маршрутам за рейс, (рейсы, 3)."""
    accepted = simulate(req, rule)
    return np.stack([((req == i) & accepted).sum(axis=1) for i in range(3)], axis=1)
