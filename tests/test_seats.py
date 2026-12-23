"""Проверки модели и правил. Рейсы test здесь не используются."""
import itertools

import numpy as np
import pytest

from seats import policies as pol
from seats.metrics import paired_gain, revenue, summary
from seats.model import CAPACITY, DAYS, FARES, SHARES, SPLITS, STEPS, USES, demand, requests, run, simulate


@pytest.fixture(scope="module", params=[0.1, 0.5, 0.8])
def data(request):
    s = request.param
    return s, requests("train", s), requests("validation", s)[:60]


def rules(s, train):
    fc = pol.Forecast(train)
    return {
        "first_come": pol.FirstCome(),
        "static": pol.Quota(fc),
        **{f"recalc{e}": pol.Quota(fc, e) for e in (1, 3, 5)},
        "mean": pol.Quota(pol.Forecast(train, "mean"), 1),
        "optimal": pol.Optimal(s),
    }


def test_splits_do_not_overlap():
    for a, b in itertools.combinations(SPLITS.values(), 2):
        assert not set(a) & set(b)


def test_same_through_steps_and_symmetric_scenarios():
    base = requests("train", 0.5)
    assert base.shape == (1000, STEPS)
    for s in SHARES:
        assert ((requests("train", s) == 2) == (base == 2)).all()


def test_route_frequencies():
    req = requests("train", 0.8)
    freq = [(req == i).mean() for i in range(3)]
    assert np.allclose(freq, [0.48, 0.12, 0.40], atol=0.005)


def test_capacity_demand_and_upper_bound(data):
    s, train, req = data
    best = pol.hindsight(req)
    for name, sold in {"hindsight": best, **{n: run(req, r) for n, r in rules(s, train).items()}}.items():
        assert (sold @ USES <= CAPACITY).all(), name
        assert (sold <= demand(req)).all(), name
        assert (revenue(sold) <= revenue(best)).all(), name


def test_overbooking_is_visible():
    """Симулятор не скрывает нарушение вместимости."""
    class AcceptAll:
        def accept(self, t, route, left):
            return np.ones(len(route), dtype=bool)

    assert summary(run(requests("train", 0.5)[:20], AcceptAll()))["overbooked"] == 1


def test_hindsight_matches_full_search():
    req = requests("train", 0.6)[:3]
    for d, x in zip(demand(req), pol.hindsight(req)):
        best = max(
            k * FARES[2] + min(d[0], CAPACITY - k) * FARES[0] + min(d[1], CAPACITY - k) * FARES[1]
            for k in range(min(d[2], CAPACITY) + 1))
        assert x @ FARES == best


def test_static_sales_equal_min_of_limit_and_demand(data):
    """Для постоянной квоты прогноз точен на самом train."""
    _, train, _ = data
    fc = pol.Forecast(train)
    k = pol.initial_quota(fc)
    sold = run(train, pol.Quota(fc))
    assert (sold == np.minimum(demand(train), [CAPACITY - k, CAPACITY - k, k])).all()
    others = [revenue(np.minimum(demand(train), [CAPACITY - j, CAPACITY - j, j])).sum()
              for j in range(CAPACITY + 1)]
    assert k == int(np.argmax(others))


def test_no_recalculation_equals_static(data):
    _, train, req = data
    fc = pol.Forecast(train)
    assert (simulate(req, pol.Quota(fc, DAYS)) == simulate(req, pol.Quota(fc))).all()


def test_rules_do_not_see_the_future(data):
    """Решения первых 15 дней не меняются, если заменить оставшиеся заявки."""
    s, train, req = data
    half = STEPS // 2
    other = req.copy()
    other[:, half:] = 2 - other[:, half:]
    for name in rules(s, train):
        a = simulate(req, rules(s, train)[name])
        b = simulate(other, rules(s, train)[name])
        assert (a[:, :half] == b[:, :half]).all(), name


def test_optimal_value_matches_simulation():
    s = 0.7
    rule = pol.Optimal(s)
    r = revenue(run(requests("train", s), rule))
    assert abs(r.mean() - rule.v[0, CAPACITY, CAPACITY]) < 4 * r.std() / np.sqrt(len(r))


def test_dynamic_program_small_case():
    """Последний шаг: ожидаемая выручка равна средней цене доступных билетов."""
    v = pol.dynamic_program(0.5)
    assert v[STEPS - 1, 5, 5] == pytest.approx(0.3 * 1200 + 0.3 * 3400 + 0.4 * 4000)
    assert v[STEPS - 1, 5, 0] == pytest.approx(0.3 * 1200)
    assert v[STEPS - 1, 0, 0] == 0


def test_paired_gain_of_equal_rules_is_zero():
    x = run(requests("train", 0.5)[:20], pol.FirstCome())
    assert paired_gain(x, x) == {"gain": 0, "low": 0, "high": 0}
