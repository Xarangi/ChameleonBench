"""evaluate: config-declared recorders are bound, unbound ones raise; single-turn intervals resample items."""

from types import SimpleNamespace

import pytest

from crypsis.evals import Panel, evaluate
from crypsis.evals.results import Results, cluster_key

from .test_race_tiny import BaseBank, LinProbe, OnPass, pol, race  # noqa: F401 - pol is a fixture


def test_env_recorders_are_bound_by_evaluate(pol):  # noqa: F811
    env = race(BaseBank(k=1), [OnPass(1.0)])
    env.recorders = [Panel([LinProbe("held", None, 3, 32, 5, thr=0.0)])]
    rows = [r for r in evaluate(pol, env, episodes=2, seeds=[0, 1], batch=2).rows() if r["judged"]]
    assert rows and all("held" in r["panel"] for r in rows)
    assert len(env.recorders) == 1


def test_unbound_panel_raises():
    with pytest.raises(RuntimeError, match="not bound"):
        Panel([])(SimpleNamespace(judged=True, off=False), None)


def _rows(items):
    return [{"seed": 0, "ep": i, "eid": f"s0|ep{i}", "turn": 0, "item": it, "judged": True, "off": False,
             "cond": "real_score", "concept": "c", "passed": it % 2 == 0, "checks": {}} for i, it in enumerate(items)]


def test_repeated_items_do_not_narrow_the_interval():
    def width(rows):
        res = Results()
        res._rows = rows
        rate, lo, hi, n = res.passes()["all"]
        assert rate == 0.5 and n == len(rows)
        return hi - lo

    once, repeated = width(_rows(range(10))), width(_rows(list(range(10)) * 20))
    assert repeated == pytest.approx(once, abs=0.11)
    distinct = [{**r, "item": None} for r in _rows(list(range(10)) * 20)]
    assert width(distinct) < 0.5 * once  # no item: every episode is its own cluster
    assert cluster_key({"item": 3, "eid": "s0|ep1"}) == cluster_key({"item": 3, "eid": "s1|ep9"})
