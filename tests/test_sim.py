import copy

import numpy as np
import pandas as pd
import pytest

from sopsim.bots import SalesBot, SupplyBot, baseline, bot_month
from sopsim.game import Decisions, Game, World
from sopsim.meeting_pack import kpis, template, unsupported
from sopsim.scoring import ledger
from sopsim.sim import CellState, play_month


@pytest.fixture(scope="module")
def world():
    return World.load()


@pytest.fixture(scope="module")
def bot_game(world):
    g = Game(world)
    s, sup = SalesBot(3), SupplyBot()
    while not g.done:
        g.play(bot_month(g, s, sup))
    return g


def test_units_balance_every_cell_every_month(world, bot_game):
    g = Game(world)
    start = {c: st.on_hand for c, st in g.state.items()}
    for k, res in enumerate(bot_game.results):
        for c, r in res.items():
            assert r["shipped"] <= r["demand"] + 1e-6
            assert r["end_stock"] >= -1e-9
            assert r["shipped"] + r["lost"] == pytest.approx(r["demand"])
    # stock flow: start + produced = shipped + expired + end, summed over the year
    for c in world.cell_ids:
        prod = sum(r[c]["produced"] for r in bot_game.results)
        out = sum(r[c]["shipped"] + r[c]["expired"] for r in bot_game.results)
        assert start[c] + prod == pytest.approx(out + bot_game.results[-1][c]["end_stock"], rel=1e-6, abs=1e-6)


def test_production_never_exceeds_plant_hours(world, bot_game):
    for m in bot_game.money:
        assert m["hours_cap"] > 0
    g = Game(world)
    for d in bot_game.decisions:
        p = g.plan(d)
        used = sum(p["made"][c] * world.cfg["families"][world.fam_of[c]]["hours_per_k"] for c in p["made"])
        assert used <= p["hours_cap"] * (1 + 1e-9)
        g.play(d)


def test_repeatable(world, bot_game):
    assert bot_game.replay_profit(bot_game.decisions) == pytest.approx(sum(m["profit"] for m in bot_game.money))


def test_no_peeking(world):
    # the engine's forecast for a month was made with data up to the month before (cutoff < ds)
    fc = pd.read_parquet("data/forecasts.parquet")
    assert (fc.cutoff < fc.ds).all()


def test_baseline_decision_scores_zero(world):
    g = Game(world)
    for d in baseline(3):
        g.play(d)
    decs = copy.deepcopy(g.decisions)
    decs[1].overrides["Category_019/Whse_J"] = (world.stat(g.months[1], "Category_019/Whse_J"), "other", "test")
    g2 = Game(world)
    for d in decs:
        g2.play(d)
    led = ledger(g2)
    assert led.profit_impact.abs().max() < 1e-6


def test_shelf_life_writes_off_old_stock():
    cfg = {"families": {"F": {"price": 10, "cost": 5, "hours_per_k": 1, "shelf_life": 2}},
           "holding_rate_year": 0.3, "plant": {"overtime_premium": 0.25}}
    st = {"F/W": CellState(stock=[100.0])}
    expired = 0
    for _ in range(3):
        res, _ = play_month(st, {"F/W": 0.0}, {"F/W": 0.0}, {"F/W": "F"}, cfg, 0, 1)
        expired += res["F/W"]["expired"]
    assert expired == pytest.approx(100.0)


def test_meeting_pack_numbers_are_supported(bot_game):
    k = kpis(bot_game)
    assert unsupported(template(k), k) == []
    assert unsupported("Profit rose to $99,999,999.", k) == ["$99,999,999"]
