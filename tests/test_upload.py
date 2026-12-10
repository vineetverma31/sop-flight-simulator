import pandas as pd
import pytest

from sopsim import upload as U
from sopsim.bots import SalesBot, SupplyBot, bot_month
from sopsim.game import Game


def test_guess_and_aggregate_handles_accounting_negatives():
    df = pd.DataFrame({"Date": ["2020/1/3", "2020/1/9", "2020/2/1"], "Category": ["A", "A", "B"],
                       "Whse": ["W1", "W1", "W2"], "Order_Demand": ["100 ", "(20)", "1,000"]})
    m = U.guess_columns(df)
    assert m == {"date": "Date", "family": "Category", "location": "Whse", "quantity": "Order_Demand"}
    assert U.parse_qty(df.Order_Demand).tolist() == [100, -20, 1000]


def test_too_short_history_is_refused():
    cells = pd.DataFrame({"cell": "A/W", "family": "A", "warehouse": "W",
                          "month": pd.date_range("2020-01-01", periods=20, freq="MS"), "demand": 10.0})
    with pytest.raises(ValueError):
        U.plan(cells)


@pytest.mark.slow
def test_sample_file_builds_and_plays():
    df = U.sample_csv()
    cells, info = U.to_cells(df, U.guess_columns(df))
    assert info["families_kept"] == 5 and info["locations_kept"] == 3
    w, fc, p = U.build_world(cells, U.default_params(cells))
    assert (fc.cutoff < fc.ds).all()                                   # no peeking
    assert p["game_months"] == 12
    g = Game(w)
    bot, sup = SalesBot(0), SupplyBot()
    while not g.done:
        g.play(bot_month(g, bot, sup))
    assert len(g.money) == 12
