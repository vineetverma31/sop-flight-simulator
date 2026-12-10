"""The game: a year of monthly S&OP cycles on real demand, with a ledger that prices every decision."""
from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT, load_config, sales_targets
from .sim import POLICY_Z, CellState, allocate, plan_requests, play_month, sigma_from_q80

REASONS = ["target gap", "customer feedback", "promotion", "market intel", "other"]


@dataclass
class Decisions:
    overrides: dict = field(default_factory=dict)       # cell -> (value, reason, owner)
    overtime: bool = False
    policy: str = "standard"
    allocation: str = "fair"


class World:
    """Everything that does not change during a game: data, forecasts, targets, plant capacity."""

    def __init__(self, cells: pd.DataFrame, fc: pd.DataFrame, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.cells = cells
        self.cell_ids = sorted(cells.cell.unique())
        self.fam_of = dict(zip(cells.cell, cells.family))
        self.demand = cells.pivot(index="month", columns="cell", values="demand")
        fc = fc[~fc.unique_id.str.endswith("/ALL")]
        self.fc = fc.pivot(index="ds", columns="unique_id", values="stat")
        self.q80 = fc.pivot(index="ds", columns="unique_id", values="q80")
        t, self.growth = sales_targets(cells, self.cfg)
        self.target = t.pivot(index="month", columns="cell", values="target")
        fams = self.cfg["families"]
        # plant hours are sized on the 12 months before the game starts
        gs = pd.Timestamp(self.cfg["game_start"])
        prev = self.demand.loc[gs - pd.DateOffset(months=12): gs - pd.DateOffset(months=1)]
        need = (prev * pd.Series({c: fams[self.fam_of[c]]["hours_per_k"] for c in self.cell_ids})).sum(axis=1)
        self.base_hours = float(need.mean() * self.cfg["plant"]["capacity_vs_need"])

    @classmethod
    def load(cls, folder: str | Path | None = None):
        f = Path(folder or ROOT / "data")
        return cls(pd.read_parquet(f / "cells.parquet"), pd.read_parquet(f / "forecasts.parquet"))

    def hours_cap(self, month: pd.Timestamp, overtime: bool) -> float:
        cap = self.base_hours * self.cfg["plant"]["low_months"].get(month.month, 1.0)
        return cap * (1 + self.cfg["plant"]["overtime_extra"]) if overtime else cap

    def months(self, start=None, n=None):
        s = pd.Timestamp(start or self.cfg["game_start"])
        return list(pd.date_range(s, periods=n or self.cfg["game_months"], freq="MS"))

    def stat(self, month, cell):
        return float(self.fc.loc[month, cell])

    def sigma(self, month, cell):
        q = self.q80.loc[month, cell] if month in self.q80.index else np.nan
        return sigma_from_q80(q, 0.25 * max(self.stat(month, cell), 1e-6))


class Game:
    def __init__(self, world: World, start=None, n_months=None):
        self.w = world
        self.months = world.months(start, n_months)
        self.k = 0                                   # index of the month being planned
        self.decisions: list[Decisions] = []
        self.results: list[dict] = []
        self.money: list[dict] = []
        self.state = self._initial_state()

    def _initial_state(self):
        m0 = self.months[0]
        prev = self.w.demand.loc[:m0 - pd.DateOffset(months=1)].tail(6).mean()
        cover = self.w.cfg["start_cover_months"]
        return {c: CellState(stock=[float(prev[c]) * cover]) for c in self.w.cell_ids}

    @property
    def month(self):
        return self.months[self.k]

    @property
    def done(self):
        return self.k >= len(self.months)

    # ---- what the players see ------------------------------------------
    def review_table(self, dec: Decisions | None = None) -> pd.DataFrame:
        m, w = self.month, self.w
        rows = []
        for c in w.cell_ids:
            f = w.stat(m, c)
            o = (dec.overrides.get(c) if dec else None)
            rows.append({"cell": c, "family": w.fam_of[c], "label": w.cfg["families"][w.fam_of[c]]["label"],
                         "warehouse": c.split("/")[1], "stat": f, "range80": w.q80.loc[m, c],
                         "target": float(w.target.loc[m, c]), "on_hand": self.state[c].on_hand,
                         "consensus": o[0] if o else f})
        return pd.DataFrame(rows)

    def plan(self, dec: Decisions):
        """Supply plan for the current month given the decisions (does not change state)."""
        m, w = self.month, self.w
        cons = {c: (dec.overrides[c][0] if c in dec.overrides else w.stat(m, c)) for c in w.cell_ids}
        sig = {c: w.sigma(m, c) for c in w.cell_ids}
        req = plan_requests(w.cell_ids, cons, sig, {c: self.state[c].on_hand for c in w.cell_ids}, POLICY_Z[dec.policy])
        made, hours = allocate(req, w.fam_of, w.cfg, w.hours_cap(m, dec.overtime), dec.allocation)
        return {"consensus": cons, "requested": req, "made": made, "hours_needed":
                sum(req[c] * w.cfg["families"][w.fam_of[c]]["hours_per_k"] for c in req),
                "hours_used": hours, "hours_cap": w.hours_cap(m, dec.overtime), "base_cap": w.hours_cap(m, False)}

    # ---- advance one month ---------------------------------------------
    def play(self, dec: Decisions) -> dict:
        p = self.plan(dec)
        demand = {c: float(self.w.demand.loc[self.month, c]) for c in self.w.cell_ids}
        res, money = play_month(self.state, demand, p["made"], self.w.fam_of, self.w.cfg, p["hours_used"], p["base_cap"])
        for c in res:
            res[c].update(stat=self.w.stat(self.month, c), consensus=p["consensus"][c],
                          target=float(self.w.target.loc[self.month, c]))
        self.decisions.append(copy.deepcopy(dec))
        self.results.append(res)
        self.money.append({**money, "month": str(self.month.date()), "hours_needed": p["hours_needed"],
                           "hours_cap": p["hours_cap"]})
        self.k += 1
        return {"results": res, "money": money, "plan": p}

    # ---- replay with a different set of decisions -------------------------
    def replay_profit(self, decisions: list[Decisions]) -> float:
        g = Game(self.w, self.months[0], len(self.months))
        for d in decisions:
            g.play(d)
        return float(sum(m["profit"] for m in g.money))

    def to_json(self) -> str:
        return json.dumps({"start": str(self.months[0].date()), "n": len(self.months),
                           "decisions": [{**asdict(d), "overrides": {c: list(v) for c, v in d.overrides.items()}}
                                         for d in self.decisions]})

    @classmethod
    def from_json(cls, world, text):
        j = json.loads(text)
        g = cls(world, j["start"], j["n"])
        for d in j["decisions"]:
            g.play(Decisions(overrides={c: tuple(v) for c, v in d["overrides"].items()}, overtime=d["overtime"],
                             policy=d["policy"], allocation=d["allocation"]))
        return g
