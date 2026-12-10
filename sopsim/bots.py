"""Rule-based players. Their habits follow what research on demand planners reports:
optimistic upward overrides when behind target, small pointless tweaks, and occasional
well-informed changes (here simulated by peeking at the real outcome with noise, standing in for
genuine market knowledge a salesperson might have)."""
from __future__ import annotations

import numpy as np

from .game import Decisions, Game


class SalesBot:
    def __init__(self, seed=0, optimism=0.6, tweak=0.2, informed=0.08):
        self.rng = np.random.default_rng(seed)
        self.optimism, self.tweak, self.informed = optimism, tweak, informed

    def overrides(self, game: Game) -> dict:
        rng, w, m = self.rng, game.w, game.month
        out = {}
        # behind target this year? (per family, on what has been shipped so far)
        behind = {}
        for f in w.cfg["families"]:
            cs = [c for c in w.cell_ids if w.fam_of[c] == f]
            got = sum(r[c]["demand"] for r in game.results for c in cs)
            want = sum(r[c]["target"] for r in game.results for c in cs)
            behind[f] = (got < want) if game.results else True
        for c in w.cell_ids:
            f = w.stat(m, c)
            t = float(w.target.loc[m, c])
            if rng.random() < self.informed:
                a = float(w.demand.loc[m, c])
                v = f + rng.uniform(0.4, 0.8) * (a - f) + rng.normal(0, 0.05) * f
                out[c] = (max(v, 0.0), rng.choice(["market intel", "customer feedback", "other"], p=[.6, .25, .15]), "Sales bot")
            elif behind[w.fam_of[c]] and t > f and rng.random() < self.optimism:
                v = f + rng.uniform(0.5, 1.2) * (t - f)          # sometimes past the target
                out[c] = (v, rng.choice(["target gap", "customer feedback", "promotion"], p=[.5, .3, .2]), "Sales bot")
            elif rng.random() < self.tweak:
                v = f * (1 + rng.choice([-1, 1]) * rng.uniform(0.02, 0.06))
                out[c] = (v, rng.choice(["other", "customer feedback", "market intel"], p=[.5, .3, .2]), "Sales bot")
        return {c: v for c, v in out.items() if abs(v[0] - w.stat(m, c)) > 1e-9}   # drop "changes" that change nothing


class SupplyBot:
    def decide(self, game: Game, dec: Decisions) -> Decisions:
        p = game.plan(dec)
        dec.overtime = p["hours_needed"] > p["base_cap"] * 1.03
        return dec


def bot_month(game: Game, sales: SalesBot | None, supply: SupplyBot | None, human: Decisions | None = None) -> Decisions:
    dec = human or Decisions()
    if sales is not None and not dec.overrides:
        dec.overrides = sales.overrides(game)
    if supply is not None:
        dec = supply.decide(game, dec)
    return dec


def baseline(n: int) -> list[Decisions]:
    """Trust the engine: no overrides, standard policy, no overtime."""
    return [Decisions() for _ in range(n)]
