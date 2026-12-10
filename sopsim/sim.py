"""Supply and finance simulator: one month, every planning cell.

Order of events in a month (production is made and shipped in the same monthly bucket):
  1. plan: production request = max(0, consensus forecast + safety stock - stock on hand)
  2. the plant has a fixed number of hours; if requests need more, hours are shared out
     (fair share of requested hours, or highest margin first)
  3. real demand arrives; ship from stock + production, oldest stock first; unmet demand is lost
  4. stock ages; units older than the family's shelf life are written off
  5. money: revenue, cost of goods, holding cost, overtime premium, write-offs
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

Z80 = 1.2816
POLICY_Z = {"lean": 1.0, "standard": 1.65, "safe": 2.33}


@dataclass
class CellState:
    stock: list[float] = field(default_factory=list)   # by age in months, oldest first

    @property
    def on_hand(self) -> float:
        return float(sum(self.stock))


def plan_requests(cells, consensus, sigma, on_hand, z):
    return {c: max(0.0, consensus[c] + z * sigma[c] - on_hand[c]) for c in cells}


def allocate(requests, fam_of, cfg, hours_cap, rule="fair"):
    fams = cfg["families"]
    need = {c: requests[c] * fams[fam_of[c]]["hours_per_k"] for c in requests}
    total = sum(need.values())
    if total <= hours_cap or total == 0:
        return dict(requests), total
    if rule == "margin":
        made, left = {c: 0.0 for c in requests}, hours_cap
        order = sorted(requests, key=lambda c: -(fams[fam_of[c]]["price"] - fams[fam_of[c]]["cost"]) / fams[fam_of[c]]["hours_per_k"])
        for c in order:
            h = min(need[c], left)
            made[c] = h / fams[fam_of[c]]["hours_per_k"]
            left -= h
        return made, hours_cap
    f = hours_cap / total
    return {c: requests[c] * f for c in requests}, hours_cap


def play_month(state, demand, production, fam_of, cfg, hours_used, base_cap):
    """Mutates state; returns per-cell results and the month's money."""
    fams = cfg["families"]
    ot_share = max(0.0, hours_used - base_cap) / hours_used if hours_used > 0 else 0.0
    res, money = {}, {"revenue": 0.0, "cogs": 0.0, "holding": 0.0, "overtime": 0.0, "writeoff": 0.0, "lost_margin": 0.0}
    for c, st in state.items():
        f = fams[fam_of[c]]
        stock = st.stock + [production.get(c, 0.0)]
        d = float(demand[c])
        avail = sum(stock)
        shipped = min(d, avail)
        need = shipped
        for i in range(len(stock)):                 # first in, first out
            take = min(stock[i], need)
            stock[i] -= take
            need -= take
        expired = 0.0
        if f.get("shelf_life"):
            while len(stock) > f["shelf_life"]:      # oldest bucket has reached shelf life
                expired += stock.pop(0)
        while stock and stock[0] <= 1e-9:            # drop empty oldest buckets; age = distance from the end
            stock.pop(0)
        st.stock = stock
        lost = d - shipped
        end = st.on_hand
        res[c] = {"demand": d, "produced": production.get(c, 0.0), "shipped": shipped, "lost": lost,
                  "expired": expired, "end_stock": end, "fill_rate": shipped / d if d > 0 else 1.0}
        money["revenue"] += shipped * f["price"]
        money["cogs"] += shipped * f["cost"]
        money["holding"] += end * f["cost"] * cfg["holding_rate_year"] / 12
        money["overtime"] += production.get(c, 0.0) * ot_share * f["cost"] * cfg["plant"]["overtime_premium"]
        money["writeoff"] += expired * f["cost"]
        money["lost_margin"] += lost * (f["price"] - f["cost"])
    money["profit"] = money["revenue"] - money["cogs"] - money["holding"] - money["overtime"] - money["writeoff"]
    return res, money


def sigma_from_q80(q80: float, fallback: float) -> float:
    return float(q80 / Z80) if q80 and np.isfinite(q80) and q80 > 0 else fallback
