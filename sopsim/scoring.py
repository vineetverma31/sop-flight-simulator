"""Score decisions: forecast value added, bias, and the money each decision made or cost.

Shadow simulation: to price one decision, the whole game is replayed on the same real demand with
only that decision reverted to the baseline (engine forecast, standard policy, no overtime). The
difference in total profit is that decision's effect. Decisions are reverted one at a time, so
effects that interact need not add up exactly to the total; the debrief shows the total separately.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from .game import Decisions, Game


def ledger(game: Game, price: bool = True, max_priced: int = 400, only_k: int | None = None) -> pd.DataFrame:
    rows = []
    for k, (dec, res) in enumerate(zip(game.decisions, game.results)):
        if only_k is not None and k != only_k:
            continue
        month = str(game.months[k].date())[:7]
        for c, (v, reason, owner) in dec.overrides.items():
            a, f = res[c]["demand"], res[c]["stat"]
            rows.append({"k": k, "month": month, "owner": owner, "type": "override", "cell": c, "stat": f, "value": v,
                         "reason": reason, "actual": a,
                         "fva_pts": 100 * (abs(f - a) - abs(v - a)) / max(a, f, v, 1e-9),
                         "helped": float(abs(v - a) < abs(f - a))})
        if dec.overtime:
            rows.append({"k": k, "month": month, "owner": "Supply", "type": "overtime", "cell": "plant", "value": 1})
        if dec.policy != "standard":
            rows.append({"k": k, "month": month, "owner": "Supply", "type": f"policy: {dec.policy}", "cell": "all", "value": 1})
        if dec.allocation != "fair":
            rows.append({"k": k, "month": month, "owner": "Supply", "type": "allocate by margin", "cell": "plant", "value": 1})
    led = pd.DataFrame(rows)
    if led.empty or not price:
        return led
    base_profit = game.replay_profit(game.decisions)
    impacts = []
    for i, r in enumerate(led.itertuples()):
        if i >= max_priced:
            impacts.append(np.nan)
            continue
        decs = copy.deepcopy(game.decisions)
        d = decs[r.k]
        if r.type == "override":
            d.overrides.pop(r.cell, None)
        elif r.type == "overtime":
            d.overtime = False
        elif r.type.startswith("policy"):
            d.policy = "standard"
        else:
            d.allocation = "fair"
        impacts.append(base_profit - game.replay_profit(decs))
    led["profit_impact"] = impacts
    return led


def scoreboard(game: Game, base: Game | None = None) -> dict:
    """Totals for the debrief, compared with the 'trust the engine' run on the same demand."""
    def tot(g):
        m = pd.DataFrame(g.money)
        res = [r for mo in g.results for r in mo.values()]
        d = sum(r["demand"] for r in res)
        return {"profit": float(m.profit.sum()), "revenue": float(m.revenue.sum()),
                "lost_margin": float(m.lost_margin.sum()), "holding": float(m.holding.sum()),
                "writeoff": float(m.writeoff.sum()), "overtime": float(m.overtime.sum()),
                "fill_rate": sum(r["shipped"] for r in res) / max(d, 1e-9),
                "wape_consensus": sum(abs(r["consensus"] - r["demand"]) for r in res) / max(d, 1e-9),
                "wape_stat": sum(abs(r["stat"] - r["demand"]) for r in res) / max(d, 1e-9)}
    out = {"you": tot(game)}
    if base is not None:
        out["engine"] = tot(base)
    return out


def bias_flags(game: Game, window: int = 3) -> pd.DataFrame:
    """Target-contamination score per cell, 0-100: is the 'forecast' really the target in disguise?"""
    rows = []
    for c in game.w.cell_ids:
        hist = [(r[c]["consensus"], r[c]["target"], r[c]["demand"], r[c]["stat"]) for r in game.results][-window:]
        if len(hist) < 2:
            continue
        cons, tgt, act, stat = map(np.array, zip(*hist))
        near_target = np.mean(np.abs(cons - tgt) / np.maximum(tgt, 1e-9) < 0.02)
        moved_to_target = np.mean((np.abs(cons - tgt) < np.abs(stat - tgt) * 0.5) & (np.abs(cons - stat) > 0.01 * stat))
        bias = float((cons - act).sum() / max(act.sum(), 1e-9))
        all_e = [(r[c]["demand"] - r[c]["consensus"]) for r in game.results]
        mad = np.mean(np.abs(all_e)) if all_e else 0
        ts = float(np.sum(all_e) / mad) if mad > 0 else 0.0
        score = 100 * (0.35 * near_target + 0.25 * moved_to_target + 0.25 * min(max(bias, 0) / 0.10, 1)
                       + 0.15 * min(max(-ts, 0) / 4, 1))
        rows.append({"cell": c, "score": round(score), "near_target": near_target, "bias": bias,
                     "tracking_signal": ts})
    return pd.DataFrame(rows).sort_values("score", ascending=False) if rows else pd.DataFrame()
