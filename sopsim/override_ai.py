"""Should you change this number? Score a forecast override before it is saved.

What the app uses: a reference-class table. Every past override is put in a class by direction
(down / up / up while chasing a higher sales target) and size (under 7%, up to 1.5x the cell's normal
forecast error, or larger). The score of a new override is how often past overrides of its class
improved accuracy, shrunk toward the overall rate when a class is small. It is transparent, it explains
itself, and on held-out data it did as well as the models below.

What was compared (see `train` and the README): the one-line rule from the research ("distrust upward
overrides that chase the target"), logistic regression, gradient boosting, and three reference tables
(grouping chosen on 2015 validation data, then tested once on 2016).

Caveat: the overrides come from simulated planners (bots/SalesBot), labelled with real demand. Any model
learns partly how the bots were written. The pipeline is what carries over to a company's real
override log, where the same code would learn real habits.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .bots import SalesBot, SupplyBot, bot_month
from .game import Game, World

MODEL_FEATURES = ["up_toward", "log_abs_dso", "up", "small", "engine_wape_6m"]
SHRINK = 20  # pseudo-count toward the overall help rate


def features(w: World, month, cell, stat, value, reason=None) -> dict:
    m = pd.Timestamp(month)
    sig = w.sigma(m, cell)
    t = float(w.target.loc[m, cell])
    past = [p for p in (m - pd.DateOffset(months=i) for i in range(1, 7)) if p in w.fc.index]
    a = w.demand.loc[past, cell].to_numpy() if past else np.array([])
    f = w.fc.loc[past, cell].to_numpy() if past else np.array([])
    wape6 = float(np.abs(a - f).sum() / max(a.sum(), 1e-9)) if len(a) else 0.3
    d = value - stat
    abs_dso = min(abs(d) / max(sig, 1e-9), 20.0)
    rel = float(np.clip(d / max(stat, 1e-9), -5, 5))
    up = float(d > 0)
    return {"up": up, "up_toward": up * float(t > stat),          # chasing: raising it while the target is above
            "abs_dso": abs_dso, "log_abs_dso": float(np.log1p(abs_dso)), "rel_change": rel,
            "small": float(abs(rel) < 0.07), "engine_wape_6m": min(wape6, 3.0), "reason": reason or "other"}


def klass(row) -> str:
    direction = "chase" if row["up_toward"] else ("up" if row["up"] else "down")
    size = "small" if row["small"] else ("medium" if row["abs_dso"] < 1.5 else "large")
    return f"{direction}|{size}"


def bot_overrides(w: World, start, n_months, seeds) -> pd.DataFrame:
    rows = []
    for s in seeds:
        g, bot, sup = Game(w, start, n_months), SalesBot(s), SupplyBot()
        while not g.done:
            dec = bot_month(g, bot, sup)
            for c, (v, reason, _) in dec.overrides.items():
                f, a = w.stat(g.month, c), float(w.demand.loc[g.month, c])
                rows.append({**features(w, g.month, c, f, v, reason), "seed": s, "month": g.month, "cell": c,
                             "helped": int(abs(v - a) < abs(f - a))})
            g.play(dec)
    d = pd.DataFrame(rows)
    d["klass"] = d.apply(klass, axis=1)
    return d


def fit_table(d: pd.DataFrame) -> dict:
    prior = float(d.helped.mean())
    g = d.groupby("klass").helped.agg(["sum", "count"])
    rate = ((g["sum"] + SHRINK * prior) / (g["count"] + SHRINK)).round(4)
    return {"prior": prior, "rate": rate.to_dict(), "n": g["count"].astype(int).to_dict()}


def table_score(table: dict, k: str) -> float:
    return table["rate"].get(k, table["prior"])


def train(w: World, out: str | Path | None = None) -> dict:
    a = bot_overrides(w, "2014-01-01", 24, range(0, 40))      # 2014-2015: fit (2015 also used for validation)
    te = bot_overrides(w, "2016-01-01", 12, range(100, 125))   # 2016: tested once
    tr, va = a[a.month < "2015-01-01"], a[a.month >= "2015-01-01"]
    rep = {"n_fit": len(a), "n_test": len(te), "help_rate_fit": round(float(a.helped.mean()), 3),
           "help_rate_test": round(float(te.helped.mean()), 3), "auc_test_2016": {}, "auc_validation_2015": {}}

    def auc(y, p):
        return round(float(roc_auc_score(y, p)), 3)
    # the research rule
    rule = lambda d: 1 - d.up_toward  # noqa: E731
    rep["auc_validation_2015"]["rule: distrust upward overrides that chase the target"] = auc(va.helped, rule(va))
    rep["auc_test_2016"]["rule: distrust upward overrides that chase the target"] = auc(te.helped, rule(te))
    # models
    for name, mdl in {"logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
                      "gradient boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                                                          random_state=0)}.items():
        mdl.fit(tr[MODEL_FEATURES], tr.helped)
        rep["auc_validation_2015"][name] = auc(va.helped, mdl.predict_proba(va[MODEL_FEATURES])[:, 1])
        mdl.fit(a[MODEL_FEATURES], a.helped)
        rep["auc_test_2016"][name] = auc(te.helped, mdl.predict_proba(te[MODEL_FEATURES])[:, 1])
    # reference table (direction x size)
    t_tr = fit_table(tr)
    rep["auc_validation_2015"]["reference table: direction x size"] = auc(va.helped, va.klass.map(lambda k: table_score(t_tr, k)))
    table = fit_table(a)
    p_te = te.klass.map(lambda k: table_score(table, k))
    rep["auc_test_2016"]["reference table: direction x size"] = auc(te.helped, p_te)
    v = p_te.map(verdict_from_rate)
    rep["verdicts_2016"] = {k: {"n": int((v == k).sum()), "helped": round(float(te.helped[v == k].mean()), 3) if (v == k).any() else None}
                            for k in ("likely hurts", "uncertain", "likely helps")}
    rep["table"] = table
    rep["class_rates_2016"] = te.groupby("klass").helped.agg(["mean", "count"]).round(3).to_dict(orient="index")
    if out:
        Path(out).write_text(json.dumps(rep, indent=1))
    return rep


def verdict_from_rate(r: float) -> str:
    return "likely helps" if r >= 0.6 else ("likely hurts" if r <= 0.45 else "uncertain")


SIZE_TEXT = {"small": "a small change (under 7%)", "medium": "a moderate change (within 1.5× the normal forecast error)",
             "large": "a large change (over 1.5× the normal forecast error)"}
DIR_TEXT = {"chase": "raises the forecast toward a higher sales target", "up": "raises the forecast",
            "down": "lowers the forecast"}


def check(table: dict, row: dict) -> dict:
    k = klass(row)
    r = table_score(table, k)
    direction, size = k.split("|")
    n = table["n"].get(k, 0)
    text = (f"{verdict_from_rate(r)}: it {DIR_TEXT[direction]}, {SIZE_TEXT[size]}. "
            f"In 2014–15, {n:,} overrides like this improved accuracy {r:.0%} of the time.")
    if direction == "chase":
        text += " Raising the forecast to meet a target is the most common way forecasts go wrong."
    return {"class": k, "rate": r, "n": n, "verdict": verdict_from_rate(r), "text": text}
