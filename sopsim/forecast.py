"""Rolling statistical forecasts for every planning cell.

For every month-end from Dec 2013 to Nov 2016, models are refit on the history up to that month and
forecast the next month. The game only ever reads forecasts made before the month being planned,
so it can never peek at the future.

* Models: seasonal naive (12), naive, AutoETS, AutoTheta. The engine's number is the median of
  ETS, Theta and seasonal naive, a combination that is hard to beat in practice.
* Reconciliation: forecasts of each family total and of its warehouse cells are made consistent with
  structural-scaling WLS (the "wls_struct" variant of MinT), so cells add up to the family.
* Range: an 80% interval per cell and horizon from the cell's last 12 forecast errors (split conformal).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, AutoTheta, Naive, SeasonalNaive

MODELS = ["seasonal_naive", "naive", "ets", "theta"]


def _sf():
    return StatsForecast(models=[SeasonalNaive(season_length=12, alias="seasonal_naive"), Naive(alias="naive"),
                                 AutoETS(season_length=12, alias="ets"), AutoTheta(season_length=12, alias="theta")],
                         freq="MS", n_jobs=1)


def rolling(cells: pd.DataFrame, first_cutoff="2013-12-01", last_cutoff="2016-11-01", h: int = 1) -> pd.DataFrame:
    fam = cells.groupby(["family", "month"], as_index=False).demand.sum().assign(cell=lambda d: d.family + "/ALL")
    long = pd.concat([cells[["cell", "month", "demand"]], fam[["cell", "month", "demand"]]])
    long = long.rename(columns={"cell": "unique_id", "month": "ds", "demand": "y"})
    n_windows = (pd.Timestamp(last_cutoff).to_period("M") - pd.Timestamp(first_cutoff).to_period("M")).n + 1
    end = pd.Timestamp(last_cutoff) + pd.DateOffset(months=h)
    cv = _sf().cross_validation(df=long[long.ds <= end], h=h, step_size=1, n_windows=n_windows)
    cv = cv.reset_index() if "unique_id" not in cv.columns else cv
    cv["ensemble"] = cv[["ets", "theta", "seasonal_naive"]].median(axis=1)
    cv["horizon"] = ((cv.ds.dt.year - cv.cutoff.dt.year) * 12 + cv.ds.dt.month - cv.cutoff.dt.month)
    for m in MODELS + ["ensemble"]:
        cv[m] = cv[m].clip(lower=0)
    return reconcile(cv)


def select_per_family(cv: pd.DataFrame, before, candidates=("ensemble", "ets", "theta", "seasonal_naive", "naive")):
    """Pick each family's method by its error on months before `before` only, then reconcile again.
    Returns the new forecasts and the choice per family."""
    cv = cv.copy()
    cv["family"] = cv.unique_id.str.split("/").str[0]
    hist = cv[(cv.ds < pd.Timestamp(before)) & ~cv.unique_id.str.endswith("/ALL")]
    choice = {}
    for fam, g in hist.groupby("family"):
        errs = {m: wape(g.y, g[m]) for m in candidates}
        choice[fam] = min(errs, key=errs.get)
    cv["ensemble_original"] = cv["ensemble"]
    cv["ensemble"] = [r[choice.get(r.family, "ensemble")] for _, r in cv.iterrows()]
    return reconcile(cv), choice


def reconcile(cv: pd.DataFrame) -> pd.DataFrame:
    """Structural WLS reconciliation within each family, per cutoff and month."""
    cv = cv.copy()
    cv["family"] = cv.unique_id.str.split("/").str[0]
    cv["stat"] = cv["ensemble"]
    out = []
    for (fam, cutoff, ds), g in cv.groupby(["family", "cutoff", "ds"]):
        top = g[g.unique_id.str.endswith("/ALL")]
        bot = g[~g.unique_id.str.endswith("/ALL")]
        n = len(bot)
        if not len(top) or n == 0:
            out.append(g)
            continue
        S = np.vstack([np.ones((1, n)), np.eye(n)])
        y = np.concatenate([top.ensemble.to_numpy(), bot.ensemble.to_numpy()])
        Winv = np.diag(1.0 / S.sum(axis=1))
        P = np.linalg.solve(S.T @ Winv @ S, S.T @ Winv)
        yb = np.clip(P @ y, 0, None)
        g = g.copy()
        g.loc[bot.index, "stat"] = yb
        g.loc[top.index, "stat"] = yb.sum()
        out.append(g)
    return pd.concat(out).sort_values(["unique_id", "cutoff", "ds"]).reset_index(drop=True)


def add_intervals(fc: pd.DataFrame, level: float = 0.8, window: int = 12) -> pd.DataFrame:
    """80% range from the cell's last `window` errors at the same horizon, known before the cutoff."""
    fc = fc.copy()
    fc["err"] = fc.y - fc.stat
    fc["q80"] = np.nan
    for (uid, h), g in fc.groupby(["unique_id", "horizon"]):
        g = g.sort_values("cutoff")
        qs = []
        for i, row in enumerate(g.itertuples()):
            # errors whose actual month is already known at this cutoff
            past = g[(g.ds <= row.cutoff)].err.to_numpy()[-window:]
            if len(past) >= 6:
                e = np.sort(np.abs(past))
                k = min(len(e), math.ceil((len(e) + 1) * level))
                qs.append(e[k - 1])
            else:
                qs.append(np.nan)
        fc.loc[g.index, "q80"] = qs
    return fc


def wape(actual, forecast) -> float:
    a = np.asarray(actual, float)
    return float(np.abs(a - np.asarray(forecast, float)).sum() / max(a.sum(), 1e-9))


def scorecard(fc: pd.DataFrame, start="2016-01-01", horizon: int = 1) -> pd.DataFrame:
    """WAPE per family and model over the game year at the planning horizon."""
    f = fc[(fc.ds >= start) & (fc.horizon == horizon) & ~fc.unique_id.str.endswith("/ALL")]
    cols = MODELS + ["ensemble", "stat"] + (["ensemble_original"] if "ensemble_original" in f else [])
    rows = []
    for fam, g in f.groupby("family"):
        rows.append({"family": fam, **{m: round(wape(g.y, g[m]), 3) for m in cols}})
    rows.append({"family": "all cells (per-family WAPE averaged)",
                 **{m: round(float(np.mean([r[m] for r in rows])), 3) for m in cols}})
    return pd.DataFrame(rows)
