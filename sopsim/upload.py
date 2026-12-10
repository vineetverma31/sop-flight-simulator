"""Bring your own demand data: any CSV with dates, products and quantities.

Steps
  1. guess_columns: propose which column is the date, product family, location and quantity
  2. to_cells: aggregate to monthly demand per family x location (largest 6 families x 4 locations)
  3. plan: decide the game window: the last up-to-12 months, with 12 months before it to measure
     forecast error, and at least 18 months of history before that
  4. build_world: rolling forecasts and ranges for every game month, then a World the game can play
  5. next_months: a forward forecast for the months after the data ends
"""
from __future__ import annotations

import copy
import math

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, AutoTheta, SeasonalNaive

from .data import load_config
from .forecast import add_intervals, rolling, scorecard, select_per_family
from .game import World

MAX_FAMILIES, MAX_LOCATIONS = 6, 4
MIN_HISTORY, CALIB = 18, 12

DATE_HINTS = ("date", "day", "month", "week", "period", "time", "ds")
QTY_HINTS = ("demand", "qty", "quantity", "units", "sales", "volume", "order", "y")
FAM_HINTS = ("category", "family", "product_line", "line", "group", "segment", "brand", "class", "product", "sku", "item")
LOC_HINTS = ("warehouse", "location", "region", "store", "site", "plant", "dc", "market", "country", "city", "whse")


def parse_qty(s: pd.Series) -> pd.Series:
    """Numbers, including accounting negatives like '(100)' and thousands separators."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = s.astype(str).str.strip().str.replace(",", "", regex=False)
    neg = t.str.startswith("(") & t.str.endswith(")")
    v = pd.to_numeric(t.str.strip("()"), errors="coerce")
    return v.where(~neg, -v)


def guess_columns(df: pd.DataFrame) -> dict:
    cols = list(df.columns)
    low = {c: c.lower() for c in cols}

    def pick(hints, ok):
        for h in hints:
            for c in cols:
                if h in low[c] and ok(c):
                    return c
        return next((c for c in cols if ok(c)), None)

    def is_date(c):
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return True
        x = pd.to_datetime(df[c].dropna().astype(str).head(200), errors="coerce", format="mixed")
        return x.notna().mean() > 0.9

    def is_num(c):
        return parse_qty(df[c].head(500)).notna().mean() > 0.9

    def is_cat(c):
        n = df[c].nunique()
        return 2 <= n <= 5000 and not is_num(c)

    date = pick(DATE_HINTS, is_date)
    qty = pick(QTY_HINTS, lambda c: c != date and is_num(c))
    rest = [c for c in cols if c not in (date, qty)]
    cats = [c for c in rest if is_cat(c)]
    # family: a category with a moderate number of values; location: a small one
    fam = next((c for h in FAM_HINTS for c in cats if h in low[c] and df[c].nunique() <= 200), None) or \
        next((c for c in sorted(cats, key=lambda c: df[c].nunique()) if df[c].nunique() > 1), None)
    loc = next((c for h in LOC_HINTS for c in cats if h in low[c] and c != fam and df[c].nunique() <= 100), None)
    return {"date": date, "family": fam, "location": loc, "quantity": qty}


def to_cells(df: pd.DataFrame, m: dict) -> tuple[pd.DataFrame, dict]:
    d = pd.DataFrame({"date": pd.to_datetime(df[m["date"]], errors="coerce", format="mixed"),
                      "family": df[m["family"]].astype(str),
                      "warehouse": df[m["location"]].astype(str) if m.get("location") else "All",
                      "qty": parse_qty(df[m["quantity"]])})
    info = {"rows": len(d), "dropped_rows": int(d[["date", "qty"]].isna().any(axis=1).sum())}
    d = d.dropna(subset=["date", "qty"])
    d["month"] = d.date.dt.to_period("M").dt.to_timestamp()
    # the last month is usually partial: drop it if it has clearly fewer days than a full month
    last = d.month.max()
    if d[d.month == last].date.dt.day.max() < 25:
        d = d[d.month < last]
        info["dropped_partial_last_month"] = str(last.date())[:7]
    top_f = d.groupby("family").qty.sum().nlargest(MAX_FAMILIES).index
    top_l = d[d.family.isin(top_f)].groupby("warehouse").qty.sum().nlargest(MAX_LOCATIONS).index
    info["families_kept"], info["families_total"] = len(top_f), d.family.nunique()
    info["locations_kept"], info["locations_total"] = len(top_l), d.warehouse.nunique()
    info["share_of_volume_kept"] = float(d[d.family.isin(top_f) & d.warehouse.isin(top_l)].qty.sum() / max(d.qty.sum(), 1e-9))
    d = d[d.family.isin(top_f) & d.warehouse.isin(top_l)]
    g = d.groupby(["family", "warehouse", "month"], as_index=False).qty.sum().rename(columns={"qty": "demand"})
    months = pd.date_range(g.month.min(), g.month.max(), freq="MS")
    pairs = g.groupby(["family", "warehouse"]).demand.sum()
    pairs = pairs[pairs > 0].index
    grid = pd.MultiIndex.from_tuples([(f, w, mo) for f, w in pairs for mo in months], names=["family", "warehouse", "month"])
    g = g.set_index(["family", "warehouse", "month"]).reindex(grid, fill_value=0.0).reset_index()
    g["demand"] = g.demand.clip(lower=0)
    # keep numbers readable: express each family in a unit where a typical month is 10-10,000
    scale = {}
    for f, x in g.groupby("family").demand:
        mean = max(x.mean(), 1e-9)
        scale[f] = 10 ** max(0, math.floor(math.log10(mean)) - 3)
    g["demand"] = g.demand / g.family.map(scale)
    info["unit_scale"] = scale
    g["cell"] = g.family + "/" + g.warehouse
    info["months"] = len(months)
    info["first_month"], info["last_month"] = str(months.min().date())[:7], str(months.max().date())[:7]
    return g.sort_values(["cell", "month"]).reset_index(drop=True), info


def plan(cells: pd.DataFrame) -> dict:
    months = sorted(cells.month.unique())
    n = len(months)
    game = min(12, n - MIN_HISTORY - CALIB)
    if game < 3:
        need = MIN_HISTORY + CALIB + 3
        raise ValueError(f"Need at least {need} months of data to forecast and play; this file has {n}.")
    start = pd.Timestamp(months[-game])
    return {"game_start": start, "game_months": game,
            "first_cutoff": start - pd.DateOffset(months=CALIB + 1), "last_cutoff": pd.Timestamp(months[-2])}


def default_params(cells: pd.DataFrame) -> pd.DataFrame:
    fams = sorted(cells.family.unique())
    avg = cells.groupby("family").demand.sum() / cells.month.nunique()
    return pd.DataFrame({"family": fams, "label": fams, "price": 100.0, "cost": 65.0,
                         "shelf_life_months": 0, "avg_monthly_demand": [round(float(avg[f]), 1) for f in fams]})


def make_cfg(params: pd.DataFrame, p: dict, locations) -> dict:
    cfg = copy.deepcopy(load_config())
    cfg["company"] = "Your company"
    cfg["currency"] = "USD"
    fams = {}
    for r in params.itertuples():
        # every family needs the same plant hours per average month, so no family dominates the plant
        fams[r.family] = {"label": str(r.label), "price": float(r.price), "cost": float(r.cost),
                          "hours_per_k": 1000.0 / max(r.avg_monthly_demand, 1e-9),
                          "shelf_life": int(r.shelf_life_months) or None}
    cfg["families"] = fams
    cfg["warehouses"] = {w: str(w) for w in locations}
    cfg["game_start"] = str(p["game_start"].date())
    cfg["game_months"] = int(p["game_months"])
    cfg["plant"]["low_months"] = {}
    return cfg


def build_world(cells: pd.DataFrame, params: pd.DataFrame) -> tuple[World, pd.DataFrame, dict]:
    p = plan(cells)
    raw = rolling(cells, first_cutoff=p["first_cutoff"], last_cutoff=p["last_cutoff"], h=1)
    fc, choice = select_per_family(raw, before=p["game_start"])
    fc = add_intervals(fc)
    p["method_per_family"] = choice
    cfg = make_cfg(params, p, sorted(cells.warehouse.unique()))
    return World(cells, fc, cfg), fc, p


def accuracy(fc: pd.DataFrame, p: dict) -> pd.DataFrame:
    return scorecard(fc, start=str(p["game_start"].date()), horizon=1)


def next_months(cells: pd.DataFrame, fc: pd.DataFrame, h: int = 3, choice: dict | None = None) -> pd.DataFrame:
    """Forecast past the end of the data with each family's chosen method; range from the cell's recent errors."""
    long = cells.rename(columns={"cell": "unique_id", "month": "ds", "demand": "y"})[["unique_id", "ds", "y"]]
    sf = StatsForecast(models=[SeasonalNaive(season_length=12, alias="seasonal_naive"),
                               AutoETS(season_length=12, alias="ets"), AutoTheta(season_length=12, alias="theta")],
                       freq="MS", n_jobs=1)
    f = sf.forecast(df=long, h=h)
    f = f.reset_index() if "unique_id" not in f.columns else f
    f["ensemble"] = f[["ets", "theta", "seasonal_naive"]].median(axis=1)
    if "naive" not in f:
        last = cells.sort_values("month").groupby("cell").demand.last()
        f["naive"] = f.unique_id.map(last)
    fam = f.unique_id.str.split("/").str[0]
    f["forecast"] = [r[(choice or {}).get(fa, "ensemble")] for fa, (_, r) in zip(fam, f.iterrows())]
    f["forecast"] = f["forecast"].clip(lower=0)
    last_q = fc[~fc.unique_id.str.endswith("/ALL")].sort_values("cutoff").groupby("unique_id").q80.last()
    f["range80"] = f.unique_id.map(last_q)
    return f[["unique_id", "ds", "forecast", "range80"]].rename(columns={"unique_id": "cell", "ds": "month"})


def sample_csv(seed: int = 5) -> pd.DataFrame:
    """A made-up weekly demand file in a different layout, for trying the upload."""
    rng = np.random.default_rng(seed)
    lines = {"Snacks": 900, "Beverages": 1400, "Personal care": 500, "Home care": 650, "Frozen": 380}
    regions = {"North": 1.0, "South": 0.8, "West": 0.6}
    weeks = pd.date_range("2020-01-06", "2024-12-30", freq="W-MON")
    rows = []
    for line, base in lines.items():
        season_peak = rng.integers(1, 13)
        for reg, rf in regions.items():
            for sku in range(1, 4):
                lvl = base * rf * rng.uniform(0.6, 1.4) / 3
                t = np.arange(len(weeks))
                trend = 1 + rng.uniform(-0.002, 0.004) * t
                season = 1 + 0.25 * np.cos(2 * np.pi * (weeks.month - season_peak) / 12)
                mu = np.maximum(lvl * trend * season, 1)
                units = rng.poisson(mu * rng.lognormal(0, 0.12, len(weeks)))
                for w, u in zip(weeks, units):
                    rows.append({"week_start": w.date(), "sku": f"{line[:3].upper()}-{reg[0]}{sku:02d}",
                                 "product_line": line, "region": reg, "units_sold": int(u)})
    return pd.DataFrame(rows)
