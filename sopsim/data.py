"""Load the real demand history and turn it into monthly planning cells."""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict:
    return yaml.safe_load(Path(path or ROOT / "config" / "master.yml").read_text())


def monthly_cells(csv: str | Path, cfg: dict) -> pd.DataFrame:
    """Monthly net demand (orders minus returns) in thousand units per family x warehouse, 2012-2016."""
    fams = list(cfg["families"])
    con = duckdb.connect()
    df = con.execute(f"""
        WITH raw AS (
            SELECT Product_Category AS family, Warehouse AS warehouse,
                   try_strptime(Date, '%Y/%m/%d') AS dt,
                   TRY_CAST(replace(replace(trim(Order_Demand), '(', '-'), ')', '') AS DOUBLE) AS qty
            FROM read_csv('{Path(csv).as_posix()}', header=true, all_varchar=true))
        SELECT family, warehouse, CAST(date_trunc('month', dt) AS DATE) AS month, sum(qty) / 1000.0 AS demand
        FROM raw
        WHERE dt >= DATE '2012-01-01' AND dt < DATE '2017-01-01' AND family IN ({", ".join(f"'{f}'" for f in fams)})
        GROUP BY ALL""").df()
    df["month"] = pd.to_datetime(df["month"])
    df["demand"] = df["demand"].clip(lower=0)
    # complete grid; drop cells that never exist (e.g. a family not stocked in a warehouse)
    cells = df.groupby(["family", "warehouse"]).demand.sum()
    cells = cells[cells > 0].index
    months = pd.date_range("2012-01-01", "2016-12-01", freq="MS")
    grid = pd.MultiIndex.from_tuples([(f, w, m) for f, w in cells for m in months], names=["family", "warehouse", "month"])
    df = df.set_index(["family", "warehouse", "month"]).reindex(grid, fill_value=0.0).reset_index()
    df["cell"] = df.family + "/" + df.warehouse
    return df.sort_values(["cell", "month"]).reset_index(drop=True)


def sales_targets(cells: pd.DataFrame, cfg: dict, seed: int = 11) -> pd.DataFrame:
    """Synthetic sales targets: last year's actual x (1 + an ambition growth rate per family)."""
    rng = np.random.default_rng(seed)
    lo, hi = cfg["target_growth"]
    growth = {f: rng.uniform(lo, hi) for f in cfg["families"]}
    t = cells.copy()
    prev = t.copy()
    prev["month"] = prev["month"] + pd.DateOffset(years=1)
    t = t.drop(columns="demand").merge(prev[["cell", "month", "demand"]], on=["cell", "month"], how="inner")
    t["target"] = t.demand * t.family.map(growth)
    t["target"] = t["target"] + t.demand
    return t[["cell", "family", "warehouse", "month", "target"]], growth
