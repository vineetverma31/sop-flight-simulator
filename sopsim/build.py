"""Rebuild everything in data/ from the raw Kaggle file.

  python -m sopsim.build --src "path/to/Historical Product Demand.csv"
"""
import argparse
import json
import time

from .data import ROOT, load_config, monthly_cells
from .forecast import add_intervals, rolling, scorecard
from .game import World
from .override_ai import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data_raw" / "Historical Product Demand.csv"))
    a = ap.parse_args()
    t = time.time()
    cfg = load_config()
    cells = monthly_cells(a.src, cfg)
    cells.to_parquet(ROOT / "data" / "cells.parquet", index=False)
    print(f"cells: {cells.cell.nunique()} planning cells x {cells.month.nunique()} months")
    fc = add_intervals(rolling(cells))
    fc.to_parquet(ROOT / "data" / "forecasts.parquet", index=False)
    print(scorecard(fc).to_string(index=False))
    rep = train(World.load(), ROOT / "data" / "override_model_report.json")
    print(json.dumps(rep["auc_test_2016"], indent=1))
    print(f"done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
