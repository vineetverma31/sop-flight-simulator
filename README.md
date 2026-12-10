# S&OP Flight Simulator

**A browser game of a manufacturer's monthly planning meeting, played on real demand data.**

In most companies, the monthly sales and operations planning (S&OP) meeting runs on numbers that don't agree:
the statistical forecast, the sales target, plant capacity and the budget. People override the forecast to match
the target, and nobody checks a month later whether those decisions helped. This game puts you in the meeting:

* the **engine** forecasts every product family at every warehouse (rolling, reconciled, with an 80% range);
* you play **Sales**, **Supply** or both, and bots play the rest;
* an **override check** scores each forecast change as you type it, from how similar past changes worked out;
* the month **plays out on the company's real demand**: lost sales, stock, write-offs and overtime are costed;
* every decision is **priced** by replaying the game without it on the same demand (shadow simulation).

> **Live demo:** _link added after deployment_ · Quick play (June to August 2016) takes about 5 minutes.

| Demand review | Supply review: the gap in money | Month result: every decision priced |
|---|---|---|
| ![Demand review](docs/demand.png) | ![Supply review](docs/supply.png) | ![Month result](docs/result.png) |

Demand is real: monthly orders of a manufacturing company's products from 4 central warehouses, 2012–2016
([Kaggle: Forecasts for Product Demand](https://www.kaggle.com/datasets/felixzhao/productdemandforecasting)).
The company name, product labels, prices, costs and plant hours are assumptions in `config/master.yml`.

---

## Try it on your own data

Choose **Your own data (upload a CSV)** in the lobby. Any demand history works: one row per order, day, week or
month with a date, a product column (family, category or SKU), optionally a location column, and a quantity.
Accounting negatives such as `(100)` count as returns.

1. The app guesses which column is which; you can change it.
2. It keeps the 6 largest products and 4 largest locations (it reports what share of volume that covers) and
   aggregates to monthly demand. A partial last month is dropped.
3. **Forecast check:** for each product family it back-tests the methods month by month, picks the best one using
   only the 12 months *before* the test period, and reports error on the test period against "same month last year"
   and "last month". You can view any product · location with its one-month-ahead forecasts, 80% range and the
   forecast for the next 3 months.
4. Play the game on that data. Enter prices and costs if you know them; plant hours are sized on the 12 months before the game.

At least 33 months of history are needed: 18 to learn from, 12 to measure error, 3 or more to play. Building takes
about 20–90 seconds. A sample file (weekly, 5 product lines × 3 regions, 2020–2024) can be downloaded in the app.
On that sample the check picks "same month last year" for every family, because it was the best method before the
test period; the engine does not pretend to beat a baseline that wins.

## Results

### The engine's forecast (2016, one month ahead, history only)

| Product family | Seasonal naive | Naive | **Engine** |
|---|---|---|---|
| Fasteners (Category 019) | 18.4% | 16.7% | **13.4%** |
| Seals and gaskets (006) | 31.0% | 24.1% | **19.0%** |
| Adhesives (005) | 28.2% | 14.3% | **14.5%** |
| Bearings (007) | 37.8% | 41.7% | **31.2%** |
| Lubricants (028) | 77.0% | 61.9% | **55.0%** |
| Precision tools (021) | 65.3% | 33.8% | **36.6%** |
| **Average of families** | 42.9% | 32.1% | **28.3%** |

WAPE (weighted absolute percentage error), lower is better. The engine is the median of ETS, Theta and seasonal
naive, reconciled so warehouses add up to the family. It is 34% more accurate than seasonal naive and 12% more
accurate than naive on average, but not best everywhere: naive edges it on adhesives and precision tools.
The 80% range contained 84.8% of actual months.

### What the bots' habits cost (2016, 10 games, same real demand)

Bots that behave like the planners in the research (raise the forecast toward the target when behind,
make small tweaks, occasionally know something real) were compared with simply trusting the engine:

| | Trusting the engine | Bot planners (mean of 10) |
|---|---|---|
| Forecast error planned on (unit-weighted WAPE) | 14.7% | 19.3% |
| Holding + overtime + write-off | baseline | +$0.64M |
| Profit (on about $110M revenue) | $36.71M | −$0.62M (range −$0.47M to −$0.79M) |
| Fill rate | 99.7% | 99.8% |
| Overrides that improved accuracy | – | 41% (raising the forecast: 35%; lowering it: 70%) |

The lesson the game teaches: forecasts that chase targets barely improve service but build stock, overtime and write-offs.

### The override check: what worked, honestly

Overrides were simulated by bots and labelled with real demand: 9,491 from 2014–15 to fit, 3,985 from 2016 to
test once. Grouping choices were made on 2015 validation data.

| Method | AUC, 2015 validation | AUC, 2016 test |
|---|---|---|
| Research rule: distrust upward overrides that chase the target | 0.574 | 0.618 |
| Logistic regression (5 features) | 0.576 | 0.570 |
| Gradient boosting (same features) | 0.510 | 0.619 |
| **Reference table: direction × size** (used in the app) | **0.629** | 0.607 |

No model clearly beat the one-line rule from the research. The app uses the reference table because it was best
on validation, is transparent ("In 2014–15, 3,063 overrides like this improved accuracy 43% of the time"), and its
verdicts separate well on 2016: overrides called *likely helps* improved accuracy **96%** of the time, versus
**35%** for *likely hurts*.

**Caveat:** because the overrides come from bots, any model partly learns how the bots were written. What carries
over to a real company is the pipeline: score overrides before they are saved, track forecast value added, and
retrain the table on the company's real override log.

## How it works

```mermaid
flowchart LR
    A[Real monthly demand<br/>23 family x warehouse cells] --> B[Rolling forecasts<br/>ETS, Theta, seasonal naive<br/>median + WLS reconciliation]
    B --> C[Demand review<br/>engine vs target<br/>override check]
    C --> D[Supply review<br/>order-up-to plan<br/>plant hours, overtime]
    D --> E[Month plays out<br/>real demand, lost sales,<br/>ageing, write-offs]
    E --> F[Scorecard<br/>FVA, bias check,<br/>shadow-priced ledger]
    F --> C
```

| Part | Method |
|---|---|
| Planning cells | 6 largest product categories × 4 warehouses = 23 cells (one combination never existed); monthly net demand (orders minus returns), Jan 2012 – Dec 2016. |
| Forecast | Refit every month on history only (Dec 2013 – Nov 2016 cutoffs, [statsforecast](https://github.com/Nixtla/statsforecast)); median of AutoETS, AutoTheta and seasonal naive; structural-scaling WLS reconciliation within each family; 80% range from the cell's last 12 errors (split conformal). |
| Supply plan | Order-up-to: production = max(0, consensus + z·σ − stock), with z = 1.0 / 1.65 / 2.33 for lean / standard / safe stock. Plant hours are fixed (90% of 2015 average need; 85% in August, 90% in December); overtime adds 15% hours at a 25% premium. Short hours are shared fairly or by best margin. |
| Simulation | Monthly: ship first-in first-out, unmet demand is lost, stock ages and expires for adhesives (6 months) and lubricants (4 months). Profit = revenue − cost of goods − holding (30%/yr) − overtime premium − write-offs. |
| Decision pricing | Shadow simulation: replay the whole game on the same demand with one decision reverted. One-at-a-time effects can interact, so the debrief shows the total separately. |
| Bias check | Target-contamination score per cell: forecast within 2% of target, forecast moved toward target, running bias over 10%, tracking signal below −4. |
| Meeting pack | One-page summary from a KPI JSON: template by default; with `ANTHROPIC_API_KEY` an LLM rewrites it and the text is rejected if any number is not in the JSON. |

## Run it

```bash
git clone https://github.com/vineetverma31/sop-flight-simulator && cd sop-flight-simulator
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The repo ships with the monthly cells, precomputed forecasts and the override table in `data/`. To rebuild from the raw file:

```bash
# download "Historical Product Demand.csv" from Kaggle, then:
python -m sopsim.build --src "path/to/Historical Product Demand.csv"
python -m pytest -q
```

Deploy free on [share.streamlit.io](https://share.streamlit.io) with main file `app/streamlit_app.py`.

## Project layout

```
sopsim/
  data.py          raw orders -> monthly family x warehouse cells; synthetic sales targets
  forecast.py      rolling forecasts, reconciliation, conformal ranges, WAPE scorecard
  sim.py           one month of supply: plan, plant hours, shipping, ageing, money
  game.py          World (fixed data) and Game (state, decisions, replay, save/load)
  bots.py          rule-based Sales and Supply players
  scoring.py       decision ledger with shadow pricing, scoreboard, bias check
  override_ai.py   override check: features, reference table, model comparison
  meeting_pack.py  one-page summary with number validation
  build.py         rebuild data/ from the raw CSV
  upload.py        bring your own CSV: column guessing, monthly cells, method choice, next-3-month forecast
app/streamlit_app.py   the game: lobby, demand review, supply review, month result, debrief
config/master.yml      company assumptions (prices, costs, plant, policies)
tests/                 simulator invariants: units balance, capacity, repeatability, no peeking, zero-impact baseline
```

Code: MIT. Built by [Vineet Verma](https://github.com/vineetverma31).
