"""S&OP Flight Simulator: play a year of monthly planning meetings on real demand."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sopsim.bots import SalesBot, SupplyBot, baseline, bot_month  # noqa: E402
from sopsim.forecast import scorecard  # noqa: E402
from sopsim.game import REASONS, Decisions, Game, World  # noqa: E402
from sopsim.meeting_pack import kpis, write  # noqa: E402
from sopsim.override_ai import check, features  # noqa: E402
from sopsim.scoring import bias_flags, ledger, scoreboard  # noqa: E402

st.set_page_config(page_title="S&OP Flight Simulator", page_icon="🛫", layout="wide")
INK, ACC, MUTE = "#0b1f4b", "#d10f58", "#9fb4ef"


@st.cache_resource(show_spinner="Loading demand data and forecasts…")
def world():
    return World.load()


@st.cache_resource
def model_report():
    return json.loads((ROOT / "data" / "override_model_report.json").read_text())


S = st.session_state
S.setdefault("screen", "lobby")
W = S.get("world") or world()          # the uploaded dataset's world, or the bundled one
FAM = W.cfg["families"]


def label(cell):
    f, wh = cell.split("/", 1)
    return f"{FAM[f]['label']} · {W.cfg['warehouses'].get(wh, wh)}"


def money(x):
    return f"${x:,.0f}"


def ai_chip(month, cell, stat, value, reason):
    r = check(model_report()["table"], features(W, month, cell, stat, value, reason))
    return r["rate"], r["text"], {"likely helps": "helps", "likely hurts": "hurts"}.get(r["verdict"], "unsure")


def new_game(mode, role):
    if mode == "upload":
        w = S.upload_world
        start, n = w.cfg["game_start"], w.cfg["game_months"]
        S.world = w
    else:
        S.pop("world", None)
        w = world()
        start, n = ("2016-06-01", 3) if mode == "quick" else ("2016-01-01", 12)
    S.game = Game(w, start, n)
    S.base = Game(w, start, n)
    for d in baseline(n):
        S.base.play(d)
    S.role, S.mode = role, mode
    S.sales_bot, S.supply_bot = SalesBot(int(np.random.default_rng().integers(1e6))), SupplyBot()
    S.pending = None
    S.screen = "demand"


# ------------------------------------------------------------------ upload
def upload_panel():
    from sopsim import upload as U
    st.markdown("Upload any demand history: one row per order, day, week or month, with a **date**, a **product** "
                "column (family, category or SKU), optionally a **location** column, and a **quantity**. "
                "At least 33 months are needed: 18 to learn from, 12 to measure forecast error, and 3 or more to play.")
    st.download_button("Download a sample file to try (weekly, 5 product lines × 3 regions, 2020–2024)",
                       (ROOT / "data" / "sample_upload.csv").read_bytes(), file_name="sample_demand.csv")
    f = st.file_uploader("Demand CSV", type=["csv"], help="Up to about 100 MB. Don't upload confidential data to a public demo.")
    if f is None:
        return
    key = f"{f.name}:{f.size}"
    if S.get("upload_key") != key:
        try:
            S.upload_df = pd.read_csv(f, low_memory=False)
        except Exception as e:
            st.error(f"Could not read the CSV: {e}")
            return
        S.upload_key = key
        for k in ("upload_world", "upload_fc", "upload_plan", "upload_cells"):
            S.pop(k, None)
    df = S.upload_df
    st.caption(f"{len(df):,} rows, {len(df.columns)} columns. First rows:")
    st.dataframe(df.head(5), hide_index=True, width="stretch")
    g = U.guess_columns(df)
    cols = list(df.columns)
    c1, c2, c3, c4 = st.columns(4)
    m = {"date": c1.selectbox("Date column", cols, index=cols.index(g["date"]) if g["date"] in cols else 0),
         "family": c2.selectbox("Product / family column", cols, index=cols.index(g["family"]) if g["family"] in cols else 0),
         "location": c3.selectbox("Location column", ["(none)"] + cols,
                                  index=(cols.index(g["location"]) + 1) if g["location"] in cols else 0),
         "quantity": c4.selectbox("Quantity column", cols, index=cols.index(g["quantity"]) if g["quantity"] in cols else 0)}
    if m["location"] == "(none)":
        m["location"] = None
    try:
        cells, info = U.to_cells(df, m)
    except Exception as e:
        st.error(f"Could not use these columns: {e}")
        return
    st.caption(f"{info['months']} months ({info['first_month']} to {info['last_month']}). Keeping the largest "
               f"{info['families_kept']} of {info['families_total']} products and {info['locations_kept']} of "
               f"{info['locations_total']} locations: {info['share_of_volume_kept']:.0%} of all volume. "
               + (f"Dropped the partial month {info['dropped_partial_last_month']}. " if "dropped_partial_last_month" in info else "")
               + (f"{info['dropped_rows']:,} rows without a valid date or quantity were skipped." if info["dropped_rows"] else ""))
    try:
        p = U.plan(cells)
    except ValueError as e:
        st.error(str(e))
        return
    st.markdown("**Prices and costs** (per unit shown in the table below; edit if you know them, otherwise defaults are used)")
    params = st.data_editor(U.default_params(cells), hide_index=True, width="stretch", disabled=["family", "avg_monthly_demand"],
                            key=f"params_{key}")
    if st.button("Build forecasts for this data"):
        with st.spinner("Back-testing the forecasting methods month by month… usually 20–90 seconds"):
            w, fc, p = U.build_world(cells, params)
        S.upload_world, S.upload_fc, S.upload_plan, S.upload_cells = w, fc, p, cells
    if "upload_world" in S:
        forecast_check(U)


def forecast_check(U):
    w, fc, p, cells = S.upload_world, S.upload_fc, S.upload_plan, S.upload_cells
    st.subheader("Forecast check on your data")
    gs = p["game_start"]
    st.caption(f"Every forecast below was made with data up to the month before it, never later. Each family's "
               f"method was chosen on months before {gs:%b %Y} only; accuracy is measured on {gs:%b %Y} onward.")
    sc = U.accuracy(fc, p)
    meth = p["method_per_family"]
    names = {"ensemble": "median of 3 models", "ets": "ETS", "theta": "Theta", "seasonal_naive": "same month last year",
             "naive": "last month"}
    sc["method chosen"] = sc.family.map(lambda f: names.get(meth.get(f), ""))
    show = sc.rename(columns={"seasonal_naive": "same month last year", "naive": "last month", "stat": "engine"})
    st.dataframe(show[["family", "method chosen", "same month last year", "last month", "engine"]], hide_index=True,
                 width="stretch", column_config={c: st.column_config.NumberColumn(format="percent") for c in
                                                  ["same month last year", "last month", "engine"]})
    st.caption("Error is WAPE (total absolute error ÷ total demand); lower is better.")
    cell = st.selectbox("See one product · location", sorted(cells.cell.unique()))
    h = cells[cells.cell == cell].set_index("month").demand
    f = fc[(fc.unique_id == cell)].set_index("ds")
    nm = U.next_months(cells[cells.cell == cell], fc, choice=meth)
    fig = go.Figure()
    fig.add_scatter(x=h.index, y=h.values, name="Actual", line=dict(color=INK, width=2))
    ff = f[f.index >= gs - pd.DateOffset(months=12)]
    fig.add_scatter(x=list(ff.index) + list(ff.index[::-1]), y=list(ff.stat + ff.q80) + list((ff.stat - ff.q80).clip(lower=0)[::-1]),
                    fill="toself", fillcolor="rgba(59,91,181,0.15)", line=dict(width=0), name="80% range", hoverinfo="skip")
    fig.add_scatter(x=ff.index, y=ff.stat, name="Engine (made a month ahead)", line=dict(color="#3b5bb5", dash="dot"))
    fig.add_scatter(x=nm.month, y=nm.forecast, name="Next 3 months", mode="lines+markers", line=dict(color=ACC, width=2.5))
    fig.add_vline(x=gs, line_dash="dash", line_color="#888")
    fig.update_layout(height=360, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white", legend=dict(orientation="h", y=-0.2),
                      title=label_for(w, cell))
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Game window: {gs:%b %Y} for {p['game_months']} months. Pick a role above and start.")


def label_for(w, cell):
    f, wh = cell.split("/", 1)
    return f"{w.cfg['families'][f]['label']} · {w.cfg['warehouses'].get(wh, wh)}"


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### S&OP Flight Simulator")
    if "game" in S:
        g = S.game
        st.progress(g.k / len(g.months), text=f"Month {min(g.k + 1, len(g.months))} of {len(g.months)}")
        st.caption(f"You play: **{S.role}** · bots play the other roles")
        prof = sum(m["profit"] for m in g.money)
        st.metric("Profit so far", money(prof))
        if st.button("Restart"):
            for k in ("game", "base", "pending", "world"):
                S.pop(k, None)
            S.screen = "lobby"
            st.rerun()
    if "world" in S:
        st.caption("Playing on your uploaded data. Prices and costs are the values you entered; plant hours are sized on "
                   "the 12 months before the game.")
    st.caption("Northstar Components is fictional. Its customer demand is real: monthly orders from a manufacturer's "
               "4 warehouses, 2012–2016 (Kaggle: Forecasts for Product Demand). Prices, costs and plant hours are assumptions.")

# ------------------------------------------------------------------ lobby
if S.screen == "lobby":
    st.title("S&OP Flight Simulator")
    st.markdown("Every month, companies hold a sales and operations planning (S&OP) meeting to agree how much they will "
                "sell and make. The engine gives a statistical forecast, Sales has a target, the plant has limited hours. "
                "**You make the calls, then real demand arrives and every decision gets a price.**")
    c1, c2 = st.columns([3, 2])
    with c1:
        mode = st.radio("Mode", ["quick", "full", "upload"], horizontal=True,
                        format_func=lambda m: {"quick": "Quick play: Jun–Aug 2016 (about 5 minutes)", "full": "Full year 2016",
                                               "upload": "Your own data (upload a CSV)"}[m])
        role = st.radio("Your role", ["Sales Head", "Supply Head", "All roles"], horizontal=True)
        if mode == "upload":
            upload_panel()
            if "upload_world" in S and st.button(f"Start the game on your data ({S.upload_world.cfg['game_months']} months)", type="primary"):
                new_game("upload", role)
                st.rerun()
        elif st.button("Start the game", type="primary"):
            new_game(mode, role)
            st.rerun()
        st.markdown("**How a month works**\n1. **Demand review**: the engine's forecast next to Sales' target. Sales may "
                    "override; an AI scores each override as you type it.\n2. **Supply review**: the forecast becomes a "
                    "production plan against plant hours. Choose overtime, stock policy, and how to share scarce hours.\n"
                    "3. **The month plays out** on the company's real demand. Shortfalls are lost sales; extra stock "
                    "costs money to hold; adhesives and lubricants expire.\n4. **Scorecard**: each decision is priced by "
                    "replaying the year without it on the same demand.")
    with c2:
        sc = scorecard(pd.read_parquet(ROOT / "data" / "forecasts.parquet"))
        st.markdown("**The engine's accuracy in 2016** (WAPE, one month ahead, lower is better)")
        sc["family"] = sc.family.map(lambda f: FAM[f]["label"] if f in FAM else "Average")
        st.dataframe(sc[["family", "seasonal_naive", "naive", "stat"]].rename(columns={"stat": "engine"}),
                     hide_index=True, width="stretch")
        rep = model_report()
        vc = rep["verdicts_2016"]
        st.markdown(f"**Override check**: scores each override by how often similar past overrides helped. On "
                    f"{rep['n_test']:,} simulated 2016 overrides it never saw, those it called *likely helps* improved accuracy "
                    f"{vc['likely helps']['helped']:.0%} of the time and *likely hurts* {vc['likely hurts']['helped']:.0%}.")
        st.dataframe(pd.Series(rep["auc_test_2016"], name="AUC, 2016").to_frame(), width="stretch")
    st.stop()

g: Game = S.game
if g.done:
    S.screen = "debrief"

# ------------------------------------------------------------------ demand review
if S.screen == "demand":
    m = g.month
    st.title(f"Demand review · {m:%B %Y}")
    if S.role == "Supply Head" and f"bot{g.k}" not in S:     # draw the bot's overrides once per month
        S[f"bot{g.k}"] = S.sales_bot.overrides(g)
    bot_over = S.get(f"bot{g.k}", {})
    tab = g.review_table()
    tab["label"] = tab.cell.map(label)
    if S.role == "Supply Head":
        st.info("Sales (a bot) made these overrides. As Supply Head you plan against them next.")
        tab["consensus"] = [bot_over.get(c, (f,))[0] for c, f in zip(tab.cell, tab.stat)]
        tab["reason"] = [bot_over.get(c, (None, ""))[1] for c in tab.cell]
    else:
        st.caption("Change **Your forecast** where you know something the engine doesn't. The target is what Sales wants "
                   "to sell; the forecast should be what customers will actually buy.")
        tab["reason"] = ""
    view = tab[["label", "stat", "range80", "target", "on_hand", "consensus", "reason"]].rename(columns={
        "label": "Product family · warehouse", "stat": "Engine forecast", "range80": "± 80% range", "target": "Sales target",
        "on_hand": "Stock on hand", "consensus": "Your forecast", "reason": "Reason"})
    edited = st.data_editor(view, hide_index=True, width="stretch", disabled=S.role == "Supply Head" or
                            list(view.columns[:5]), key=f"ed{g.k}",
                            column_config={c: st.column_config.NumberColumn(format="%.1f") for c in view.columns[1:6]} |
                            {"Reason": st.column_config.SelectboxColumn(options=REASONS)})
    overrides, chips = {}, []
    for i, r in edited.iterrows():
        c, f = tab.cell[i], tab.stat[i]
        v = float(r["Your forecast"])
        if abs(v - f) > 1e-6 * max(f, 1):
            reason = r["Reason"] or "other"
            overrides[c] = (v, reason, "You" if S.role != "Supply Head" else "Sales bot")
            p, why, verdict = ai_chip(m, c, f, v, reason)
            chips.append({"cell": label(c), "change": f"{(v - f) / max(f, 1e-9):+.0%}", "AI": why, "v": verdict})
    if chips:
        st.subheader("Override check")
        for ch in chips:
            {"helps": st.success, "hurts": st.error, "unsure": st.warning}[ch["v"]](f"**{ch['cell']}** ({ch['change']}): {ch['AI']}")
    if g.results:
        bf = bias_flags(g)
        bf = bf[bf.score >= 60] if len(bf) else bf
        if len(bf):
            with st.expander(f"Bias check: {len(bf)} cell(s) where the forecast looks like the target in disguise"):
                st.dataframe(bf.assign(cell=bf.cell.map(label)), hide_index=True, width="stretch")
    if st.button("Send to supply review", type="primary"):
        S.pending = Decisions(overrides=overrides)
        S.screen = "supply"
        st.rerun()

# ------------------------------------------------------------------ supply review + decide
elif S.screen == "supply":
    m = g.month
    st.title(f"Supply review and decision · {m:%B %Y}")
    dec: Decisions = S.pending
    if S.role == "Sales Head":
        dec = S.supply_bot.decide(g, dec)
        st.info(f"Supply (a bot) chose: overtime **{'on' if dec.overtime else 'off'}**, stock policy **{dec.policy}**.")
    else:
        c1, c2, c3 = st.columns(3)
        dec.overtime = c1.toggle("Overtime (+15% hours, +25% cost on those units)", value=dec.overtime)
        dec.policy = c2.select_slider("Stock policy", ["lean", "standard", "safe"], value=dec.policy,
                                      help="Safety stock of 1.0, 1.65 or 2.33 standard deviations of forecast error")
        dec.allocation = c3.radio("If hours run short", ["fair", "margin"], horizontal=True,
                                  format_func=lambda a: {"fair": "share fairly", "margin": "best margin first"}[a])
    p = g.plan(dec)
    st.metric("Plant hours needed vs available", f"{p['hours_needed']:,.0f} / {p['hours_cap']:,.0f}",
              f"{p['hours_needed'] / p['hours_cap'] - 1:+.0%}", delta_color="inverse")
    rows = []
    for f, meta in FAM.items():
        cs = [c for c in W.cell_ids if W.fam_of[c] == f]
        stat = sum(W.stat(m, c) for c in cs)
        cons = sum(p["consensus"][c] for c in cs)
        tgt = sum(float(W.target.loc[m, c]) for c in cs)
        rows.append({"Family": meta["label"], "Engine $": stat * meta["price"], "Consensus $": cons * meta["price"],
                     "Target $": tgt * meta["price"], "Requested (k units)": sum(p["requested"][c] for c in cs),
                     "Made (k units)": sum(p["made"][c] for c in cs)})
    df = pd.DataFrame(rows)
    fig = go.Figure()
    for col, color in [("Engine $", MUTE), ("Consensus $", INK), ("Target $", ACC)]:
        fig.add_bar(name=col.replace(" $", ""), x=df.Family, y=df[col], marker_color=color)
    fig.update_layout(barmode="group", height=320, margin=dict(l=10, r=10, t=30, b=10), title="The gap in money",
                      plot_bgcolor="white", legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig, width="stretch")
    gap = df["Target $"].sum() - df["Engine $"].sum()
    st.caption(f"Target is {money(gap)} above the engine's forecast this month. Planning to the target means building "
               "stock for sales that may not come; that gap needs a sales plan, not a bigger forecast.")
    st.dataframe(df.round(0), hide_index=True, width="stretch")
    if st.button("Approve and play the month", type="primary"):
        g.play(dec)
        S.last_ledger = ledger(g, only_k=g.k - 1)
        S.screen = "result"
        st.rerun()

# ------------------------------------------------------------------ month result
elif S.screen == "result":
    k = g.k - 1
    res, mon = g.results[k], g.money[k]
    bmon = S.base.money[k]
    st.title(f"What happened in {g.months[k]:%B %Y}")
    c = st.columns(4)
    c[0].metric("Profit", money(mon["profit"]), f"{mon['profit'] - bmon['profit']:+,.0f} vs trusting the engine")
    c[1].metric("Fill rate", f"{sum(r['shipped'] for r in res.values()) / max(sum(r['demand'] for r in res.values()), 1e-9):.1%}")
    c[2].metric("Margin lost to stockouts", money(mon["lost_margin"]))
    c[3].metric("Holding + overtime + write-off", money(mon["holding"] + mon["overtime"] + mon["writeoff"]))
    led = S.last_ledger
    st.subheader("Your decisions, priced")
    if len(led):
        show = led.assign(cell=led.cell.map(lambda c: label(c) if "/" in c else c))
        cols = [c for c in ["owner", "type", "cell", "stat", "value", "actual", "reason", "fva_pts", "profit_impact"] if c in show]
        st.dataframe(show[cols].round(1), hide_index=True, width="stretch",
                     column_config={"profit_impact": st.column_config.NumberColumn("profit impact ($, whole game)", format="%.0f"),
                                    "fva_pts": st.column_config.NumberColumn("accuracy gained (pts)", format="%.1f")})
    else:
        st.caption("No overrides or supply changes this month: the plan followed the engine.")
    st.subheader("Meeting pack")
    pack = write(kpis(g, led))
    st.text(pack["text"])
    st.caption(f"Written by: {pack['source']}")
    if st.button("Next month" if not g.done else "See the debrief", type="primary"):
        S.screen = "debrief" if g.done else "demand"
        st.rerun()

# ------------------------------------------------------------------ debrief
if S.screen == "debrief":
    st.title("Debrief")
    sb = scoreboard(g, S.base)
    you, eng = sb["you"], sb["engine"]
    c = st.columns(4)
    c[0].metric("Your profit", money(you["profit"]), f"{you['profit'] - eng['profit']:+,.0f} vs trusting the engine")
    c[1].metric("Forecast error you planned on", f"{you['wape_consensus']:.1%}", f"{(you['wape_consensus'] - eng['wape_stat']) * 100:+.1f} pts",
                delta_color="inverse")
    c[2].metric("Fill rate", f"{you['fill_rate']:.1%}", f"{(you['fill_rate'] - eng['fill_rate']) * 100:+.1f} pts")
    c[3].metric("Holding + overtime + write-off", money(you["holding"] + you["overtime"] + you["writeoff"]),
                f"{(you['holding'] + you['overtime'] + you['writeoff']) - (eng['holding'] + eng['overtime'] + eng['writeoff']):+,.0f}",
                delta_color="inverse")
    with st.spinner("Pricing every decision by replaying the game without it…"):
        led = ledger(g)
    if len(led):
        by = led.groupby(["owner", "type"]).agg(decisions=("type", "size"), profit_impact=("profit_impact", "sum")).reset_index()
        if "helped" in led:
            ov = led[led.type == "override"]
            st.markdown(f"**Overrides helped accuracy {ov.helped.mean():.0%} of the time** ({len(ov)} overrides).")
        st.dataframe(by.round(0), hide_index=True, width="stretch")
        best, worst = led.loc[led.profit_impact.idxmax()], led.loc[led.profit_impact.idxmin()]
        st.success(f"Best decision: {best.type} on {label(best.cell) if '/' in best.cell else best.cell} in {best.month}: {money(best.profit_impact)}")
        st.error(f"Costliest decision: {worst.type} on {label(worst.cell) if '/' in worst.cell else worst.cell} in {worst.month}: {money(worst.profit_impact)}")
        st.caption("Each decision is priced by replaying the whole game on the same real demand with only that decision "
                   "reverted. Effects that interact need not add up exactly to the total above.")
    st.download_button("Download my game (JSON)", g.to_json(), file_name="sop_game.json")
    if st.button("Play again", type="primary"):
        for k in ("game", "base", "pending", "world"):
            S.pop(k, None)
        S.screen = "lobby"
        st.rerun()
