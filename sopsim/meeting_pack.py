"""The one-page executive S&OP summary. Template by default; optional LLM rewrite whose numbers are checked."""
from __future__ import annotations

import json
import os
import re

import pandas as pd

NUM = re.compile(r"(?<![\w.])[-+]?\$?\d[\d,]*(?:\.\d+)?[%kKmM]?")


def kpis(game, led: pd.DataFrame | None = None) -> dict:
    m = game.money[-1]
    res = game.results[-1]
    d = sum(r["demand"] for r in res.values())
    fams = game.w.cfg["families"]
    by_fam = {}
    for c, r in res.items():
        f = fams[game.w.fam_of[c]]["label"]
        x = by_fam.setdefault(f, {"demand": 0, "shipped": 0, "target": 0, "consensus": 0, "stat": 0})
        for k in x:
            x[k] += r[k] if k in r else 0
    gaps = sorted(((f, x["target"] - x["stat"], x["target"]) for f, x in by_fam.items()), key=lambda t: -abs(t[1] / max(t[2], 1e-9)))
    worst_fill = sorted(((f, x["shipped"] / max(x["demand"], 1e-9)) for f, x in by_fam.items()), key=lambda t: t[1])
    out = {"month": str(game.months[game.k - 1].date())[:7], "profit": round(m["profit"]), "revenue": round(m["revenue"]),
           "lost_margin": round(m["lost_margin"]), "fill_rate_pct": round(100 * sum(r["shipped"] for r in res.values()) / max(d, 1e-9), 1),
           "hours_needed": round(m["hours_needed"]), "hours_cap": round(m["hours_cap"]),
           "biggest_target_gap": {"family": gaps[0][0], "gap_pct": round(100 * gaps[0][1] / max(gaps[0][2], 1e-9), 1)},
           "lowest_fill": {"family": worst_fill[0][0], "fill_pct": round(100 * worst_fill[0][1], 1)}}
    if led is not None and len(led) and "profit_impact" in led:
        cur = led[led.k == game.k - 1].dropna(subset=["profit_impact"])
        if len(cur):
            best, worst = cur.loc[cur.profit_impact.idxmax()], cur.loc[cur.profit_impact.idxmin()]
            out["best_decision"] = {"what": f"{best.type} {best.cell}", "impact": round(best.profit_impact)}
            out["worst_decision"] = {"what": f"{worst.type} {worst.cell}", "impact": round(worst.profit_impact)}
    return out


def template(k: dict) -> str:
    lines = [f"S&OP summary for {k['month']}.",
             f"Profit was ${k['profit']:,} on revenue of ${k['revenue']:,}; fill rate {k['fill_rate_pct']}%, "
             f"with ${k['lost_margin']:,} of margin lost to stockouts.",
             f"The plant needed {k['hours_needed']:,} hours against {k['hours_cap']:,} available.",
             f"Largest gap between target and the engine's forecast: {k['biggest_target_gap']['family']} "
             f"({k['biggest_target_gap']['gap_pct']}%). Treat that gap as a sales plan to fund, not as a forecast.",
             f"Weakest service: {k['lowest_fill']['family']} at {k['lowest_fill']['fill_pct']}% fill."]
    if "best_decision" in k:
        lines.append(f"Best decision this month: {k['best_decision']['what']} (${k['best_decision']['impact']:,}). "
                     f"Costliest: {k['worst_decision']['what']} (${k['worst_decision']['impact']:,}).")
    lines.append("Decision needed: approve next month's plan, and agree who owns the target gap.")
    return "\n".join(lines)


def _num(t):
    t = t.replace("$", "").replace(",", "")
    mult = {"k": 1e3, "m": 1e6}.get(t[-1].lower(), 1) if t[-1].lower() in "km" else 1
    return float(t.rstrip("%kKmM")) * mult


def unsupported(text: str, k: dict) -> list[str]:
    allowed = []
    def walk(x):
        if isinstance(x, (int, float)) and not isinstance(x, bool):
            allowed.append(float(x))
        elif isinstance(x, str):
            allowed.extend(_num(t) for t in NUM.findall(x) if any(ch.isdigit() for ch in t))
        elif isinstance(x, dict):
            [walk(v) for v in x.values()]
    walk(k)
    bad = []
    for t in NUM.findall(text):
        v = _num(t)
        if not any(abs(v - a) <= max(abs(a) * 0.01, 0.6) for a in allowed):
            bad.append(t)
    return bad


def write(k: dict) -> dict:
    base = template(k)
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return {"text": base, "source": "template"}
    try:
        import anthropic
        r = anthropic.Anthropic(api_key=key).messages.create(
            model=os.environ.get("SOP_LLM_MODEL", "claude-haiku-5-5"), max_tokens=350, temperature=0,
            system="Write a 5-line executive S&OP summary from this JSON. Use only numbers in the JSON. End with the decision needed.",
            messages=[{"role": "user", "content": json.dumps(k)}])
        text = r.content[0].text.strip()
        bad = unsupported(text, k)
        return {"text": base, "source": f"template (LLM text rejected: {bad[:3]})"} if bad else {"text": text, "source": "llm"}
    except Exception as e:
        return {"text": base, "source": f"template ({type(e).__name__})"}
