"""Selling the lottery tickets in mention markets as a resting order: python scripts/mention_tickets.py run [min_event_usd] [max] [limit] | report [min] [max]

Takers who buy Yes under 20c in word markets lose nearly all of it (`scripts/mention_flow.py`). This asks what a NEW
resting seller would have been filled on, with the project's maker backtest (`polybt/maker.py`), whose every
assumption leans against the order:

  whenever the best offer for Yes is CAP (20c) or less and there is a bid, rest one sell order at the best offer,
  QUOTE_USD of tickets, re-priced once a second; it joins the BACK of the queue, the queue ahead shrinks only when
  trades print at that price, and a trade through the price fills it in full (so the buyer who lifts the offers the
  second the word is said takes ours too). At most three quotes short per market a day. Nothing is bought back:
  every share sold is held to resolution and costs $1 if the word counted. Makers pay no fee.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from polybt import arb, config, maker, bookarchive

OUT = config.DATA / "mention_tickets.jsonl"
CAP, QUOTE_USD = 0.20, 20.0


def one_day(token_a: str, token_b: str, day: str, first_us: int, last_us: int) -> dict | None:
    t0 = int(pd.Timestamp(day, tz="UTC").value // 1000)
    grid = np.arange(max(t0, first_us), min(t0 + 86400 * 10**6, last_us), 10**6)
    top = arb.tops(token_a, grid) if len(grid) else None
    if top is None:
        return None
    top[:, ~(top[0] <= CAP + 1e-9)] = np.nan                      # quote only while the offer is 20c or less
    tape = maker.tape(token_a, token_b, day)
    r = maker.simulate(top, grid, tape[(tape.ts >= grid[0]) & (tape.ts <= grid[-1])], 0.0, 0.0, sides=(-1,))
    return {"day": day, "sold": -r["pos"], "premium": r["cash"], "fills": r["fills"], "quoted_s": r["quoted_seconds"]}


def run(min_usd: float = 50_000, max_usd: float = float("inf"), limit: float = float("inf")):
    import importlib.util
    spec = importlib.util.spec_from_file_location("mention_fade", str(config.DATA.parent / "scripts" / "mention_fade.py"))
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    maker.QUOTE_USD = QUOTE_USD
    X = mf.markets(min_usd, max_usd)
    done = {r["market_id"] for r in config.read_jsonl(OUT)}
    X = X.sample(frac=1, random_state=1).head(int(min(limit, len(X))))                               # its own fixed random order; `limit` takes the first of it
    todo = [r for r in X.itertuples() if r.market_id not in done]
    print("word markets", len(X), "| to do", len(todo), flush=True)
    sess = requests.Session()

    def one(r):
        rec = {"market_id": r.market_id, "event_id": r.event_id, "event": r.event_title, "word": r.word, "yes": bool(r.yes_won), "event_usd": float(r.event_usd), "days": []}
        try:
            yes_token, no_token = json.loads(sess.get(f"https://gamma-api.polymarket.com/markets/{r.market_id}", timeout=60).json()["clobTokenIds"])
            a, b = int(r.created_at.timestamp() * 1e6), int(r.closed_at.timestamp() * 1e6)
            for day in pd.date_range(r.created_at.normalize(), r.closed_at.normalize()).strftime("%Y-%m-%d"):
                d = one_day(yes_token, no_token, day, a, b)
                if d:
                    rec["days"].append(d)
        except bookarchive.ArchiveAuthError:
            raise
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"[:120]
        return rec

    with config.open_jsonl(OUT) as out, ThreadPoolExecutor(3) as pool:
        for i, rec in enumerate(pool.map(one, todo)):
            if "error" not in rec:
                out.write(json.dumps(rec) + "\n")
                out.flush()
            sold, prem = sum(d["sold"] for d in rec["days"]), sum(d["premium"] for d in rec["days"])
            print(f"{rec['event'][:44]:44s} {str(rec['word'])[:18]:18s} said {rec['yes']!s:5s} sold {sold:7.0f} for ${prem:7.2f} -> ${prem - sold * rec['yes']:8.2f} {rec.get('error', '')}", flush=True)


def report(min_usd: float = 50_000, max_usd: float = float("inf")):
    pd.set_option("display.width", 250)
    R = pd.DataFrame(config.read_jsonl(OUT))
    R = R[(R.event_usd >= min_usd) & (R.event_usd < max_usd)].copy()
    print(f"events of ${min_usd:,.0f} to ${max_usd:,.0f}")
    R["sold"], R["premium"] = R.days.map(lambda d: sum(x["sold"] for x in d)), R.days.map(lambda d: sum(x["premium"] for x in d))
    R["fills"], R["hours"] = R.days.map(lambda d: sum(x["fills"] for x in d)), R.days.map(lambda d: sum(x["quoted_s"] for x in d) / 3600)
    R["pnl"] = R.premium - R.sold * R.yes
    R["stake"] = R.sold - R.premium                                  # what the No side of those shares costs: the money at risk
    t = R[R.sold > 0]
    ev = R.groupby("event_id")[["pnl", "stake", "premium"]].sum()
    boot = [ev.sample(len(ev), replace=True, random_state=i).pnl.sum() for i in range(2000)]
    print(f"word markets {len(R)} in {R.event_id.nunique()} events | quoted in {int((R.hours > 0).sum())} for {R.hours.sum():,.0f} market-hours | filled in {len(t)} ({int(t.fills.sum())} fills)")
    print(f"tickets sold {t.sold.sum():,.0f} for ${t.premium.sum():,.0f} (average {t.premium.sum() / max(t.sold.sum(), 1):.3f}) | of the markets sold in, the word counted in {int(t.yes.sum())} of {len(t)}"
          f" | paid out ${(t.sold * t.yes).sum():,.0f}")
    print(f"profit ${R.pnl.sum():,.0f} on ${R.stake.sum():,.0f} at risk ({R.pnl.sum() / max(R.stake.sum(), 1):+.1%}) | 95% ${np.percentile(boot, 2.5):,.0f} to ${np.percentile(boot, 97.5):,.0f}"
          f" | events up {int((ev.pnl > 0).sum())}, down {int((ev.pnl < 0).sum())} | worst event ${ev.pnl.min():,.0f} | worst market ${R.pnl.min():,.0f}")
    M = pd.read_json(config.DATA / "pm_mention_markets.json", dtype={"market_id": str}).set_index("market_id").created_at.astype(str).str[:7]
    R["month"] = R.market_id.map(M)
    print("\nby month the market opened:")
    print(R.groupby("month").agg(markets=("pnl", "size"), events=("event_id", "nunique"), sold_in=("sold", lambda s: int((s > 0).sum())), premium=("premium", "sum"), stake=("stake", "sum"), pnl=("pnl", "sum")).round(0).to_string())
    R["who"] = R.event.str.extract(r"What will (.+?) say", expand=False).fillna("other").str.replace(r"^the ", "", regex=True)
    print("\nby speaker:")
    print(R.groupby("who").agg(markets=("pnl", "size"), events=("event_id", "nunique"), premium=("premium", "sum"), stake=("stake", "sum"), pnl=("pnl", "sum")).sort_values("premium", ascending=False).head(10).round(0).to_string())
    print("\nworst markets:")
    print(R.nsmallest(8, "pnl")[["event", "word", "sold", "premium", "pnl"]].assign(event=lambda d: d.event.str[:50]).round(0).to_string(index=False))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]](*map(float, sys.argv[2:]))
