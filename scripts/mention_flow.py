"""Who loses in mention markets: python scripts/mention_flow.py run [min_event_usd] | report [min] [max]

Buying No from the bids six hours after a word market opens loses, and so does buying Yes from the offers
(`scripts/mention_fade.py`): whoever crosses the spread pays. This reads the other side. Every trade of every word
market in the events with $50k+ (the archive trade tape, both tokens, the market's whole life), each held to resolution:

  taker bought Yes at p   the taker makes (1 - p) a share if the word was said, loses p if not, and pays the fee;
                          the resting order that sold to them makes the opposite and pays none.
  taker sold Yes at p     the mirror.

Kept per market by side, by price (10c bands) and by the market's age at the trade. A resting order that was
picked off when the word was said is in here like any other fill, so the maker's column is what makers really made.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

from polybt import config, maker, bookarchive

OUT = config.DATA / "mention_flow.jsonl"
FEE = 0.05
AGES = ((0, 6, "under 6 h"), (6, 24, "6 to 24 h"), (24, 1e9, "over 24 h"))


def cells(t: pd.DataFrame, created_us: int, yes: bool, fee: float = FEE) -> list:
    """[side, price band (0-9), age label, shares, dollars paid by the taker, taker's profit before fee, fee] per cell."""
    if t.empty:
        return []
    age = (t.ts.to_numpy() - created_us) / 3.6e9
    d = pd.DataFrame({"side": t.side.to_numpy(), "band": np.clip((t.price.to_numpy() * 10).astype(int), 0, 9),
                      "age": np.select([age < hi for _, hi, _ in AGES], [label for *_, label in AGES], AGES[-1][2]), "shares": t.shares.to_numpy(),
                      # a taker who SOLD Yes at p bought No at 1 - p: that is what they paid
                      "paid": t.shares.to_numpy() * np.where(t.side > 0, t.price, 1 - t.price),
                      "profit": t.shares.to_numpy() * t.side.to_numpy() * (float(yes) - t.price.to_numpy()),
                      "fee": fee * t.shares.to_numpy() * t.price.to_numpy() * (1 - t.price.to_numpy())})
    g = d.groupby(["side", "band", "age"], as_index=False)[["shares", "paid", "profit", "fee"]].sum()
    return [[int(r.side), int(r.band), r.age, float(r.shares), float(r.paid), float(r.profit), float(r.fee)] for r in g.itertuples()]


def run(min_usd: float = 50_000):
    import importlib.util
    spec = importlib.util.spec_from_file_location("mention_fade", str(config.DATA.parent / "scripts" / "mention_fade.py"))
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    X = mf.markets(min_usd)
    done = {r["market_id"] for r in config.read_jsonl(OUT)}
    todo = [r for r in X.sample(frac=1, random_state=0).itertuples() if r.market_id not in done]
    print("word markets", len(X), "in", X.event_id.nunique(), "events | to do", len(todo), flush=True)
    sess = requests.Session()

    def one(r):
        try:
            m = sess.get(f"https://gamma-api.polymarket.com/markets/{r.market_id}", timeout=60).json()
            yes_token, no_token = json.loads(m["clobTokenIds"])
            days = pd.date_range(r.created_at.normalize(), r.closed_at.normalize()).strftime("%Y-%m-%d")
            t = pd.concat([maker.tape(yes_token, no_token, d) for d in days])
        except bookarchive.ArchiveAuthError:
            raise
        except Exception as e:
            return {"market_id": r.market_id, "status": f"error {type(e).__name__}"}
        return {"market_id": r.market_id, "event_id": r.event_id, "event": r.event_title, "word": r.word, "yes": bool(r.yes_won), "event_usd": float(r.event_usd),
                "status": "ok", "trades": len(t), "cells": cells(t, int(r.created_at.timestamp() * 1e6), bool(r.yes_won))}

    with config.open_jsonl(OUT) as out, ThreadPoolExecutor(4) as pool:
        for i, rec in enumerate(pool.map(one, todo)):
            if rec["status"] == "ok":
                out.write(json.dumps(rec) + "\n")
                out.flush()
            if i % 50 == 0:
                print(i, rec.get("event", "")[:50], rec.get("word"), rec["status"], rec.get("trades"), flush=True)


def table(d, by):
    rows = []
    for key, g in d.groupby(by, observed=True):
        ev = g.groupby("event_id")[["maker", "paid"]].sum()
        boot = [(lambda s: s.maker.sum() / s.paid.sum())(ev.sample(len(ev), replace=True, random_state=i)) for i in range(1000)]
        rows.append({**dict(zip(by, key if isinstance(key, tuple) else (key,))), "markets": g.market_id.nunique(), "events": len(ev), "takers paid": g.paid.sum(), "takers made": g.taker.sum(),
                     "makers made": g.maker.sum(), "maker return": g.maker.sum() / g.paid.sum(), "95% low": np.percentile(boot, 2.5), "95% high": np.percentile(boot, 97.5),
                     "events makers up": f"{int((ev.maker > 0).sum())} / {int((ev.maker < 0).sum())}"})
    return pd.DataFrame(rows).round(3).to_string(index=False)


def report(min_usd: float = 50_000, max_usd: float = float("inf")):
    pd.set_option("display.width", 250)
    R = [r for r in config.read_jsonl(OUT) if min_usd <= r["event_usd"] < max_usd]
    C = pd.DataFrame([[r["market_id"], r["event_id"], r["event"], r["yes"], *c] for r in R for c in r["cells"]],
                     columns=["market_id", "event_id", "event", "yes", "side", "band", "age", "shares", "paid", "profit", "fee"])
    C["taker"], C["maker"] = C.profit - C.fee, -C.profit
    print(f"word markets {len(R)} in {C.event_id.nunique()} events | trades {sum(r['trades'] for r in R):,} | takers paid ${C.paid.sum():,.0f} | takers made ${C.taker.sum():,.0f} | makers made ${C.maker.sum():,.0f}")

    C["taker bought"] = np.where(C.side > 0, "Yes", "No")
    C["price of Yes"] = pd.cut(C.band, [-1, 1, 3, 5, 7, 9], labels=["0-20c", "20-40c", "40-60c", "60-80c", "80-100c"])
    print("\nby what the taker bought:")
    print(table(C, ["taker bought"]))
    print("\nby what the taker bought and the price of Yes at the trade:")
    print(table(C, ["taker bought", "price of Yes"]))
    print("\nby what the taker bought and the market's age:")
    print(table(C, ["taker bought", "age"]))
    C["month"] = C.market_id.map(pd.read_json(config.DATA / "pm_mention_markets.json", dtype={"market_id": str}).set_index("market_id").created_at.astype(str).str[:7])
    print("\ntaker bought Yes, by month:")
    print(table(C[C.side > 0], ["month"]))
    C["who"] = C.event.str.extract(r"What will (.+?) say", expand=False).fillna("other").str.replace(r"^the ", "", regex=True)
    top = C.groupby("who").paid.sum().nlargest(8).index
    print("\ntaker bought Yes, by speaker:")
    print(table(C[(C.side > 0) & C.who.isin(top)], ["who"]))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]](*map(float, sys.argv[2:]))
