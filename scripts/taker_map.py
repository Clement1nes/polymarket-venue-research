"""Where do takers win? A map of every non-sports family: python scripts/taker_map.py run|report

Where does crossing the spread make money? Instead of guessing, this measures it everywhere:
every taker fill (Polymarket's public data API) in every non-sports market that settled 2 Oct to 16 Nov 2026, held
to settlement, fee paid. A sale of a token at p is counted as a purchase of the other side at 1 - p.

Per market the fills are kept by price paid and by how long before the market closed they were made; the report
groups markets into families by the template of the question and ranks families by what takers made.
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from polybt import config, wallets

OUT = config.DATA / "taker_map.jsonl"
FILES = ("other_all_2026-10-02_2026-10-25.parquet", "other_all_2026-10-25_2026-11-17.parquet")
PRICES, LATE = (0, .10, .50, .90, .97, 1.0001), (0, 1, 6, 24, 1e9)          # price paid; hours before the market closed
MONTH = r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b"


def template(q: str) -> str:
    q = re.sub(MONTH, "MON", q or "?")
    q = re.sub(r'"[^"]+"|“[^”]+”', '"W"', q)
    return re.sub(r"[\d,\.]+", "#", q)[:80]


def markets() -> pd.DataFrame:
    d = pd.concat([pd.read_parquet(config.DATA / f) for f in FILES]).drop_duplicates("market_id")
    return d[(d.final >= .97) | (d.final <= .03)]


def run():
    M = markets()
    info = {}
    for m in M.itertuples():
        close = m.closed_at.timestamp()
        info[m.token_a] = (str(m.market_id), float(m.final >= .97), close, float(m.fee_rate or 0))
        info[m.token_b] = (str(m.market_id), float(m.final <= .03), close, float(m.fee_rate or 0))
    events = sorted(M.event_id.unique())
    batches = [events[i:i + 20] for i in range(0, len(events), 20)]
    done = {r["batch"] for r in config.read_jsonl(OUT)}
    print("markets", len(M), "| events", len(events), "| batches", len(batches), "| done", len(done), flush=True)
    def work(b):
        cells, n = {}, 0
        for t in wallets.event_trades(batches[b]):
            i = info.get(t["token_id"])
            if i is None:
                continue
            buy = t["side"] == "BUY"
            p, won = (t["price"], i[1]) if buy else (1 - t["price"], 1 - i[1])   # a sale at p = the other side bought at 1 - p
            k = (i[0], int(np.searchsorted(PRICES, p, side="right")) - 1, int(np.searchsorted(LATE, max(i[2] - t["timestamp"], 0) / 3600, side="right")) - 1)
            c = cells.setdefault(k, [0.0, 0.0, 0.0, 0])
            c[0] += t["size"] * p
            c[1] += t["size"] * (won - p)
            c[2] += i[3] * t["size"] * p * (1 - p)
            c[3] += 1
            n += 1
        return b, cells, n

    with config.open_jsonl(OUT) as out, ThreadPoolExecutor(3) as pool:
        for b, cells, n in pool.map(work, [b for b in range(len(batches)) if b not in done]):
            out.write(json.dumps({"batch": b, "cells": [[*k, *v] for k, v in cells.items()]}) + "\n")
            out.flush()
            print(f"batch {b} of {len(batches)} | fills {n}", flush=True)


def report():
    pd.set_option("display.width", 250, "display.max_colwidth", 82, "display.max_rows", 300)
    M = markets()
    once = {r["batch"]: r for r in config.read_jsonl(OUT)}                 # a batch pulled twice (two runs at once) counts once
    C = pd.DataFrame([c for r in once.values() for c in r["cells"]], columns=["market_id", "price", "late", "cost", "gross", "fee", "fills"])
    M = M.assign(market_id=M.market_id.astype(str), family=M.question.map(template))
    C = C.merge(M[["market_id", "event_id", "family", "kind"]], on="market_id")
    C["pnl"] = C.gross - C.fee
    print(f"fills {int(C.fills.sum()):,} in {C.market_id.nunique():,} markets | takers paid ${C.cost.sum():,.0f} | made ${C.pnl.sum():,.0f} after ${C.fee.sum():,.0f} of fees ({C.pnl.sum() / C.cost.sum():+.2%})")

    def table(d, by, min_events=1):
        rows = []
        for key, g in d.groupby(by, observed=True):
            ev = g.groupby("event_id")[["pnl", "cost"]].sum()
            if len(ev) < min_events:
                continue
            boot = [(lambda s: s.pnl.sum() / s.cost.sum())(ev.sample(len(ev), replace=True, random_state=i)) for i in range(400)]
            rows.append({by: key, "events": len(ev), "markets": g.market_id.nunique(), "fills": int(g.fills.sum()), "takers paid": g.cost.sum(), "takers made": g.pnl.sum(),
                         "return": g.pnl.sum() / g.cost.sum(), "95% low": np.percentile(boot, 2.5), "95% high": np.percentile(boot, 97.5), "events up": float((ev.pnl > 0).mean())})
        return pd.DataFrame(rows)

    print("\nby fee type:")
    print(table(C, "kind").sort_values("takers made", ascending=False).round(3).to_string(index=False))
    C["price paid"] = C.price.map(dict(enumerate(["under 10c", "10-50c", "50-90c", "90-97c", "97c+"])))
    C["before the close"] = C.late.map(dict(enumerate(["under 1 h", "1-6 h", "6-24 h", "over 24 h"])))
    print("\nby price paid:")
    print(table(C, "price paid").round(3).to_string(index=False))
    print("\nby time before the market closed:")
    print(table(C, "before the close").round(3).to_string(index=False))
    f = table(C, "family", min_events=8)
    f = f[f["takers paid"] >= 50_000]
    print(f"\nfamilies with 8+ events and $50k+ paid: {len(f)} | those where takers made money with a 95% interval above zero:")
    print(f[f["95% low"] > 0].sort_values("takers made", ascending=False).head(40).round(3).to_string(index=False))
    print("\nthe 25 families where takers made the most, whatever the interval:")
    print(f.sort_values("takers made", ascending=False).head(25).round(3).to_string(index=False))
    print("\nand lost the most:")
    print(f.sort_values("takers made").head(12).round(3).to_string(index=False))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
