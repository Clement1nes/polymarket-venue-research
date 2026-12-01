"""Who loses in Kalshi's mention markets: python scripts/kalshi_mention_flow.py run|report   (free, resumable)

The same reading as scripts/mention_flow.py on the second venue: every trade of every word market in the settled
Kalshi mention events since 27 Sep 2026, held to settlement. Kalshi's tape names the taker's side; the taker pays
0.07 * p * (1 - p) a contract, and the resting order's profit is shown before any maker fee.
"""
import importlib.util
import json
import sys
import time

import numpy as np
import pandas as pd
import requests

from polybt import config, xlag

OUT, TAPES = config.DATA / "kalshi_mention_flow.jsonl", config.DATA / "kalshi_tape"
spec = importlib.util.spec_from_file_location("mention_flow", str(config.DATA.parent / "scripts" / "mention_flow.py"))
fl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fl)


def run():
    E = pd.read_json(config.DATA / "kalshi_mention_events.json")
    E = E[E.close >= "2026-09-27"].sort_values("vol", ascending=False)
    done = {r["event_id"] for r in config.read_jsonl(OUT)}
    sess = requests.Session()
    with config.open_jsonl(OUT) as out:
        for e in E.itertuples():
            if e.event in done:
                continue
            r = sess.get(f"{xlag.KALSHI}/events/{e.event}", params={"with_nested_markets": "true"}, timeout=60)
            if r.status_code != 200:
                time.sleep(2)
                continue
            n, tapes = 0, []
            for m in r.json()["event"].get("markets") or []:
                if m.get("result") not in ("yes", "no") or float(m.get("volume_fp") or 0) <= 0:
                    continue
                a, b = int(pd.Timestamp(m["open_time"]).timestamp()), int(pd.Timestamp(m["close_time"]).timestamp()) + 60
                k = xlag.kalshi_trades(m["ticker"], a, b)
                if len(k):
                    tapes.append(k[["ts", "yes", "n", "taker_side"]].assign(ticker=m["ticker"], won=m["result"] == "yes", open=a))
                    t = pd.DataFrame({"ts": (k.ts.to_numpy() * 1e6).astype(np.int64), "side": np.where(k.taker_side == "yes", 1, -1), "price": k.yes.to_numpy(), "shares": k.n.to_numpy()})
                    out.write(json.dumps({"market_id": m["ticker"], "event_id": e.event, "event": e.title, "word": m.get("yes_sub_title"), "yes": m["result"] == "yes",
                                          "trades": len(t), "month": m["open_time"][:7], "cells": fl.cells(t, a * 10**6, m["result"] == "yes", xlag.KALSHI_FEE)}) + "\n")
                    n += 1
                time.sleep(0.05)
            out.flush()
            if tapes:                                           # the raw tape is kept: the resting-order simulation reads it
                TAPES.mkdir(exist_ok=True)
                pd.concat(tapes).to_parquet(TAPES / f"{e.event}.parquet")
            print(f"{e.title[:60]:60s} word markets {n}", flush=True)


def report():
    pd.set_option("display.width", 250)
    R = config.read_jsonl(OUT)
    C = pd.DataFrame([[r["market_id"], r["event_id"], r["event"], r["month"], r["yes"], *c] for r in R for c in r["cells"]],
                     columns=["market_id", "event_id", "event", "month", "yes", "side", "band", "age", "shares", "paid", "profit", "fee"])
    C["taker"], C["maker"] = C.profit - C.fee, -C.profit
    print(f"word markets {len(R)} in {C.event_id.nunique()} events | trades {sum(r['trades'] for r in R):,} | takers paid ${C.paid.sum():,.0f} | takers made ${C.taker.sum():,.0f} | resting orders made ${C.maker.sum():,.0f}")
    C["taker bought"] = np.where(C.side > 0, "Yes", "No")
    C["price of Yes"] = pd.cut(C.band, [-1, 0, 1, 3, 5, 7, 8, 9], labels=["0-10c", "10-20c", "20-40c", "40-60c", "60-80c", "80-90c", "90-100c"])
    for by in (["taker bought"], ["taker bought", "price of Yes"], ["taker bought", "age"]):
        print("\nby " + " and ".join(by) + ":")
        print(fl.table(C, by))
    C["series"] = C.event_id.str.split("-").str[0]
    low = C[(C.side > 0) & (C.band <= 1)]
    print("\ntaker bought Yes under 20c, by month:")
    print(fl.table(low, ["month"]))
    print("\ntaker bought Yes under 20c, by series (largest):")
    print(fl.table(low[low.series.isin(low.groupby("series").paid.sum().nlargest(10).index)], ["series"]))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
