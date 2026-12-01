"""Selling lottery tickets in Kalshi's mention markets as a resting order: python scripts/kalshi_tickets.py run|report

Kalshi keeps no historical book, so a queue cannot be simulated; this rule needs none. A "ticket" is either side of a
word market while it costs 10c or less (Yes when the word looks unlikely, No once it looks said). From the tape
(`data/kalshi_tape/`, written by scripts/kalshi_mention_flow.py), per market and side, with no look-ahead:

  each time a taker BUYS the ticket at p <= 10c, the best offer was p: one second later our offer rests at p - 1c
  (nothing to improve at 1c: no order). An offer 1c better than the one just lifted is first in line, so every later
  taker purchase at our price or higher fills it, up to SIZE contracts an order and CAP contracts a market side.
  A purchase BELOW our price means the market has moved under us: re-price to 1c under that. A purchase above 10c
  fills what is resting (this is the buyer who lifts everything the moment the word is said) and ends the quoting
  until the ticket trades at 10c or less again.

Every contract sold is held to settlement and pays $1 if the ticket wins. Kalshi's maker fee, where it applies, is
0.0175 * p * (1 - p) a contract; it is reported apart as the worst case.
"""
import json
import sys

import numpy as np
import pandas as pd

from polybt import config

TAPES, OUT = config.DATA / "kalshi_tape", config.DATA / "kalshi_tickets.jsonl"
CAP_PRICE, STEP, SIZE, CAP, LATENCY, MAKER_FEE = 0.10, 0.01, 100.0, 500.0, 1.0, 0.0175
EPS = 1e-9


def sell(ts, price, n) -> dict:
    """ts, price, n: the purchases of one ticket by takers, oldest first. {our price in cents: [contracts sold, fills]}."""
    out, order, sold = {}, None, 0.0                         # order: [price, live from, contracts left]
    for t, p, k in zip(ts, price, n):
        if order and t >= order[1] and p >= order[0] - EPS:
            got = min(k, order[2], CAP - sold)
            if got > 0:
                cell = out.setdefault(int(round(order[0] * 100)), [0.0, 0])
                cell[0], cell[1], sold, order[2] = cell[0] + got, cell[1] + 1, sold + got, order[2] - got
            if order[2] <= EPS:
                order = None
        target = round(p - STEP, 4)
        if p > CAP_PRICE + EPS or target < STEP - EPS or sold >= CAP - EPS:
            order = None
        elif order is None or abs(order[0] - target) > EPS:
            order = [target, t + LATENCY, SIZE]
    return out


def run():
    done = {r["event_id"] for r in config.read_jsonl(OUT)}
    with config.open_jsonl(OUT) as out:
        for path in sorted(TAPES.glob("*.parquet")):
            if path.stem in done:
                continue
            T = pd.read_parquet(path).sort_values(["ticker", "ts"], kind="stable")
            rec = {"event_id": path.stem, "month": pd.Timestamp(T.ts.min(), unit="s").strftime("%Y-%m"), "sides": []}
            for ticker, g in T.groupby("ticker", sort=False):
                for side in ("yes", "no"):
                    b = g[g.taker_side == side]
                    cells = sell(b.ts.to_numpy(), (b.yes if side == "yes" else 1 - b.yes).to_numpy(), b.n.to_numpy())
                    if cells:
                        rec["sides"].append({"ticker": ticker, "ticket": side, "pays": bool(g.won.iloc[0]) == (side == "yes"), "cells": cells})
            out.write(json.dumps(rec) + "\n")
            sold = sum(c[0] for s in rec["sides"] for c in s["cells"].values())
            print(f"{path.stem:40s} ticket sides sold {len(rec['sides']):4d} contracts {sold:9.0f}", flush=True)


def report():
    pd.set_option("display.width", 250)
    R = config.read_jsonl(OUT)
    D = pd.DataFrame([{"event_id": r["event_id"], "month": r["month"], "ticker": s["ticker"], "ticket": s["ticket"], "pays": s["pays"], "price": int(c) / 100, "sold": v[0], "fills": v[1]}
                      for r in R for s in r["sides"] for c, v in s["cells"].items()])
    D["premium"], D["payout"] = D.sold * D.price, D.sold * D.pays
    D["pnl"], D["stake"], D["fee"] = D.premium - D.payout, D.sold * (1 - D.price), MAKER_FEE * D.sold * D.price * (1 - D.price)

    def line(d):
        ev = d.groupby("event_id")[["pnl", "stake"]].sum().reindex([r["event_id"] for r in R], fill_value=0.0)
        boot = [ev.sample(len(ev), replace=True, random_state=i).pnl.sum() for i in range(2000)]
        return {"events": int((ev.stake > 0).sum()), "ticket sides": d.groupby(["ticker", "ticket"]).ngroups, "paid out in": d[d.pays].groupby(["ticker", "ticket"]).ngroups, "contracts": d.sold.sum(),
                "avg price": d.premium.sum() / max(d.sold.sum(), 1), "share that paid": d.payout.sum() / max(d.sold.sum(), 1), "premium": d.premium.sum(), "paid out": d.payout.sum(),
                "pnl": d.pnl.sum(), "maker fee if charged": d.fee.sum(), "at risk": d.stake.sum(), "return": d.pnl.sum() / max(d.stake.sum(), 1),
                "95% low": np.percentile(boot, 2.5), "95% high": np.percentile(boot, 97.5), "events up/down": f"{int((ev.pnl > 0).sum())} / {int((ev.pnl < 0).sum())}",
                "median event": ev.pnl.median(), "worst event": ev.pnl.min()}

    print(f"events {len(R)} | {SIZE:.0f} contracts an order, {CAP:.0f} a market side, tickets at {CAP_PRICE:.0%} or less, our offer 1c under the last purchase")
    print(pd.DataFrame([{"": "all", **line(D)}] + [{"": f"{k} tickets", **line(g)} for k, g in D.groupby("ticket")]).round(3).T.to_string(header=False))
    print("\nby our price:")
    print(pd.DataFrame([{"our price": f"{int(k * 100)}c", **line(g)} for k, g in D.groupby("price")])[["our price", "ticket sides", "contracts", "share that paid", "premium", "paid out", "pnl", "return", "95% low", "95% high"]].round(4).to_string(index=False))
    print("\nby month:")
    print(pd.DataFrame([{"month": k, **line(g)} for k, g in D.groupby("month")])[["month", "events", "contracts", "premium", "paid out", "pnl", "at risk", "return", "events up/down"]].round(3).to_string(index=False))
    D["series"] = D.event_id.str.split("-").str[0]
    top = D.groupby("series").stake.sum().nlargest(10).index
    print("\nby series (largest):")
    print(pd.DataFrame([{"series": k, **line(g)} for k, g in D[D.series.isin(top)].groupby("series")])[["series", "events", "contracts", "premium", "paid out", "pnl", "return", "events up/down"]].round(3).to_string(index=False))
    worst = D.groupby(["event_id", "ticker", "ticket"])[["sold", "premium", "payout", "pnl"]].sum().nsmallest(8, "pnl")
    print("\nworst ticket sides:")
    print(worst.round(0).to_string())


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
