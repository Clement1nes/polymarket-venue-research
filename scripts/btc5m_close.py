"""The last seconds of the 5-minute Bitcoin markets: python scripts/btc5m_close.py run|report   (needs BOOK_ARCHIVE_KEY)

These markets settle on Chainlink's 60-second TWAP of BTC/USD: Up if the average over the window's last minute is at
or above the average over the minute before it opened. So inside the last minute the answer fills in second by
second: with `left` seconds to go, 60 - left of the 60 prices in the final average are already known.

The rules are in README.md, "the last seconds of the 5-minute Bitcoin markets", written before the run:
  the call    from Binance's prices: the final average expected if the price stays where it is, its distance from
              the opening average in standard deviations of what the remaining seconds can still add. |z| >= 4: sure.
  the trade   0.5 s later, from the recorded book: every offer for that side at 99c (and 97c) or less, taker fee
              paid, held to settlement. A call that turns out wrong loses the stake.
"""
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
import requests

from polybt import book, config, bookarchive

LEFT, Z, LATENCY, CAPS, DAY = (30, 20, 10, 5, 3, 2, 1, 0), 4.0, 0.5, (0.99, 0.97), "2026-11-25"
OUT = config.DATA / "btc5m_close.jsonl"


def script(name: str):
    spec = importlib.util.spec_from_file_location(name, str(config.DATA.parent / "scripts" / f"{name}.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def zscore(px: np.ndarray, end: int, left: int, opened: float, sigma: float) -> float:
    """px[i]: the price at second i; `end`: the index of the window's last second. With `left` seconds to go, how far
    the expected final 60-second average stands from the opening average, in standard deviations of what is left."""
    now = end - left
    expected = (px[end - 59:now + 1].sum() + left * px[now]) / 60        # the seconds already in the average, and the rest at the price now
    sd = px[now] * sigma * (left / 60) * np.sqrt(left / 3)               # an average of `left` more steps of a random walk
    return float((expected - opened) / sd) if sd > 0 else float(np.sign(expected - opened) * np.inf) if expected != opened else 0.0


def run():
    bq, nc = script("btc5m_quotes"), script("noon_close")
    M = [m for m in config.read_jsonl(config.DATA / "hft_markets.jsonl") if m["kind"] == "crypto up/down 5m" and m["slug"].startswith("btc-") and m["closed"]]
    M = sorted((m for m in M if pd.Timestamp(int(m["slug"].rsplit("-", 1)[1]), unit="s").strftime("%Y-%m-%d") == DAY), key=lambda m: m["slug"])
    done = {r["id"] for r in config.read_jsonl(OUT)}
    bt, bp = bq.binance_ticks(DAY)
    with config.open_jsonl(OUT) as out:
        for m in M:
            if m["id"] in done:
                continue
            start = int(m["slug"].rsplit("-", 1)[1])
            g = requests.get(f"https://gamma-api.polymarket.com/markets/{m['id']}", timeout=60).json()
            paid, (up, _), fee = json.loads(g["outcomePrices"]), json.loads(g["clobTokenIds"]), float((g.get("feeSchedule") or {}).get("rate") or 0)
            secs = np.arange(start - 1800, start + 301)
            px = bp[np.maximum(np.searchsorted(bt, secs * 10**6, side="right") - 1, 0)]      # Binance's last trade at each second
            i0, end = 1800, 2100
            opened, final, sigma = px[i0 - 59:i0 + 1].mean(), px[end - 59:end + 1].mean(), np.diff(np.log(px[:i0 + 1])).std()
            rec = {"id": m["id"], "start": start, "up_won": paid[0] == "1", "twap_up": bool(final >= opened), "point_up": bool(px[end] >= px[i0]), "gap_usd": float(final - opened), "calls": []}
            qs = [int((start + 300 - left + LATENCY) * 10**6) for left in LEFT]
            paths = bookarchive.l2_paths(up, qs[0] - 60 * 10**6, qs[-1])
            l2 = book.load_l2(paths) if paths else None
            for left, st in zip(LEFT, book.book_states(l2, qs) if l2 else [None] * len(LEFT)):
                z = zscore(px, end, left, opened, sigma)
                c = {"left": left, "z": z if np.isfinite(z) else float(np.sign(z) * 99), "sure": bool(abs(z) >= Z), "book": st is not None}
                if c["sure"]:
                    for cap in CAPS:
                        sh, cost, best = nc.take(st, z > 0, fee, cap)
                        c[f"sh{cap}"], c[f"cost{cap}"], c["best"] = sh, cost, best
                rec["calls"].append(c)
            out.write(json.dumps(rec) + "\n")
            out.flush()


def report():
    pd.set_option("display.width", 230)
    R = list(config.read_jsonl(OUT))
    twap, point = np.mean([r["twap_up"] == r["up_won"] for r in R]), np.mean([r["point_up"] == r["up_won"] for r in R])
    miss = [abs(r["gap_usd"]) for r in R if r["twap_up"] != r["up_won"]]
    print(f"markets {len(R)} | settled as Binance's 60-second averages say: {twap:.0%} | as Binance's last price against its first says: {point:.0%}"
          f" | where the averages called it wrong the two averages were ${np.median(miss) if miss else 0:.0f} apart at the median, ${max(miss) if miss else 0:.0f} at most (all markets: ${np.median([abs(r['gap_usd']) for r in R]):.0f})")
    rows = []
    for left in LEFT:
        C = [(r, next(c for c in r["calls"] if c["left"] == left)) for r in R]
        sure = [(r, c) for r, c in C if c["sure"]]
        wrong = sum((c["z"] > 0) != r["up_won"] for r, c in sure)
        row = {"seconds left": left, "called sure": len(sure), "wrong": wrong, "no book": sum(not c["book"] for _, c in sure),
               "best offer, median": np.median([c["best"] for _, c in sure if c.get("best") is not None]) if any(c.get("best") is not None for _, c in sure) else np.nan}
        for cap in CAPS:
            pnl = np.array([c[f"sh{cap}"] * ((c["z"] > 0) == r["up_won"]) - c[f"cost{cap}"] for r, c in sure])
            cost = np.array([c[f"cost{cap}"] for _, c in sure])
            boot = [pnl[np.random.default_rng(i).integers(0, len(pnl), len(pnl))].sum() for i in range(2000)] if len(pnl) else [0]
            row.update({f"with an offer at {cap:.0%}": int((cost > 0).sum()), f"spent {cap:.0%}": cost.sum(), f"profit {cap:.0%}": pnl.sum(), f"low {cap:.0%}": np.percentile(boot, 2.5), f"high {cap:.0%}": np.percentile(boot, 97.5)})
        rows.append(row)
    print(f"\nthe side Binance's averages call sure (|z| >= {Z:g}), bought {LATENCY} s later at the recorded book, fee paid, held to settlement:")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
