"""Does Kalshi lag Polymarket when a market reprices? Kalshi's tape against Polymarket's recorded book.

Kalshi publishes every trade (price, size, which side the taker took, microsecond time) but no historical book.
A taker who bought an outcome at p on Kalshi at time t proves that offer stood until t. If Polymarket was already
BIDDING more than p for the same outcome `lag` seconds earlier, the same contract could have been bought on Kalshi
and sold on Polymarket (by buying the opposite outcome there) for bid - p less both fees, whoever wins. The sum over
such trades is what slower Kalshi buyers captured: a lower bound on what stood there for anyone watching Polymarket.
"""
import numpy as np
import pandas as pd
import requests

from . import book, bookarchive

KALSHI, KALSHI_FEE = "https://api.elections.kalshi.com/trade-api/v2", 0.07


def kalshi_trades(ticker: str, a: int, b: int) -> pd.DataFrame:
    """Trades of one market in [a, b] (epoch seconds), oldest first: ts, yes (Yes price), n (contracts), taker_side.
    Trades before Kalshi's archive cutoff are served by /historical/trades."""
    out = []
    for path in ("/markets/trades", "/historical/trades"):
        cur = ""
        while True:
            r = requests.get(KALSHI + path, params={"ticker": ticker, "min_ts": a, "max_ts": b, "limit": 1000, "cursor": cur}, timeout=60)
            if r.status_code != 200:
                break
            j = r.json()
            out += j.get("trades", [])
            cur = j.get("cursor") or ""
            if not cur:
                break
        if out:
            break
    if not out:
        return pd.DataFrame(columns=["ts", "yes", "n", "taker_side"])
    d = pd.DataFrame(out)
    return pd.DataFrame({"ts": pd.to_datetime(d.created_time, format="ISO8601", utc=True).astype("datetime64[ns, UTC]").astype("int64") / 1e9, "yes": d.yes_price_dollars.astype(float),
                         "n": d.count_fp.astype(float), "taker_side": d.taker_side}).sort_values("ts", ignore_index=True)


def against_polymarket(k: pd.DataFrame, pm_token: str, same_side: bool = True, lag: float = 1.0) -> pd.DataFrame:
    """Each Kalshi trade with what Polymarket bid and asked, `lag` seconds earlier, for the outcome the Kalshi taker
    BOUGHT. pm_token is the Polymarket Yes token of the twin market; same_side=False when the twin's Yes is Kalshi's No.
    Adds p (price the taker paid), pm_bid, pm_ask, pm_bid_size (shares bid at pm_bid or better within 1c)."""
    if k.empty:
        return k.assign(p=[], pm_bid=[], pm_ask=[], pm_bid_size=[])
    qs = ((k.ts - lag) * 1e6).astype("int64").tolist()
    paths = bookarchive.l2_paths(pm_token, min(qs) - 120 * 10**6, max(qs))
    l2 = book.load_l2(paths) if paths else None
    states = book.book_states(l2, qs) if l2 else [None] * len(qs)
    S, rows = book.SCALE, []
    for r, st in zip(k.itertuples(), states):
        buys_yes = r.taker_side == "yes"
        p = r.yes if buys_yes else 1 - r.yes
        bid = ask = size = np.nan
        if st and st[0] and st[1]:
            bids, asks = st
            if buys_yes == same_side:                 # the taker's outcome is Polymarket's Yes
                bid, ask = bids[0][0] / S, asks[0][0] / S
                size = sum(s for q, s in bids if q >= bids[0][0] - 0.01 * S)
            else:                                     # ... is Polymarket's No: its bid is 1 - the Yes ask
                bid, ask = 1 - asks[0][0] / S, 1 - bids[0][0] / S
                size = sum(s for q, s in asks if q <= asks[0][0] + 0.01 * S)
        rows.append((p, bid, ask, size))
    return pd.concat([k.reset_index(drop=True), pd.DataFrame(rows, columns=["p", "pm_bid", "pm_ask", "pm_bid_size"])], axis=1)


def locked(x: pd.DataFrame, pm_fee: float, margin: float = 0.0) -> pd.Series:
    """Profit per contract from buying at the Kalshi trade's price and selling at Polymarket's earlier bid, after
    both taker fees; NaN where there was no Polymarket book. Positive only where it beats `margin`."""
    g = x.pm_bid - x.p - KALSHI_FEE * x.p * (1 - x.p) - pm_fee * x.pm_bid * (1 - x.pm_bid)
    return g.where(g > margin)
