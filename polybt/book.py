"""Rebuild a Polymarket order book from recorded L2 messages and fill fill-and-kill orders against it.

Nothing here invents liquidity: an order fills only against resting size that was recorded at that moment, level by
level, and a moment with no trustworthy book returns None (the caller records "no book", never a guess).
"""
import numpy as np
import pandas as pd

SCALE = 10_000  # prices are held as integers (1/100 of a cent) so book levels compare exactly


def load_l2(paths) -> tuple:
    """The archive's `incremental_book_L2` files of one token (consecutive days), ordered by exchange time.
    None if they hold no rows (the archive serves an empty file for a token with no messages that day)."""
    frames = []
    for p in paths:
        try:
            frames.append(pd.read_csv(p, usecols=["timestamp", "local_timestamp", "is_snapshot", "side", "price", "amount"]))
        except pd.errors.EmptyDataError:
            pass
    if not frames or not sum(map(len, frames)):
        return None
    df = pd.concat(frames, ignore_index=True)
    # The matching engine's clock decides what an arriving order meets. Ordering by the recorder's clock instead
    # would show a book a few ms older, which after news is a book that still holds quotes already pulled.
    df = df.iloc[np.argsort(df.timestamp.to_numpy(), kind="stable")]
    return (df.timestamp.tolist(), df.local_timestamp.tolist(), df.is_snapshot.astype(bool).tolist(),
            (df.side == "bid").tolist(), np.rint(df.price.to_numpy() * SCALE).astype(int).tolist(), df.amount.tolist())


def book_states(l2: tuple, queries_us, view=None) -> list:
    """The book at each query time (microseconds, ascending): (bids high->low, asks low->high) or None.

    None when no snapshot has arrived yet, when the recording ended over 60 s earlier (a closed market's last book
    must not be traded against), or when the rebuilt book is crossed (messages in flight; not a real quote).

    `view(bids, asks)` (two {price: size} dicts) replaces the full ladders with whatever it returns. A scan asking
    for every second of a day must use it: 86,400 full ladders of one busy token are gigabytes, their tops are not.
    """
    ts, lts, snap, is_bid, px, amt = l2
    bids, asks, out = {}, {}, []
    i, n, seen, prev_snap, prev_lts = 0, len(ts), False, False, -1
    for q in queries_us:
        while i < n and ts[i] <= q:
            if snap[i] and (not prev_snap or lts[i] != prev_lts):  # a new full-book message replaces the book
                bids.clear(), asks.clear()
                seen = True
            side = bids if is_bid[i] else asks
            if amt[i] > 0:
                side[px[i]] = amt[i]
            else:
                side.pop(px[i], None)
            prev_snap, prev_lts = snap[i], lts[i]
            i += 1
        if not seen or (i == n and q - ts[-1] > 60e6) or (bids and asks and max(bids) >= min(asks)):
            out.append(None)
        else:
            out.append(view(bids, asks) if view else (sorted(bids.items(), reverse=True), sorted(asks.items())))
    return out


def fak_buy(asks: list, usd: float, limit: int) -> tuple[float, float, float]:
    """Spend up to `usd` on asks priced at or under `limit`; the rest of the order is killed.
    Returns (shares, cost, fee weight), fee weight being sum(shares * p * (1 - p)) over the fills."""
    shares = cost = weight = 0.0
    for p_int, size in asks:
        if p_int > limit or usd - cost < 1e-9:
            break
        p = p_int / SCALE
        take = min(size, (usd - cost) / p)
        shares, cost, weight = shares + take, cost + take * p, weight + take * p * (1 - p)
    return shares, cost, weight


def fak_sell(bids: list, shares: float) -> tuple[float, float, float]:
    """Sell `shares` down the whole bid ladder. Returns (sold, proceeds, fee weight); sold < shares if bids ran out."""
    sold = proceeds = weight = 0.0
    for p_int, size in bids:
        if shares - sold < 1e-9:
            break
        p = p_int / SCALE
        take = min(size, shares - sold)
        sold, proceeds, weight = sold + take, proceeds + take * p, weight + take * p * (1 - p)
    return sold, proceeds, weight


def fee(rate: float, weight: float) -> float:
    """Polymarket taker fee in USDC: shares * rate * p * (1 - p), rounded to 5 decimals (docs, read 2026-11-16)."""
    return round(rate * weight, 5)
