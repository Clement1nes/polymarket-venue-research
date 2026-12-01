"""Polymarket and Kalshi side by side, for paper trading news (scripts/paper_news.py). Public data only: no key,
no orders. Both venues' books come back in one shape, the offers to BUY one side, cheapest first:
[(price in dollars, shares)].

Polymarket: one book per Yes token; buying No = selling Yes, so No's offers are 1 - each Yes bid.
Kalshi: the book lists BIDS for Yes and for No; buying Yes takes a No bid at 1 - its price, and the reverse.
"""
import json
import re
import time

import pandas as pd
import requests

GAMMA, CLOB, KALSHI = "https://gamma-api.polymarket.com", "https://clob.polymarket.com", "https://api.elections.kalshi.com/trade-api/v2"
KALSHI_FEE = 0.07                    # taker fee per contract: 0.07 x p x (1-p), rounded UP to the cent per order
KALSHI_SKIP = {"Sports", "Crypto", "Climate and Weather"}
# Not news markets: games, crypto and price ladders, weather. Words in the question are enough for a paper run.
POLY_SKIP = re.compile(r"\bvs\.?\b|Up or Down|O/U|Spread:|temperature|°|Bitcoin|Ethereum|Solana|XRP|\bprice of\b|Dota|Counter-Strike|LoL:", re.I)


def poly_markets(min_volume: float = 20_000) -> pd.DataFrame:
    rows, off = [], 0
    while True:
        r = requests.get(GAMMA + "/markets", params={"closed": "false", "active": "true", "limit": 500, "offset": off,
                                                     "volume_num_min": min_volume, "order": "volumeNum", "ascending": "false"}, timeout=60)
        if r.status_code == 422 and off:             # shortcut: the endpoint stops paging near 2,000; the busiest come first
            return pd.DataFrame(rows)
        r.raise_for_status()
        page = r.json()
        for m in page:
            if not m.get("clobTokenIds") or not m.get("acceptingOrders", True) or POLY_SKIP.search(m["question"]):
                continue
            fee = (m.get("feeSchedule") or {}).get("rate", 0) if m.get("feesEnabled") else 0
            rows.append({"venue": "polymarket", "market_id": str(m["id"]), "book_id": json.loads(m["clobTokenIds"])[0],
                         "question": m["question"], "fee_rate": float(fee or 0)})
        if not page:                                     # the endpoint may cap a page below `limit`
            return pd.DataFrame(rows)
        off += len(page)


def kalshi_question(event: dict, m: dict) -> str:
    title = event.get("title") or m.get("title", "")
    sub = m.get("yes_sub_title") or ""
    return title if len(event.get("markets") or []) <= 1 or not sub else f"{title} {sub}"


def kalshi_markets(min_volume: float = 1_000) -> pd.DataFrame:
    rows, cursor = [], ""
    while True:
        r = requests.get(KALSHI + "/events", params={"status": "open", "limit": 200, "with_nested_markets": "true", "cursor": cursor}, timeout=60)
        r.raise_for_status()
        j = r.json()
        for e in j.get("events", []):
            if e.get("category") in KALSHI_SKIP or e.get("event_ticker", "").startswith("KXMVE"):
                continue
            for m in e.get("markets") or []:
                if m.get("status") != "active" or float(m.get("volume_fp") or 0) < min_volume:
                    continue
                rows.append({"venue": "kalshi", "market_id": m["ticker"], "book_id": m["ticker"],
                             "question": kalshi_question(e, m), "fee_rate": KALSHI_FEE})
        cursor = j.get("cursor") or ""
        if not cursor:
            return pd.DataFrame(rows)


def universe() -> pd.DataFrame:
    u = pd.concat([poly_markets(), kalshi_markets()], ignore_index=True)
    return u.assign(created_at=pd.Timestamp("2000-01-01", tz="UTC"), closed_at=pd.NaT)   # pipeline.Candidates wants these


# ---- books -----------------------------------------------------------------------------------------------------------
def poly_offers(book: dict, yes: bool) -> list[tuple]:
    if yes:
        return sorted((float(a["price"]), float(a["size"])) for a in book.get("asks", []))
    return sorted((round(1 - float(b["price"]), 6), float(b["size"])) for b in book.get("bids", []))


def kalshi_offers(book: dict, yes: bool) -> list[tuple]:
    ob = book.get("orderbook_fp") or {}
    other = ob.get("no_dollars" if yes else "yes_dollars") or []     # buying Yes meets the No bids, and the reverse
    return sorted((round(1 - float(p), 6), float(s)) for p, s in other)


_s = requests.Session()


def offers(venue: str, book_id: str, yes: bool) -> tuple[float, list]:
    """(arrival time of the book, offers to buy that side cheapest first)."""
    if venue == "polymarket":
        b = _s.get(CLOB + "/book", params={"token_id": book_id}, timeout=10).json()
        return time.time(), poly_offers(b, yes)
    b = _s.get(f"{KALSHI}/markets/{book_id}/orderbook", timeout=10).json()
    return time.time(), kalshi_offers(b, yes)


def take(offs: list, fee_rate: float, usd: float = 1e18, max_px: float = 0.99) -> dict:
    """Buy cheapest first up to `usd` (fee included) and never above max_px. Profit is if that side then wins."""
    shares = cost = fee = 0.0
    for px, sz in offs:
        if px > max_px or cost + fee >= usd:
            break
        unit = px + fee_rate * px * (1 - px)
        n = min(sz, (usd - cost - fee) / unit)
        shares, cost, fee = shares + n, cost + n * px, fee + n * fee_rate * px * (1 - px)
    return {"best": offs[0][0] if offs else None, "shares": shares, "cost": cost, "fee": fee, "profit_if_right": shares - cost - fee}


def resolution(venue: str, market_id: str):
    """True: Yes won, False: No won, None: not settled yet."""
    if venue == "polymarket":
        m = requests.get(f"{GAMMA}/markets/{market_id}", timeout=30).json()
        p = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
        return (p[0] > .5) if m.get("closed") and p and max(p) > .99 else None
    m = requests.get(f"{KALSHI}/markets/{market_id}", timeout=30).json().get("market", {})
    return {"yes": True, "no": False}.get(m.get("result") or "")
